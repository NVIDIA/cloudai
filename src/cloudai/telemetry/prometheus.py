# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import gzip
import json
import logging
import math
import re
import time
from datetime import datetime
from typing import Annotated, Any, cast
from urllib.parse import urlencode

import requests
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from cloudai.core import TelemetryConfig, TelemetrySample, TelemetrySource

Label = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
COUNTER_NAME = re.compile(r"[A-Za-z_:][A-Za-z0-9_:]*")


class PrometheusQuery(BaseModel):
    """A PromQL expression whose node label can differ from the source default."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, description="PromQL expression. Use $nodes in a regex matcher for the job nodes.")
    node_label: Label | None = Field(default=None, description="Override the source's node label for this query.")


class PrometheusTelemetryConfig(TelemetryConfig):
    """Configuration of a Prometheus-compatible range query source."""

    url: str = Field(default="", description="Base URL of the Prometheus HTTP API.")
    node_label: Label = Field(default="host", description="Label containing the job node name.")
    queries: dict[str, str | PrometheusQuery] = Field(
        default_factory=dict, description="PromQL by counter name. Use $nodes for the job's node matcher."
    )
    settle_s: float = Field(
        default=0, ge=0, description="Seconds after the workload to allow for scraping and ingestion."
    )
    timeout_s: float = Field(default=60, gt=0, description="Seconds shared by this source's requests after settling.")

    @model_validator(mode="after")
    def check_queries(self) -> Self:
        if self.enable and not self.url.startswith(("http://", "https://")):
            raise ValueError("An enabled Prometheus source needs an HTTP or HTTPS URL.")
        for counter in self.counters:
            if not COUNTER_NAME.fullmatch(counter):
                raise ValueError(f"'{counter}' is not a valid Prometheus metric name.")
        if len(set(self.counters)) != len(self.counters):
            raise ValueError("Counters are listed more than once.")
        if unknown := self.queries.keys() - set(self.counters):
            raise ValueError(f"Queries without a matching counter: {', '.join(sorted(unknown))}.")
        return self

    def query_for(self, counter: str, matcher: str) -> tuple[str, str]:
        """Scope bare metrics and expand explicit $nodes matchers in custom expressions."""
        query = self.queries.get(counter)
        if query is None:
            return f'{counter}{{{self.node_label}=~"{matcher}"}}', self.node_label
        if isinstance(query, str):
            return query.replace("$nodes", matcher), self.node_label
        return query.query.replace("$nodes", matcher), query.node_label or self.node_label


def _query_range(url: str, data: dict[str, str], timeout: float) -> list[dict[str, Any]]:
    # Requests applies the read timeout between reads. A streaming response can exceed the budget.
    response = requests.post(f"{url.rstrip('/')}/api/v1/query_range", data=data, timeout=timeout)
    try:
        payload = response.json()
    except ValueError:
        raise ValueError(f"HTTP {response.status_code}: {response.reason}") from None
    if not response.ok or payload.get("status") != "success":
        raise ValueError(f"HTTP {response.status_code}: {payload.get('error', response.reason)}")
    matrix = payload["data"]
    if matrix["resultType"] != "matrix":
        raise ValueError(f"the query returned a {matrix['resultType']}, not time series")
    if not matrix["result"]:
        raise ValueError("the store returned no series")
    return matrix["result"]


def _job_series(
    result: list[dict[str, Any]], nodes: set[str], label: str, window: dict[str, str]
) -> list[dict[str, Any]]:
    series = [s for s in result if s["metric"].get(label) in nodes]
    if not series:
        seen = sorted({s["metric"].get(label, "(no such label)") for s in result})
        raise ValueError(f"no job nodes in '{label}' (values seen: {', '.join(seen[:5])})")

    start, end = float(window["start"]), float(window["end"])
    for item in series:
        if "histograms" in item:
            raise ValueError("native histograms are unsupported, query a float value per series")
        previous = -math.inf
        for ts, _ in item["values"]:
            if not start <= ts <= end or ts <= previous:
                raise ValueError("expected strictly increasing timestamps within the requested window")
            previous = ts
    return series


class PrometheusTelemetrySource(TelemetrySource):
    """Fetch one matrix per counter. Splitting the window can change rates and lose boundary samples."""

    def collect_after_job(self, nodes: list[str], start: datetime, end: datetime) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        errors_file = self.output_dir / "errors.txt"
        errors_file.unlink(missing_ok=True)
        for counter in self.config.counters:
            (self.output_dir / f"{counter}.json.gz").unlink(missing_ok=True)

        errors = self._collect(set(nodes), start, end)
        if errors:
            errors_file.write_text("\n".join(errors) + "\n")
            raise RuntimeError("; ".join(errors))

    def _collect(self, nodes: set[str], start: datetime, end: datetime) -> list[str]:
        if not nodes:
            return ["the nodes of the job are not known"]
        if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", node) for node in nodes):
            return ["invalid job node name"]

        config = cast(PrometheusTelemetryConfig, self.config)
        # Clock skew between the runner and the job must not extend the configured wait.
        elapsed = max(0.0, (datetime.now(end.tzinfo) - end).total_seconds())
        if elapsed < config.settle_s:
            time.sleep(config.settle_s - elapsed)

        deadline = time.monotonic() + config.timeout_s
        errors = []
        for counter in config.counters:
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"the queries took longer than timeout_s = {config.timeout_s:g} s")
                self._collect_counter(counter, nodes, start, end, remaining)
            except Exception as e:
                (self.output_dir / f"{counter}.json.gz").unlink(missing_ok=True)
                errors.append(f"{counter}: {str(e) or type(e).__name__}")
        return errors

    def _collect_counter(self, counter: str, nodes: set[str], start: datetime, end: datetime, timeout: float) -> None:
        # Keep the decoded matrix local so it can be released before the next request.
        config = cast(PrometheusTelemetryConfig, self.config)
        matcher = "|".join(node.replace(".", "[.]") for node in sorted(nodes))
        window = {
            "start": f"{start.timestamp():.3f}",
            "end": f"{end.timestamp():.3f}",
            "step": f"{config.interval_ms / 1000:.3f}",
        }
        query, label = config.query_for(counter, matcher)
        result = _query_range(config.url, {"query": query, **window}, timeout)
        series = _job_series(result, nodes, label, window)
        missing = nodes - {s["metric"][label] for s in series}
        if missing:
            logging.warning(f"{counter}: no series for {', '.join(sorted(missing))}")
        with gzip.open(self.output_dir / f"{counter}.json.gz", "wt") as output:
            json.dump({"start": start.isoformat(), "node_label": label, "series": series}, output)

    def samples(self, counter: str) -> list[TelemetrySample]:
        """Read finite samples in cluster wall time. Consumers decide how to handle gaps."""
        path = self.output_dir / f"{counter}.json.gz"
        if not COUNTER_NAME.fullmatch(counter) or not path.is_file():
            return []
        with gzip.open(path, "rt") as counter_file:
            data = json.load(counter_file)
        tz = datetime.fromisoformat(data["start"]).tzinfo
        samples = []
        for series in data["series"]:
            labels = series["metric"]
            node = labels.pop(data["node_label"])
            device = urlencode(sorted(labels.items()))
            for ts, value in series["values"]:
                if math.isfinite(number := float(value)):
                    timestamp = datetime.fromtimestamp(ts, tz).replace(tzinfo=None)
                    samples.append(TelemetrySample(timestamp, node, device, number))
        return samples
