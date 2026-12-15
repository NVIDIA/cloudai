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
import math
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, cast

import requests
import toml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing_extensions import Self

from cloudai.core import TelemetryConfig, TelemetrySample, TelemetrySource

COLLECTION_FILE = "collection.toml"
ERRORS_FILE = "errors.txt"
COUNTER_NAME = re.compile(r"[A-Za-z_:][A-Za-z0-9_:]*")
MAX_MISSING = 0.05  # share of a window's steps a series may lack, and never fewer than one step
NODES_PLACEHOLDER = "$nodes"
NODE_NAME = re.compile(r"[A-Za-z0-9_.-]+")
LABEL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
MAX_LABEL_VALUES_IN_ERROR = 5


def check_label_name(value: str | None) -> str | None:
    if value is not None and not LABEL_NAME.fullmatch(value):
        raise ValueError(f"'{value}' is not a valid Prometheus label name.")
    return value


class PrometheusQuery(BaseModel):
    """A PromQL expression for one counter, with its own node label if it differs from the table's."""

    model_config = ConfigDict(extra="forbid")

    query: str
    node_label: str | None = None

    _check_node_label = field_validator("node_label")(check_label_name)


class PrometheusTelemetryConfig(TelemetryConfig):
    """Configuration of the ``prometheus`` telemetry source."""

    url: str = Field(description="Base URL of a server that implements the Prometheus HTTP API.")
    node_label: str = Field(description="Label that holds the node name of a series.")
    queries: dict[str, str | PrometheusQuery] = Field(
        default_factory=dict,
        description=(
            "PromQL expressions by counter name. A counter without an entry is queried as a metric of that name. "
            "`$nodes` in an expression is replaced with a regular expression that matches the nodes of the job."
        ),
    )
    settle_s: float = Field(
        default=0,
        ge=0,
        description=(
            "How long after the end of the workload the store needs to hold all of its samples. A range query "
            "fills a step the store has not ingested yet with the previous value, so a value that is too short "
            "gives stale points at the end of the window, not missing ones."
        ),
    )
    max_samples_per_query: int = Field(
        default=10000,
        gt=0,
        description="Most points per series asked for in one request; longer windows are split into several.",
    )
    timeout_s: float = Field(
        default=60,
        gt=0,
        description="How long all queries of one job may take together, so a slow store cannot hold up other jobs.",
    )
    compress: bool = Field(
        default=True,
        description="Keep the responses gzip-compressed (`<counter>.jsonl.gz`) instead of as plain `<counter>.jsonl`.",
    )

    _check_node_label = field_validator("node_label")(check_label_name)

    @field_validator("url")
    @classmethod
    def check_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError(f"'{value}' must start with http:// or https://.")
        return value

    @field_validator("counters")
    @classmethod
    def check_counter_names(cls, value: list[str]) -> list[str]:
        for counter in value:
            if not COUNTER_NAME.fullmatch(counter):
                raise ValueError(f"'{counter}' is not a valid Prometheus metric name.")
        return value

    @model_validator(mode="after")
    def check_queries_are_counters(self) -> Self:
        unknown = sorted(set(self.queries) - set(self.counters))
        if unknown:
            raise ValueError(f"Queries without a counter of the same name: {', '.join(unknown)}.")
        return self

    def query_of(self, counter: str) -> tuple[str, str]:
        """Return the PromQL expression and the node label of a counter."""
        query = self.queries.get(counter, counter)
        if isinstance(query, PrometheusQuery):
            return query.query, query.node_label or self.node_label
        return query, self.node_label

    def query_for_nodes(self, counter: str, nodes: list[str]) -> str:
        """
        Return the PromQL expression of a counter, asking the store for the series of the given nodes only.

        A metric name gets a matcher on the node label. A PromQL expression is narrowed where it says ``$nodes``;
        without it the store returns the series of all nodes, and the others are dropped when the response is parsed.

        Raises:
            ValueError: if there are no nodes or a name cannot be a node name; no query is built without them.
        """
        if not nodes:
            raise ValueError("the nodes of the job are not known")
        for node in nodes:
            if not NODE_NAME.fullmatch(node):
                raise ValueError(f"'{node}' is not a node name")
        query, node_label = self.query_of(counter)
        matcher = "|".join(node.replace(".", "[.]") for node in nodes)
        if counter not in self.queries:
            return f'{query}{{{node_label}=~"{matcher}"}}'
        return query.replace(NODES_PLACEHOLDER, matcher)


class PrometheusTelemetrySource(TelemetrySource):
    """
    Counters queried from a Prometheus-compatible store after the job has ended.

    Each counter is one ``query_range`` over the workload window at a step of ``interval_ms``, narrowed to the
    nodes of the job where the expression allows it. The raw output is ``<counter>.jsonl.gz`` with one response
    per line, or ``<counter>.jsonl`` when ``compress`` is off. Series of nodes outside the job are ignored when
    the responses are parsed.
    """

    def collect_after_job(self, nodes: list[str], start: datetime, end: datetime) -> None:
        config = cast(PrometheusTelemetryConfig, self.config)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / COLLECTION_FILE).open("w") as collection_file:
            toml.dump({"start": start, "end": end, "nodes": nodes}, collection_file)

        (self.output_dir / ERRORS_FILE).unlink(missing_ok=True)

        errors = self._collect_counters(config, nodes, start, end)
        if errors:
            (self.output_dir / ERRORS_FILE).write_text("\n".join(errors) + "\n")
            raise RuntimeError("; ".join(errors))

    def _collect_counters(
        self, config: PrometheusTelemetryConfig, nodes: list[str], start: datetime, end: datetime
    ) -> list[str]:
        """Collect every counter and return what failed. The caller waits, so the time this takes is bounded."""
        try:
            queries = {counter: config.query_for_nodes(counter, nodes) for counter in config.counters}
        except ValueError as e:  # without the nodes a query would return every node of the store
            return [f"nothing was queried: {e}"]

        settle = (end + timedelta(seconds=config.settle_s) - datetime.now(end.tzinfo)).total_seconds()
        if settle > 0:
            time.sleep(settle)

        deadline = time.monotonic() + config.timeout_s
        errors: list[str] = []
        for counter, query in queries.items():
            try:
                self._collect_counter(config, counter, query, set(nodes), start, end, deadline)
            except Exception as e:  # also a response too large to hold in memory must not stop the other counters
                self._counter_path(counter, config.compress).unlink(missing_ok=True)  # never read a partial file
                errors.append(f"{counter}: {str(e) or type(e).__name__}")
        return errors

    def _counter_path(self, counter: str, compress: bool) -> Path:
        return self.output_dir / f"{counter}.jsonl{'.gz' if compress else ''}"

    def _collected_path(self, counter: str) -> Path | None:
        """Return the file a counter was collected into, whatever ``compress`` was at that time."""
        for compress in (True, False):
            if (path := self._counter_path(counter, compress)).is_file():
                return path
        return None

    @staticmethod
    def _open(path: Path, mode: str) -> IO[str]:
        return cast(IO[str], gzip.open(path, f"{mode}t") if path.suffix == ".gz" else path.open(mode))

    def _collect_counter(
        self,
        config: PrometheusTelemetryConfig,
        counter: str,
        query: str,
        nodes: set[str],
        start: datetime,
        end: datetime,
        deadline: float,
    ) -> None:
        _, node_label = config.query_of(counter)
        seen: set[str | None] = set()  # values of the node label in the responses
        step = timedelta(milliseconds=config.interval_ms)
        for compress in (True, False):  # a rerun with the other setting must not leave two files
            self._counter_path(counter, compress).unlink(missing_ok=True)
        with self._open(self._counter_path(counter, config.compress), "w") as counter_file:
            chunk_start = start
            while chunk_start <= end:
                chunk_end = min(chunk_start + step * (config.max_samples_per_query - 1), end)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"the queries took longer than timeout_s = {config.timeout_s:g} s")
                response = requests.post(
                    f"{config.url.rstrip('/')}/api/v1/query_range",
                    data={
                        "query": query,
                        "start": f"{chunk_start.timestamp():.3f}",
                        "end": f"{chunk_end.timestamp():.3f}",
                        "step": f"{step.total_seconds():.3f}",
                    },
                    timeout=remaining,
                )
                try:
                    payload = response.json()
                except ValueError:  # an error page of a proxy or gateway
                    raise ValueError(f"HTTP {response.status_code}: {response.reason}") from None
                if not response.ok or payload.get("status") != "success":
                    raise ValueError(f"HTTP {response.status_code}: {payload.get('error', response.reason)}")
                if payload["data"]["resultType"] != "matrix":
                    raise ValueError(f"the query returned a {payload['data']['resultType']}, not time series")
                seen.update(result["metric"].get(node_label) for result in payload["data"]["result"])
                counter_file.write(json.dumps(payload) + "\n")
                chunk_start = chunk_end + step
        if not seen:
            raise ValueError("the store returned no series")
        if not seen & nodes:
            values = sorted("(no such label)" if value is None else value for value in seen)
            more = ", ..." if len(values) > MAX_LABEL_VALUES_IN_ERROR else ""
            raise ValueError(
                f"no returned series has a node of the job in '{node_label}' "
                f"(values seen: {', '.join(values[:MAX_LABEL_VALUES_IN_ERROR])}{more})"
            )

    def samples(self, counter: str) -> list[TelemetrySample]:
        """
        Return the samples of a counter for the nodes of the job.

        Raises:
            ValueError: if a series lacks more than 5% of the steps of the workload window, and more than one.
        """
        counter_path, collection_path = self._collected_path(counter), self.output_dir / COLLECTION_FILE
        if counter_path is None or not collection_path.is_file():
            return []
        config = cast(PrometheusTelemetryConfig, self.config)
        collection = toml.load(collection_path)
        start, end, nodes = collection["start"], collection["end"], set(collection["nodes"])
        _, node_label = config.query_of(counter)

        series: dict[tuple[str, str], list[tuple[float, float]]] = {}
        with self._open(counter_path, "r") as counter_file:  # one response at a time; a file can be very large
            for line in counter_file:
                for result in json.loads(line)["data"]["result"]:
                    labels: dict[str, str] = result["metric"]
                    node = labels.get(node_label)
                    if node not in nodes:
                        continue
                    device = ",".join(
                        f"{k}={v}" for k, v in sorted(labels.items()) if k not in (node_label, "__name__")
                    )
                    points = series.setdefault((cast(str, node), device), [])
                    points.extend((float(ts), float(value)) for ts, value in result["values"])

        expected = int((end - start) / timedelta(milliseconds=config.interval_ms)) + 1
        samples: list[TelemetrySample] = []
        for (node, device), points in series.items():
            values = [(ts, value) for ts, value in points if math.isfinite(value)]
            if expected - len(values) > max(1, MAX_MISSING * expected):
                raise ValueError(f"series '{device}' on {node} has {len(values)} of {expected} points")
            samples.extend(
                # Samples are compared with the workload window in the wall-clock time of the cluster.
                TelemetrySample(datetime.fromtimestamp(ts, start.tzinfo).replace(tzinfo=None), node, device, value)
                for ts, value in values
            )
        return samples
