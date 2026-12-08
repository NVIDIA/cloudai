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

import logging
import math
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import toml

from .registry import Registry
from .telemetry_source import TelemetrySample

if TYPE_CHECKING:
    from .test_scenario import TestRun

TELEMETRY_METRIC_PREFIX = "telemetry:"
TELEMETRY_WINDOW_FILE = "window.toml"
MIN_WINDOW_TOLERANCE = timedelta(seconds=2)


def _percentile(percent: float) -> Callable[[list[float]], float]:
    def nearest_rank(values: list[float]) -> float:
        ordered = sorted(values)
        return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)]

    return nearest_rank


SPATIAL_REDUCTIONS: dict[str, Callable[[list[float]], float]] = {
    "mean": statistics.fmean,
    "min": min,
    "max": max,
    "sum": sum,
}
TEMPORAL_REDUCTIONS: dict[str, Callable[[list[float]], float]] = {
    "mean": statistics.fmean,
    "min": min,
    "max": max,
    "p50": _percentile(50),
    "p95": _percentile(95),
    "p99": _percentile(99),
}


@dataclass(frozen=True)
class TelemetryMetric:
    """A parsed ``telemetry:<source>:<counter>[:<spatial>]:<temporal>`` metric name."""

    source: str
    counter: str
    spatial: str
    temporal: str

    @classmethod
    def parse(cls, name: str) -> TelemetryMetric:
        parts = name.split(":")
        if len(parts) < 4 or parts[0] != "telemetry" or not parts[1]:
            raise ValueError(
                f"'{name}' is not a telemetry metric, expected 'telemetry:<source>:<counter>[:<spatial>]:<temporal>'."
            )
        temporal = parts[-1]
        if temporal not in TEMPORAL_REDUCTIONS:
            raise ValueError(
                f"Unknown reduction over time '{temporal}' in '{name}', use one of: {', '.join(TEMPORAL_REDUCTIONS)}."
            )
        # The counter may itself contain colons, so the spatial reduction is recognized by its name.
        has_spatial = len(parts) > 4 and parts[-2] in SPATIAL_REDUCTIONS
        counter = ":".join(parts[2:-2] if has_spatial else parts[2:-1])
        if not counter:
            raise ValueError(f"No counter name in telemetry metric '{name}'.")
        return cls(parts[1], counter, parts[-2] if has_spatial else "mean", temporal)


def is_telemetry_metric(name: str) -> bool:
    return name.startswith(TELEMETRY_METRIC_PREFIX)


def load_window(run_path: Path) -> tuple[datetime, datetime]:
    """Return the workload window of a run as wall-clock times of the cluster, without a time zone."""
    window = toml.load(run_path / "telemetry" / TELEMETRY_WINDOW_FILE)
    start, end = window["start"], window["end"]  # no "end" means the job did not get past the workload
    return start.replace(tzinfo=None), end.replace(tzinfo=None)


def reduce_samples(
    samples: list[TelemetrySample], start: datetime, end: datetime, interval: timedelta, spatial: str, temporal: str
) -> float:
    """
    Reduce samples of one counter to a number: across devices at each point in time, then over the window.

    Devices are not sampled at exactly the same instant, so samples are grouped into ``interval`` wide steps
    from ``start``. A device without a sample in a step keeps its previous value.

    Raises:
        ValueError: if a device has no data near the start or the end of the window.
    """
    by_device: dict[tuple[str, str], dict[int, list[float]]] = {}
    for sample in samples:
        if start <= sample.timestamp <= end:
            step = int((sample.timestamp - start) / interval)
            by_device.setdefault((sample.node, sample.device), {}).setdefault(step, []).append(sample.value)
    if not by_device:
        raise ValueError("no samples in the workload window")

    tolerance = max(2 * interval, MIN_WINDOW_TOLERANCE)
    first_step, last_step = int(tolerance / interval), int((end - start - tolerance) / interval)
    for (node, device), steps in by_device.items():
        if min(steps) > first_step or max(steps) < last_step:
            raise ValueError(f"samples of device {device} on {node} do not cover the workload window")

    begin = max(min(steps) for steps in by_device.values())
    finish = max(max(steps) for steps in by_device.values())
    series: list[float] = []
    current: dict[tuple[str, str], float] = {}
    for step in range(finish + 1):
        for device, steps in by_device.items():
            if step in steps:
                current[device] = statistics.fmean(steps[step])
        if step >= begin:
            series.append(SPATIAL_REDUCTIONS[spatial](list(current.values())))
    return TEMPORAL_REDUCTIONS[temporal](series)


def telemetry_metric_value(test_run: TestRun, name: str) -> float | None:
    """Return the value of a telemetry metric for a completed run, or None if it cannot be trusted."""
    try:
        metric = TelemetryMetric.parse(name)
        config = test_run.telemetry.get(metric.source)
        if config is None or not config.enable:
            raise ValueError(f"telemetry source '{metric.source}' is not enabled for this run")
        source = Registry().telemetry_sources[config.type or metric.source](metric.source, config, test_run.output_path)
        start, end = load_window(test_run.output_path)
        samples = source.samples(metric.counter)
        num_nodes = len({sample.node for sample in samples})
        if not isinstance(test_run.num_nodes, list) and num_nodes < test_run.num_nodes:
            raise ValueError(f"samples from {num_nodes} of {test_run.num_nodes} nodes")
        interval = timedelta(milliseconds=config.interval_ms)
        return reduce_samples(samples, start, end, interval, metric.spatial, metric.temporal)
    except (ValueError, KeyError, OSError, toml.TomlDecodeError) as e:
        logging.warning(f"Telemetry metric '{name}' is not available for {test_run.name}: {e}")
        return None
