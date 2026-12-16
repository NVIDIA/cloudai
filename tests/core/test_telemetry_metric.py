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

from datetime import datetime, timedelta
from pathlib import Path
from typing import ClassVar
from unittest.mock import Mock

import pytest

from cloudai._core.telemetry_metric import TelemetryMetric, is_telemetry_metric, reduce_samples
from cloudai.configurator import Trajectory
from cloudai.core import METRIC_ERROR, ReportGenerationStrategy, System, TelemetrySample, TestDefinition, TestRun
from cloudai.models.workload import CmdArgs
from cloudai.telemetry import NvidiaSmiTelemetryConfig, NvidiaSmiTelemetrySource

START = datetime(2026, 12, 8, 20, 0, 0)
SECOND = timedelta(seconds=1)
# Two GPUs on one node over three seconds, as in the design example.
GRID = {"0": [200.0, 300.0, 250.0], "1": [100.0, 300.0, 350.0]}


def grid_samples(grid: dict[str, list[float]], node: str = "node01", jitter_ms: int = 0) -> list[TelemetrySample]:
    return [
        TelemetrySample(START + i * SECOND + timedelta(milliseconds=jitter_ms * int(device)), node, device, value)
        for device, values in grid.items()
        for i, value in enumerate(values)
    ]


@pytest.mark.parametrize(
    "name,expected",
    [
        ("telemetry:nvidia_smi:power.draw:mean", TelemetryMetric("nvidia_smi", "power.draw", "mean", "mean")),
        ("telemetry:nvidia_smi:power.draw:sum:max", TelemetryMetric("nvidia_smi", "power.draw", "sum", "max")),
        ("telemetry:gpus:power.draw:max:p95", TelemetryMetric("gpus", "power.draw", "max", "p95")),
        ("telemetry:prom:job:rate5m:p99", TelemetryMetric("prom", "job:rate5m", "mean", "p99")),
        ("telemetry:prom:job:rate5m:sum:mean", TelemetryMetric("prom", "job:rate5m", "sum", "mean")),
        ("telemetry:prom:sum:mean", TelemetryMetric("prom", "sum", "mean", "mean")),
    ],
)
def test_metric_name_is_parsed(name: str, expected: TelemetryMetric) -> None:
    assert is_telemetry_metric(name)
    assert TelemetryMetric.parse(name) == expected


@pytest.mark.parametrize(
    "name",
    ["telemetry:nvidia_smi:mean", "telemetry:nvidia_smi:power.draw:sum", "telemetry::power.draw:mean", "default"],
)
def test_invalid_metric_name_is_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        TelemetryMetric.parse(name)


@pytest.mark.parametrize(
    "spatial,temporal,expected",
    [
        ("mean", "mean", 250.0),
        ("sum", "mean", 500.0),
        ("sum", "max", 600.0),
        ("sum", "min", 300.0),
        ("max", "max", 350.0),
        ("min", "min", 100.0),
        ("sum", "p50", 600.0),
        ("sum", "p99", 600.0),
    ],
)
def test_samples_are_reduced_across_devices_then_over_time(spatial: str, temporal: str, expected: float) -> None:
    samples = grid_samples(GRID)
    assert reduce_samples(samples, START, START + 2 * SECOND, SECOND, spatial, temporal) == expected


def test_devices_sampled_at_different_instants_share_a_step() -> None:
    samples = grid_samples(GRID, jitter_ms=3)
    assert reduce_samples(samples, START, START + 3 * SECOND, SECOND, "sum", "max") == 600.0


def test_device_without_a_sample_in_a_step_keeps_its_previous_value() -> None:
    samples = [s for s in grid_samples(GRID) if not (s.device == "1" and s.timestamp == START + SECOND)]
    # GPU 1 reports 100 W, nothing, 350 W; the second step uses 100 W for it.
    assert reduce_samples(samples, START, START + 2 * SECOND, SECOND, "sum", "max") == 600.0
    assert reduce_samples(samples, START, START + 2 * SECOND, SECOND, "sum", "mean") == (300 + 400 + 600) / 3


def test_samples_outside_the_window_are_ignored() -> None:
    samples = [
        TelemetrySample(START - SECOND, "node01", "0", 9999.0),
        *grid_samples(GRID),
        TelemetrySample(START + 3 * SECOND, "node01", "0", 9999.0),
    ]
    assert reduce_samples(samples, START, START + 2 * SECOND, SECOND, "max", "max") == 350.0


@pytest.mark.parametrize(
    "samples,match",
    [
        ([], "no samples in the workload window"),
        (grid_samples({"0": [1.0] * 5}), "do not cover the workload window"),  # stops 6 s before the end
        (
            [s for s in grid_samples({"0": [1.0] * 11, "1": [1.0] * 11}) if s.device == "0" or s.timestamp > START],
            None,
        ),
        (
            [
                s
                for s in grid_samples({"0": [1.0] * 11, "1": [1.0] * 11})
                if s.device == "0" or s.timestamp > START + 4 * SECOND
            ],
            "device 1 on node01 do not cover the workload window",  # starts 5 s late
        ),
        (
            [*grid_samples({"0": [1.0] * 11}), TelemetrySample(START - SECOND, "node01", "1", 1.0)],
            "device 1 on node01 has no samples in the workload window",  # its sampler died before the workload
        ),
        (
            [s for s in grid_samples({"0": [1.0] * 11}) if not START + 3 * SECOND < s.timestamp < START + 7 * SECOND],
            "device 0 on node01 have a gap in the workload window",  # 3 samples in a row are missing
        ),
        ([s for s in grid_samples({"0": [1.0] * 11}) if s.timestamp != START + 5 * SECOND], None),  # one is
    ],
)
def test_samples_must_cover_the_window(samples: list[TelemetrySample], match: str | None) -> None:
    if match is None:
        assert reduce_samples(samples, START, START + 10 * SECOND, SECOND, "mean", "mean") == 1.0
        return
    with pytest.raises(ValueError, match=match):
        reduce_samples(samples, START, START + 10 * SECOND, SECOND, "mean", "mean")


class MyReport(ReportGenerationStrategy):
    metrics: ClassVar[list[str]] = ["default"]

    def can_handle_directory(self) -> bool:
        return True

    def generate_report(self) -> None:
        return

    def get_metric(self, metric: str) -> float:
        return 42.0


POWER_SUM = "telemetry:nvidia_smi:power.draw:sum:mean"
POWER_MEAN = "telemetry:nvidia_smi:power.draw:mean"


def write_run(run_path: Path, nodes: list[str], window: str | None = None) -> None:
    out = run_path / "telemetry" / "nvidia_smi"
    out.mkdir(parents=True)
    for node in nodes:
        rows = ["timestamp, index, uuid, power.draw [W]"]
        for second in range(11):
            rows.extend(
                f"2026/12/08 20:00:{second:02d}.{gpu}00, {gpu}, GPU-{gpu}, {100 * (gpu + 1)}.00 W" for gpu in (0, 1)
            )
        (out / f"node-{node}.csv").write_text("\n".join(rows) + "\n")
    if window is None:
        window = "num_nodes = 2\nstart = 2026-12-08T20:00:00.000+02:00\nend = 2026-12-08T20:00:10.500+02:00\n"
    (run_path / "telemetry" / "window.toml").write_text(window)


@pytest.fixture
def tr(tmp_path: Path) -> TestRun:
    tdef = TestDefinition(name="test", description="", test_template_name="Test", cmd_args=CmdArgs())
    tdef.agent_metrics = ["default", POWER_SUM]
    return TestRun(
        name="test",
        test=tdef,
        num_nodes=2,
        nodes=[],
        output_path=tmp_path,
        reports={MyReport},
        telemetry={"nvidia_smi": NvidiaSmiTelemetryConfig(enable=True, counters=["power.draw"])},
    )


def test_workload_and_telemetry_metrics_are_mixed(tr: TestRun, slurm_system: System) -> None:
    write_run(tr.output_path, ["node01", "node02"])

    assert tr.metric_reporter is MyReport
    assert tr.get_metric_value(slurm_system, "default") == 42.0
    assert tr.get_metric_value(slurm_system, POWER_SUM) == 600.0  # (100 W + 200 W) on each of two nodes
    assert tr.get_metric_value(slurm_system, POWER_MEAN) == 150.0
    assert tr.get_metric_value(slurm_system, "telemetry:nvidia_smi:power.draw:max:max") == 200.0


def test_only_telemetry_metrics_need_no_report(tr: TestRun, slurm_system: System) -> None:
    write_run(tr.output_path, ["node01", "node02"])
    tr.reports.clear()
    tr.test.agent_metrics = [POWER_SUM]

    assert tr.get_metric_value(slurm_system, POWER_SUM) == 600.0


@pytest.mark.parametrize(
    "case",
    [
        "no_files",
        "node_missing",
        "no_window_end",
        "source_disabled",
        "source_unknown",
        "counter_unknown",
        "bad_name",
    ],
)
def test_incomplete_telemetry_is_a_metric_error(tr: TestRun, slurm_system: System, case: str) -> None:
    metric = POWER_SUM
    if case == "node_missing":
        write_run(tr.output_path, ["node01"])
    elif case == "no_window_end":
        write_run(tr.output_path, ["node01", "node02"], window="num_nodes = 2\nstart = 2026-12-08T20:00:00.000+02:00\n")
    elif case != "no_files":
        write_run(tr.output_path, ["node01", "node02"])
    if case == "source_disabled":
        tr.telemetry["nvidia_smi"].enable = False
    elif case == "source_unknown":
        metric = "telemetry:other:power.draw:sum:mean"
    elif case == "counter_unknown":
        metric = "telemetry:nvidia_smi:fan.speed:sum:mean"
    elif case == "bad_name":
        metric = "telemetry:nvidia_smi:power.draw:sum:median"

    assert tr.get_metric_value(slurm_system, metric) is METRIC_ERROR


@pytest.mark.parametrize(
    "case", ["node_stopped_before_window", "gpu_without_values", "window_not_a_time", "nan", "out_of_memory"]
)
def test_telemetry_that_cannot_be_trusted_is_a_metric_error(
    tr: TestRun, slurm_system: System, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = 'num_nodes = 2\nstart = "20:00"\nend = "20:10"\n' if case == "window_not_a_time" else None
    write_run(tr.output_path, ["node01", "node02"], window=window)
    node02 = tr.output_path / "telemetry" / "nvidia_smi" / "node-node02.csv"
    if case == "node_stopped_before_window":
        node02.write_text(node02.read_text().replace("2026/12/08 20:", "2026/12/08 19:"))
    elif case == "gpu_without_values":
        node02.write_text(node02.read_text().replace("200.00 W", "[N/A]"))
    elif case == "nan":  # a source may return values that do not reduce to a number
        monkeypatch.setattr("cloudai._core.telemetry_metric.reduce_samples", lambda *_: float("nan"))
    elif case == "out_of_memory":  # millions of samples of a fast source
        monkeypatch.setattr(NvidiaSmiTelemetrySource, "samples", Mock(side_effect=MemoryError))

    assert tr.get_metric_value(slurm_system, POWER_SUM) is METRIC_ERROR


def test_metric_name_is_a_trajectory_column(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    trajectory.append(step=1, action={"x": 1}, reward=1.0, observation={"default": 42.0, POWER_SUM: 600.0})

    row = trajectory.find(action={"x": 1})

    assert row is not None
    assert row[f"observation.{POWER_SUM}"] == 600.0  # the name has dots and colons; the gym's cache reads this column
    assert Trajectory.load(trajectory.output_path).find(action={"x": 1})["observation"] == [42.0, 600.0]  # pyright: ignore[reportOptionalSubscript]
