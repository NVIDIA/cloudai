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

from datetime import datetime
from pathlib import Path

import pytest

from cloudai.core import Registry, TelemetrySample
from cloudai.telemetry import NvidiaSmiTelemetryConfig, NvidiaSmiTelemetrySource

REF_DATA = Path(__file__).parent.parent / "ref_data" / "telemetry"


@pytest.fixture
def source(tmp_path: Path) -> NvidiaSmiTelemetrySource:
    config = NvidiaSmiTelemetryConfig(enable=True, interval_ms=500, counters=["power.draw", "utilization.gpu"])
    source = NvidiaSmiTelemetrySource("nvidia_smi", config, tmp_path)
    source.output_dir.mkdir(parents=True)
    for csv in REF_DATA.glob("node-*.csv"):
        (source.output_dir / csv.name).write_text(csv.read_text())
    return source


def test_is_registered() -> None:
    assert Registry().telemetry_sources["nvidia_smi"] is NvidiaSmiTelemetrySource
    assert Registry().telemetry_configs["nvidia_smi"] is NvidiaSmiTelemetryConfig


def test_output_dir(source: NvidiaSmiTelemetrySource, tmp_path: Path) -> None:
    assert source.output_dir == tmp_path / "telemetry" / "nvidia_smi"


def test_node_command(source: NvidiaSmiTelemetrySource) -> None:
    assert source.node_command() == (
        "nvidia-smi --query-gpu=timestamp,index,uuid,power.draw,utilization.gpu --format=csv -lms 500"
    )


def test_samples_skip_unparseable_values_and_cut_lines(source: NvidiaSmiTelemetrySource) -> None:
    assert source.samples("power.draw") == [
        TelemetrySample(datetime(2026, 12, 8, 19, 46, 17, 426000), "node01", "0", 226.43),
        TelemetrySample(datetime(2026, 12, 8, 19, 46, 17, 427000), "node01", "1", 194.82),
        TelemetrySample(datetime(2026, 12, 8, 19, 46, 17, 933000), "node01", "1", 200.0),
        TelemetrySample(datetime(2026, 12, 8, 19, 46, 17, 500000), "node02", "0", 100.0),
    ]


def test_samples_of_counter_without_unit(source: NvidiaSmiTelemetrySource) -> None:
    assert [s.value for s in source.samples("temperature.gpu")] == [35.0, 35.0, 36.0, 36.0, 40.0]


def test_samples_of_unknown_counter(source: NvidiaSmiTelemetrySource) -> None:
    assert source.samples("fan.speed") == []


def test_samples_without_files(tmp_path: Path) -> None:
    config = NvidiaSmiTelemetryConfig(counters=["power.draw"])
    assert NvidiaSmiTelemetrySource("nvidia_smi", config, tmp_path).samples("power.draw") == []


def test_samples_of_empty_file(tmp_path: Path) -> None:
    source = NvidiaSmiTelemetrySource("nvidia_smi", NvidiaSmiTelemetryConfig(counters=["power.draw"]), tmp_path)
    source.output_dir.mkdir(parents=True)
    (source.output_dir / "node-node01.csv").write_text("")
    assert source.samples("power.draw") == []


HEADER = "timestamp, index, uuid, power.draw [W], temperature.gpu\n"
ROW = "2026/12/08 19:46:17.426, 0, GPU-0, 226.43 W, 35\n"


@pytest.mark.parametrize(
    "cut", ["2026/12/08 19:46:18.426, 0, GPU-0, 22", "2026/12/08 19:46:18.426, 0, GPU-0, 226.43 W, 3"]
)
def test_line_cut_inside_its_last_column_is_dropped(tmp_path: Path, cut: str) -> None:
    source = NvidiaSmiTelemetrySource("nvidia_smi", NvidiaSmiTelemetryConfig(counters=["power.draw"]), tmp_path)
    source.output_dir.mkdir(parents=True)
    (source.output_dir / "node-node01.csv").write_text(HEADER + ROW + cut)

    assert [s.value for s in source.samples("power.draw")] == [226.43]
    assert [s.value for s in source.samples("temperature.gpu")] == [35.0]


def test_non_finite_values_are_skipped(tmp_path: Path) -> None:
    source = NvidiaSmiTelemetrySource("nvidia_smi", NvidiaSmiTelemetryConfig(counters=["power.draw"]), tmp_path)
    source.output_dir.mkdir(parents=True)
    rows = ROW + ROW.replace("226.43 W", "nan").replace("17.426", "17.926") + ROW.replace("226.43 W", "inf W")
    (source.output_dir / "node-node01.csv").write_text(HEADER + rows)

    assert [s.value for s in source.samples("power.draw")] == [226.43]


def test_gpu_that_never_reports_the_counter_is_an_error(tmp_path: Path) -> None:
    source = NvidiaSmiTelemetrySource("nvidia_smi", NvidiaSmiTelemetryConfig(counters=["power.draw"]), tmp_path)
    source.output_dir.mkdir(parents=True)
    (source.output_dir / "node-node01.csv").write_text(
        "timestamp, index, uuid, power.draw [W]\n"
        "2026/12/08 20:00:00.000, 0, GPU-0, 100.00 W\n"
        "2026/12/08 20:00:00.000, 1, GPU-1, [N/A]\n"
        "2026/12/08 20:00:01.000, 0, GPU-0, [N/A]\n"
        "2026/12/08 20:00:01.000, 1, GPU-1, [N/A]\n"
    )

    with pytest.raises(ValueError, match="GPU 1 on node01 reports no value for 'power\\.draw'"):
        source.samples("power.draw")
