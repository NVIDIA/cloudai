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

from pathlib import Path
from unittest.mock import Mock

import pytest

from cloudai.core import METRIC_ERROR, TestRun
from cloudai.systems.slurm import SlurmSystem
from cloudai.workloads.osu_bench import OSUBenchCmdArgs, OSUBenchTestDefinition
from cloudai.workloads.osu_bench.report_generation_strategy import (
    OSUBenchReportGenerationStrategy,
    extract_osu_bench_data,
)

OSU_MULTIPLE_BW = """\
# OSU MPI Multiple Bandwidth / Message Rate Test v7.4
# [ pairs: 1 ] [ window size: 64 ]
# Datatype: MPI_CHAR.
# Size                  MB/s        Messages/s
1                       2.36        2356892.44
4194304             26903.29           6414.24
"""


OSU_ALLGATHER_LAT = """\
# OSU MPI Allgather Latency Test v7.4
# Datatype: MPI_CHAR.
# Size       Avg Latency(us)   Min Latency(us)   Max Latency(us)  Iterations
1                       2.81              1.89              3.73          10
1048576               104.30            104.26            104.33          10
"""


OSU_BW = """\
# OSU MPI Bandwidth Test v7.4
# Datatype: MPI_CHAR.
# Size      Bandwidth (MB/s)
1                       2.32
4194304             27161.33
"""

OSU_MULTI_LAT = """\
# OSU MPI Multi Latency Test v7.4
# Datatype: MPI_CHAR.
# Size       Avg Latency(us)
1                       1.88
2                       1.84
4                       1.88
8                       1.91
16                      1.87
32                      2.01
"""


OSU_LATENCY_BEFORE_7_4 = """\
# OSU MPI Latency Test v7.3
# Size          Latency (us)
# Datatype: MPI_CHAR.
1                       1.51
2                       0.56
"""

OSU_PUT_LATENCY = """\
# OSU MPI_Put Latency Test v7.5.3
# Window creation: MPI_Win_allocate
# Synchronization: MPI_Win_flush
# Datatype: MPI_CHAR.
# Size          Latency (us)
1                       0.62
2                       0.64
"""

OSU_IALLREDUCE_FULL = """\
# OSU MPI Non-blocking Allreduce Latency Test v7.5.3
# Overall = Coll. Init + Compute + MPI_Test + MPI_Wait

# Datatype: MPI_INT.
# Size           Overall(us)       Compute(us)    Coll. Init(us)      MPI_Test(us)      MPI_Wait(us)\
    Pure Comm.(us)     Min Comm.(us)     Max Comm.(us)        Overlap(%)
4                       4.56              3.29              0.50              0.00              0.58\
              2.72              2.27              3.17             53.16
8                       4.39              3.01              0.57              0.00              0.61\
              2.23              1.72              2.74             38.29
"""

OSU_IALLREDUCE = """\
# OSU MPI Non-blocking Allreduce Latency Test v7.5.3
# Overall = Coll. Init + Compute + MPI_Test + MPI_Wait

# Datatype: MPI_INT.
# Size           Overall(us)       Compute(us)    Pure Comm.(us)        Overlap(%)
4                       4.56              3.29              2.72             53.16
"""

OSU_BARRIER = """\

# OSU MPI Barrier Latency Test v7.5.3
# Avg Latency(us)   Min Latency(us)   Max Latency(us)  Iterations
             2.08              2.02              2.15          20
"""

OSU_IBARRIER_WITHOUT_HASH = """\

# OSU MPI Non-blocking Barrier Latency Test v5.9
# Overall = Coll. Init + Compute + MPI_Test + MPI_Wait

       Overall(us)       Compute(us)    Pure Comm.(us)        Overlap(%)
              8.51              4.84              3.23              0.00
"""


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        pytest.param(OSU_LATENCY_BEFORE_7_4, [(1, 1.51), (2, 0.56)], id="latency-before-7.4"),
        pytest.param(OSU_PUT_LATENCY, [(1, 0.62), (2, 0.64)], id="one-sided"),
        pytest.param(OSU_IALLREDUCE_FULL, [(4, 2.72), (8, 2.23)], id="non-blocking-full"),
        pytest.param(OSU_IALLREDUCE, [(4, 2.72)], id="non-blocking"),
        pytest.param(OSU_BARRIER, [(0, 2.08)], id="barrier"),
        pytest.param(OSU_IBARRIER_WITHOUT_HASH, [(0, 3.23)], id="non-blocking-barrier"),
        pytest.param(OSU_BARRIER + "2 total processes killed\n", [(0, 2.08)], id="barrier-with-trailing-line"),
    ],
)
def test_osu_latency_formats(
    output: str, expected: list[tuple[int, float]], tmp_path: Path, slurm_system: SlurmSystem
) -> None:
    (tmp_path / "stdout.txt").write_text(output)
    tr = TestRun(name="osu", test=Mock(), num_nodes=2, nodes=[], output_path=tmp_path)
    strategy = OSUBenchReportGenerationStrategy(slurm_system, tr)

    df = extract_osu_bench_data(tmp_path / "stdout.txt")

    assert list(df.itertuples(index=False, name=None)) == expected
    assert strategy.can_handle_directory()
    assert strategy.get_metric("default") == pytest.approx(sum(value for _, value in expected) / len(expected))


def test_osu_multiple_bandwidth_without_message_rate(tmp_path: Path) -> None:
    stdout = tmp_path / "stdout.txt"
    stdout.write_text("# Size                  MB/s\n1                       2.36\n")

    df = extract_osu_bench_data(stdout)

    assert df.to_dict("list") == {"size": [1], "mb_sec": [2.36]}


@pytest.mark.parametrize(
    ("benchmark", "output", "successful"),
    [
        ("osu_barrier", OSU_BARRIER, True),
        ("osu_ibarrier", OSU_IBARRIER_WITHOUT_HASH, True),
        ("osu_allgather", OSU_ALLGATHER_LAT, True),
        ("osu_barrier", "srun: error: node01: task 0: Segmentation fault\n", False),
    ],
)
def test_was_run_successful(benchmark: str, output: str, successful: bool, tmp_path: Path) -> None:
    (tmp_path / "stdout.txt").write_text(output)
    cmd_args = OSUBenchCmdArgs(docker_image_url="url", benchmarks_dir="/osu", benchmark=benchmark)
    test = OSUBenchTestDefinition(name="osu", description="osu", test_template_name="OSUBench", cmd_args=cmd_args)
    tr = TestRun(name="osu", test=test, num_nodes=2, nodes=[], output_path=tmp_path)

    assert test.was_run_successful(tr).is_successful is successful


def test_osu_multiple_bandwidth_message_rate_parsing(tmp_path: Path) -> None:
    stdout = tmp_path / "stdout.txt"
    stdout.write_text(OSU_MULTIPLE_BW)

    df = extract_osu_bench_data(stdout)
    assert list(df.columns) == ["size", "mb_sec", "messages_sec"]
    assert df.shape == (2, 3)
    assert df["size"].iloc[0] == 1
    assert df["mb_sec"].iloc[0] == pytest.approx(2.36)
    assert df["messages_sec"].iloc[0] == pytest.approx(2356892.44)
    assert df["size"].iloc[-1] == 4194304
    assert df["mb_sec"].iloc[-1] == pytest.approx(26903.29)
    assert df["messages_sec"].iloc[-1] == pytest.approx(6414.24)


def test_osu_latency_parsing(tmp_path: Path) -> None:
    stdout = tmp_path / "stdout.txt"
    stdout.write_text(OSU_ALLGATHER_LAT)

    df = extract_osu_bench_data(stdout)
    assert list(df.columns) == ["size", "avg_lat"]
    assert df.shape == (2, 2)
    assert df["size"].iloc[0] == 1
    assert df["avg_lat"].iloc[0] == pytest.approx(2.81)
    assert df["size"].iloc[-1] == 1048576
    assert df["avg_lat"].iloc[-1] == pytest.approx(104.30)


def test_osu_bandwidth_parsing(tmp_path: Path) -> None:
    stdout = tmp_path / "stdout.txt"
    stdout.write_text(OSU_BW)

    df = extract_osu_bench_data(stdout)
    assert list(df.columns) == ["size", "mb_sec"]
    assert df.shape == (2, 2)
    assert df["size"].iloc[0] == 1
    assert df["mb_sec"].iloc[0] == pytest.approx(2.32)
    assert df["size"].iloc[-1] == 4194304
    assert df["mb_sec"].iloc[-1] == pytest.approx(27161.33)


def test_osu_multi_latency_short_header_parsing(tmp_path: Path) -> None:
    stdout = tmp_path / "stdout.txt"
    stdout.write_text(OSU_MULTI_LAT)

    df = extract_osu_bench_data(stdout)
    assert list(df.columns) == ["size", "avg_lat"]
    assert df.shape == (6, 2)
    assert df["size"].tolist() == [1, 2, 4, 8, 16, 32]
    assert df["avg_lat"].tolist() == pytest.approx([1.88, 1.84, 1.88, 1.91, 1.87, 2.01])


@pytest.mark.parametrize("metric", OSUBenchReportGenerationStrategy.metrics)
def test_get_metric_returns_mean_latency(metric: str, tmp_path: Path, slurm_system: SlurmSystem) -> None:
    (tmp_path / "stdout.txt").write_text(OSU_ALLGATHER_LAT)
    tr = TestRun(name="osu", test=Mock(), num_nodes=2, nodes=[], output_path=tmp_path)
    strategy = OSUBenchReportGenerationStrategy(slurm_system, tr)

    assert strategy.get_metric(metric) == pytest.approx((2.81 + 104.30) / 2)


def test_get_metric_returns_error_for_unsupported_metric_or_output(tmp_path: Path, slurm_system: SlurmSystem) -> None:
    (tmp_path / "stdout.txt").write_text(OSU_BW)
    tr = TestRun(name="osu", test=Mock(), num_nodes=2, nodes=[], output_path=tmp_path)
    strategy = OSUBenchReportGenerationStrategy(slurm_system, tr)

    for metric in strategy.metrics:
        assert strategy.get_metric(metric) is METRIC_ERROR
    assert strategy.get_metric("unsupported") is METRIC_ERROR


def test_extract_osu_bench_data_file_not_found_returns_empty_dataframe(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent.txt"
    df = extract_osu_bench_data(missing)
    assert df.empty


def test_extract_osu_bench_data_empty_file_returns_empty_dataframe(tmp_path: Path) -> None:
    stdout = tmp_path / "stdout.txt"
    stdout.write_text("")
    df = extract_osu_bench_data(stdout)
    assert df.empty


def test_extract_osu_bench_data_no_recognizable_header_returns_empty_dataframe(tmp_path: Path) -> None:
    # e.g. osu_hello or other benchmark with no OSU latency/bandwidth header
    stdout = tmp_path / "stdout.txt"
    stdout.write_text("Hello world from rank 0\nHello world from rank 1\n")
    df = extract_osu_bench_data(stdout)
    assert df.empty


def test_extract_osu_bench_data_valid_header_no_data_rows_returns_empty_dataframe(tmp_path: Path) -> None:
    # Benchmark failed after printing header (e.g. crash before any data)
    stdout = tmp_path / "stdout.txt"
    stdout.write_text("# OSU MPI Bandwidth Test v7.4\n# Datatype: MPI_CHAR.\n# Size      Bandwidth (MB/s)\n")
    df = extract_osu_bench_data(stdout)
    assert df.empty
    assert list(df.columns) == ["size", "mb_sec"]
