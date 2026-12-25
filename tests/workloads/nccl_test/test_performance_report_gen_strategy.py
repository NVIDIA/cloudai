# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import copy
from pathlib import Path

import pandas as pd
import pytest

from cloudai import TestRun
from cloudai.core import METRIC_ERROR, TestScenario
from cloudai.report_generator.comparison_report import ComparisonReportConfig
from cloudai.systems.slurm.slurm_system import SlurmSystem
from cloudai.util.lazy_imports import lazy
from cloudai.workloads.nccl_test import NcclComparisonReport, NcclTestPerformanceReportGenerationStrategy
from cloudai.workloads.nccl_test.performance_report_generation_strategy import _parse_device_info, extract_nccl_data


@pytest.fixture
def report_strategy(slurm_system: SlurmSystem, nccl_tr: TestRun) -> NcclTestPerformanceReportGenerationStrategy:
    return NcclTestPerformanceReportGenerationStrategy(slurm_system, nccl_tr)


def test_can_handle_directory(report_strategy: NcclTestPerformanceReportGenerationStrategy) -> None:
    assert report_strategy.can_handle_directory() is True


def test_generate_performance_report(
    report_strategy: NcclTestPerformanceReportGenerationStrategy, nccl_tr: TestRun
) -> None:
    report_strategy.generate_report()

    csv_report_path = nccl_tr.output_path / "cloudai_nccl_test_csv_report.csv"
    assert csv_report_path.is_file(), "CSV report was not generated."

    df = pd.read_csv(csv_report_path)
    assert not df.empty, "CSV report is empty."

    # Validate data types
    assert df["Size (B)"].dtype == int, "Size (B) is not an integer."
    assert df["Time (us) Out-of-place"].dtype == float, "Time (us) Out-of-place is not a float."
    assert df["Time (us) In-place"].dtype == float, "Time (us) In-place is not a float."

    # Validate human-readable sizes
    assert df.iloc[0]["Size Human-readable"] == "976.6KB"
    assert df.iloc[-1]["Size Human-readable"] == "11.4MB"

    # Validate first entry
    assert df.iloc[0]["Size (B)"] == 1000000
    assert df.iloc[0]["Algbw (GB/s) Out-of-place"] == 10.10
    assert df.iloc[0]["Busbw (GB/s) Out-of-place"] == 20.20

    # Validate last entry
    assert df.iloc[-1]["Size (B)"] == 12000000
    assert df.iloc[-1]["Algbw (GB/s) Out-of-place"] == 120.30
    assert df.iloc[-1]["Busbw (GB/s) Out-of-place"] == 130.40

    # Ensure extracted values match expectations
    assert df["GPU Type"].iloc[0] == "H100", "GPU Type was not extracted correctly."
    assert df["Devices per Node"].iloc[0] == 8, "Devices per Node is incorrect."
    assert df["Ranks"].iloc[0] == 16, "Ranks is incorrect."


def _nccl_stdout(
    *,
    cputime: bool = False,
    iterations: bool = False,
    timestamps: bool = False,
    tuning: bool = False,
) -> str:
    """One nccl-tests table formatted the way the given nccl-tests output options emit it."""
    time_column = "cputime" if cputime else "time"
    header = ["size", "count", "type", "redop", "root", time_column, "algbw", "busbw", "#wrong"]
    if iterations:
        header += ["i_min", "i_max", "i_p99", "i_cv%"]
    header += [time_column, "algbw", "busbw", "#wrong"]
    if iterations:
        header += ["i_min", "i_max", "i_p99", "i_cv%"]
    if timestamps:
        header += ["timestamp"]
    if tuning:
        header += [
            "impl",
            "algo",
            "proto",
            "kernelVariant",
            "sync",
            "#channels",
            "#warps",
            "netChunkSize",
        ]

    lines = [
        "# Rank  0 Group  0 Pid 1000 on node1 device  0 [0xaa] NVIDIA H100",
        "#",
        "#                                                              out-of-place                       in-place",
        "#       " + "   ".join(header),
    ]
    for size, out_of_place_time, in_place_time in ((1000000, 1.11, 1.12), (2000000, 2.22, 2.23)):
        row = [str(size), str(size), "float", "sum", "-1", str(out_of_place_time), "10.10", "20.20", "0"]
        if iterations:
            row += ["1.10", "1.20", "1.30", "0.50"]
        row += [str(in_place_time), "10.11", "20.21", "0"]
        if iterations:
            row += ["1.10", "1.20", "1.30", "0.50"]
        if timestamps:
            # nccl-tests prints the date and the time as two separate tokens.
            row += ["2026-11-03", "07:17:49"]
        if tuning:
            row += ["N/A", "N/A", "N/A", "N/A", "0", "2", "8", "1048576"]
        lines.append("     " + "   ".join(row))
    lines.append("# Avg bus bandwidth    : 20.155")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"timestamps": True},
        {"cputime": True},
        {"iterations": True},
        {"tuning": True},
        {"iterations": True, "timestamps": True, "tuning": True},
    ],
    ids=["default", "timestamps", "cputime", "iterations", "tuning", "combined"],
)
def test_output_options_are_reported(
    report_strategy: NcclTestPerformanceReportGenerationStrategy,
    nccl_tr: TestRun,
    options: dict[str, bool],
) -> None:
    (nccl_tr.output_path / "stdout.txt").write_text(_nccl_stdout(**options))
    extract_nccl_data.cache_clear()

    assert report_strategy.can_handle_directory() is True

    rows, _, _, _ = extract_nccl_data(nccl_tr.output_path / "stdout.txt")
    assert [row[0] for row in rows] == ["1000000", "2000000"]
    assert report_strategy.get_metric("default") == pytest.approx((1.12 + 2.23) / 2)


def test_repeated_headers_are_parsed_per_table(
    report_strategy: NcclTestPerformanceReportGenerationStrategy, nccl_tr: TestRun
) -> None:
    (nccl_tr.output_path / "stdout.txt").write_text(_nccl_stdout() + _nccl_stdout(cputime=True))
    extract_nccl_data.cache_clear()

    assert report_strategy.can_handle_directory() is True

    rows, _, _, _ = extract_nccl_data(nccl_tr.output_path / "stdout.txt")
    assert [row[0] for row in rows] == ["1000000", "2000000", "1000000", "2000000"]


def test_parse_gpu_types(report_strategy: NcclTestPerformanceReportGenerationStrategy, tmp_path: Path) -> None:
    test_cases = [
        ("NVIDIA Tesla V100-PCIE-32GB", "Tesla V100-PCIE-32GB"),
        ("NVIDIA H100-SXM5-80GB", "H100-SXM5-80GB"),
        ("NVIDIA A100-SXM4-40GB", "A100-SXM4-40GB"),
        ("NVIDIA Tesla T4", "Tesla T4"),
        ("NVIDIA H100", "H100"),
    ]

    for gpu_line, expected_type in test_cases:
        stdout_content = f"""# Rank  0 Group  0 Pid 1000 on node1 device  0 [0xaa] {gpu_line}
#
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
         128            32     float     sum      -1    21.89    0.01    0.01      0    17.61    0.01    0.01      0
# Avg bus bandwidth    : 111.111
"""
        test_file = tmp_path / "test_stdout.txt"
        test_file.write_text(stdout_content)

        with test_file.open("r", encoding="utf-8") as file:
            _, gpu_type, _ = _parse_device_info(file)
            assert gpu_type == expected_type, f"Failed to parse GPU type for {gpu_line}"


@pytest.mark.parametrize(
    "metric,ref_values",
    [
        ("default", [1.12, 2.23, 13.14]),
        ("latency-in-place", [1.12, 2.23, 13.14]),
        ("latency-out-of-place", [1.11, 2.22, 13.13]),
    ],
)
def test_get_metric(
    report_strategy: NcclTestPerformanceReportGenerationStrategy, metric: str, ref_values: list[float]
) -> None:
    res = report_strategy.get_metric(metric)
    assert res is not None and res != METRIC_ERROR
    assert res == lazy.np.mean(ref_values)


@pytest.mark.parametrize("metric,expected", [("max-busbw-in-place", 130.41), ("max-busbw-out-of-place", 130.40)])
def test_peak_bandwidth(
    report_strategy: NcclTestPerformanceReportGenerationStrategy, nccl_tr: TestRun, metric: str, expected: float
) -> None:
    stdout = nccl_tr.output_path / "stdout.txt"
    stdout.write_text(
        stdout.read_text().replace("# Avg bus bandwidth", "# Out of bounds values : 0 OK\n# Avg bus bandwidth")
    )
    assert report_strategy.get_metric(metric) == expected


@pytest.mark.parametrize("metric", ["max-busbw-in-place", "max-busbw-out-of-place"])
def test_peak_bandwidth_rejects_partial_stdout(
    report_strategy: NcclTestPerformanceReportGenerationStrategy, nccl_tr: TestRun, metric: str
) -> None:
    stdout = nccl_tr.output_path / "stdout.txt"
    stdout.write_text(stdout.read_text().split("# Avg bus bandwidth")[0])
    assert report_strategy.get_metric(metric) is METRIC_ERROR


def test_get_metric_returns_metric_error_for_malformed_numeric_row(
    report_strategy: NcclTestPerformanceReportGenerationStrategy, nccl_tr: TestRun
) -> None:
    (nccl_tr.output_path / "stdout.txt").write_text(
        """# Rank  0 Group  0 Pid 1000 on node1 device  0 [0xaa] NVIDIA H100
#
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
         8             2       float     sum      -1    NaNbad  2.0     3.0       0    1.0     2.0     3.0       0
# Avg bus bandwidth    : 111.111
"""
    )
    extract_nccl_data.cache_clear()

    assert report_strategy.get_metric("default") is METRIC_ERROR


def test_comparison_report_aligns_runs_by_message_size(
    nccl_tr: TestRun, slurm_system: SlurmSystem, tmp_path: Path
) -> None:
    """A run that measured only the largest message is compared with the other run at that size."""
    large_only = copy.deepcopy(nccl_tr)
    large_only.name = "large_only"
    large_only.output_path = tmp_path / "large_only"
    large_only.output_path.mkdir()
    lines = (nccl_tr.output_path / "stdout.txt").read_text().splitlines(keepends=True)
    (large_only.output_path / "stdout.txt").write_text(
        "".join(line for line in lines if not line.lstrip().startswith(("1000000 ", "2000000 "))).replace(
            "130.40", "100.00"
        )
    )
    report = NcclComparisonReport(
        slurm_system,
        TestScenario(name="nccl", test_runs=[nccl_tr, large_only]),
        tmp_path,
        ComparisonReportConfig(enable=True),
    )

    sections = report.build_sections([report.create_group([nccl_tr, large_only])])
    bandwidth = next(section for section in sections if section.title == "Bandwidth")
    rows = report._build_table_v2(bandwidth)["rows"]

    assert [row["info_cells"] for row in rows] == [["1000000"], ["2000000"], ["12000000"]]
    # The first three cells are the out-of-place bandwidth of both runs and their difference.
    assert [row["data_cells"][:3] for row in rows] == [
        ["20.2", "n/a", "n/a"],
        ["30.3", "n/a", "n/a"],
        ["130.4", "100.0", "+30.40 (+30.40%)"],
    ]
