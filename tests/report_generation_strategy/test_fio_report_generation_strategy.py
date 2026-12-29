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

import pytest

from cloudai.core import METRIC_ERROR, TestRun
from cloudai.systems.standalone import StandaloneSystem
from cloudai.workloads.fio import FioCmdArgs, FioReportGenerationStrategy, FioTestDefinition
from cloudai.workloads.fio.report_generation_strategy import extract_fio_data

FIO_STDOUT = """
job1: (groupid=0, jobs=1): err= 0: pid=1
  write: IOPS=100, BW=10MiB/s (10MB/s)(80.0MiB/14msec)
     lat (usec): min=1, max=3, avg=2.00, stdev=0.1
job2: (groupid=0, jobs=1): err= 0: pid=2
  write: IOPS=200, BW=1.0GiB/s (1074MB/s)(80.0MiB/14msec)
     lat (nsec): min=2000, max=4000, avg=3000.00, stdev=100
job3: (groupid=0, jobs=1): err= 0: pid=3
  read: IOPS=300, BW=30MiB/s (30MB/s)(80.0MiB/14msec)
     lat (usec): min=3, max=5, avg=4.00, stdev=0.1
"""

FIO_STDOUT_TWO_TASKS = """
smoke: (groupid=0, jobs=1): err= 0: pid=101
  read: IOPS=30.1k, BW=118MiB/s (123MB/s)(3976KiB/33msec)
    slat (nsec): min=30, max=2400, avg=45.10, stdev=12.30
    clat (usec): min=2, max=854, avg=22.96, stdev=47.33
     lat (usec): min=2, max=855, avg=23.00, stdev=47.34
    clat percentiles (usec):
     |  1.00th=[    2],  5.00th=[    3], 10.00th=[    3], 20.00th=[    4],
  write: IOPS=31.9k, BW=125MiB/s (131MB/s)(4216KiB/33msec); 0 zone resets
    clat (usec): min=2, max=184, avg= 3.51, stdev= 2.46
     lat (usec): min=2, max=184, avg= 3.60, stdev= 2.47
  lat (usec)   : 4=31.15%, 10=17.24%, 20=0.88%, 50=0.68%
smoke: (groupid=0, jobs=1): err= 0: pid=102
  read: IOPS=30.9k, BW=121MiB/s (126MB/s)(3952KiB/32msec)
    clat (usec): min=2, max=186, avg= 8.95, stdev= 4.24
     lat (usec): min=2, max=187, avg= 9.00, stdev= 4.24
  write: IOPS=33.1k, BW=1.0GiB/s (1074MB/s)(4240KiB/32msec); 0 zone resets
    clat (msec): min=2, max=140, avg= 2.34, stdev= 2.23
     lat (msec): min=2, max=140, avg= 2.40, stdev= 2.26
"""

FIO_STDOUT_WRITE_ONLY = """
smoke: (groupid=0, jobs=1): err= 0: pid=101
  write: IOPS=100, BW=10MiB/s (10MB/s)(80.0MiB/14msec); 0 zone resets
     lat (usec): min=2, max=184, avg= 8.64, stdev= 4.55
"""

FIO_STDOUT_TWO_CLIENTS = """
smoke: (groupid=0, jobs=1): err= 0: pid=134673
  read: IOPS=9289, BW=145MiB/s (152MB/s)(15.5MiB/107msec)
     lat (usec): min=3, max=3842, avg=86.24, stdev=166.95
smoke: (groupid=0, jobs=1): err= 0: pid=134640
  read: IOPS=7255, BW=113MiB/s (119MB/s)(15.5MiB/137msec)
     lat (usec): min=3, max=3048, avg=117.46, stdev=232.45
All clients: (groupid=0, jobs=2): err= 0: pid=0
  read: IOPS=14.5k, BW=227Mi (238M)(31.1MiB/137msec)
     lat (usec): min=3, max=3842, avg=101.85, stdev=202.92
"""


def test_fio_report_happy_path(standalone_system: StandaloneSystem, tmp_path: Path) -> None:
    tdef = FioTestDefinition(
        name="fio",
        description="fio test",
        test_template_name="Fio",
        cmd_args=FioCmdArgs(args={"name": "smoke"}),
    )
    tr = TestRun(name="fio", test=tdef, num_nodes=1, nodes=[], output_path=tmp_path)
    (tmp_path / "stdout.txt").write_text(FIO_STDOUT)
    strategy = FioReportGenerationStrategy(standalone_system, tr)

    assert strategy.can_handle_directory()
    assert strategy.get_metric("default") == 1064
    assert strategy.get_metric("write_iops") == 300
    assert strategy.get_metric("read_bw") == 30
    assert strategy.get_metric("unknown") is METRIC_ERROR

    strategy.generate_report()

    csv_path = tmp_path / "fio_summary.csv"
    assert csv_path.is_file()
    csv_text = csv_path.read_text()
    assert "operation,iops,bw,bw_unit,bw_mib,latency_avg,latency_unit,latency_usec" in csv_text
    assert "write,200.0,1.0,GiB/s,1024.0,3000.0,nsec,3.0" in csv_text
    assert "read,300.0,30.0,MiB/s,30.0,4.0,usec,4.0" in csv_text


def _strategy_for_metric(
    standalone_system: StandaloneSystem,
    tmp_path: Path,
    metric_operation: str = "all",
    metric_name: str = "bw",
    metric_aggregate: str = "sum",
    stdout: str = FIO_STDOUT,
) -> FioReportGenerationStrategy:
    tdef = FioTestDefinition(
        name="fio",
        description="fio test",
        test_template_name="Fio",
        cmd_args=FioCmdArgs(
            args={"name": "smoke"},
            metric_operation=metric_operation,
            metric_name=metric_name,
            metric_aggregate=metric_aggregate,
        ),
    )
    tr = TestRun(name="fio", test=tdef, num_nodes=1, nodes=[], output_path=tmp_path)
    (tmp_path / "stdout.txt").write_text(stdout)
    return FioReportGenerationStrategy(standalone_system, tr)


@pytest.mark.parametrize(
    ("metric_operation", "metric_name", "metric_aggregate", "expected"),
    [
        ("write", "bw", "sum", 1034),
        ("write", "iops", "mean", 150),
        ("all", "bw", "min", 10),
        ("all", "bw", "max", 1024),
        ("all", "bw", "first", 10),
        ("all", "latency", "mean", 3),
    ],
)
def test_default_metric_configuration(
    standalone_system: StandaloneSystem,
    tmp_path: Path,
    metric_operation: str,
    metric_name: str,
    metric_aggregate: str,
    expected: float,
) -> None:
    strategy = _strategy_for_metric(
        standalone_system,
        tmp_path,
        metric_operation=metric_operation,
        metric_name=metric_name,
        metric_aggregate=metric_aggregate,
    )

    assert strategy.get_metric("default") == expected


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("read_bw", 239),
        ("write_bw", 1149),
        ("read_iops", 61_000),
        ("write_iops", 65_000),
        ("read_latency", 16),
    ],
)
def test_named_metrics_cover_all_tasks(
    standalone_system: StandaloneSystem, tmp_path: Path, metric: str, expected: float
) -> None:
    strategy = _strategy_for_metric(standalone_system, tmp_path, stdout=FIO_STDOUT_TWO_TASKS)

    assert metric in strategy.metrics
    assert strategy.get_metric(metric) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("default", 258), ("read_bw", 258), ("read_iops", 16_544), ("read_latency", 101.85)],
)
def test_client_totals_are_not_counted_twice(
    standalone_system: StandaloneSystem, tmp_path: Path, metric: str, expected: float
) -> None:
    strategy = _strategy_for_metric(standalone_system, tmp_path, stdout=FIO_STDOUT_TWO_CLIENTS)

    assert strategy.get_metric(metric) == pytest.approx(expected)


def test_job_named_all_clients_is_kept(standalone_system: StandaloneSystem, tmp_path: Path) -> None:
    stdout = FIO_STDOUT_WRITE_ONLY.replace("smoke:", "All clients:")
    strategy = _strategy_for_metric(standalone_system, tmp_path, stdout=stdout)

    assert strategy.get_metric("write_bw") == 10


@pytest.mark.parametrize("metric", ["read_bw", "read_iops", "read_latency"])
def test_named_metric_without_matching_operation(
    standalone_system: StandaloneSystem, tmp_path: Path, metric: str
) -> None:
    strategy = _strategy_for_metric(standalone_system, tmp_path, stdout=FIO_STDOUT_WRITE_ONLY)

    assert strategy.get_metric(metric) is METRIC_ERROR


def test_latency_average_padded_by_fio(tmp_path: Path) -> None:
    stdout_file = tmp_path / "stdout.txt"
    stdout_file.write_text(FIO_STDOUT_TWO_TASKS)

    assert [row.latency_usec for row in extract_fio_data(stdout_file)] == pytest.approx([23, 3.6, 9, 2400])
