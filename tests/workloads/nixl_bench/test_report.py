# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from typing import Any, cast

import pytest

import cloudai.metrics
from cloudai.core import METRIC_ERROR, TestRun, TestScenario
from cloudai.report_generator.comparison_report import ComparisonReportConfig
from cloudai.systems.slurm import SlurmSystem
from cloudai.util.lazy_imports import lazy
from cloudai.workloads.common.nixl import extract_nixlbench_data
from cloudai.workloads.nixl_bench import NIXLBenchCmdArgs, NIXLBenchComparisonReport, NIXLBenchTestDefinition
from cloudai.workloads.nixl_bench.report_generation_strategy import NIXLBenchReportGenerationStrategy

LEGACY_FORMAT = """
Block Size (B)      Batch Size     Avg Lat. (us)  B/W (MiB/Sec)  B/W (GiB/Sec)  B/W (GB/Sec)
--------------------------------------------------------------------------------
4096                1              21.1726        184.495        0.180171       0.193457
8192                1              21.7391        359.376        0.350953       0.376833
33554432            1              24.6508        1.29813e+06    1267.71        1361.19
67108864            1              39.746         1.61022e+06    1572.48        1688.44
"""

NEW_FORMAT = """
Block Size (B)      Batch Size     B/W (GB/Sec)   Avg Lat. (us)  Avg Prep (us)  P99 Prep (us)  Avg Post (us)  P99 Post (us)  Avg Tx (us)    P99 Tx (us)
----------------------------------------------------------------------------------------------------------------------------------------------------------------
4096                1              0.958841       4.3            11.0           11.0           0.8            1.0            3.5            4.0
8192                1              1.745779       4.7            13.0           13.0           0.8            1.0            3.8            5.0
33554432            1              23.506385      1427.5         13.0           13.0           1.0            9.0            1426.0         1446.0
67108864            1              23.582432      2845.7         13.0           13.0           0.9            9.0            2844.5         2851.0
"""  # noqa: E501


@pytest.fixture
def nixl_tr(tmp_path: Path) -> TestRun:
    test = NIXLBenchTestDefinition(
        name="nixl",
        description="desc",
        test_template_name="t",
        cmd_args=NIXLBenchCmdArgs(docker_image_url="fake://url/nixl", path_to_benchmark="fake://url/nixl_bench"),
    )
    tr = TestRun(name="nixl_test", test=test, num_nodes=2, nodes=[], output_path=tmp_path)
    return tr


@pytest.mark.parametrize(
    "sample,exp_latency,exp_bw",
    [
        (LEGACY_FORMAT, [21.1726, 21.7391, 24.6508, 39.746], [0.193457, 0.376833, 1361.19, 1688.44]),
        (NEW_FORMAT, [4.3, 4.7, 1427.5, 2845.7], [0.958841, 1.745779, 23.506385, 23.582432]),
    ],
    ids=["LegacyFormat", "NewFormat"],
)
def test_nixl_bench_report_parsing(tmp_path: Path, sample: str, exp_latency: list[float], exp_bw: list[float]):
    (tmp_path / "nixl_bench.log").write_text(sample)
    df = extract_nixlbench_data(tmp_path / "nixl_bench.log")
    assert df.shape == (4, 4)
    assert df["block_size"].tolist() == [4096, 8192, 33554432, 67108864]
    assert df["batch_size"].tolist() == [1, 1, 1, 1]
    assert df["avg_lat"].tolist() == exp_latency
    assert df["bw_gb_sec"].tolist() == exp_bw


def test_comparison_report_contains_sol(
    tmp_path: Path,
    nixl_tr: TestRun,
    slurm_system: SlurmSystem,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_runs = []
    for batch_size in (1, 4, 16):
        tr = copy.deepcopy(nixl_tr)
        tr.name = f"nixl_test_batch_{batch_size}"
        tr.output_path = tmp_path / f"batch-{batch_size}"
        tr.output_path.mkdir()
        tr.output_path.joinpath("nixlbench.csv").write_text(
            f"block_size,batch_size,avg_lat,bw_gb_sec\n4096,{batch_size},3.5,1.2\n1048576,{batch_size},18.1,58.0\n"
        )
        tr.metric_sol = cloudai.metrics.parse_sol_spec(
            {
                "bandwidth": [{"value": 100}],
                "latency": [{"value": 10}],
            }
        )
        test_runs.append(tr)

    report = NIXLBenchComparisonReport(
        slurm_system,
        TestScenario(name="nixl", test_runs=test_runs),
        tmp_path,
        ComparisonReportConfig(enable=True),
    )
    monkeypatch.setattr(report, "load_test_runs", lambda: setattr(report, "trs", test_runs))

    report.generate()

    legacy_html = tmp_path.joinpath("nixl_comparison.html").read_text()
    assert "SOL" in legacy_html
    assert "100.0" in legacy_html
    assert "58.0%" in legacy_html

    html = tmp_path.joinpath("nixl_comparison_v2.html").read_text()
    assert "Bandwidth" in html
    assert "100.0" in html
    assert "58.0%" in html
    assert html.count('"source_color_index":') == 6
    assert html.count('"is_sol": true') == 2


@pytest.mark.parametrize(
    "first,second,sizes,rows",
    [
        (
            {4096: 1.0, 65536: 8.0, 1048576: 50.0},
            {1048576: 40.0},
            ["4KB", "64KB", "1MB"],
            [["1.0", "n/a", "n/a"], ["8.0", "n/a", "n/a"], ["50.0", "40.0", "+10.00 (+25.00%)"]],
        ),
        (
            {1048576: 40.0},
            {4096: 1.0, 65536: 8.0, 1048576: 50.0},
            ["4KB", "64KB", "1MB"],
            [["n/a", "1.0", "n/a"], ["n/a", "8.0", "n/a"], ["40.0", "50.0", "-10.00 (-20.00%)"]],
        ),
        (
            {4096: 1.0, 1048576: 50.0},
            {65536: 10.0, 4194304: 60.0},
            ["4KB", "64KB", "1MB", "4MB"],
            [["1.0", "n/a", "n/a"], ["n/a", "10.0", "n/a"], ["50.0", "n/a", "n/a"], ["n/a", "60.0", "n/a"]],
        ),
        (
            {4096: 1.0, 1048576: 50.0},
            {4096: 2.0, 1048576: 40.0},
            ["4KB", "1MB"],
            [["1.0", "2.0", "-1.00 (-50.00%)"], ["50.0", "40.0", "+10.00 (+25.00%)"]],
        ),
        (
            {4096: 1.0, 1048576: 50.0},
            {},
            ["4KB", "1MB"],
            [["1.0", "n/a", "n/a"], ["50.0", "n/a", "n/a"]],
        ),
    ],
    ids=["second-narrower", "first-narrower", "no-shared-size", "same-sizes", "second-has-no-results"],
)
def test_comparison_report_aligns_runs_by_block_size(
    tmp_path: Path,
    nixl_tr: TestRun,
    slurm_system: SlurmSystem,
    first: dict[int, float],
    second: dict[int, float],
    sizes: list[str],
    rows: list[list[str]],
) -> None:
    test_runs = []
    for name, bandwidths in (("first", first), ("second", second)):
        tr = copy.deepcopy(nixl_tr)
        tr.name = name
        tr.output_path = tmp_path / name
        tr.output_path.mkdir()
        if bandwidths:
            tr.output_path.joinpath("nixlbench.csv").write_text(
                "block_size,batch_size,avg_lat,bw_gb_sec\n"
                + "".join(f"{size},1,3.5,{bandwidth}\n" for size, bandwidth in bandwidths.items())
            )
        test_runs.append(tr)
    report = NIXLBenchComparisonReport(
        slurm_system, TestScenario(name="nixl", test_runs=test_runs), tmp_path, ComparisonReportConfig(enable=True)
    )
    group = report.create_group(test_runs)

    section = next(section for section in report.build_sections([group]) if section.title == "Bandwidth")
    payload = report._build_sections_v2([section])[0]
    assert payload["chart"]["labels"] == sizes
    assert [dataset["data"] for dataset in payload["chart"]["datasets"]] == [
        [None if row[run] == "n/a" else float(row[run]) for row in rows]
        for run, bandwidths in enumerate((first, second))
        if bandwidths
    ]
    assert [row["data_cells"] for row in payload["table"]["rows"]] == rows

    legacy_table = report.create_table(group, section.dfs, section.title, section.info_columns, section.data_columns)
    assert [list(cells) for cells in zip(*(column.cells for column in legacy_table.columns[1:]), strict=True)] == rows

    # Each legacy line keeps only the sizes its own run measured, so the line has no gaps.
    legacy_chart = report._render_bokeh_charts([section])[0]
    lines = [cast(Any, renderer).data_source.data for renderer in legacy_chart.renderers[::2]]
    assert [dict(zip(line["x"], line["y"], strict=True)) for line in lines] == [
        bandwidths for bandwidths in (first, second) if bandwidths
    ]


def test_nixlbench_report_parsing__noisy_output(tmp_path: Path):
    sample = """
----------------------------------------------------------------------------------------------------------------------------------------------------------------

Block Size (B)      Batch Size     B/W (GB/Sec)   Avg Lat. (us)  Avg Prep (us)  P99 Prep (us)  Avg Post (us)  P99 Post (us)  Avg Tx (us)    P99 Tx (us)
----------------------------------------------------------------------------------------------------------------------------------------------------------------
[1757492049.543051] [ptyche0321:627036:0]   +--------------------------------+---------------------------------------------------------+
[1757492049.543052] [ptyche0321:627036:0]   | ucp_context_0 intra-node cfg#2 | active message by ucp_am_send*(egr) from host memory    |
[1757492049.543053] [ptyche0321:627036:0]   +--------------------------------+-------------------------------------+-------------------+
[1757492049.543053] [ptyche0321:627036:0]   |                        0..8184 | short                               | tcp/enP6p3s0f1np1 |
[1757492049.543053] [ptyche0321:627036:0]   |                      8185..inf | multi-frag copy-in                  | tcp/enP6p3s0f1np1 |
[1757492049.543054] [ptyche0321:627036:0]   +--------------------------------+-------------------------------------+-------------------+
4096                1              0.198413       20.6           13.0           13.0           10.6           16.0           10.1           14.0
8192                1              0.381410       21.5           9.0            9.0            10.9           17.0           10.6           15.0
16384               1              0.786957       20.8           7.0            7.0            10.5           15.0           10.3           16.0
32768               1              1.580617       20.7           8.0            8.0            10.6           13.0           10.1           15.0
65536               1              3.151882       20.8           6.0            6.0            10.5           16.0           10.3           15.0
131072              1              6.133162       21.4           6.0            6.0            10.9           14.0           10.5           16.0
262144              1              12.458916      21.0           12.0           12.0           10.6           16.0           10.4           15.0
524288              1              24.594299      21.3           7.0            7.0            10.8           15.0           10.5           14.0
1048576             1              49.639065      21.1           6.0            6.0            10.6           16.0           10.5           13.0
2097152             1              90.493545      23.2           6.0            6.0            12.0           40.0           11.0           13.0
4194304             1              184.397175     22.7           6.0            6.0            11.5           38.0           11.1           19.0
8388608             1              367.256639     22.8           6.0            6.0            10.8           39.0           11.9           22.0
16777216            1              681.912650     24.6           5.0            5.0            11.4           40.0           13.1           17.0
33554432            1              1205.204798    27.8           6.0            6.0            11.3           40.0           16.3           18.0
67108864            1              1636.801561    41.0           5.0            5.0            11.7           36.0           29.2           38.0
[1757492049.615857] [ptyche0321:627915:0]   |                      8177..inf | multi-frag copy-in                                    | tcp/enP6p3s0f1np1 |
[1757492049.615862] [ptyche0321:627915:0]   +--------------------------------+-------------------------------------------------------+-------------------+
"""  # noqa: E501
    (tmp_path / "stdout.txt").write_text(sample)
    df = extract_nixlbench_data(tmp_path / "stdout.txt")
    assert df.shape == (15, 4)


class TestWasRunSuccessful:
    def test_no_file(self, nixl_tr: TestRun):
        assert not nixl_tr.test.was_run_successful(nixl_tr).is_successful

    def test_no_data(self, nixl_tr: TestRun):
        nixl_tr.output_path.mkdir(parents=True, exist_ok=True)
        nixl_tr.output_path.joinpath("stdout.txt").write_text("")
        assert not nixl_tr.test.was_run_successful(nixl_tr).is_successful

    @pytest.mark.parametrize("sample", [LEGACY_FORMAT, NEW_FORMAT], ids=["LegacyFormat", "NewFormat"])
    def test_was_run_successful(self, nixl_tr: TestRun, slurm_system: SlurmSystem, sample: str):
        nixl_tr.output_path.mkdir(parents=True, exist_ok=True)
        nixl_tr.output_path.joinpath("stdout.txt").write_text(sample)
        assert nixl_tr.test.was_run_successful(nixl_tr).is_successful

        report = NIXLBenchReportGenerationStrategy(slurm_system, nixl_tr)
        report.generate_report()
        expected = extract_nixlbench_data(nixl_tr.output_path / "stdout.txt")
        actual = lazy.pd.read_csv(nixl_tr.output_path / "nixlbench.csv")
        lazy.pd.testing.assert_frame_equal(actual, expected)
        assert not (nixl_tr.output_path / "nixlbench_per_task.csv").exists()
        assert report.get_metric("latency") == pytest.approx(expected["avg_lat"].mean())


@pytest.fixture
def independent_nixl_tr(nixl_tr: TestRun) -> TestRun:
    task_path = nixl_tr.output_path / "nixlbench"
    task_path.mkdir()
    (task_path / "ntasks").write_text("2\n")
    for task_id in range(2):
        rows = [
            f"4096 1 {1 + 2 * task_id} {10 + 20 * task_id} 0 0 0 0 0 0",
            f"8192 4 {2 + 2 * task_id} {20 + 20 * task_id} 0 0 0 0 0 0",
        ]
        if task_id == 1:
            rows.reverse()
        (task_path / f"{task_id}.stdout").write_text(
            "Block Size (B)      Batch Size     B/W (GB/Sec)   Avg Lat. (us)\n" + "\n".join(rows) + "\n"
        )
        (task_path / f"{task_id}.status").write_text("0\n")
        (task_path / f"{task_id}.hostname").write_text(f"node-{task_id}\n")
    return nixl_tr


def test_independent_tasks_reporting(independent_nixl_tr: TestRun, slurm_system: SlurmSystem) -> None:
    tr = independent_nixl_tr
    report = NIXLBenchReportGenerationStrategy(slurm_system, tr)
    assert tr.test.was_run_successful(tr).is_successful
    assert report.can_handle_directory()
    assert report.get_metric("latency") == pytest.approx(25)
    assert report.get_metric("unknown") is METRIC_ERROR

    # Native observations work before report generation and retain their existing semantics.
    observations = tr.test.metric_observations(slurm_system, tr)
    assert [item.value for item in observations if item.metric is cloudai.metrics.LATENCY] == [20, 30]
    assert [item.value for item in observations if item.metric is cloudai.metrics.BANDWIDTH] == [2, 3]

    report.generate_report()
    df = lazy.pd.read_csv(tr.output_path / "nixlbench.csv")
    assert df.to_dict("list") == {
        "block_size": [4096, 8192],
        "batch_size": [1, 4],
        "avg_lat": [20, 30],
        "bw_gb_sec": [2, 3],
        "bw_min_gb_sec": [1, 2],
        "bw_sum_gb_sec": [4, 6],
        "task_count": [2, 2],
    }
    raw = lazy.pd.read_csv(tr.output_path / "nixlbench_per_task.csv")
    assert raw["task_id"].tolist() == [0, 0, 1, 1]
    assert raw["hostname"].tolist() == ["node-0", "node-0", "node-1", "node-1"]
    assert raw["bw_gb_sec"].tolist() == [1, 2, 4, 3]
    html = (tr.output_path / "cloudai_nixlbench_bokeh_report.html").read_text()
    for label in (
        "Mean Per-Task Latency",
        "Mean per-task bandwidth",
        "Minimum per-task bandwidth",
        "Sum of task bandwidths",
        "Batch size 1",
        "Batch size 4",
    ):
        assert label in html
    assert tr.test.metric_observations(slurm_system, tr) == observations


@pytest.mark.parametrize(
    "filename,content,error",
    [
        ("ntasks", None, "ntasks"),
        ("1.status", None, "1.status"),
        ("1.status", "1", "exited with status 1"),
        ("1.stdout", None, "data not found for task 1"),
        ("1.stdout", "", "data not found for task 1"),
        ("1.stdout", NEW_FORMAT, "different set of measurements"),
    ],
)
def test_incomplete_independent_tasks_are_not_reported(
    independent_nixl_tr: TestRun,
    slurm_system: SlurmSystem,
    filename: str,
    content: str | None,
    error: str,
) -> None:
    tr = independent_nixl_tr
    path = tr.output_path / "nixlbench" / filename
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    # Stale aggregate data and legacy stdout cannot hide an incomplete independent run.
    (tr.output_path / "stdout.txt").write_text(NEW_FORMAT)
    (tr.output_path / "nixlbench.csv").write_text("block_size,batch_size,avg_lat,bw_gb_sec\n4096,1,10,1\n")
    status = tr.test.was_run_successful(tr)
    assert not status.is_successful
    assert error in status.error_message
    report = NIXLBenchReportGenerationStrategy(slurm_system, tr)
    assert not report.can_handle_directory()
    assert report.get_metric("latency") is METRIC_ERROR
    assert tr.test.metric_observations(slurm_system, tr) == []
    report.generate_report()
    assert not (tr.output_path / "cloudai_nixlbench_bokeh_report.html").exists()
