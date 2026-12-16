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


import csv
import json
import math

import defusedxml.ElementTree as ET
import pytest
import toml

import cloudai.configurator.trajectory as trajectory_module
from cloudai.core import CommandGenStrategy
from cloudai.report_generator.dse_report import build_dse_summaries


@pytest.mark.parametrize(
    "artifact",
    [
        "absent",
        "orphan",
        "duplicate-header",
        "wide-row",
        "missing-metadata-step",
        "missing-observation",
        "duplicate-metadata-step",
        "core-metadata-overlap",
    ],
)
def test_report_reader_uses_shared_integrity_boundary(recorded_reader_report, artifact):
    reporter, directory = recorded_reader_report
    source = directory / "trajectory.csv"
    if artifact == "absent":
        source.unlink()
    elif artifact == "orphan":
        source.unlink()
        (directory / "metadata.csv").write_text("step,execution.ticket\n0,T-0\n")
    elif artifact == "duplicate-header":
        source.write_text("step,action,reward,reward,observation\n0,{},1,2,[]\n")
    elif artifact == "wide-row":
        source.write_text("step,action,reward,observation\n0,{},1,[],extra\n")
    elif artifact == "missing-metadata-step":
        source.write_text("step,action,reward,observation\n0,{},1,[]\n1,{},2,[]\n")
        (directory / "metadata.csv").write_text("step,execution.ticket\n0,T-0\n")
    elif artifact == "missing-observation":
        source.write_text("step,action,reward\n0,{},1\n")
    elif artifact == "duplicate-metadata-step":
        source.write_text("step,action,reward,observation\n0,{},1,[]\n")
        (directory / "metadata.csv").write_text("step,execution.ticket\n0,T-0\n0,T-1\n")
    else:
        source.write_text("step,action,reward,observation\n0,{},1,[]\n")
        (directory / "metadata.csv").write_text("step,reward.detail\n0,forbidden\n")
    original = {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}
    if artifact == "absent":
        assert (
            build_dse_summaries(reporter.system, reporter.results_root, reporter.trs, reporter.test_scenario.test_runs)
            == []
        )
    else:
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            build_dse_summaries(reporter.system, reporter.results_root, reporter.trs, reporter.test_scenario.test_runs)
    assert {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()} == original


@pytest.mark.parametrize(
    ("rows", "observations"),
    [
        ([[0, {"x": "001"}, "010", []]], ["n/a"]),
        ([[0, {"x": 1}, "", []]], ["n/a"]),
        ([[0, {"x": float("nan")}, "nan", [float("nan")]]], ["n/a"]),
        ([[0, {"x": 1}, "1", []], [1, {"x": 2}, "2.5", []]], ["n/a", "n/a"]),
        ([[0, {"model": {"layers": 8}, "empty": {}}, "2", [1.0]]], ["1"]),
        ([], []),
    ],
    ids=["leading-zero", "empty-reward", "nan", "mixed-numbers", "nested-actions", "header-only"],
)
def test_report_preserves_reader_data(recorded_reader_report, rows, observations):
    reporter, directory = recorded_reader_report
    source = directory / "trajectory.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        for step, action, reward, observation in rows:
            writer.writerow([step, repr(action), reward, repr(observation)])
    original = source.read_bytes()
    summaries = build_dse_summaries(
        reporter.system, reporter.results_root, reporter.trs, reporter.test_scenario.test_runs
    )
    if rows:
        assert len(summaries) == 1
        chart = summaries[0].reward_chart_data
        assert chart is not None
        assert chart["labels"] == [row[0] for row in rows]
        for actual, row in zip(chart["rewards"], rows, strict=True):
            expected = float(row[2]) if row[2] else float("nan")
            if math.isnan(expected):
                assert math.isnan(actual)
            else:
                assert actual == expected
        assert chart["observations"] == observations
    else:
        assert summaries == []
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    ("reward", "observation", "expected_reward", "expected_observation", "refused"),
    [
        ("1", "hello", 1.0, "n/a", False),
        ("1", "'hello'", 1.0, "hello", False),
        ("N/A", "[]", float("nan"), "n/a", False),
        ("NaN", "[]", float("nan"), "n/a", False),
        ("'NaN'", "[]", None, None, True),
        ("'3'", "[]", None, None, True),
        ("1", "2", 1.0, "n/a", False),
        ("1", "[truncated observation]", 1.0, "n/a", False),
    ],
    ids=["bare-label", "quoted-label", "NA-reward", "bare-NaN", "quoted-NaN", "quoted-number", "scalar", "truncated"],
)
def test_report_preserves_reader_edge_cells(
    recorded_reader_report, reward, observation, expected_reward, expected_observation, refused
):
    reporter, directory = recorded_reader_report
    source = directory / "trajectory.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        writer.writerow([0, "{}", reward, observation])
    original = source.read_bytes()
    if refused:
        with pytest.raises(ValueError):
            build_dse_summaries(reporter.system, reporter.results_root, reporter.trs, reporter.test_scenario.test_runs)
    else:
        summaries = build_dse_summaries(
            reporter.system, reporter.results_root, reporter.trs, reporter.test_scenario.test_runs
        )
        assert len(summaries) == 1
        chart = summaries[0].reward_chart_data
        assert chart is not None
        assert chart["observations"] == [expected_observation]
        if math.isnan(expected_reward):
            assert math.isnan(chart["rewards"][0])
        else:
            assert chart["rewards"] == [expected_reward]
    assert source.read_bytes() == original


@pytest.fixture
def untimed_grid_report(recorded_reader_report):
    reporter, directory = recorded_reader_report
    case = reporter.test_scenario.test_runs[0]
    case.test.extra_env_vars = {}
    case.test.agent_metrics = ["latency", "bandwidth"]
    case.test.cmd_args.ngpus = [8, 2, 4, 16, 32, 64]
    for step, ngpus in enumerate(case.test.cmd_args.ngpus):
        (directory / str(step) / "slurm-job.toml").unlink(missing_ok=True)
        path = directory / str(step) / CommandGenStrategy.TEST_RUN_DUMP_FILE_NAME
        dump = toml.load(path)
        dump["test_definition"]["extra_env_vars"] = {}
        dump["test_definition"]["cmd_args"]["ngpus"] = ngpus
        dump["test_definition"]["agent_metrics"] = ["bandwidth", "latency"]
        dump["test_definition"]["agent_config"] = {"rewards": {"metric_failure": -99}}
        path.write_text(toml.dumps(dump))
    (directory / "3" / CommandGenStrategy.TEST_RUN_DUMP_FILE_NAME).unlink()
    for step in (3, 4, 5):
        (directory / str(step) / "stdout.txt").write_bytes((directory / "1" / "stdout.txt").read_bytes())
    reporter.trs.clear()
    reporter.load_test_runs()
    return reporter, directory


@pytest.mark.parametrize(
    "reward, failed_reward",
    [(float("nan"), None), (float("nan"), 0), (5, 10)],
    ids=["all-missing", "failed-only", "mixed"],
)
def test_grid_report_with_missing_rewards_preserves_measured_metrics(untimed_grid_report, reward, failed_reward):
    reporter, directory = untimed_grid_report
    case = reporter.test_scenario.test_runs[0]
    with (directory / trajectory_module.Trajectory.file_name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        writer.writerow([0, {"ngpus": 8}, float("nan"), [float("nan"), 7]])
        writer.writerow([1, {"ngpus": 2}, reward, [reward, 1]])
        if failed_reward is not None:
            writer.writerow([2, {"ngpus": 4}, failed_reward, [10, 8]])

    (summary,) = build_dse_summaries(reporter.system, reporter.results_root, reporter.trs, [case])
    assert summary.observed_runtime == "n/a"
    assert bool(summary.best_config_toml) == math.isfinite(reward)
    reporter.trs.clear()
    reporter.generate()

    html = (reporter.results_root / "reader-scenario-dse-report.html").read_text()
    charts = [
        json.loads(script.split(">", 1)[1].split("</script>", 1)[0], parse_constant=pytest.fail)
        for script in html.split('<script type="application/json"')[1:]
    ]
    assert {"metric": "latency", "parameter": "ngpus", "points": [{"x": 2, "y": 1}, {"x": 8, "y": 7}]} in charts
    export = directory / f"{case.name}.toml"
    if math.isnan(reward):
        if failed_reward is None:
            assert len(charts) == 1
        else:
            (chart,) = [chart for chart in charts if "rewards" in chart]
            assert chart["rewards"] == [None, None, 0]
            assert chart["best_index"] is None
        assert not export.exists()
        assert '<pre id="best-config-text-' not in html
        assert 'class="value-pill value-pill--selected"' not in html
        export.write_text("previous = true")
        reporter.generate()
        assert export.read_text() == "previous = true"
        assert (
            "Any existing best-config TOML is from an earlier export"
            in (reporter.results_root / "reader-scenario-dse-report.html").read_text()
        )
    else:
        assert toml.load(export)["cmd_args"]["ngpus"] == 2
        assert 'class="value-pill value-pill--selected">2<' in html
        (chart,) = [chart for chart in charts if "rewards" in chart]
        assert chart["rewards"] == [None, reward, 10]
        assert chart["best_index"] == 1


@pytest.mark.parametrize("observation", [[-99, 0], [float("nan"), 7]], ids=["configured-failure", "nan"])
def test_grid_reports_observations_by_action_without_step_timings(untimed_grid_report, observation):
    reporter, directory = untimed_grid_report
    case = reporter.test_scenario.test_runs[0]
    with (directory / trajectory_module.Trajectory.file_name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        writer.writerow([0, {"ngpus": 8}, 9, [0.00012345, 7]])
        writer.writerow([1, {"ngpus": 2}, 5, [0.00012346, 1]])
        writer.writerow([2, {"ngpus": 4}, -1, [0, 0]])
        writer.writerow([3, {"ngpus": 16}, 3, [6, 11]])
        writer.writerow([4, {"ngpus": 32}, 4, [12]])
        writer.writerow([5, {"ngpus": 64}, 0, observation])

    (summary,) = build_dse_summaries(reporter.system, reporter.results_root, reporter.trs, [case])

    assert summary.observed_runtime == "n/a"
    assert summary.metric_charts == [
        {"parameter": "ngpus", "metric": "bandwidth", "points": [{"x": 2, "y": 0.00012346}, {"x": 8, "y": 0.00012345}]},
        {
            "parameter": "ngpus",
            "metric": "latency",
            "points": [{"x": 2, "y": 1}, {"x": 8, "y": 7}, {"x": 64, "y": observation[1]}],
        },
    ]

    reporter.trs.clear()
    reporter.generate()
    html = (reporter.results_root / "reader-scenario-dse-report.html").read_text()
    charts = [
        json.loads(script.split(">", 1)[1].split("</script>", 1)[0])
        for script in html.split('<script type="application/json" id="metric-chart-data-')[1:]
    ]
    assert charts == summary.metric_charts
    tables = html.split("<details open>")[1:]
    for chart, fragment in zip(charts, tables, strict=True):
        details = ET.fromstring("<details>" + fragment.split("</details>", 1)[0] + "</details>")
        assert details.findtext("summary") == f"View data for {chart['metric']}"
        rows = details.findall("table[@class='space-table']/tbody/tr")
        assert [[cell.text for cell in row] for row in rows] == [[str(p["x"]), str(p["y"])] for p in chart["points"]]


@pytest.mark.parametrize("agent, second_axis", [("random", False), ("grid_search", True)])
def test_report_keeps_reward_only_for_adaptive_or_multidimensional_search(recorded_reader_report, agent, second_axis):
    reporter, directory = recorded_reader_report
    case = reporter.test_scenario.test_runs[0]
    case.test.cmd_args.ngpus = [1, 2]
    if not second_axis:
        case.test.extra_env_vars = {}
    action: dict[str, int | str] = {"ngpus": 1}
    if second_axis:
        action["extra_env_vars.VAR1"] = "value1"
    case.test.agent = agent
    reporter.trs[0].test.agent = agent
    with (directory / trajectory_module.Trajectory.file_name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        writer.writerow([0, action, 5, [10]])

    (summary,) = build_dse_summaries(reporter.system, reporter.results_root, reporter.trs, [case])

    assert summary.metric_charts == []
    assert summary.reward_chart_data is not None
    assert summary.reward_chart_data["rewards"] == [5]


def test_summary_counts_search_space_without_enumerating_trials(recorded_reader_report, monkeypatch):
    reporter, _ = recorded_reader_report
    case = reporter.test_scenario.test_runs[0]
    case.test.extra_env_vars = {f"VAR{i}": ["a", "b"] for i in range(30)}
    monkeypatch.setattr(type(case), "all_combinations", property(lambda _: pytest.fail("materialized all trials")))

    (summary,) = build_dse_summaries(reporter.system, reporter.results_root, reporter.trs, [case])

    assert summary.efficiency_steps == "12 / 1,073,741,824 steps"
