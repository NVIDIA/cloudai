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
import math

import pytest

import cloudai.configurator.trajectory as trajectory_module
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
