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

import copy

from cloudai.core import METRIC_ERROR, TestScenario
from cloudai.report_generator.comparison_report import ComparisonReportConfig
from cloudai.workloads.nixl_ep_v2 import NixlEPV2ComparisonReport, NixlEPV2ReportGenerationStrategy


def test_correctness_report_without_timings(epv2_run, slurm_system, write_epv2):
    write_epv2()
    report = NixlEPV2ReportGenerationStrategy(slurm_system, epv2_run)
    assert report.can_handle_directory()
    report.generate_report()
    assert (epv2_run.output_path / "nixl-ep-v2.csv").is_file()
    assert report.get_metric("default") == METRIC_ERROR
    observations = epv2_run.test.metric_observations(slurm_system, epv2_run)
    assert len(observations) == 12
    assert {obs.dimensions["execution_mode"] for obs in observations} == {"direct", "hybrid"}
    assert {obs.dimensions["rank"] for obs in observations} == {0, 1, 2, 3}
    comparison = NixlEPV2ComparisonReport(
        slurm_system, TestScenario(name="epv2", test_runs=[epv2_run]), epv2_run.output_path, ComparisonReportConfig()
    )
    df = comparison.extract_data_as_df(epv2_run)
    assert len(df) == 12
    sections = comparison.build_sections([comparison.create_group([epv2_run])])
    assert len(sections) == 1
    assert len(sections[0].dfs[0]) == 12
    comparison.trs = [epv2_run]
    comparison.generate()
    assert (epv2_run.output_path / "nixl_ep_v2_comparison.html").is_file()


def test_teardown_failure_does_not_report_performance(epv2_run, slurm_system, write_epv2):
    write_epv2(exit_code="1")
    report = NixlEPV2ReportGenerationStrategy(slurm_system, epv2_run)
    assert not report.can_handle_directory()
    assert epv2_run.test.metric_observations(slurm_system, epv2_run) == []


def test_performance_comparison_retains_missing_samples(epv2_run, epv2_data, slurm_system, write_epv2):
    epv2_run.test.cmd_args.benchmark = True
    epv2_data["config"]["benchmark"] = True
    for rank in epv2_data["ranks"]:
        for phase in rank["phases"]:
            phase["performance"] = {
                "events": {
                    key: {"avg_us": 10.0, "min_us": 8.0, "max_us": 12.0} for key in ("dispatch", "combine", "pair")
                },
                "pair_payload_gbps": 100.0,
                "remote_payload_gbps": 0.0,
            }
    write_epv2()
    report = NixlEPV2ReportGenerationStrategy(slurm_system, epv2_run)
    assert report.get_metric("default") == 100.0
    assert report.get_metric("events.pair.avg_us") == 10.0
    observations = epv2_run.test.metric_observations(slurm_system, epv2_run)
    assert any(obs.metric.key == "bandwidth" and obs.value == 100.0 for obs in observations)
    other = copy.deepcopy(epv2_run)
    other.name = "missing-results"
    other.output_path = epv2_run.output_path / "missing"
    comparison = NixlEPV2ComparisonReport(
        slurm_system,
        TestScenario(name="epv2", test_runs=[epv2_run, other]),
        epv2_run.output_path,
        ComparisonReportConfig(),
    )
    sections = comparison.build_sections([comparison.create_group([epv2_run, other])])
    bandwidth = next(section for section in sections if section.title == "pair_payload_gbps")
    assert list(bandwidth.dfs[0]["Sample"]) == list(bandwidth.dfs[1]["Sample"])
    assert bandwidth.dfs[1]["Value"].isna().all()
    comparison.trs = [epv2_run, other]
    comparison.generate()
    assert (epv2_run.output_path / "nixl_ep_v2_comparison.html").is_file()
    assert "+nan" not in (epv2_run.output_path / "nixl_ep_v2_comparison_v2.html").read_text()
