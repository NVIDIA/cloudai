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

import pytest

from cloudai.workloads.nixl_ep_v2.report_generation_strategy import NixlEPV2ReportGenerationStrategy
from cloudai.workloads.nixl_ep_v2.results import EPV2Results


@pytest.mark.parametrize(
    "problem",
    [
        "worker",
        "duplicate_worker",
        "phase",
        "duplicate_phase",
        "mode",
        "plan",
        "dtype",
        "topology",
        "location",
        "pid",
        "graph",
    ],
)
def test_incomplete_or_mismatched_results(epv2_run, epv2_data, write_epv2, problem):
    if problem == "worker":
        epv2_data["ranks"].pop()
    elif problem == "duplicate_worker":
        epv2_data["ranks"][1] = epv2_data["ranks"][0]
    elif problem == "phase":
        epv2_data["ranks"][0]["phases"].pop()
    elif problem == "duplicate_phase":
        epv2_data["ranks"][0]["phases"].append(epv2_data["ranks"][0]["phases"][0])
    elif problem == "mode":
        epv2_data["ranks"][0]["phases"][0]["mode"] = "hybrid"
    elif problem == "plan":
        epv2_data["plan"] = []
    elif problem == "dtype":
        epv2_data["config"]["dtype"] = "fp8"
    elif problem == "topology":
        epv2_data["config"]["maximum_world"] = [4, 2]
    else:
        field = {"location": "gpu_uuid", "pid": "pid", "graph": "graph_id"}[problem]
        epv2_data["ranks"][0]["phases"][1][field] = "invalid" if field == "gpu_uuid" else -1
    write_epv2()
    assert not epv2_run.test.was_run_successful(epv2_run).is_successful


@pytest.mark.parametrize("missing", ["kernel", "events"])
def test_selected_phase_requires_both_timings(epv2_run, epv2_data, write_epv2, slurm_system, missing):
    epv2_run.test.cmd_args.perf_phases = "0"
    epv2_data["config"]["perf_phases"] = "0"
    for rank in epv2_data["ranks"]:
        for phase in rank["phases"]:
            if phase["phase"] == 0:
                phase["performance"] = {
                    "events": {
                        name: {"avg_us": 10.0, "min_us": 8.0, "max_us": 12.0}
                        for name in ("dispatch", "combine", "pair")
                    },
                    "kineto": {name: 5.0 for name in ("dispatch_us", "copy_us", "combine_us", "reduce_us")},
                    "pair_payload_gbps": 100.0,
                    "remote_payload_gbps": 0.0,
                }
    write_epv2()
    assert epv2_run.test.was_run_successful(epv2_run).is_successful
    report = NixlEPV2ReportGenerationStrategy(slurm_system, epv2_run)
    assert report.get_metric("kineto.dispatch.us") == 5.0
    if missing == "kernel":
        epv2_data["ranks"][0]["phases"][0]["performance"]["kineto"].pop("copy_us")
    else:
        epv2_data["ranks"][0]["phases"][0]["performance"]["events"] = None
    write_epv2()
    assert not epv2_run.test.was_run_successful(epv2_run).is_successful


@pytest.mark.parametrize("bandwidth", ["pair_payload_gbps", "remote_payload_gbps"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_present_bandwidth_without_positive_timing(epv2_run, epv2_data, write_epv2, bandwidth, value):
    perf = {"events": {name: {"avg_us": 0.0, "min_us": 0.0, "max_us": 0.0} for name in ("dispatch", "combine", "pair")}}
    epv2_data["ranks"][0]["phases"][0]["performance"] = perf
    write_epv2()
    assert epv2_run.test.was_run_successful(epv2_run).is_successful
    perf[bandwidth] = value
    write_epv2()
    assert epv2_run.test.was_run_successful(epv2_run).is_successful == (value == 0.0)
    perf.pop("events")
    write_epv2()
    assert epv2_run.test.was_run_successful(epv2_run).is_successful == (value == 0.0)


def test_phase_rank_mode_rows(epv2_data):
    rows = EPV2Results.model_validate(epv2_data).rows()
    assert len(rows) == 12
    assert {row["Mode"] for row in rows} == {"direct", "hybrid"}
    assert {row["Rank"] for row in rows if row["Phase"] == 2} == {2, 3}
