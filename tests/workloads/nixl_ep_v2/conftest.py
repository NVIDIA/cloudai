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

import json

import pytest

from cloudai.core import TestRun
from cloudai.workloads.nixl_ep_v2 import NixlEPV2CmdArgs, NixlEPV2TestDefinition
from cloudai.workloads.nixl_ep_v2.nixl_ep_v2 import EXIT_CODE_FILE, RESULTS_FILE


@pytest.fixture
def epv2_run(tmp_path):
    return TestRun(
        name="epv2",
        num_nodes=2,
        nodes=[],
        output_path=tmp_path,
        test=NixlEPV2TestDefinition(
            name="epv2",
            description="EPv2",
            test_template_name="NixlEPV2",
            cmd_args=NixlEPV2CmdArgs(
                docker_image_url="/images/epv2.sqsh",
                num_processes_per_node=2,
                plan="[[0,1],[0,1,2,3],[2,3],[0,1,2,3]]",
                max_scaleout_ranks=2,
                max_scaleup_ranks=2,
            ),
        ),
    )


@pytest.fixture
def epv2_data(epv2_run):
    args = epv2_run.test.cmd_args.model_dump()
    config = {
        k: v
        for k, v in args.items()
        if k not in {"docker_image_url", "elastic_script", "python_executable", "store_port"}
    }
    config["num_processes"] = config.pop("num_processes_per_node")
    config["maximum_world"] = [2, 2]
    config["position_offset"] = 0
    plan = json.loads(args["plan"])
    return {
        "schema_version": 2,
        "config": config,
        "plan": plan,
        "ranks": [
            {
                "world_rank": rank,
                "phases": [
                    {
                        "phase": idx,
                        "ranks": phase,
                        "mode": "direct" if len({r // 2 for r in phase}) == 1 else "hybrid",
                        "extent": [max(r // 2 for r in phase) + 1, max(r % 2 for r in phase) + 1],
                        "eager_num_recv": 16,
                        "graph_num_recv": 16,
                        "graph_rerouted_num_recv": 16,
                        "host_id": f"host{rank // 2}",
                        "gpu_uuid": f"gpu{rank}",
                        "pid": rank + 100 + (100 if idx == 3 and rank < 2 else 0),
                        "graph_capture_phase": 3 if idx == 3 and rank < 2 else 1 if rank >= 2 else 0,
                        "graph_id": 500 + (100 if idx == 3 and rank < 2 else 0),
                        "performance": None,
                    }
                    for idx, phase in enumerate(plan)
                    if rank in phase
                ],
            }
            for rank in range(4)
        ],
    }


@pytest.fixture
def write_epv2(epv2_run, epv2_data):
    def write(data=None, exit_code="0"):
        (epv2_run.output_path / RESULTS_FILE).write_text(json.dumps(epv2_data if data is None else data))
        (epv2_run.output_path / EXIT_CODE_FILE).write_text(exit_code)
        records = epv2_data if data is None else data
        plan = records.get("plan", [])
        launches = []
        for phase, active in enumerate(plan):
            for rank in active:
                if phase > 0 and rank in plan[phase - 1]:
                    continue
                launches.append(
                    {
                        "node": f"node{rank // 2}",
                        "expected": [[rank, phase]],
                        "exit_code": 0,
                        "workers": [
                            {
                                "rank": rank,
                                "first_phase": phase,
                                "gpu": str(rank % 2),
                                "pid": rank + 100 + (100 if phase == 3 and rank < 2 else 0),
                            }
                        ],
                    }
                )
        (epv2_run.output_path / "nixl-ep-v2-launches.json").write_text(json.dumps(launches))

    return write
