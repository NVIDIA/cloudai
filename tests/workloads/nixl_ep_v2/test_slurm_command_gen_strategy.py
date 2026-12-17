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

from cloudai.workloads.nixl_ep_v2 import NixlEPV2SlurmCommandGenStrategy
from cloudai.workloads.nixl_ep_v2.nixl_ep_v2 import PLAN_FILE


@pytest.mark.parametrize("nnodes", [1, 2])
def test_supervisor_launch_spec(epv2_run, slurm_system, nnodes):
    epv2_run.num_nodes = nnodes
    epv2_run.test.cmd_args.benchmark = True
    if nnodes == 1:
        epv2_run.test.cmd_args.num_processes_per_node = 4
    epv2_run.test.extra_container_mounts = ["/public/data:/data"]
    strategy = NixlEPV2SlurmCommandGenStrategy(slurm_system, epv2_run)
    command = strategy.gen_srun_command()
    assert "nixl-ep-v2-launch.py" in command
    assert f">> {epv2_run.output_path}/stdout.txt" in command
    assert f"2>> {epv2_run.output_path}/stderr.txt" in command
    spec = json.loads((epv2_run.output_path / "nixl-ep-v2-launch.json").read_text())
    assert spec["nnodes"] == nnodes
    assert "/public/data:/data" in " ".join(spec["srun"])
    assert spec["timeout"] == 600
    assert (epv2_run.output_path / PLAN_FILE).is_file()
    script = (epv2_run.output_path / "nixl-ep-v2-node.sh").read_text()
    assert 'CUDA_VISIBLE_DEVICES="$1"' in script
    assert "unset PYTHONOPTIMIZE" in script
    assert "--benchmark" in spec["command"]
    assert "--kineto" not in spec["command"]
    assert "--tcp-server" not in spec["command"]
    assert "--save-output" in spec["command"]
    assert "--max-scaleout-ranks" in spec["command"]
    assert "--max-scaleup-ranks" in spec["command"]
