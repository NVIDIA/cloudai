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

from cloudai.workloads.nixl_ep_v2 import NixlEPV2CmdArgs
from cloudai.workloads.nixl_ep_v2.nixl_ep_v2 import EXIT_CODE_FILE, RESULTS_FILE


def test_correctness_only_and_teardown_exit(epv2_run, write_epv2):
    write_epv2()
    assert epv2_run.test.was_run_successful(epv2_run).is_successful
    write_epv2(exit_code="1")
    assert not epv2_run.test.was_run_successful(epv2_run).is_successful
    write_epv2(exit_code="124")
    assert not epv2_run.test.was_run_successful(epv2_run).is_successful
    (epv2_run.output_path / EXIT_CODE_FILE).unlink()
    assert not epv2_run.test.was_run_successful(epv2_run).is_successful


@pytest.mark.parametrize("text", ["", "{", "{}", '{"schema_version":2}'])
def test_bad_results_fail(epv2_run, write_epv2, text):
    write_epv2()
    (epv2_run.output_path / RESULTS_FILE).write_text(text)
    assert not epv2_run.test.was_run_successful(epv2_run).is_successful


@pytest.mark.parametrize("plan", ["[]", "[[-1,0]]", "[[0,0]]", "[[0,true]]"])
def test_invalid_plans(plan):
    with pytest.raises(ValueError):
        NixlEPV2CmdArgs(docker_image_url="image", plan=plan)


def test_plan_sweep_and_installables(epv2_run):
    tdef = epv2_run.test
    tdef.cmd_args.plan = ["[[0,1]]", "[[0,1],[2,3]]"]
    assert tdef.is_dse_job
    assert tdef.installables == [tdef.docker_image]


def test_missing_or_incomplete_launch_manifest_fails(epv2_run, write_epv2):
    write_epv2()
    path = epv2_run.output_path / "nixl-ep-v2-launches.json"
    path.write_text("[]")
    assert not epv2_run.test.was_run_successful(epv2_run).is_successful
    path.unlink()
    assert not epv2_run.test.was_run_successful(epv2_run).is_successful
