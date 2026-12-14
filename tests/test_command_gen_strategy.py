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

from pathlib import Path
from typing import Any, cast

import pytest
import toml

from cloudai.core import CommandGenStrategy, GitRepo, Registry, TestRun, load_test_run
from cloudai.models.workload import CmdArgs, TestDefinition
from cloudai.systems.slurm.slurm_system import SlurmSystem
from cloudai.workloads.dynamo_mocker import DynamoMockerTestDefinition


class MyCmdGen(CommandGenStrategy):
    def gen_exec_command(self) -> str:
        return "echo 'Hello, World!'"

    def store_test_run(self) -> None:
        pass


@pytest.fixture
def test_run() -> TestRun:
    return TestRun(
        test_definition=TestDefinition(
            name="n", description="d", test_template_name="tt", cmd_args=CmdArgs(), id="test_a", num_nodes=1
        ),
        nodes=["node1"],
    )


@pytest.mark.parametrize(
    "sys_env,tr_env,expected",
    [
        ({}, {}, {}),
        ({"VAR1": "V1"}, {}, {"VAR1": "V1"}),
        ({"VAR1": "V1"}, {"VAR2": "V2"}, {"VAR1": "V1", "VAR2": "V2"}),
        ({"VAR1": "V1"}, {"VAR1": "V2"}, {"VAR1": "V2"}),
    ],
)
def test_final_env_vars(
    slurm_system: SlurmSystem,
    test_run: TestRun,
    sys_env: dict[str, str],
    tr_env: dict[str, str | list[str]],
    expected: dict[str, str],
):
    slurm_system.global_env_vars = sys_env
    test_run.test.extra_env_vars = tr_env
    cmd_gen = MyCmdGen(slurm_system, test_run)

    assert cmd_gen.final_env_vars == expected


def test_final_env_vars_can_override(slurm_system: SlurmSystem, test_run: TestRun):
    slurm_system.global_env_vars = {}
    test_run.test.extra_env_vars = {}
    cmd_gen = MyCmdGen(slurm_system, test_run)
    cmd_gen.final_env_vars["VAR1"] = "V1"

    assert cmd_gen.final_env_vars == {"VAR1": "V1"}


@pytest.mark.parametrize(
    "template,system_fixture,args",
    [
        ("Sleep", "slurm_system", {}),
        ("Sleep", "k8s_system", {}),
        ("Sleep", "standalone_system", {}),
        ("Fio", "standalone_system", {"fio_binary": "fio", "args": {"name": "smoke"}}),
        (
            "Aiconfigurator",
            "standalone_system",
            {
                "model_name": "LLAMA3.1_70B",
                "system": "h200_sxm",
                "isl": 4000,
                "osl": 500,
                "agg": {"batch_size": 1, "ctx_tokens": 4000},
            },
        ),
        ("DynamoMocker", "standalone_system", {}),
    ],
)
def test_saved_paths_round_trip(
    template: str,
    system_fixture: str,
    args: dict[str, Any],
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    system = request.getfixturevalue(system_fixture)
    registry = Registry()
    definition = registry.test_definitions_map[template].model_validate(
        {
            "name": "paths",
            "description": "Path round trip",
            "test_template_name": template,
            "cmd_args": args,
        }
    )
    repo_path = tmp_path / "repo with spaces and 'quotes'"
    definition.git_repos = [
        GitRepo(url="https://github.com/NVIDIA/CloudAI.git", commit="main", installed_path=repo_path)
    ]
    if template == "DynamoMocker":
        cast(DynamoMockerTestDefinition, definition).python_environment.venv_path = tmp_path / "venv"
    tr = TestRun(test_definition=definition.model_copy(update={"id": "paths", "num_nodes": 1}), output_path=tmp_path)
    get_strategy = (
        registry.get_json_gen_strategy if system_fixture == "k8s_system" else registry.get_command_gen_strategy
    )
    strategy = get_strategy(type(system), type(definition))(system, tr)
    strategy.store_test_run()
    data = toml.load(tmp_path / strategy.TEST_RUN_DUMP_FILE_NAME)
    assert data["test_definition"]["git_repos"][0]["installed_path"] == str(repo_path)
    restored = load_test_run(tmp_path / strategy.TEST_RUN_DUMP_FILE_NAME)
    assert restored.test_definition.git_repos[0].installed_path == repo_path
