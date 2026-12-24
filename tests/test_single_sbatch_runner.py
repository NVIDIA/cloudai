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
import datetime
import logging
import re
from pathlib import Path
from typing import Generator, Optional, cast
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import toml

import cloudai.metrics
import cloudai.models.output
from cloudai.configurator import CloudAIGymEnv
from cloudai.configurator.env_params import EnvParams, EnvParamSpec
from cloudai.core import JobStatusResult, Registry, System, TestRun, TestScenario
from cloudai.systems.slurm import SingleSbatchRunner, SlurmJob, SlurmJobMetadata, SlurmSystem
from cloudai.systems.slurm.slurm_metadata import SlurmStepMetadata
from cloudai.telemetry import NvidiaSmiTelemetryConfig
from cloudai.workloads.nccl_test import NCCLCmdArgs, NCCLTestDefinition
from cloudai.workloads.nccl_test.slurm_command_gen_strategy import NcclTestSlurmCommandGenStrategy
from cloudai.workloads.sleep import SleepCmdArgs, SleepTestDefinition


class MyNCCL(NCCLTestDefinition):
    def constraint_check(self, tr: TestRun, system: Optional[System]) -> bool:
        return "CONSTRAINT" not in tr.test.extra_env_vars


@pytest.fixture
def nccl_tr(slurm_system: SlurmSystem) -> Generator[TestRun, None, None]:
    tr = TestRun(
        name="nccl_test",
        test=MyNCCL(
            name="nccl",
            description="desc",
            test_template_name="NcclTest",
            cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
        ),
        num_nodes=2,
        nodes=[],
        output_path=slurm_system.output_path / "nccl_test",
    )
    Registry().add_command_gen_strategy(SlurmSystem, MyNCCL, NcclTestSlurmCommandGenStrategy)
    yield tr
    del Registry().command_gen_strategies_map[(SlurmSystem, MyNCCL)]


@pytest.fixture
def sleep_tr(slurm_system: SlurmSystem) -> TestRun:
    tr = TestRun(
        name="sleep_test",
        test=SleepTestDefinition(name="sleep", description="desc", test_template_name="t", cmd_args=SleepCmdArgs()),
        num_nodes=1,
        nodes=[],
        output_path=slurm_system.output_path / "sleep_test",
    )
    tr.output_path.mkdir(parents=True, exist_ok=True)
    return tr


@pytest.mark.parametrize("gres_support", [True, False])
def test_sbatch_default(sleep_tr: TestRun, slurm_system: SlurmSystem, gres_support: bool) -> None:
    tc = TestScenario(name="tc", test_runs=[sleep_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)

    runner.system.supports_gpu_directives_cache = gres_support

    expected = [
        f"#SBATCH -N {sleep_tr.num_nodes}",
        f"#SBATCH --job-name={runner.job_name}",
        f"#SBATCH --output={runner.scenario_root.absolute() / 'common.out'}",
        f"#SBATCH --error={runner.scenario_root.absolute() / 'common.err'}",
        f"#SBATCH --partition={slurm_system.default_partition}",
    ]
    if gres_support:
        expected.extend(
            [
                f"#SBATCH --gpus-per-node={slurm_system.gpus_per_node}",
                f"#SBATCH --gres=gpu:{slurm_system.gpus_per_node}",
            ]
        )

    sbatch_lines = runner.get_sbatch_directives()
    assert sbatch_lines == expected


def test_sbatch_system_fields(sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
    sleep_tr.time_limit = "00:00:10"
    tc = TestScenario(name="tc", test_runs=[sleep_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)

    runner.system.account = "test_account"
    runner.system.distribution = "test_distribution"
    runner.system.supports_gpu_directives_cache = True
    runner.system.gpus_per_node = 2
    runner.system.ntasks_per_node = 4
    runner.system.extra_sbatch_args = ["--test-arg1", "--test-arg2"]
    sbatch_lines = runner.get_sbatch_directives()
    assert sbatch_lines == [
        f"#SBATCH -N {sleep_tr.num_nodes}",
        f"#SBATCH --job-name={runner.job_name}",
        f"#SBATCH --output={runner.scenario_root.absolute() / 'common.out'}",
        f"#SBATCH --error={runner.scenario_root.absolute() / 'common.err'}",
        f"#SBATCH --partition={slurm_system.default_partition}",
        f"#SBATCH --time={sleep_tr.time_limit}",
        f"#SBATCH --account={runner.system.account}",
        f"#SBATCH --distribution={runner.system.distribution}",
        f"#SBATCH --gpus-per-node={runner.system.gpus_per_node}",
        f"#SBATCH --gres=gpu:{runner.system.gpus_per_node}",
        f"#SBATCH --ntasks-per-node={runner.system.ntasks_per_node}",
        "#SBATCH --test-arg1",
        "#SBATCH --test-arg2",
    ]


class TestNodeSpec:
    def test_max_nodes(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        another_tr = copy.deepcopy(sleep_tr)
        another_tr.num_nodes = 3
        tc = TestScenario(name="tc", test_runs=[sleep_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        sbatch_lines = runner.get_sbatch_directives()
        assert sbatch_lines[0] == f"#SBATCH -N {another_tr.num_nodes}"

    def test_nodes_list_covers_max(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        another_tr = copy.deepcopy(sleep_tr)
        sleep_tr.nodes = []
        sleep_tr.num_nodes = 1
        another_tr.nodes = ["node-[030-035]"]
        tc = TestScenario(name="tc", test_runs=[sleep_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        sbatch_lines = runner.get_sbatch_directives()
        _, node_list = runner.system.get_nodes_by_spec(1, another_tr.nodes)
        assert sbatch_lines[0] == f"#SBATCH --nodelist={','.join(node_list)}"

    def test_nodes_list_does_not_cover_max(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        another_tr = copy.deepcopy(sleep_tr)
        sleep_tr.nodes = []
        sleep_tr.num_nodes = 1
        another_tr.nodes = ["node-[030-035]"]
        nnodes, _ = slurm_system.get_nodes_by_spec(1, another_tr.nodes)
        sleep_tr.num_nodes = nnodes + 1

        tc = TestScenario(name="tc", test_runs=[sleep_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        with pytest.raises(ValueError) as exc_info:
            runner.get_sbatch_directives()

        assert str(exc_info.value) == (
            f"Number of nodes in the nodes list ({nnodes}) does not cover the max number "
            f"of nodes ({sleep_tr.num_nodes})"
        )

    def test_mixed_spec(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        another_tr = copy.deepcopy(sleep_tr)
        sleep_tr.nodes = []
        sleep_tr.num_nodes = 1
        another_tr.nodes = ["node-[030-035]"]
        tc = TestScenario(name="tc", test_runs=[sleep_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        srun_cmd = runner.get_single_tr_block(sleep_tr)
        assert f"-N{sleep_tr.num_nodes}" in srun_cmd
        assert "--nodelist" not in srun_cmd

        srun_cmd = runner.get_single_tr_block(another_tr)
        assert f"-N{another_tr.num_nodes}" not in srun_cmd
        assert "--nodelist" in srun_cmd

    def test_extract_sbatch_nodes_spec_excludes_configured_nodes(
        self, sleep_tr: TestRun, slurm_system: SlurmSystem
    ) -> None:
        another_tr = copy.deepcopy(sleep_tr)
        sleep_tr.nodes = []
        sleep_tr.num_nodes = 1
        another_tr.nodes = ["node-[030-035]"]
        another_tr.exclude_nodes = ["node-030"]
        tc = TestScenario(name="tc", test_runs=[sleep_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        _, node_list = runner.extract_sbatch_nodes_spec()

        assert "node-030" not in node_list

    def test_single_tr_block_excludes_configured_nodes(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        sleep_tr.nodes = ["node-[030-035]"]
        sleep_tr.exclude_nodes = ["node-030"]
        tc = TestScenario(name="tc", test_runs=[sleep_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        srun_cmd = runner.get_single_tr_block(sleep_tr)

        assert "node-030" not in srun_cmd
        assert "--nodelist=" in srun_cmd


class TestTimeLimit:
    def test_simple(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        sleep_tr.time_limit = "00:00:10"
        tc = TestScenario(name="tc", test_runs=[sleep_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        assert runner.build_time_limit() == sleep_tr.time_limit

    def test_no_limits(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        another_tr = copy.deepcopy(sleep_tr)
        another_tr.time_limit = None
        sleep_tr.time_limit = None
        tc = TestScenario(name="tc", test_runs=[sleep_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        assert runner.build_time_limit() is None

    def test_mixed_limits(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        another_tr = copy.deepcopy(sleep_tr)
        another_tr.time_limit = None
        sleep_tr.time_limit = "00:00:10"
        tc = TestScenario(name="tc", test_runs=[sleep_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        with pytest.raises(ValueError) as exc_info:
            runner.build_time_limit()

        assert str(exc_info.value) == "All tests must have a time limit or none of them must have a time limit"

    def test_sum_limits(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        sleep_tr.time_limit = "00:00:10"
        another_tr = copy.deepcopy(sleep_tr)
        another_tr.time_limit = "1-00:10:20"
        tc = TestScenario(name="tc", test_runs=[sleep_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        assert runner.build_time_limit() == "1-00:10:30"


class TestAuxCommands:
    def test_bare_metal(self, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
        tc = TestScenario(name="tc", test_runs=[sleep_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        aux_cmds = runner.aux_commands()
        assert len(aux_cmds) == 2

        metadata_cmd = (
            f"srun --export=ALL --mpi=none -N{sleep_tr.num_nodes} --ntasks=1 --ntasks-per-node=1 "
            f"--output={runner.scenario_root}/metadata/node-%N.toml "
            f"--error={runner.scenario_root}/metadata/nodes.err "
            "bash "
            f"{runner.system.install_path}/slurm-metadata.sh"
        )
        assert aux_cmds[0] == metadata_cmd

        ranks_mapping_cmd = (
            f"srun --export=ALL --mpi=pmix -N{sleep_tr.num_nodes} --output={runner.scenario_root}/mapping-stdout.txt "
            f"--error={runner.scenario_root}/mapping-stderr.txt bash -c "
            r'"echo \$(date): \$(hostname):node \${SLURM_NODEID}:rank \${SLURM_PROCID}."'
        )
        assert aux_cmds[1] == ranks_mapping_cmd

    def test_container(self, nccl_tr: TestRun, slurm_system: SlurmSystem) -> None:
        tdef = cast(NCCLTestDefinition, nccl_tr.test)
        tc = TestScenario(name="tc", test_runs=[nccl_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        aux_cmds = runner.aux_commands()
        assert len(aux_cmds) == 2

        mounts = (
            f"--container-mounts={runner.system.output_path.absolute()}:/cloudai_run_results,"
            f"{runner.system.install_path.absolute()}:/cloudai_install,"
            f"{runner.system.output_path.absolute()}"
        )
        metadata_cmd = (
            f"srun --export=ALL --mpi=none -N{nccl_tr.num_nodes} --ntasks=2 --ntasks-per-node=1 "
            f"--output={runner.scenario_root}/metadata/node-%N.toml "
            f"--error={runner.scenario_root}/metadata/nodes.err "
            f"--container-image={tdef.docker_image.installed_path} {mounts} --no-container-mount-home "
            "bash /cloudai_install/slurm-metadata.sh runtime\n"
            f"srun --export=ALL --mpi=none -N{nccl_tr.num_nodes} --ntasks=2 --ntasks-per-node=1 "
            f"--output={runner.scenario_root}/metadata/node-%N.toml "
            f"--error={runner.scenario_root}/metadata/nodes.err --open-mode=append "
            f"bash {runner.system.install_path}/slurm-metadata.sh host"
        )
        assert aux_cmds[0] == metadata_cmd
        assert "--container-image" not in aux_cmds[0].splitlines()[1]

        ranks_mapping_cmd = (
            f"srun --export=ALL --mpi=pmix -N{nccl_tr.num_nodes} --container-image={tdef.docker_image.installed_path} "
            f"{mounts} --no-container-mount-home --output={runner.scenario_root}/mapping-stdout.txt "
            f"--error={runner.scenario_root}/mapping-stderr.txt bash -c "
            r'"echo \$(date): \$(hostname):node \${SLURM_NODEID}:rank \${SLURM_PROCID}."'
        )
        assert aux_cmds[1] == ranks_mapping_cmd

    def test_max_nodes_used_for_metadata(self, nccl_tr: TestRun, slurm_system: SlurmSystem) -> None:
        another_tr = copy.deepcopy(nccl_tr)
        another_tr.num_nodes = nccl_tr.nnodes + 1
        tc = TestScenario(name="tc", test_runs=[nccl_tr, another_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        aux_cmds = runner.aux_commands()

        metadata_cmd = aux_cmds[0]
        assert f"--ntasks={another_tr.nnodes}" in metadata_cmd

    def test_max_nodes_used_for_metadata_dse(self, nccl_tr: TestRun, slurm_system: SlurmSystem) -> None:
        nccl_tr.num_nodes = [1, 2]
        tc = TestScenario(name="tc", test_runs=[nccl_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )
        aux_cmds = runner.aux_commands()

        metadata_cmd = aux_cmds[0]
        assert f"--ntasks={max(nccl_tr.num_nodes)}" in metadata_cmd


def test_single_tr_block(sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
    tc = TestScenario(name="tc", test_runs=[sleep_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)

    runner.system.global_env_vars["GLOBAL_VAR"] = "global_value"
    sleep_tr.test.extra_env_vars["LOCAL_VAR"] = "local_value"
    block = runner.get_single_tr_block(sleep_tr)

    tdef = cast(SleepTestDefinition, sleep_tr.test)
    assert block == (
        f"srun -N1 "
        f"--output={sleep_tr.output_path.absolute()}/stdout.txt "
        f"--error={sleep_tr.output_path.absolute()}/stderr.txt "
        f'--export=ALL --mpi=pmix -N{sleep_tr.num_nodes} bash -c "source {sleep_tr.output_path.absolute()}/env_vars.sh;'
        f' sleep {tdef.cmd_args.seconds}"'
    )


@pytest.mark.parametrize(
    ("agent", "config", "message"),
    [
        ("bo_gp", {}, "supports only grid_search"),
        ("grid_search", {"max_consecutive_rejected_proposals": 2}, "unsupported for single-sbatch DSE"),
        ("grid_search", {"max_parallelism": 2}, "Single-sbatch DSE supports only max_parallelism = 1"),
    ],
)
def test_single_sbatch_rejects_adaptive_retry_settings(
    nccl_tr: TestRun, slurm_system: SlurmSystem, agent: str, config: dict, message: str
) -> None:
    nccl_tr.test.extra_env_vars["NCCL_VAR"] = ["v1", "v2"]
    nccl_tr.test.agent = agent
    nccl_tr.test.agent_config = config
    tc = TestScenario(name="tc", test_runs=[nccl_tr])

    with pytest.raises(ValueError, match=message):
        SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)


def test_unroll_dse(nccl_tr: TestRun, slurm_system: SlurmSystem) -> None:
    nccl_tr.test.extra_env_vars["NCCL_VAR"] = ["v1", "v2"]
    nccl_tr.test.agent_config = {"max_parallelism": 1}
    tc = TestScenario(name="tc", test_runs=[nccl_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)

    dse_runs = list(runner.unroll_dse(nccl_tr))

    assert len(dse_runs) == 2
    assert dse_runs[0].test.extra_env_vars["NCCL_VAR"] == "v1"
    assert dse_runs[1].test.extra_env_vars["NCCL_VAR"] == "v2"


def test_unroll_dse_constraint_check(nccl_tr: TestRun, slurm_system: SlurmSystem) -> None:
    nccl_tr.test.extra_env_vars["CONSTRAINT"] = "1"
    tc = TestScenario(name="tc", test_runs=[nccl_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)

    dse_runs = list(runner.unroll_dse(nccl_tr))
    assert len(dse_runs) == 0


class TestSbatch:
    def test_single_case(self, slurm_system: SlurmSystem, nccl_tr: TestRun) -> None:
        nccl_tr.test.extra_env_vars["NCCL_VAR"] = "nccl_value"
        tc = TestScenario(name="tc", test_runs=[nccl_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        sbatch = runner.gen_sbatch_content()
        output_paths = [
            p.replace(f"{runner.scenario_root.absolute()}", "SCENARIO_ROOT")
            for p in re.findall(r"--output=(\S+)", sbatch)
        ]
        assert len(output_paths) == 5
        assert output_paths[0] == "SCENARIO_ROOT/common.out"
        assert output_paths[1] == "SCENARIO_ROOT/metadata/node-%N.toml"
        assert output_paths[2] == "SCENARIO_ROOT/metadata/node-%N.toml"
        assert output_paths[3] == "SCENARIO_ROOT/mapping-stdout.txt"
        assert output_paths[4] == f"SCENARIO_ROOT/{nccl_tr.name}/0/stdout.txt"

    def test_with_two_cases(self, slurm_system: SlurmSystem, nccl_tr: TestRun, sleep_tr: TestRun) -> None:
        nccl_tr.test.extra_env_vars["NCCL_VAR"] = "nccl_value"
        sleep_tr.test.extra_env_vars["SLEEP_VAR"] = "sleep_value"
        tc = TestScenario(name="tc", test_runs=[nccl_tr, sleep_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        sbatch = runner.gen_sbatch_content()
        sbatch = sbatch.replace(str(runner.scenario_root.absolute()), "SCENARIO_ROOT").replace(
            str(runner.system.install_path.absolute()), "INSTALL_PATH"
        )

        ref = "\n".join(
            [
                "#!/bin/bash",
                *runner.get_sbatch_directives(),
                "",
                *runner.aux_commands(),
                "",
                runner.get_global_env_vars(),
                "",
                runner.get_single_tr_block(nccl_tr),
                "",
                runner.get_single_tr_block(sleep_tr),
                "",
            ]
        )
        ref = ref.replace(str(runner.scenario_root.absolute()), "SCENARIO_ROOT").replace(
            str(runner.system.install_path.absolute()), "INSTALL_PATH"
        )

        assert sbatch == ref

        output_paths = [
            p.replace(f"{runner.scenario_root.absolute()}", "SCENARIO_ROOT")
            for p in re.findall(r"--output=(\S+)", sbatch)
        ]
        assert len(output_paths) == 6
        assert output_paths[-2] != output_paths[-1]

    def test_dse(self, nccl_tr: TestRun, slurm_system: SlurmSystem) -> None:
        nccl_tr.test.extra_env_vars["NCCL_VAR"] = ["v1", "v2"]
        tc = TestScenario(name="tc", test_runs=[nccl_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        sbatch = runner.gen_sbatch_content()
        sbatch = sbatch.replace(str(runner.scenario_root.absolute()), "SCENARIO_ROOT").replace(
            str(runner.system.install_path.absolute()), "INSTALL_PATH"
        )

        dse_runs = list(runner.unroll_dse(nccl_tr))
        ref = "\n".join(
            [
                "#!/bin/bash",
                *runner.get_sbatch_directives(),
                "",
                *runner.aux_commands(),
                "",
                runner.get_global_env_vars(),
                "",
                runner.get_single_tr_block(dse_runs[0]),
                "",
                runner.get_single_tr_block(dse_runs[1]),
                "",
            ]
        )
        ref = ref.replace(str(runner.scenario_root.absolute()), "SCENARIO_ROOT").replace(
            str(runner.system.install_path.absolute()), "INSTALL_PATH"
        )

        assert sbatch == ref

        paths = set([str(tr.output_path.absolute()) for tr in dse_runs])
        assert len(paths) == len(dse_runs), "Output paths are not unique"

    def test_dse_and_non_dse(self, nccl_tr: TestRun, slurm_system: SlurmSystem) -> None:
        dse_nccl = copy.deepcopy(nccl_tr)
        dse_nccl.test.extra_env_vars["NCCL_VAR"] = ["v1", "v2"]

        tc = TestScenario(name="tc", test_runs=[dse_nccl, nccl_tr])
        runner = SingleSbatchRunner(
            mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path
        )

        runner.on_job_submit = Mock()
        sbatch = runner.gen_sbatch_content()
        sbatch = sbatch.replace(str(runner.scenario_root.absolute()), "SCENARIO_ROOT").replace(
            str(runner.system.install_path.absolute()), "INSTALL_PATH"
        )

        dse_runs = list(runner.unroll_dse(dse_nccl))
        ref = "\n".join(
            [
                "#!/bin/bash",
                *runner.get_sbatch_directives(),
                "",
                *runner.aux_commands(),
                "",
                runner.get_global_env_vars(),
                "",
                runner.get_single_tr_block(dse_runs[0]),
                "",
                runner.get_single_tr_block(dse_runs[1]),
                "",
                runner.get_single_tr_block(nccl_tr),
                "",
            ]
        )
        ref = ref.replace(str(runner.scenario_root.absolute()), "SCENARIO_ROOT").replace(
            str(runner.system.install_path.absolute()), "INSTALL_PATH"
        )
        assert sbatch == ref
        assert runner.on_job_submit.call_count == 3  # 2 dse runs + 1 non-dse run


def test_store_job_metadata(nccl_tr: TestRun, slurm_system: SlurmSystem) -> None:
    tc = TestScenario(name="tc", test_runs=[nccl_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)
    nccl_tr.output_path.mkdir(parents=True, exist_ok=True)
    runner.mode = "dry-run"

    runner.store_job_metadata(SlurmJob(nccl_tr, id=1))

    out_file = runner.scenario_root / "slurm-job.toml"
    assert out_file.exists()
    sjm = SlurmJobMetadata.model_validate(toml.load(out_file))
    assert sjm.job_id == 1
    assert sjm.is_single_sbatch is True
    assert sjm.srun_cmd == "n/a for single sbatch run"
    assert sjm.test_cmd == "n/a for single sbatch run"
    assert sjm.job_root == runner.scenario_root.absolute()

    assert sjm == SlurmJobMetadata.model_validate(toml.loads(toml.dumps(sjm.model_dump())))


def test_on_job_completion_cleans_all_effective_test_runs(
    dse_tr: TestRun, nccl_tr: TestRun, slurm_system: SlurmSystem
) -> None:
    tc = TestScenario(name="tc", test_runs=[dse_tr, nccl_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)
    runner.mode = "dry-run"
    runner.store_job_metadata = Mock()

    cleanup_calls: list[Path] = []

    def _cmd_gen(_, tr: TestRun):
        return Mock(cleanup_job_artifacts=Mock(side_effect=lambda: cleanup_calls.append(tr.output_path)))

    runner.get_cmd_gen_strategy = Mock(side_effect=_cmd_gen)

    expected_paths = [tr.output_path for tr in runner.all_trs]
    job = SlurmJob(nccl_tr, id=1)

    with patch.object(SlurmSystem, "complete_job"):
        runner.on_job_completion(job)

    assert cleanup_calls == expected_paths


def test_run_tracks_and_cancels_job_on_shutdown(sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
    tc = TestScenario(name="tc", test_runs=[sleep_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)
    job = SlurmJob(sleep_tr, id=123)
    runner._submit_test = Mock(return_value=job)
    runner.handle_dse = Mock()
    runner.on_job_completion = Mock()

    def shutdown_during_monitoring(monitored_job: SlurmJob) -> bool:
        assert monitored_job is job
        assert runner.jobs == [job]
        runner.shutdown()
        return False

    with (
        patch.object(SlurmSystem, "is_job_completed", side_effect=shutdown_during_monitoring),
        patch.object(SlurmSystem, "kill") as kill,
    ):
        runner.run()

    kill.assert_called_once_with(job)
    assert runner.jobs == []


def test_run_cancels_job_when_shutdown_occurs_during_submission(sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
    tc = TestScenario(name="tc", test_runs=[sleep_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)
    job = SlurmJob(sleep_tr, id=123)
    runner.handle_dse = Mock()
    runner.on_job_completion = Mock()

    def submit_after_shutdown(_: TestRun) -> SlurmJob:
        runner.shutdown()
        return job

    runner._submit_test = Mock(side_effect=submit_after_shutdown)

    with patch.object(SlurmSystem, "kill") as kill:
        runner.run()

    kill.assert_called_once_with(job)
    assert runner.jobs == []


@pytest.mark.parametrize("enable", [True, False])
def test_run_warns_once_that_telemetry_is_not_collected(
    sleep_tr: TestRun, slurm_system: SlurmSystem, caplog: pytest.LogCaptureFixture, enable: bool
) -> None:
    second_tr = copy.deepcopy(sleep_tr)
    second_tr.name = "second"
    for tr in (sleep_tr, second_tr):
        tr.telemetry = {"nvidia_smi": NvidiaSmiTelemetryConfig(enable=enable, counters=["power.draw"])}
    tc = TestScenario(name="tc", test_runs=[sleep_tr, second_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)
    runner.handle_dse = Mock()
    runner.on_job_completion = Mock()

    def submit_then_shut_down(_: TestRun) -> SlurmJob:
        runner.shutdown()
        return SlurmJob(sleep_tr, id=123)

    runner._submit_test = Mock(side_effect=submit_then_shut_down)

    with patch.object(SlurmSystem, "kill"), caplog.at_level(logging.WARNING):
        runner.run()

    message = "Skipping telemetry (nvidia_smi) in single-sbatch mode"
    assert caplog.text.count(message) == (1 if enable else 0)


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled", "unknown"])
def test_run_removes_completed_job_from_tracking(sleep_tr: TestRun, slurm_system: SlurmSystem, status: str) -> None:
    second_tr = copy.deepcopy(sleep_tr)
    second_tr.name = "second"
    tc = TestScenario(name="tc", test_runs=[sleep_tr, second_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)
    runs = list(runner.all_trs)
    job = SlurmJob(sleep_tr, id=123)
    runner._submit_test = Mock(return_value=job)
    runner.handle_dse = Mock()
    runner.on_job_completion = Mock(side_effect=runner.store_job_metadata)
    allocation = SlurmStepMetadata(
        job_id=123,
        step_id="",
        name="allocation",
        state="CANCELLED",
        exit_code="1:0",
        start_time="2026-01-02T03:04:00Z",
        end_time="2026-01-02T03:04:30Z",
        elapsed_time_sec=30,
        submit_line="sbatch run.sh",
    )
    steps = [allocation]
    for tr, step, start, end in [(sleep_tr, "3", 1, 4), (second_tr, "4", 5, 9), (second_tr, "5", 7, 12)]:
        if tr is second_tr and status == "unknown":
            continue
        steps.append(
            allocation.model_copy(
                update={
                    "step_id": step,
                    "submit_line": f"srun --output={tr.output_path.absolute()}/stdout.txt bash run.sh",
                    "state": "CANCELLED" if tr is second_tr and status == "cancelled" else "FAILED",
                    "start_time": f"2026-01-02T03:04:{start:02}Z",
                    "end_time": f"2026-01-02T03:04:{end:02}Z",
                    "elapsed_time_sec": end - start,
                }
            )
        )
    with (
        patch.object(SlurmSystem, "is_job_completed", return_value=True),
        patch.object(SlurmSystem, "get_job_status", return_value=steps),
        patch.object(SlurmSystem, "kill") as kill,
        patch.object(
            SleepTestDefinition,
            "was_run_successful",
            side_effect=lambda tr: JobStatusResult(
                is_successful=tr.name == sleep_tr.name or status == "completed",
            ),
        ),
        patch.object(
            SleepTestDefinition,
            "metric_observations",
            side_effect=lambda system, tr: [
                cloudai.metrics.MetricObservation(cloudai.metrics.BANDWIDTH, 5 if tr.name == sleep_tr.name else 10, {}),
            ],
        ),
    ):
        runner.run()
        assert [run.duration for test in runner.experiment_output.experiment.tests for run in test.runs] == [
            3,
            None if status == "unknown" else 7,
        ]
        runner.finish_output(successful=True)

    kill.assert_not_called()
    assert runner.jobs == []
    stored = cloudai.models.output.Experiment.model_validate_json(
        (runner.scenario_root / "experiment.json").read_text()
    )
    assert stored.status == status
    start = datetime.datetime(2026, 1, 2, 3, 4, tzinfo=datetime.timezone.utc)
    expected = []
    for index, tr in enumerate(runs):
        run_status = "completed" if index == 0 else status
        metrics = [{"name": "Bandwidth", "value": 5 * (index + 1), "unit": "GB/s", "dimensions": []}]
        if run_status != "completed":
            metrics = []
        expected.append(
            {
                "id": tr.name,
                "name": "sleep",
                "description": "desc",
                "status": run_status,
                "path": str(runner.scenario_root / tr.name),
                "metrics": metrics,
                "dse": None,
                "runs": [
                    {
                        "path": str(tr.output_path.absolute()),
                        "jobid": "123",
                        "error_message": "",
                        "status": run_status,
                        "metrics": metrics,
                        "start": start + datetime.timedelta(seconds=1 if index == 0 else 5)
                        if run_status != "unknown"
                        else None,
                        "finish": start + datetime.timedelta(seconds=4 if index == 0 else 12)
                        if run_status != "unknown"
                        else None,
                        "duration": (3 if index == 0 else 7) if run_status != "unknown" else None,
                        "iteration": 0,
                        "step": 0,
                    }
                ],
            }
        )
    assert [test.model_dump() for test in stored.tests] == expected


def test_pre_test(nccl_tr: TestRun, sleep_tr: TestRun, slurm_system: SlurmSystem) -> None:
    nccl_tr.pre_test = TestScenario(name="pre_test", test_runs=[sleep_tr])
    tc = TestScenario(name="tc", test_runs=[nccl_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)

    pre_tests = runner.add_pre_tests(nccl_tr.pre_test, nccl_tr)
    tdef = cast(SleepTestDefinition, sleep_tr.test)

    assert pre_tests == "\n".join(
        [
            f"srun --output={sleep_tr.output_path.absolute()}/stdout.txt "
            f"--error={sleep_tr.output_path.absolute()}/stderr.txt "
            f"--export=ALL --mpi=pmix -N{sleep_tr.num_nodes} bash -c "
            f'"source {sleep_tr.output_path.absolute()}/env_vars.sh; sleep {tdef.cmd_args.seconds}"',
            "SUCCESS_0=$()",
            "PRE_TEST_SUCCESS=$( [ $SUCCESS_0 -eq 1 ] && echo 1 || echo 0 )",
            "if [ $PRE_TEST_SUCCESS -ne 1 ]; then",
            "    exit 1",
            "fi",
            "",
        ]
    )


@pytest.mark.parametrize("failed_step", [None, 2])
def test_trajectory_saved(dse_tr: TestRun, slurm_system: SlurmSystem, failed_step: int | None) -> None:
    tc = TestScenario(name="tc", test_runs=[dse_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)
    dse_tr.output_path = slurm_system.output_path / dse_tr.name
    dse_tr.output_path.mkdir(parents=True, exist_ok=True)

    trajectory_path = runner.scenario_root / dse_tr.name / f"{dse_tr.current_iteration}" / "trajectory.csv"
    trajectory_path.unlink(missing_ok=True)
    dse_tr.test.agent_reward_function = "identity"
    for tr in runner.all_trs:
        runner.experiment_output.update_run(
            dse_tr.name,
            cloudai.models.output.Run(
                path=str(tr.output_path),
                jobid="123",
                iteration=0,
                step=tr.step,
                status="failed" if tr.step == failed_step else "completed",
                metrics=[cloudai.models.output.Metric(name="Bandwidth", value=tr.step * 12.5, unit="GB/s")],
            ),
        )
    with patch.object(
        CloudAIGymEnv,
        "get_observation",
        side_effect=[{metric: float(step) for metric in dse_tr.test.agent_metrics} for step in (1, 2)],
    ):
        runner.handle_dse()
    stored = cloudai.models.output.Experiment.model_validate_json(
        (runner.scenario_root / "experiment.json").read_text()
    )
    test = stored.tests[0]
    best_step = 1 if failed_step else 2
    assert test.dse is not None
    assert test.dse.model_dump() == {
        "space": {"extra_env_vars.VAR1": ["value1", "value2"]},
        "best_step": best_step,
        "best_config": {"extra_env_vars.VAR1": f"value{best_step}"},
    }
    assert [metric.model_dump() for metric in test.metrics] == [
        {"name": "Bandwidth", "value": best_step * 12.5, "unit": "GB/s", "dimensions": []},
    ]
    assert len(test.runs) == 2

    assert trajectory_path.exists()
    df = pd.read_csv(trajectory_path)
    assert df.shape[0] == len(dse_tr.all_combinations)
    assert df["step"].tolist() == list(range(1, len(dse_tr.all_combinations) + 1))


def test_dse_env_params_are_applied_to_runs_and_trajectory(dse_tr: TestRun, slurm_system: SlurmSystem) -> None:
    dse_tr.test.cmd_args.nthreads = [1, 2]
    dse_tr.test.env_params = {"nthreads": EnvParamSpec()}
    dse_tr.test.agent_config = {"random_seed": 42}
    tc = TestScenario(name="tc", test_runs=[dse_tr])
    runner = SingleSbatchRunner(mode="run", system=slurm_system, test_scenario=tc, output_path=slurm_system.output_path)
    trajectory_path = runner.scenario_root / dse_tr.name / f"{dse_tr.current_iteration}" / "trajectory.csv"
    metadata_path = trajectory_path.with_name("metadata.csv")
    trajectory_path.unlink(missing_ok=True)
    metadata_path.unlink(missing_ok=True)

    params = EnvParams.from_test(dse_tr.test)
    assert params is not None
    expected_samples = [params.sample(step) for step in range(1, len(dse_tr.all_combinations) + 1)]

    unrolled = list(runner.unroll_dse(dse_tr))
    assert [tr.test.cmd_args.nthreads for tr in unrolled] == [sample["nthreads"] for sample in expected_samples]

    runner.handle_dse()

    trajectory = pd.read_csv(trajectory_path)
    metadata = pd.read_csv(metadata_path)
    assert trajectory["step"].tolist() == metadata["step"].tolist()
    assert metadata["env_params.nthreads"].tolist() == [sample["nthreads"] for sample in expected_samples]
