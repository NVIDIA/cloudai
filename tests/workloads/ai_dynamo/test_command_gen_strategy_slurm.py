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
import json
import shlex
from datetime import date
from pathlib import Path
from typing import cast

import pytest
import toml
import yaml

from cloudai._core.test_scenario import TestRun, TestScenario
from cloudai.core import GitRepo
from cloudai.systems.slurm import SingleSbatchRunner, SlurmSystem
from cloudai.workloads.ai_dynamo import (
    HICACHE_CONFIG_FILE_NAME,
    LMCACHE_CONFIG_BACKUP_FILE_NAME,
    LMCACHE_CONFIG_FILE_NAME,
    AIDynamoArgs,
    AIDynamoCmdArgs,
    AIDynamoSlurmCommandGenStrategy,
    AIDynamoTestDefinition,
    AIPerf,
    AIPerfAccuracy,
    AIPerfPhase,
    GenAIPerf,
    LMCacheController,
    WorkerBaseArgs,
    WorkerConfig,
)


def test_worker_config_allows_omitting_launch_fields_when_num_nodes_is_zero() -> None:
    worker = WorkerConfig.model_validate({"num-nodes": 0})

    assert worker.num_nodes == 0
    assert worker.cmd is None
    assert worker.worker_initialized_regex is None


def test_worker_config_skips_topology_validation_when_num_nodes_is_zero() -> None:
    worker = WorkerConfig.model_validate(
        {
            "num-nodes": 0,
            "nodes-per-worker": 2,
            "multiple-workers-per-node": True,
        }
    )

    assert worker.num_nodes == 0
    assert worker.nodes_per_worker == 2


@pytest.mark.parametrize("num_nodes", [1, [0, 1]])
def test_worker_config_requires_launch_fields_when_any_num_nodes_is_nonzero(num_nodes: int | list[int]) -> None:
    with pytest.raises(ValueError, match="cmd, worker-initialized-regex must be set when num-nodes is non-zero"):
        WorkerConfig.model_validate({"num-nodes": num_nodes})


def test_ai_dynamo_args_accepts_disabled_prefill_worker_without_launch_fields() -> None:
    args = AIDynamoArgs.model_validate({"prefill_worker": {"num-nodes": 0}})

    assert args.prefill_worker.num_nodes == 0
    assert args.prefill_worker.cmd is None
    assert args.prefill_worker.worker_initialized_regex is None
    assert args.decode_worker.cmd == "python3 -m dynamo.vllm"


@pytest.fixture
def cmd_args() -> AIDynamoCmdArgs:
    return AIDynamoCmdArgs(
        docker_image_url="url",
        dynamo=AIDynamoArgs(
            model="model",
            workspace_path="/workspace",
            prefill_worker=WorkerConfig(
                cmd="python3 -m dynamo.vllm",
                worker_initialized_regex="VllmWorker.*has.been.initialized",
                **{
                    "num-nodes": 1,
                    "args": WorkerBaseArgs(
                        **{
                            "gpu-memory-utilization": 0.95,
                            "tensor-parallel-size": 8,
                        }
                    ),
                },
            ),
            decode_worker=WorkerConfig(
                cmd="python3 -m dynamo.vllm",
                worker_initialized_regex="VllmWorker.*has.been.initialized",
                **{
                    "num-nodes": 1,
                    "args": WorkerBaseArgs(
                        **{
                            "gpu-memory-utilization": 0.95,
                            "tensor-parallel-size": 8,
                        }
                    ),
                },
            ),
        ),
        genai_perf=GenAIPerf(
            **{
                "endpoint-type": "chat",
                "streaming": True,
                "warmup-request-count": 10,
                "random-seed": 42,
                "synthetic-input-tokens-mean": 128,
                "synthetic-input-tokens-stddev": 32,
                "output-tokens-mean": 256,
                "output-tokens-stddev": 64,
                "extra-inputs": None,
                "concurrency": 2,
                "request-count": 10,
            }
        ),
    )


@pytest.fixture
def test_run(tmp_path: Path, cmd_args: AIDynamoCmdArgs) -> TestRun:
    dynamo_repo_path = tmp_path / "dynamo_repo"
    dynamo_repo_path.mkdir()

    tdef = AIDynamoTestDefinition(
        name="test",
        description="desc",
        test_template_name="template",
        cmd_args=cmd_args,
    )
    tdef.repo.installed_path = dynamo_repo_path

    return TestRun(name="run", test=tdef, nodes=["n0", "n1"], num_nodes=2, output_path=tmp_path)


@pytest.fixture
def strategy(slurm_system: SlurmSystem, test_run: TestRun) -> AIDynamoSlurmCommandGenStrategy:
    return AIDynamoSlurmCommandGenStrategy(slurm_system, test_run)


def test_mp_server_command(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = strategy.td
    adapter = {"type": "nixl_native", "backend_params": {"label": "two words"}}
    config = td.cmd_args.model_dump()
    td.cmd_args = AIDynamoCmdArgs.model_validate(
        {**config, "lmcache_mp": {"l2_adapters": [adapter, {"type": "fs"}], "server_args": ["--l1-size-gb", "4"]}}
    )
    args = strategy._gen_script_args(td)
    assert "--mp-port 5555" in args
    assert not any(arg.startswith(("--mp-coordinator-port", "--mp-p2p-port")) for arg in args)
    command = json.loads((strategy.test_run.output_path / "lmcache-mp-server.json").read_text())
    assert command[:4] == ["lmcache", "server", "--l1-size-gb", "4"]
    assert command[command.index("--http-host") + 1] == "127.0.0.1"
    assert [command[index + 1] for index, flag in enumerate(command) if flag == "--l2-adapter"] == [
        adapter,
        {"type": "fs"},
    ]
    assert "LMCACHE_CONFIG_FILE" not in strategy.final_env_vars
    config_path = strategy.final_env_vars["LMCACHE_MP_CONFIG_FILE"]
    assert isinstance(config_path, str)
    assert config_path.endswith("/lmcache-mp-server.json")
    run = strategy.test_run
    assert not run.is_dse_job
    assert not run.param_space
    td.cmd_args.dynamo.decode_worker.args.tensor_parallel_size = [2, 4]
    assert run.is_dse_job
    assert len(run.all_combinations) == 2
    for combination in run.all_combinations:
        unrolled = cast(AIDynamoTestDefinition, run.apply_params_set(combination).test)
        assert unrolled.cmd_args.lmcache_mp == td.cmd_args.lmcache_mp
    with pytest.raises(ValueError, match="without legacy"):
        AIDynamoCmdArgs.model_validate({**config, "lmcache": {}, "lmcache_mp": {}})


def test_mp_worker_connector_wiring(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = strategy.td
    td.cmd_args = AIDynamoCmdArgs.model_validate({**td.cmd_args.model_dump(), "lmcache_mp": {"port": 17555}})

    def rendered(role: str) -> dict:
        flag = f"--{role}-args-kv-transfer-config "
        (arg,) = [arg for arg in strategy._gen_script_args(td) if arg.startswith(flag)]
        return json.loads(shlex.split(arg)[1])

    default = {"kv_connector": "LMCacheMPConnector", "kv_role": "kv_both"}
    assert rendered("decode") == {**default, "kv_connector_extra_config": {"lmcache.mp.port": 17555}}
    handoff = {"kv_connector": "NixlConnector", "kv_role": "kv_both"}
    children = [handoff, {**default, "kv_connector_extra_config": {"lmcache.mp.use_vmm_api": False}}]
    config = {"kv_connector": "MultiConnector", "kv_connector_extra_config": {"connectors": children}}
    td.cmd_args.dynamo.prefill_worker.args = WorkerBaseArgs.model_validate({"kv-transfer-config": json.dumps(config)})
    td.cmd_args.dynamo.decode_worker.args = WorkerBaseArgs.model_validate({"kv-transfer-config": json.dumps(handoff)})
    assert rendered("decode") == handoff
    children[1]["kv_connector_extra_config"]["lmcache.mp.port"] = 17555
    assert rendered("prefill") == config
    for endpoint in ({"lmcache.mp.port": 1234}, {"lmcache.mp.server_urls": ["tcp://localhost:1234"]}):
        custom = {**default, "kv_connector_extra_config": endpoint}
        td.cmd_args.dynamo.decode_worker.args = WorkerBaseArgs.model_validate(
            {"kv-transfer-config": json.dumps(custom)}
        )
        assert rendered("decode") == custom


def test_mp_auto_metrics_exposes_only_http(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    config = strategy.td.cmd_args.model_dump()
    strategy.td.cmd_args = AIDynamoCmdArgs.model_validate(
        {**config, "lmcache_mp": {}, "aiperf_phases": [{"name": "metrics", "args": {"server-metrics": "auto"}}]}
    )
    strategy._gen_script_args(strategy.td)
    command = json.loads((strategy.test_run.output_path / "lmcache-mp-server.json").read_text())
    assert command[command.index("--http-host") + 1] == "0.0.0.0"
    assert command[command.index("--host") + 1] == "127.0.0.1"


def test_mp_p2p_configuration(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    config = strategy.td.cmd_args.model_dump()
    strategy.td.cmd_args = AIDynamoCmdArgs.model_validate(
        {**config, "lmcache_mp": {"p2p": True, "coordinator_port": 9100, "p2p_port": 9101}}
    )
    args = strategy._gen_script_args(strategy.td)
    assert "--mp-coordinator-port 9100" in args
    assert "--mp-p2p-port 9101" in args
    command = json.loads((strategy.test_run.output_path / "lmcache-mp-server.json").read_text())
    assert command[command.index("--http-host") + 1] == "0.0.0.0"
    with pytest.raises(ValueError, match="ports must differ"):
        AIDynamoCmdArgs.model_validate({**config, "lmcache_mp": {"p2p": True, "p2p_port": 9300}})


def test_legacy_vllm_prefill_selector_is_not_combined_with_disaggregation_mode(
    strategy: AIDynamoSlurmCommandGenStrategy,
) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.dynamo.prefill_worker.cmd = "python3 -m dynamo.vllm --is-prefill-worker"

    args = strategy._gen_script_args(td)

    assert not any(arg.startswith("--mp-") for arg in args)
    assert '--prefill-cmd "python3 -m dynamo.vllm --is-prefill-worker"' in args
    assert not any(arg.startswith("--prefill-args-disaggregation-mode ") for arg in args)
    assert '--decode-args-disaggregation-mode "decode"' in args


def test_gen_script_args_omits_launch_fields_for_disabled_prefill_worker(
    strategy: AIDynamoSlurmCommandGenStrategy,
) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.dynamo.prefill_worker = WorkerConfig(num_nodes=0, nodes_per_worker=2)

    args = strategy._gen_script_args(td)

    assert '--prefill-num-nodes "0"' in args
    assert '--prefill-nodes-per-worker "2"' in args
    assert not any(arg.startswith("--prefill-cmd ") for arg in args)
    assert not any(arg.startswith("--prefill-worker-initialized-regex ") for arg in args)
    assert '--decode-args-disaggregation-mode "agg"' in args


def test_sglang_aggregate_mode_uses_backend_default(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.dynamo.backend = "sglang"
    td.cmd_args.dynamo.prefill_worker = WorkerConfig(num_nodes=0)

    args = strategy._gen_script_args(td)

    assert not any(arg.startswith("--decode-args-disaggregation-mode ") for arg in args)


def test_explicit_sglang_aggregate_mode_is_preserved(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.dynamo.backend = "sglang"
    td.cmd_args.dynamo.prefill_worker = WorkerConfig(num_nodes=0)
    td.cmd_args.dynamo.decode_worker.args = WorkerBaseArgs.model_validate({"disaggregation-mode": "null"})

    args = strategy._gen_script_args(td)

    assert '--decode-args-disaggregation-mode "null"' in args
    assert '--decode-args-disaggregation-mode "agg"' not in args


def test_sglang_dsr1_deepep_configs_are_forwarded(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.dynamo.backend = "sglang_dsr1"
    td.cmd_args.dynamo.prefill_worker.args = WorkerBaseArgs.model_validate(
        {"deepep-config": "/configs/prefill-deepep.json"}
    )
    td.cmd_args.dynamo.decode_worker.args = WorkerBaseArgs.model_validate(
        {"deepep-config": "/configs/decode-deepep.json"}
    )

    args = strategy._gen_script_args(td)

    assert '--prefill-args-deepep-config "/configs/prefill-deepep.json"' in args
    assert '--decode-args-deepep-config "/configs/decode-deepep.json"' in args


def test_container_mounts(strategy: AIDynamoSlurmCommandGenStrategy, test_run: TestRun) -> None:
    mounts = strategy._container_mounts()

    td = test_run.test
    expected = [
        f"{strategy.system.hf_home_path.absolute()}:{strategy.CONTAINER_MOUNT_HF_HOME}",
    ]
    if td.cmd_args.storage_cache_dir:
        expected.append(f"{td.cmd_args.storage_cache_dir}:{td.cmd_args.storage_cache_dir}")
    assert mounts == expected


@pytest.mark.parametrize("provided_value", [None, ""])
def test_final_env_vars_defaults_empty_dynamo_nodelist(
    strategy: AIDynamoSlurmCommandGenStrategy,
    provided_value: str | None,
) -> None:
    if provided_value is not None:
        strategy.test_run.test.extra_env_vars["DYNAMO_NODELIST"] = provided_value

    assert strategy.final_env_vars["DYNAMO_NODELIST"] == (
        "$(scontrol show hostname $SLURM_JOB_NODELIST | tr -s '\\n' ',' | sed 's/,$//')"
    )


def test_final_env_vars_preserves_user_dynamo_nodelist(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    strategy.test_run.test.extra_env_vars["DYNAMO_NODELIST"] = "node-0,node-1"

    assert strategy.final_env_vars["DYNAMO_NODELIST"] == "node-0,node-1"


def test_installables_include_top_level_git_repos(cmd_args: AIDynamoCmdArgs) -> None:
    repo = GitRepo(url="https://github.com/example/custom-tools.git", commit="main")
    tdef = AIDynamoTestDefinition(
        name="test",
        description="desc",
        test_template_name="template",
        cmd_args=cmd_args,
        git_repos=[repo],
    )

    assert repo in tdef.installables


def test_repo_uses_configured_dynamo_version(cmd_args: AIDynamoCmdArgs) -> None:
    cmd_args.dynamo_version = "release-branch"
    tdef = AIDynamoTestDefinition(
        name="test",
        description="desc",
        test_template_name="template",
        cmd_args=cmd_args,
    )

    assert tdef.repo.commit == "release-branch"


def test_startup_cmd_image_is_installable(cmd_args: AIDynamoCmdArgs) -> None:
    cmd_args.startup_cmd = "/mnt/discover.sh"
    cmd_args.startup_cmd_docker_image = "nvcr.io/test/discovery:latest"
    tdef = AIDynamoTestDefinition(
        name="test",
        description="desc",
        test_template_name="template",
        cmd_args=cmd_args,
    )

    assert tdef.startup_cmd_docker_image in tdef.installables


def test_gen_startup_srun_command_runs_once_per_node(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.startup_cmd = "/mnt/discover.sh"
    td.cmd_args.startup_cmd_docker_image = "nvcr.io/test/discovery:latest"

    command = strategy._gen_startup_srun_command()

    assert command is not None
    assert "--container-image=nvcr.io/test/discovery:latest" in command
    assert "--nodes=2" in command
    assert "--nodelist=n0,n1" in command
    assert "--ntasks=2" in command
    assert "--ntasks-per-node=1" in command
    assert "startup-node-%n-stdout.txt" in command
    assert "CLOUDAI_RUNTIME_FILE=" in command
    assert "${SLURMD_NODENAME:-$(hostname)}.json" in command
    assert "/mnt/discover.sh" in command
    assert command.endswith("|| exit 1")


def test_gen_startup_srun_command_runs_on_bare_metal_by_default(
    strategy: AIDynamoSlurmCommandGenStrategy,
) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.startup_cmd = "/host/discover.sh"

    command = strategy._gen_startup_srun_command()

    assert command is not None
    assert "--container-image=" not in command
    assert "--container-mounts=" not in command
    assert f"{strategy.test_run.output_path.absolute()}/runtime/" in command
    assert "/cloudai_run_results/runtime/" not in command


@pytest.mark.parametrize("mp_first", [False, True])
def test_single_sbatch_scopes_mp_config(slurm_system: SlurmSystem, test_run: TestRun, mp_first: bool) -> None:
    mp_run = copy.deepcopy(test_run)
    mp_run.name = "mp"
    td = cast(AIDynamoTestDefinition, mp_run.test)
    td.cmd_args = AIDynamoCmdArgs.model_validate({**td.cmd_args.model_dump(), "lmcache_mp": {}})
    runs = [mp_run, test_run] if mp_first else [test_run, mp_run]
    runner = SingleSbatchRunner(
        "dry-run", slurm_system, TestScenario(name="mixed", test_runs=runs), slurm_system.output_path
    )
    script = runner.gen_sbatch_content()
    before, first, second = script.split("\n(\n")
    export = "export LMCACHE_MP_CONFIG_FILE="
    assert export not in before
    assert (export in first) == mp_first
    assert (export in second) != mp_first
    assert first.rstrip().endswith(")")
    assert second.rstrip().endswith(")")


def test_single_sbatch_includes_startup_srun_in_test_block(slurm_system: SlurmSystem, test_run: TestRun) -> None:
    td = cast(AIDynamoTestDefinition, test_run.test)
    td.cmd_args.startup_cmd = "/mnt/discover.sh"
    scenario = TestScenario(name="scenario", test_runs=[test_run])
    runner = SingleSbatchRunner(
        mode="run",
        system=slurm_system,
        test_scenario=scenario,
        output_path=slurm_system.output_path,
    )

    test_block = runner.get_single_tr_block(test_run)

    assert "/mnt/discover.sh" in test_block
    assert test_block.count("srun ") == 2
    assert test_block.count(f"--output={test_run.output_path.absolute()}/stdout.txt") == 2


@pytest.mark.parametrize(
    "module, config, expected",
    [
        ("graphs.agg:Frontend", "cfg.yaml", "dynamo serve graphs.agg:Frontend -f cfg.yaml"),
        (
            "components.worker:VllmPrefillWorker",
            "prefill.yaml",
            "dynamo serve components.worker:VllmPrefillWorker -f prefill.yaml",
        ),
        (
            "components.worker:VllmDecodeWorker",
            "decode.yaml",
            "dynamo serve components.worker:VllmDecodeWorker -f decode.yaml",
        ),
    ],
)
def test_dynamo_cmd(
    strategy: AIDynamoSlurmCommandGenStrategy,
    module: str,
    config: str,
    expected: str,
) -> None:
    result = strategy.gen_dynamo_cmd(module, Path(config))
    assert result.strip() == expected


def test_gen_script_args_contains_split_aiperf_accuracy_args(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.workloads = "aiperf.sh"
    setup_cmd = "python -m pip install --break-system-packages --upgrade aiperf==0.8.0"
    cli = (
        "--model {model} "
        "--url {url} "
        "--endpoint-type chat "
        "--streaming "
        "--artifact-dir {artifact_dir} "
        "--no-server-metrics "
        "--accuracy-benchmark mmlu "
        "--accuracy-n-shots 5 "
        "--accuracy-tasks abstract_algebra "
        "--concurrency 10 "
        '--extra-inputs \'{"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}\' '
        "--num-requests 100"
    )
    td.cmd_args.aiperf = AIPerf.model_validate(
        {
            "args": {
                "concurrency": 2,
                "request-count": 50,
                "synthetic-input-tokens-mean": 300,
                "output-tokens-mean": 500,
            },
        }
    )
    td.cmd_args.aiperf_accuracy = AIPerfAccuracy.model_validate(
        {
            "setup-cmd": setup_cmd,
            "cli": cli,
        }
    )

    result = strategy._gen_script_args(td)

    script = (strategy.test_run.output_path / "aiperf.sh").read_text()
    assert "--request-count 50" in script
    assert "--synthetic-input-tokens-mean 300" in script
    assert "--output-tokens-mean 500" in script
    assert f'--aiperf_accuracy-setup-cmd "{setup_cmd}"' in result
    assert '--aiperf_accuracy-name "aiperf_accuracy"' in result
    assert '--aiperf_accuracy-entrypoint "aiperf profile"' in result
    assert '--aiperf_accuracy-artifact-dir-name "aiperf_accuracy_artifacts"' in result
    assert f"--aiperf_accuracy-cli {shlex.quote(cli)}" in result


def test_gen_script_args_contains_custom_aiperf_accuracy_args(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    cli = "--model {model} --url {url} --endpoint {endpoint} --artifact-dir {artifact_dir} --prompt ping"
    td.cmd_args.aiperf_accuracy = AIPerfAccuracy.model_validate(
        {
            "entrypoint": "python /custom_accuracy/dummy_accuracy.py",
            "cli": cli,
        }
    )

    result = strategy._gen_script_args(td)

    assert '--aiperf_accuracy-entrypoint "python /custom_accuracy/dummy_accuracy.py"' in result
    assert f'--aiperf_accuracy-cli "{cli}"' in result


def test_gen_script_args_writes_resolved_aiperf_script(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.workloads = "aiperf.sh"
    td.cmd_args.aiperf = AIPerf.model_validate(
        {
            "setup-cmd": "python -m pip install --upgrade aiperf",
            "between-phase-cmd": "curl -fsS -X POST ${FRONTEND_URL}/reset_prefix_cache || true",
            "args": {
                "concurrency": 2,
                "request-count": 50,
                "synthetic-input-tokens-mean": 300,
                "output-tokens-mean": 500,
            },
        }
    )
    td.cmd_args.aiperf_phases = [
        AIPerfPhase.model_validate({"name": "round_1", "args": {"concurrency": 1}}),
        AIPerfPhase.model_validate(
            {
                "name": "round_2",
                "setup-cmd": "python -m pip install --upgrade another-aiperf-plugin",
                "args": {"request-count": 10},
            }
        ),
    ]

    result = strategy._gen_script_args(td)

    assert f"--aiperf-script {strategy.CONTAINER_MOUNT_OUTPUT}/aiperf.sh" in result
    script = (strategy.test_run.output_path / "aiperf.sh").read_text()
    assert script.count("Running aiperf setup:") == 1
    assert "bash -lc 'python -m pip install --upgrade aiperf'" in script
    assert "Running AIPerf phase setup for round_1" not in script
    assert "Running AIPerf phase setup for round_2" in script
    assert "bash -lc 'python -m pip install --upgrade another-aiperf-plugin'" in script
    assert script.count("Running AIPerf between-phase command after") == 1
    assert "Running AIPerf between-phase command after round_1" in script
    assert "bash -lc 'curl -fsS -X POST ${FRONTEND_URL}/reset_prefix_cache || true'" in script
    assert ': "${FRONTEND_URL:?FRONTEND_URL is not set}"' in script
    assert '--url "$FRONTEND_URL"' in script
    assert f"--artifact-dir {strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_artifacts/round_1" in script
    assert f"--artifact-dir {strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_artifacts/round_2" in script
    assert "--concurrency 1 --request-count 50" in script
    assert "--concurrency 2 --request-count 10" in script
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_round_1.log" in script
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_round_1_report.csv" in script
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_round_2_report.csv" in script
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_report.csv" in script


def test_generated_aiperf_script_supports_core_overrides_and_server_metrics_auto(
    strategy: AIDynamoSlurmCommandGenStrategy,
) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.workloads = "aiperf.sh"
    td.cmd_args.aiperf = AIPerf.model_validate(
        {
            "args": {
                "model": "custom-model",
                "endpoint-type": "completions",
                "streaming": False,
                "server-metrics": "auto",
                "request-count": 10,
            },
        }
    )

    strategy._gen_script_args(td)

    script = (strategy.test_run.output_path / "aiperf.sh").read_text()
    assert "--model custom-model" in script
    assert "--endpoint-type completions" in script
    assert "--streaming" not in script
    assert '--server-metrics "$AIPERF_SERVER_METRICS_URLS"' in script
    assert "--no-server-metrics" not in script


def test_generated_aiperf_script_rejects_list_args(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.workloads = "aiperf.sh"
    td.cmd_args.aiperf = AIPerf.model_validate({"args": {"server-metrics-formats": ["json", "csv"]}})

    with pytest.raises(ValueError, match="AIPerf argument 'server-metrics-formats' must be a scalar value"):
        strategy._gen_script_args(td)


def test_aiperf_extra_args_must_be_string() -> None:
    with pytest.raises(ValueError):
        AIPerf.model_validate({"extra-args": ["--server-metrics-formats", "json"]})

    with pytest.raises(ValueError):
        AIPerfPhase.model_validate({"name": "round_1", "extra-args": ["--server-metrics-formats", "json"]})


def test_dcgm_exporter_generates_launcher_and_runtime_flags(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.dynamo.dcgm_exporter.enabled = True
    td.cmd_args.dynamo.dcgm_exporter.docker_image_url = "nvcr.io/test/dcgm:latest"
    td.cmd_args.dynamo.dcgm_exporter.port = 9501

    args = strategy._gen_script_args(td)
    block = strategy._gen_dcgm_launcher_block()

    assert '--dynamo-dcgm-exporter-enabled "True"' in args
    assert '--dynamo-dcgm-exporter-port "9501"' in args
    assert any("--container-image=nvcr.io/test/dcgm:latest" in line for line in block)
    assert any("DCGM_EXPORTER_LISTEN=:9501" in line for line in block)
    assert any("DCGM_EXPORTER_STARTUP_TIMEOUT" in line for line in block)
    assert any('curl -fsS --max-time 2 "${dcgm_url}"' in line for line in block)
    assert any("FATAL: DCGM exporter metrics endpoint is unreachable" in line for line in block)
    assert any('scancel --signal=TERM "${DCGM_EXPORTER_STEP_ID}"' in line for line in block)
    assert strategy._gen_dcgm_cleanup_command() == "stop_dcgm_exporter"
    assert not any("docker run" in line for line in block)
    assert not any('kill "${DCGM_EXPORTER_SRUN_PID}"' in line for line in block)


def test_dcgm_exporter_adds_configured_docker_image_installable(cmd_args: AIDynamoCmdArgs) -> None:
    cmd_args.dynamo.dcgm_exporter.enabled = True
    cmd_args.dynamo.dcgm_exporter.docker_image_url = "nvcr.io/test/dcgm:latest"
    tdef = AIDynamoTestDefinition(
        name="test",
        description="desc",
        test_template_name="template",
        cmd_args=cmd_args,
    )

    assert tdef.dcgm_exporter_image is not None
    assert tdef.dcgm_exporter_image.url == "nvcr.io/test/dcgm:latest"
    assert tdef.dcgm_exporter_image in tdef.installables


def test_shared_node_disagg_preserves_explicit_smaller_node_count(
    slurm_system: SlurmSystem, tmp_path: Path, cmd_args: AIDynamoCmdArgs
) -> None:
    cmd_args.dynamo_version = "main"
    tdef = AIDynamoTestDefinition(
        name="test",
        description="desc",
        test_template_name="template",
        cmd_args=cmd_args,
    )
    tdef.repo.installed_path = tmp_path
    tr = TestRun(
        name="run",
        test=tdef,
        nodes=["n0"],
        num_nodes=1,
        output_path=tmp_path,
        num_nodes_explicit=True,
    )
    strategy = AIDynamoSlurmCommandGenStrategy(slurm_system, tr)

    assert strategy.get_cached_nodes_spec() == (1, ["n0"])

    srun = strategy._gen_srun_command()
    assert "--nodes=1" in srun
    assert "--nodelist=n0" in srun


def test_separate_node_disagg_keeps_role_sum_when_num_nodes_is_omitted(
    strategy: AIDynamoSlurmCommandGenStrategy,
) -> None:
    strategy.test_run.nodes = []
    strategy.test_run.num_nodes = 1
    strategy.test_run.num_nodes_explicit = False

    assert strategy.get_cached_nodes_spec()[0] == 2


def test_explicit_overlapping_worker_nodes_are_allowed_for_shared_node(
    slurm_system: SlurmSystem, tmp_path: Path, cmd_args: AIDynamoCmdArgs
) -> None:
    cmd_args.dynamo.prefill_worker.nodes = "n0"
    cmd_args.dynamo.decode_worker.nodes = "n0"
    cmd_args.dynamo_version = "main"
    tdef = AIDynamoTestDefinition(
        name="test",
        description="desc",
        test_template_name="template",
        cmd_args=cmd_args,
    )
    tdef.repo.installed_path = tmp_path
    tr = TestRun(name="run", test=tdef, nodes=[], num_nodes=1, output_path=tmp_path)
    strategy = AIDynamoSlurmCommandGenStrategy(slurm_system, tr)

    assert strategy.get_cached_nodes_spec() == (1, ["n0"])
    args = strategy._gen_script_args(tdef)
    assert "--prefill-node-list n0" in args
    assert "--decode-node-list n0" in args


def test_explicit_overlapping_worker_nodes_reject_extra_allocated_nodes(
    slurm_system: SlurmSystem, tmp_path: Path, cmd_args: AIDynamoCmdArgs
) -> None:
    cmd_args.dynamo.prefill_worker.nodes = "n0"
    cmd_args.dynamo.decode_worker.nodes = "n0"
    cmd_args.dynamo_version = "main"
    tdef = AIDynamoTestDefinition(
        name="test",
        description="desc",
        test_template_name="template",
        cmd_args=cmd_args,
    )
    tdef.repo.installed_path = tmp_path
    tr = TestRun(
        name="run",
        test=tdef,
        nodes=["n0", "n1"],
        num_nodes=2,
        output_path=tmp_path,
        num_nodes_explicit=True,
    )
    strategy = AIDynamoSlurmCommandGenStrategy(slurm_system, tr)

    with pytest.raises(ValueError, match="Overlapping prefill/decode node lists"):
        strategy.get_cached_nodes_spec()


def test_constraint_allows_shared_node_split_that_fits(slurm_system: SlurmSystem, test_run: TestRun) -> None:
    slurm_system.gpus_per_node = 8
    td = cast(AIDynamoTestDefinition, test_run.test)
    td.cmd_args.dynamo.prefill_worker.args.tensor_parallel_size = 4
    td.cmd_args.dynamo.decode_worker.args.tensor_parallel_size = 4
    test_run.num_nodes = 1
    test_run.nodes = ["n0"]
    test_run.num_nodes_explicit = True

    assert td.constraint_check(test_run, slurm_system)


def test_constraint_rejects_shared_node_split_that_exceeds_node_gpus(
    slurm_system: SlurmSystem, test_run: TestRun
) -> None:
    slurm_system.gpus_per_node = 8
    td = cast(AIDynamoTestDefinition, test_run.test)
    td.cmd_args.dynamo.prefill_worker.args.tensor_parallel_size = 4
    td.cmd_args.dynamo.decode_worker.args.tensor_parallel_size = 8
    test_run.num_nodes = 1
    test_run.nodes = ["n0"]
    test_run.num_nodes_explicit = True

    assert not td.constraint_check(test_run, slurm_system)


def test_constraint_allows_separate_node_roles_using_all_node_gpus(
    slurm_system: SlurmSystem, test_run: TestRun
) -> None:
    slurm_system.gpus_per_node = 8
    td = cast(AIDynamoTestDefinition, test_run.test)
    td.cmd_args.dynamo.prefill_worker.args.tensor_parallel_size = 8
    td.cmd_args.dynamo.decode_worker.args.tensor_parallel_size = 8
    test_run.num_nodes = 2
    test_run.nodes = ["n0", "n1"]
    test_run.num_nodes_explicit = True

    assert td.constraint_check(test_run, slurm_system)


def test_constraint_ignores_disabled_worker_with_list_valued_topology(
    slurm_system: SlurmSystem, test_run: TestRun
) -> None:
    td = cast(AIDynamoTestDefinition, test_run.test)
    td.cmd_args.dynamo.prefill_worker = WorkerConfig.model_validate(
        {
            "num-nodes": [0, 0],
            "nodes-per-worker": [2, 4],
            "multiple-workers-per-node": True,
            "args": {
                "tensor-parallel-size": [16, 32],
                "pipeline-parallel-size": [1, 2],
                "data-parallel-size": [2, 4],
                "distributed-executor-backend": "ray",
            },
        }
    )

    assert td.constraint_check(test_run, slurm_system)


def test_constraint_allows_multinode_worker_using_group_capacity(slurm_system: SlurmSystem, test_run: TestRun) -> None:
    slurm_system.gpus_per_node = 4
    td = cast(AIDynamoTestDefinition, test_run.test)
    for worker in (td.cmd_args.dynamo.prefill_worker, td.cmd_args.dynamo.decode_worker):
        worker.num_nodes = 2
        worker.nodes_per_worker = 2
        worker.args.tensor_parallel_size = 8
        worker.args.pipeline_parallel_size = 1
    test_run.num_nodes = 4
    test_run.nodes = ["n0", "n1", "n2", "n3"]
    test_run.num_nodes_explicit = True

    assert td.constraint_check(test_run, slurm_system)


def test_constraint_allows_vllm_multinode_dp_using_local_rank_capacity(
    slurm_system: SlurmSystem, test_run: TestRun
) -> None:
    slurm_system.gpus_per_node = 4
    td = cast(AIDynamoTestDefinition, test_run.test)
    for worker in (td.cmd_args.dynamo.prefill_worker, td.cmd_args.dynamo.decode_worker):
        worker.num_nodes = 2
        worker.nodes_per_worker = 2
        worker.args.tensor_parallel_size = 1
        worker.args.pipeline_parallel_size = 1
        worker.args.data_parallel_size = 8
    test_run.num_nodes = 4
    test_run.nodes = ["n0", "n1", "n2", "n3"]
    test_run.num_nodes_explicit = True

    assert td.constraint_check(test_run, slurm_system)


def test_constraint_rejects_multinode_vllm_ray(slurm_system: SlurmSystem, test_run: TestRun) -> None:
    td = cast(AIDynamoTestDefinition, test_run.test)
    worker = td.cmd_args.dynamo.decode_worker
    worker.num_nodes = 2
    worker.nodes_per_worker = 2
    worker.args.tensor_parallel_size = 8
    worker.args.distributed_executor_backend = "ray"

    assert not td.constraint_check(test_run, slurm_system)


def test_constraint_rejects_multinode_sglang_dp_without_dp_attention(
    slurm_system: SlurmSystem, test_run: TestRun
) -> None:
    td = cast(AIDynamoTestDefinition, test_run.test)
    td.cmd_args.dynamo.backend = "sglang"
    worker = td.cmd_args.dynamo.decode_worker
    worker.num_nodes = 2
    worker.nodes_per_worker = 2
    worker.args.tensor_parallel_size = 8
    worker.args.data_parallel_size = 8

    assert not td.constraint_check(test_run, slurm_system)


def test_multinode_worker_rejects_unbalanced_world_size(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    worker = strategy.td.cmd_args.dynamo.decode_worker
    worker.num_nodes = 2
    worker.nodes_per_worker = 2
    worker.args.tensor_parallel_size = 15

    with pytest.raises(ValueError, match=r"TP\*PP \(15\) must be divisible"):
        strategy._gen_script_args(strategy.td)


def test_multinode_vllm_dp_rejects_unbalanced_rank_placement(
    strategy: AIDynamoSlurmCommandGenStrategy,
) -> None:
    worker = strategy.td.cmd_args.dynamo.decode_worker
    worker.num_nodes = 2
    worker.nodes_per_worker = 2
    worker.args.tensor_parallel_size = 1
    worker.args.data_parallel_size = 7

    with pytest.raises(ValueError, match=r"data_parallel_size \(7\) must be divisible"):
        strategy._gen_script_args(strategy.td)


def test_multinode_sglang_dp_accepts_combined_list_extra_args(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    strategy.td.cmd_args.dynamo.backend = "sglang"
    worker = strategy.td.cmd_args.dynamo.decode_worker
    worker.num_nodes = 2
    worker.nodes_per_worker = 2
    worker.extra_args = ["--trust-remote-code --enable-dp-attention"]
    worker.args.tensor_parallel_size = 8
    worker.args.data_parallel_size = 8

    strategy._gen_script_args(strategy.td)


def test_multinode_sglang_dp_requires_dp_attention(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    strategy.td.cmd_args.dynamo.backend = "sglang"
    worker = strategy.td.cmd_args.dynamo.decode_worker
    worker.num_nodes = 2
    worker.nodes_per_worker = 2
    worker.args.tensor_parallel_size = 8
    worker.args.data_parallel_size = 8

    with pytest.raises(ValueError, match="requires --enable-dp-attention"):
        strategy._gen_script_args(strategy.td)


def test_multinode_vllm_worker_rejects_ray(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    worker = strategy.td.cmd_args.dynamo.decode_worker
    worker.num_nodes = 2
    worker.nodes_per_worker = 2
    worker.args.tensor_parallel_size = 16
    worker.args.distributed_executor_backend = "ray"

    with pytest.raises(ValueError, match="only the mp distributed executor"):
        strategy._gen_script_args(strategy.td)


def test_multinode_worker_topology_is_forwarded_to_runtime(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    prefill = strategy.td.cmd_args.dynamo.prefill_worker
    decode = strategy.td.cmd_args.dynamo.decode_worker
    prefill.num_nodes = 2
    prefill.nodes_per_worker = 2
    prefill.args.tensor_parallel_size = 16
    decode.num_nodes = 2
    decode.nodes_per_worker = 2
    decode.args.tensor_parallel_size = 16

    args = strategy._gen_script_args(strategy.td)

    assert '--prefill-nodes-per-worker "2"' in args
    assert '--decode-nodes-per-worker "2"' in args


def test_aiperf_phase_roundtrip_does_not_emit_default_report_name(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.workloads = "aiperf.sh"
    td.cmd_args.aiperf_phases = [
        AIPerfPhase.model_validate({"name": "round_1"}),
        AIPerfPhase.model_validate({"name": "round_2"}),
    ]

    roundtripped = AIDynamoTestDefinition.model_validate(td.model_dump())
    roundtripped.repo.installed_path = td.repo.installed_path
    strategy.test_run.test = roundtripped

    assert roundtripped.cmd_args.aiperf_phases is not None
    assert [phase.report_name for phase in roundtripped.cmd_args.aiperf_phases] == [None, None]

    strategy._gen_script_args(roundtripped)

    script = (strategy.test_run.output_path / "aiperf.sh").read_text()
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_round_1_report.csv" in script
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_round_2_report.csv" in script


def test_single_aiperf_phase_keeps_legacy_artifact_defaults(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.workloads = "aiperf.sh"
    td.cmd_args.aiperf_phases = [AIPerfPhase.model_validate({"name": "round_1", "args": {"request-count": 10}})]

    strategy._gen_script_args(td)

    script = (strategy.test_run.output_path / "aiperf.sh").read_text()
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_artifacts" in script
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_report.csv" in script
    assert f"{strategy.CONTAINER_MOUNT_OUTPUT}/aiperf_round_1.log" not in script


def test_aiperf_phase_names_must_be_unique(cmd_args: AIDynamoCmdArgs) -> None:
    with pytest.raises(ValueError, match="AIPerf phase names must be unique"):
        AIDynamoCmdArgs(
            docker_image_url=cmd_args.docker_image_url,
            dynamo=cmd_args.dynamo,
            aiperf_phases=[
                AIPerfPhase.model_validate({"name": "round_1"}),
                AIPerfPhase.model_validate({"name": "round_1"}),
            ],
        )


def test_gen_script_args_quotes_worker_json_args(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    config = '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
    td.cmd_args.dynamo.prefill_worker.args = WorkerBaseArgs.model_validate({"kv-transfer-config": config})
    td.cmd_args.dynamo.decode_worker.args = WorkerBaseArgs.model_validate({"kv-transfer-config": config})

    result = strategy._gen_script_args(td)

    assert f"--prefill-args-kv-transfer-config '{config}'" in result
    assert f"--decode-args-kv-transfer-config '{config}'" in result


def test_gen_script_args_writes_lmcache_object_as_yaml(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.lmcache = {
        "chunk_size": 512,
        "local_cpu": True,
        "controller_pull_url": "{frontend_node}:8300",
        "controller_reply_url": "{frontend_node}:8400",
        "lmcache_worker_ports": [8788, 8789, 8790, 8791],
        "extra_config": {
            "enable_nixl_storage": False,
            "nixl_backend": "POSIX",
            "nixl_path": "{storage_cache_dir}",
        },
    }

    result = strategy._gen_script_args(td)

    config_path = strategy.test_run.output_path / LMCACHE_CONFIG_FILE_NAME
    backup_path = strategy.test_run.output_path / LMCACHE_CONFIG_BACKUP_FILE_NAME
    config = yaml.safe_load(config_path.read_text())
    backup_config = yaml.safe_load(backup_path.read_text())
    assert (
        strategy.final_env_vars["LMCACHE_CONFIG_FILE"]
        == f"{strategy.CONTAINER_MOUNT_OUTPUT}/{LMCACHE_CONFIG_FILE_NAME}"
    )
    assert config["chunk_size"] == 512
    assert config["local_cpu"] is True
    assert config["controller_pull_url"] == "{frontend_node}:8300"
    assert config["controller_reply_url"] == "{frontend_node}:8400"
    assert config["lmcache_worker_ports"] == [8788, 8789, 8790, 8791]
    assert config["extra_config"]["enable_nixl_storage"] is False
    assert config["extra_config"]["nixl_backend"] == "POSIX"
    assert config["extra_config"]["nixl_path"] == "{storage_cache_dir}"
    assert backup_config == config
    assert "--lmcache" not in result


def test_gen_script_args_writes_hicache_object_as_toml(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    td.cmd_args.dynamo.backend = "sglang"
    td.cmd_args.hicache = {
        "plugin": {
            "posix": {
                "active": True,
                "use_uring": "false",
                "directory": Path("/cache with spaces"),
                "fallbacks": [Path("/cache-one"), Path("/cache-two")],
                "created": date(2026, 1, 2),
            },
        }
    }

    strategy._gen_script_args(td)

    config_path = strategy.test_run.output_path / HICACHE_CONFIG_FILE_NAME
    config = toml.loads(config_path.read_text())
    assert (
        strategy.final_env_vars["HICACHE_CONFIG_FILE"]
        == f"{strategy.CONTAINER_MOUNT_OUTPUT}/{HICACHE_CONFIG_FILE_NAME}"
    )
    assert config["plugin"]["posix"]["active"] is True
    assert config["plugin"]["posix"]["use_uring"] == "false"
    assert config["plugin"]["posix"]["directory"] == "/cache with spaces"
    assert config["plugin"]["posix"]["fallbacks"] == ["/cache-one", "/cache-two"]
    assert config["plugin"]["posix"]["created"] == date(2026, 1, 2)


def test_hicache_config_supports_dse(test_run: TestRun) -> None:
    td = cast(AIDynamoTestDefinition, test_run.test)
    td.cmd_args.hicache = {"plugin": {"posix": {"use_uring": ["false", "true"]}}}

    assert test_run.is_dse_job is True
    assert test_run.param_space["hicache.plugin.posix.use_uring"] == ["false", "true"]

    new_test_run = test_run.apply_params_set({"hicache.plugin.posix.use_uring": "true"})

    new_hicache = cast(AIDynamoTestDefinition, new_test_run.test).cmd_args.hicache
    assert new_hicache is not None
    assert new_hicache["plugin"]["posix"]["use_uring"] == "true"


def test_hicache_config_is_backend_agnostic(cmd_args: AIDynamoCmdArgs) -> None:
    data = cmd_args.model_dump()
    data["hicache"] = {"plugin": {"posix": {"active": True}}}

    parsed = AIDynamoCmdArgs.model_validate(data)

    assert parsed.dynamo.backend == "vllm"
    assert parsed.hicache == data["hicache"]


def test_lmcache_config_supports_dse_with_excluded_prefix(test_run: TestRun) -> None:
    td = cast(AIDynamoTestDefinition, test_run.test)
    td.dse_excluded_args = ["cmd_args.lmcache.lmcache_worker_ports"]
    td.cmd_args.lmcache = {
        "chunk_size": [256, 512],
        "lmcache_worker_ports": [8788, 8789, 8790, 8791],
    }

    assert test_run.is_dse_job is True
    assert test_run.param_space["lmcache.chunk_size"] == [256, 512]
    assert "lmcache.lmcache_worker_ports" not in test_run.param_space

    new_test_run = test_run.apply_params_set({"lmcache.chunk_size": 512})

    assert cast(AIDynamoTestDefinition, new_test_run.test).cmd_args.lmcache["chunk_size"] == 512  # type: ignore


def test_gen_script_args_passes_lmcache_controller_cmd(strategy: AIDynamoSlurmCommandGenStrategy) -> None:
    td = cast(AIDynamoTestDefinition, strategy.test_run.test)
    cmd = "lmcache_controller --host 0.0.0.0 --port 9000 --monitor-port 9001"
    td.cmd_args.lmcache_controller = LMCacheController(cmd=cmd)

    result = strategy._gen_script_args(td)

    assert f"--lmcache-controller-cmd {shlex.quote(cmd)}" in result
