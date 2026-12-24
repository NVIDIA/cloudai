# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import os
import subprocess
from pathlib import Path
from typing import List, Optional
from unittest.mock import Mock, patch

import pytest

from cloudai.core import GitRepo, TestRun, TestScenario
from cloudai.systems.slurm import SlurmCommandGenStrategy, SlurmSystem
from cloudai.telemetry import NvidiaSmiTelemetryConfig, PrometheusTelemetryConfig
from cloudai.workloads.nccl_test import NCCLCmdArgs, NCCLTestDefinition


class MySlurmCommandGenStrategy(SlurmCommandGenStrategy):
    def _container_mounts(self) -> List[str]:
        return []


@pytest.fixture
def testrun_fixture(tmp_path: Path) -> TestRun:
    tdef = NCCLTestDefinition(
        name="test_job",
        description="Test description",
        test_template_name="d",
        cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
        extra_env_vars={"TEST_VAR": "VALUE"},
    )

    return TestRun(name="test_job", test=tdef, output_path=tmp_path, num_nodes=2, nodes=[])


@pytest.fixture
def strategy_fixture(slurm_system: SlurmSystem, testrun_fixture: TestRun) -> SlurmCommandGenStrategy:
    strategy = MySlurmCommandGenStrategy(slurm_system, testrun_fixture)
    return strategy


def test_filename_generation(slurm_system: SlurmSystem, testrun_fixture: TestRun):
    testrun_fixture.nodes = ["node1", "node2"]
    strategy = MySlurmCommandGenStrategy(slurm_system, testrun_fixture)
    srun_command = strategy._gen_srun_command()

    sbatch_command = strategy._write_sbatch_script(srun_command)
    filepath_from_command = sbatch_command.split()[-1]

    assert strategy.test_run.output_path.joinpath("cloudai_sbatch_script.sh").exists()

    with open(filepath_from_command, "r") as file:
        file_contents = file.read()

    assert "node1,node2" in file_contents
    assert "srun" in file_contents
    assert f"--mpi={strategy.system.mpi}" in file_contents


def test_num_nodes_and_nodes(slurm_system: SlurmSystem):
    tr = make_test_run(name="test_job", output_dir=slurm_system.output_path)
    tr.nodes = ["node1", "node2"]
    tr.num_nodes = 3
    tr.output_path.mkdir(parents=True, exist_ok=True)
    strategy = MySlurmCommandGenStrategy(slurm_system, tr)

    lines: list[str] = []
    strategy._append_sbatch_directives(lines)

    assert f"#SBATCH -N {tr.num_nodes}" not in lines
    assert f"#SBATCH --nodelist={','.join(tr.nodes)}" in lines


def test_only_num_nodes(strategy_fixture: SlurmCommandGenStrategy):
    lines: list[str] = []
    strategy_fixture.test_run.nodes = []
    strategy_fixture.test_run.num_nodes = 3
    strategy_fixture._append_sbatch_directives(lines)

    assert f"#SBATCH -N {strategy_fixture.test_run.num_nodes}" in lines
    assert f"#SBATCH --nodelist={','.join(strategy_fixture.test_run.nodes)}" not in lines


def test_only_nodes(slurm_system: SlurmSystem):
    tr = make_test_run(name="test_job", output_dir=slurm_system.output_path)
    tr.num_nodes = 0
    tr.nodes = ["node1", "node2"]
    tr.output_path.mkdir(parents=True, exist_ok=True)

    strategy = MySlurmCommandGenStrategy(slurm_system, tr)

    lines: list[str] = []
    strategy._append_sbatch_directives(lines)

    assert f"#SBATCH --nodelist={','.join(tr.nodes)}" in lines
    assert f"#SBATCH -N {tr.num_nodes}" not in lines


@pytest.mark.parametrize("time_limit", [None, "1:00:00"])
def test_time_limit(time_limit: Optional[str], strategy_fixture: SlurmCommandGenStrategy):
    lines: list[str] = []
    strategy_fixture.test_run.nodes = []
    strategy_fixture.test_run.time_limit = time_limit
    strategy_fixture._append_sbatch_directives(lines)

    if time_limit is not None:
        assert any("#SBATCH --time=" in line for line in lines)
    else:
        assert not any("#SBATCH --time=" in line for line in lines)


def make_test_run(name: str, output_dir: Path) -> TestRun:
    test_def = NCCLTestDefinition(
        name=name,
        description=name,
        test_template_name="nccl",
        cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
        extra_env_vars={"TEST_VAR": "VALUE"},
    )
    return TestRun(name=name, test=test_def, num_nodes=1, nodes=["node1"], output_path=output_dir / name)


def test_pre_post_combinations(tmp_path: Path, slurm_system: SlurmSystem, strategy_fixture: SlurmCommandGenStrategy):
    test_cases = [
        {
            "pre_count": 0,
            "post_count": 0,
            "expected_lines": ["srun --export=ALL --mpi="],
        },
        {
            "pre_count": 1,
            "post_count": 0,
            "expected_lines": [
                "PRE_TEST_SUCCESS=$( [ $SUCCESS_0 -eq 1 ]",
                "if [ $PRE_TEST_SUCCESS -eq 1 ]; then",
                "srun --export=ALL --mpi=",
                "fi",
            ],
        },
        {
            "pre_count": 0,
            "post_count": 1,
            "expected_lines": [
                "srun --export=ALL --mpi=",
                "/post_test/",
            ],
        },
        {
            "pre_count": 1,
            "post_count": 1,
            "expected_lines": [
                "PRE_TEST_SUCCESS=$( [ $SUCCESS_0 -eq 1 ]",
                "if [ $PRE_TEST_SUCCESS -eq 1 ]; then",
                "srun --export=ALL --mpi=",
                "/post_test/",
                "fi",
            ],
        },
        {
            "pre_count": 2,
            "post_count": 2,
            "expected_lines": [
                "PRE_TEST_SUCCESS=$( [ $SUCCESS_0 -eq 1 ] && [ $SUCCESS_1 -eq 1 ]",
                "if [ $PRE_TEST_SUCCESS -eq 1 ]; then",
                "srun --export=ALL --mpi=",
                "/post_test/",
            ],
        },
        {
            "pre_count": 2,
            "post_count": 0,
            "expected_lines": [
                "PRE_TEST_SUCCESS=$( [ $SUCCESS_0 -eq 1 ] && [ $SUCCESS_1 -eq 1 ]",
                "if [ $PRE_TEST_SUCCESS -eq 1 ]; then",
                "srun --export=ALL --mpi=",
                "fi",
            ],
        },
        {
            "pre_count": 0,
            "post_count": 2,
            "expected_lines": [
                "srun --export=ALL --mpi=",
                "/post_test/",
            ],
        },
        {
            "pre_count": 2,
            "post_count": 1,
            "expected_lines": [
                "PRE_TEST_SUCCESS=$( [ $SUCCESS_0 -eq 1 ] && [ $SUCCESS_1 -eq 1 ]",
                "if [ $PRE_TEST_SUCCESS -eq 1 ]; then",
                "srun --export=ALL --mpi=",
                "/post_test/",
                "fi",
            ],
        },
    ]

    for case in test_cases:
        pre_count = case["pre_count"]
        post_count = case["post_count"]
        expected_lines = case["expected_lines"]

        if pre_count > 0:
            pre_runs = [make_test_run(f"pre{i}", tmp_path) for i in range(pre_count)]
            strategy_fixture.test_run.pre_test = TestScenario(name="pre", test_runs=pre_runs)
        else:
            strategy_fixture.test_run.pre_test = None

        if post_count > 0:
            post_runs = [make_test_run(f"post{i}", tmp_path) for i in range(post_count)]
            strategy_fixture.test_run.post_test = TestScenario(name="post", test_runs=post_runs)
        else:
            strategy_fixture.test_run.post_test = None

        sbatch_command = strategy_fixture.gen_exec_command()
        script_path = sbatch_command.split()[-1]
        content = Path(script_path).read_text()

        for expected in expected_lines:
            assert any(expected in line for line in content.splitlines()), f"Missing line: {expected}"


def test_default_container_mounts(strategy_fixture: SlurmCommandGenStrategy):
    strategy_fixture.test_run.output_path = Path("./")
    mounts = strategy_fixture.container_mounts()
    assert len(mounts) == 3
    assert mounts[0] == f"{strategy_fixture.test_run.output_path.absolute()}:/cloudai_run_results"
    assert mounts[1] == f"{strategy_fixture.system.install_path.absolute()}:/cloudai_install"
    assert mounts[2] == f"{strategy_fixture.test_run.output_path.absolute()}"


def test_append_sbatch_directives(strategy_fixture: SlurmCommandGenStrategy):
    content: list[str] = []
    strategy_fixture.system.extra_sbatch_args = ["--section=4", "--other-arg 1"]
    strategy_fixture._append_sbatch_directives(content)

    assert f"#SBATCH --partition={strategy_fixture.system.default_partition}" in content
    for arg in strategy_fixture.system.extra_sbatch_args:
        assert f"#SBATCH {arg}" in content


def test_default_container_mounts_with_extra_mounts(strategy_fixture: SlurmCommandGenStrategy):
    strategy_fixture.test_run.test.extra_container_mounts = ["/host:/container"]
    mounts = strategy_fixture.container_mounts()
    assert len(mounts) == 4
    assert mounts[0] == f"{strategy_fixture.test_run.output_path.absolute()}:/cloudai_run_results"
    assert mounts[1] == f"{strategy_fixture.system.install_path.absolute()}:/cloudai_install"
    assert mounts[2] == f"{strategy_fixture.test_run.output_path.absolute()}"
    assert mounts[3] == "/host:/container"


def test_default_container_mounts_with_git_repos(strategy_fixture: SlurmCommandGenStrategy):
    repo1 = GitRepo(url="./git_repo", commit="commit", mount_as="/git/r1", installed_path=Path.cwd())
    repo2 = GitRepo(url="./git_repo2", commit="commit", mount_as="/git/r2", installed_path=Path.cwd())
    strategy_fixture.test_run.test.git_repos = [repo1, repo2]

    mounts = strategy_fixture.container_mounts()

    assert len(mounts) == 5
    assert mounts[0] == f"{strategy_fixture.test_run.output_path.absolute()}:/cloudai_run_results"
    assert mounts[1] == f"{strategy_fixture.system.install_path.absolute()}:/cloudai_install"
    assert mounts[2] == f"{strategy_fixture.test_run.output_path.absolute()}"
    assert mounts[3] == f"{repo1.installed_path}:{repo1.container_mount}"
    assert mounts[4] == f"{repo2.installed_path}:{repo2.container_mount}"


def test_default_container_mounts_with_uninstalled_git_repo(strategy_fixture: SlurmCommandGenStrategy):
    repo = GitRepo(url="./git_repo", commit="commit", mount_as="/git/repo")
    strategy_fixture.test_run.test.git_repos = [repo]

    mounts = strategy_fixture.container_mounts()

    assert mounts[3] == f"{(strategy_fixture.system.install_path / repo.repo_name).absolute()}:{repo.container_mount}"


def test_ranks_mapping_cmd(strategy_fixture: SlurmCommandGenStrategy):
    strategy_fixture.test_run.test.extra_env_vars["ENABLE_RANK_MAPPING"] = "1"
    expected_command = (
        f"srun --export=ALL --mpi={strategy_fixture.system.mpi} -N{strategy_fixture.test_run.num_nodes} "
        f"--output={strategy_fixture.test_run.output_path.absolute()}/mapping-stdout.txt "
        f"--error={strategy_fixture.test_run.output_path.absolute()}/mapping-stderr.txt "
        "bash -c "
        r'"echo \$(date): \$(hostname):node \${SLURM_NODEID}:rank \${SLURM_PROCID}."'
    )

    result = strategy_fixture._ranks_mapping_cmd()
    assert result == expected_command


@pytest.mark.parametrize("value", [None, "0", "true", "1"])
def test_mapping_collection_flag(strategy_fixture: SlurmCommandGenStrategy, value: str | None):
    if value is not None:
        strategy_fixture.test_run.test.extra_env_vars["ENABLE_RANK_MAPPING"] = value
    assert bool(strategy_fixture._ranks_mapping_cmd()) == (value in (None, "1"))


@pytest.mark.parametrize("runtime", [None, False, True])
@pytest.mark.parametrize("container", [False, True])
def test_metadata_collection_flags(strategy_fixture: SlurmCommandGenStrategy, runtime: bool | None, container: bool):
    if runtime is not None:
        strategy_fixture.test_run.test.extra_env_vars["ENABLE_RUNTIME_METADATA"] = str(int(runtime))
    runtime = runtime is not False
    with patch.object(strategy_fixture, "image_path", return_value=Path("/image.sqsh") if container else None):
        command = strategy_fixture._metadata_cmd()
    assert command
    assert (strategy_fixture.test_run.output_path / "metadata").exists()
    if not container:
        mode = "" if runtime else " host --standalone"
        assert command.endswith(f"slurm-metadata.sh{mode}")
    else:
        assert ("--container-image=" in command) == runtime
        assert ("--open-mode=append" in command) == runtime
        assert ("--standalone" in command) == (not runtime)
        assert command.endswith("slurm-metadata.sh host" if runtime else "slurm-metadata.sh host --standalone")


def test_collector_env_precedence(strategy_fixture: SlurmCommandGenStrategy):
    strategy_fixture.system.global_env_vars["ENABLE_RANK_MAPPING"] = "1"
    strategy_fixture.test_run.test.extra_env_vars["ENABLE_RANK_MAPPING"] = "0"
    assert strategy_fixture._ranks_mapping_cmd() == ""


def test_nccl_topo_mount(strategy_fixture: SlurmCommandGenStrategy):
    strategy_fixture.test_run.test.extra_env_vars["NCCL_TOPO_FILE"] = "/tmp/nccl_topo.txt"
    mounts = strategy_fixture.container_mounts()
    expected_mount = f"{Path('/tmp/nccl_topo.txt').resolve()}:{Path('/tmp/nccl_topo.txt').resolve()}"
    assert expected_mount in mounts


@pytest.mark.parametrize("use_pretest_extras", [True, False])
def test_gen_srun_prefix_with_pretest_extras(
    use_pretest_extras: bool, tmp_path: Path, slurm_system: SlurmSystem, strategy_fixture: SlurmCommandGenStrategy
):
    pre_test = TestScenario(name="pre", test_runs=[make_test_run("pre", tmp_path)])

    class PreTestCmdGenStrategy(MySlurmCommandGenStrategy):
        def pre_test_srun_extra_args(self, tr: TestRun) -> List[str]:
            return ["--pre-arg1", "--pre-arg2"]

    strategy_fixture.test_run.pre_test = pre_test
    with patch.object(
        strategy_fixture,
        "_get_cmd_gen_strategy",
        return_value=PreTestCmdGenStrategy(slurm_system, strategy_fixture.test_run),
    ):
        srun_prefix_with_extras = strategy_fixture.gen_srun_prefix(use_pretest_extras=use_pretest_extras)

    assert ("--pre-arg1" in srun_prefix_with_extras) is use_pretest_extras
    assert ("--pre-arg2" in srun_prefix_with_extras) is use_pretest_extras


@pytest.mark.parametrize("container_mount_home", [True, False])
def test_gen_srun_prefix_with_container_mount_home(
    container_mount_home: bool, strategy_fixture: SlurmCommandGenStrategy
):
    strategy_fixture.system.container_mount_home = container_mount_home
    strategy_fixture.image_path = Mock(return_value="path")
    srun_prefix = strategy_fixture.gen_srun_prefix()
    assert ("--no-container-mount-home" in srun_prefix) is not container_mount_home


def test_gen_srun_prefix_tr_extra_srun_args(strategy_fixture: SlurmCommandGenStrategy):
    strategy_fixture.test_run.extra_srun_args = "--arg val --flag"
    srun_prefix = strategy_fixture.gen_srun_prefix()
    assert "--arg val --flag" in srun_prefix  # added as a single element


def test_append_distribution_and_hostfile_with_nodes(slurm_system: SlurmSystem, testrun_fixture: TestRun) -> None:
    slurm_system.distribution = "block"
    slurm_system.ntasks_per_node = 2
    testrun_fixture.nodes = ["node1", "node2"]
    strategy = MySlurmCommandGenStrategy(slurm_system, testrun_fixture)
    content: List[str] = []
    strategy._append_nodes_related_directives(content)

    assert "#SBATCH --distribution=block" in content
    assert "#SBATCH --nodelist=node1,node2" in content

    hostfile_path = strategy.test_run.output_path / "hostfile.txt"
    assert hostfile_path.exists()
    lines: List[str] = hostfile_path.read_text().splitlines()
    assert lines == ["node1", "node1", "node2", "node2"]


def test_distribution_fallback_when_no_nodes(strategy_fixture: SlurmCommandGenStrategy) -> None:
    strategy_fixture.test_run.nodes = []
    strategy_fixture.system.distribution = "cyclic"
    content: List[str] = []
    strategy_fixture._append_nodes_related_directives(content)

    assert "#SBATCH --distribution=cyclic" in content
    assert "#SBATCH --nodelist=" not in content


def test_exclude_nodes_directive_when_no_nodelist(strategy_fixture: SlurmCommandGenStrategy) -> None:
    strategy_fixture.test_run.nodes = []
    strategy_fixture.test_run.num_nodes = 3
    strategy_fixture.test_run.exclude_nodes = ["node01", "node02"]
    content: List[str] = []
    strategy_fixture._append_nodes_related_directives(content)

    assert "#SBATCH -N 3" in content
    assert "#SBATCH --exclude=node01,node02" in content


def test_no_exclude_directive_when_nodelist_present(slurm_system: SlurmSystem, testrun_fixture: TestRun) -> None:
    testrun_fixture.nodes = ["node3", "node4"]
    testrun_fixture.exclude_nodes = ["node01", "node02"]
    strategy = MySlurmCommandGenStrategy(slurm_system, testrun_fixture)
    content: List[str] = []
    strategy._append_nodes_related_directives(content)

    assert "#SBATCH --nodelist=node3,node4" in content
    assert "#SBATCH --exclude=" not in content


def test_no_exclude_directive_when_exclude_nodes_unset(strategy_fixture: SlurmCommandGenStrategy) -> None:
    strategy_fixture.test_run.nodes = []
    strategy_fixture.test_run.num_nodes = 2
    strategy_fixture.test_run.exclude_nodes = []
    content: List[str] = []
    strategy_fixture._append_nodes_related_directives(content)

    assert "#SBATCH -N 2" in content
    assert not any("--exclude" in line for line in content)


def test_enable_vboost_cmd_excludes_configured_nodes(strategy_fixture: SlurmCommandGenStrategy) -> None:
    strategy_fixture.test_run.nodes = ["n0", "n1"]
    strategy_fixture.test_run.exclude_nodes = ["n0"]

    cmd = strategy_fixture._enable_vboost_cmd()

    assert "--ntasks=1" in cmd


def test_nodelist_over_num_nodes(slurm_system: SlurmSystem, testrun_fixture: TestRun) -> None:
    testrun_fixture.nodes = ["nodeA", "nodeB", "nodeC"]
    testrun_fixture.num_nodes = 5
    strategy = MySlurmCommandGenStrategy(slurm_system, testrun_fixture)
    content: list[str] = []

    strategy._append_sbatch_directives(content)
    assert "#SBATCH --nodelist=nodeA,nodeB,nodeC" in content
    assert "#SBATCH -N" not in content

    cmd = strategy.gen_srun_prefix(with_num_nodes=True)
    assert " -N" not in " ".join(cmd)


def write_sbatch(strategy: SlurmCommandGenStrategy) -> list[str]:
    strategy._write_sbatch_script("srun workload")
    return (strategy.test_run.output_path / "cloudai_sbatch_script.sh").read_text().splitlines()


@pytest.mark.parametrize("telemetry", [{}, {"nvidia_smi": NvidiaSmiTelemetryConfig(counters=["power.draw"])}])
def test_sbatch_is_unchanged_without_enabled_telemetry(strategy_fixture: SlurmCommandGenStrategy, telemetry: dict):
    # The job name holds the current second, which may change between the two scripts.
    strategy_fixture.job_name = lambda: "job"
    baseline = write_sbatch(strategy_fixture)
    strategy_fixture.test_run.telemetry = telemetry

    assert write_sbatch(strategy_fixture) == baseline
    assert baseline[-1] == "srun workload"
    assert not (strategy_fixture.test_run.output_path / "telemetry").exists()


def test_sbatch_records_only_the_window_for_post_mortem_telemetry(strategy_fixture: SlurmCommandGenStrategy):
    tr = strategy_fixture.test_run
    tr.telemetry = {
        "prom": PrometheusTelemetryConfig(
            type="prometheus", enable=True, url="http://prom:9090", node_label="host", counters=["tx"]
        )
    }
    telemetry = tr.output_path.absolute() / "telemetry"

    lines = write_sbatch(strategy_fixture)

    date = "$(date +%Y-%m-%dT%H:%M:%S.%3N%:z)"
    start = lines.index(f"rm -rf {telemetry}") - 1
    assert "slurm-metadata.sh" in lines[start - 2]
    assert lines[start:] == [
        "# Telemetry: record when the workload starts and ends.",
        f"rm -rf {telemetry}",
        f"mkdir -p {telemetry}",
        f'echo "num_nodes = 2" > {telemetry}/window.toml',
        f'cloudai_telemetry_mark() {{ local rc=$?; echo "$1 = {date}" >> {telemetry}/window.toml; return $rc; }}',
        "",
        "(",
        "cloudai_telemetry_mark start",
        "srun workload",
        "cloudai_telemetry_mark end",
        ")",
        "",
        "# Telemetry: close the workload window. The job must end with the exit code of the workload block above,",
        "# not with the one of the commands below, so it is saved first and used for the final exit.",
        "CLOUDAI_WORKLOAD_RC=$?",
        f"grep -q '^end = ' {telemetry}/window.toml || cloudai_telemetry_mark end",
        "exit $CLOUDAI_WORKLOAD_RC",
    ]


def test_telemetry_window_leaves_out_pre_and_post_test(strategy_fixture: SlurmCommandGenStrategy, tmp_path: Path):
    tr = strategy_fixture.test_run
    tr.telemetry = {"nvidia_smi": NvidiaSmiTelemetryConfig(enable=True, counters=["power.draw"])}
    tr.pre_test = TestScenario(name="pre", test_runs=[make_test_run("pre", tmp_path)])
    tr.post_test = TestScenario(name="post", test_runs=[make_test_run("post", tmp_path)])

    strategy_fixture.gen_exec_command()
    lines = (tr.output_path / "cloudai_sbatch_script.sh").read_text().splitlines()

    start, end = lines.index("    cloudai_telemetry_mark start"), lines.index("    cloudai_telemetry_mark end")
    assert lines[start - 1] == "if [ $PRE_TEST_SUCCESS -eq 1 ]; then"
    assert not any("_test/" in line for line in lines[start:end])
    assert any("/post_test/" in line for line in lines[end:])
    assert sum("cloudai_telemetry_mark start" in line for line in lines) == 1


def test_workload_can_narrow_the_telemetry_window(slurm_system: SlurmSystem, testrun_fixture: TestRun):
    class ServerThenBench(MySlurmCommandGenStrategy):
        def _gen_srun_command(self) -> str:
            return "\n".join(["srun server &", *self._telemetry_window("srun bench"), "kill %1"])

    testrun_fixture.telemetry = {"nvidia_smi": NvidiaSmiTelemetryConfig(enable=True, counters=["power.draw"])}
    strategy = ServerThenBench(slurm_system, testrun_fixture)

    strategy.gen_exec_command()
    lines = (testrun_fixture.output_path / "cloudai_sbatch_script.sh").read_text().splitlines()

    start = lines.index("srun server &")
    assert lines[start : start + 5] == [
        "srun server &",
        "cloudai_telemetry_mark start",
        "srun bench",
        "cloudai_telemetry_mark end",
        "kill %1",
    ]
    assert sum("cloudai_telemetry_mark start" in line for line in lines) == 1

    testrun_fixture.telemetry = {}
    assert strategy._gen_srun_command() == "srun server &\nsrun bench\nkill %1"


def test_each_telemetry_table_has_its_own_sampler(strategy_fixture: SlurmCommandGenStrategy):
    # Two tables of the same source: "gpus" names its source with `type`, "nvidia_smi" is the source's own name.
    strategy_fixture.test_run.telemetry = {
        "nvidia_smi": NvidiaSmiTelemetryConfig(enable=True, counters=["power.draw"]),
        "gpus": NvidiaSmiTelemetryConfig(type="nvidia_smi", enable=True, counters=["utilization.gpu"]),
    }
    telemetry = strategy_fixture.test_run.output_path.absolute() / "telemetry"

    lines = write_sbatch(strategy_fixture)

    samplers = [line for line in lines if "nvidia-smi --query-gpu" in line]
    assert len(samplers) == 2
    assert f"--job-name=cloudai-telemetry-nvidia_smi --output={telemetry}/nvidia_smi/node-%N.csv" in samplers[0]
    assert f"--job-name=cloudai-telemetry-gpus --output={telemetry}/gpus/node-%N.csv" in samplers[1]
    assert f"mkdir -p {telemetry}/nvidia_smi {telemetry}/gpus" in lines
    assert any("-ge 4 ] && break" in line for line in lines)  # two nodes, two tables
    assert not telemetry.exists(), "generating a script must not touch the run directory's telemetry"


@pytest.mark.parametrize(
    "workload,exit_code,steps_listed,scancel_works,unlisted_sampler",
    [
        ("srun workload", 0, True, True, False),
        ("(exit 5)", 5, True, True, False),
        ("srun workload\nexit 3", 3, True, True, False),
        ("(exit 5)", 5, False, True, False),
        ("(exit 5)", 5, True, False, False),
        ("(exit 5)", 5, True, True, True),
    ],
    ids=[
        "success",
        "failure",
        "exit in the workload block",
        "steps cannot be listed",
        "scancel fails",
        "a sampler step is not listed",
    ],
)
def test_generated_script_closes_the_window_and_keeps_the_exit_code(
    strategy_fixture: SlurmCommandGenStrategy,
    tmp_path: Path,
    workload: str,
    exit_code: int,
    steps_listed: bool,
    scancel_works: bool,
    unlisted_sampler: bool,
):
    tr = strategy_fixture.test_run
    tr.telemetry = {"nvidia_smi": NvidiaSmiTelemetryConfig(enable=True, counters=["power.draw"])}
    if unlisted_sampler:
        # A second sampler whose step the squeue stand-in below never lists.
        tr.telemetry["gpus"] = NvidiaSmiTelemetryConfig(type="nvidia_smi", enable=True, counters=["utilization.gpu"])
    strategy_fixture._write_sbatch_script(workload)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Stands in for srun. For a sampler step it writes a first sample for both nodes and then, like a sampler,
    # runs until it is signalled; the test fails on its timeout if the script does not stop it.
    srun = bin_dir / "srun"
    srun.write_text(
        "#!/bin/bash\n"
        'for arg in "$@"; do case "$arg" in --output=*node-%N.csv) out="${arg#--output=}"; '
        'echo sample > "${out/\\%N/node1}"; echo sample > "${out/\\%N/node2}";; '
        '--job-name=*) name="${arg#--job-name=cloudai-telemetry-}";; esac; done\n'
        f'if [ -n "$out" ]; then echo $$ > {tmp_path}/$name.pid; exec sleep 60; fi\n'
    )
    srun.chmod(0o755)
    squeue = bin_dir / "squeue"
    steps = "echo '7.0 workload'; echo '7.1 cloudai-telemetry-nvidia_smi'" if steps_listed else "exit 1"
    squeue.write_text(f"#!/bin/bash\n{steps}\n")
    squeue.chmod(0o755)
    scancel = bin_dir / "scancel"
    # Stands in for scancel: ends the sampler step, or fails and leaves it running.
    end_step = f"kill $(cat {tmp_path}/nvidia_smi.pid)" if scancel_works else "exit 1"
    scancel.write_text(f'#!/bin/bash\necho "$@" > {tmp_path}/scancelled\n{end_step}\n')
    scancel.chmod(0o755)

    result = subprocess.run(
        ["bash", str(tr.output_path / "cloudai_sbatch_script.sh")],
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert result.returncode == exit_code, result.stderr
    window = (tr.output_path / "telemetry" / "window.toml").read_text().splitlines()
    assert [line.split(" = ")[0] for line in window] == ["num_nodes", "start", "end"]
    if steps_listed:
        assert (tmp_path / "scancelled").read_text() == "--signal=TERM 7.1\n"
    else:
        assert not (tmp_path / "scancelled").exists()
    assert sorted(path.name for path in (tr.output_path / "telemetry" / "nvidia_smi").glob("*.csv")) == [
        "node-node1.csv",
        "node-node2.csv",
    ]


def test_telemetry_paths_are_quoted(strategy_fixture: SlurmCommandGenStrategy, tmp_path: Path):
    tr = strategy_fixture.test_run
    tr.output_path = tmp_path / "run[1]"
    tr.output_path.mkdir()
    tr.telemetry = {"nvidia_smi": NvidiaSmiTelemetryConfig(enable=True, counters=["power.draw"])}

    lines = write_sbatch(strategy_fixture)

    telemetry = tr.output_path.absolute() / "telemetry"
    assert f"rm -rf '{telemetry}'" in lines
    assert f"mkdir -p '{telemetry}/nvidia_smi'" in lines
    assert any(f"> '{telemetry}/window.toml'" in line for line in lines)
    assert any(f"--output='{telemetry}/nvidia_smi'/node-%N.csv" in line for line in lines)


def test_telemetry_sampler_follows_nodelist_and_extra_srun_args(slurm_system: SlurmSystem, testrun_fixture: TestRun):
    testrun_fixture.nodes = ["node1", "node2"]
    testrun_fixture.extra_srun_args = "--extra"
    testrun_fixture.telemetry = {"nvidia_smi": NvidiaSmiTelemetryConfig(enable=True, counters=["power.draw"])}

    lines = write_sbatch(MySlurmCommandGenStrategy(slurm_system, testrun_fixture))

    sampler = next(line for line in lines if "nvidia-smi --query-gpu" in line)
    assert sampler.startswith("srun --export=ALL --mpi=none --overlap --extra --ntasks=2 --ntasks-per-node=1 ")
