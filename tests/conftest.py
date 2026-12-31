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

import csv
import subprocess
from pathlib import Path
from typing import Callable

import pytest
import toml
import yaml

from cloudai.core import CommandGenStrategy, GitRepo, TestRun, TestScenario
from cloudai.models.scenario import ReportConfig, TestRunDetails
from cloudai.models.workload import CmdArgs, TestDefinition
from cloudai.reporter import DSEReporter
from cloudai.systems.kubernetes import KubernetesSystem
from cloudai.systems.runai import RunAISystem
from cloudai.systems.slurm import SlurmGroup, SlurmPartition, SlurmSystem
from cloudai.systems.slurm.slurm_metadata import SlurmJobMetadata
from cloudai.systems.standalone import StandaloneSystem
from cloudai.workloads.nccl_test.nccl import NCCLCmdArgs, NCCLTestDefinition


@pytest.fixture
def codegen_repo(tmp_path: Path) -> tuple[GitRepo, Callable[..., str]]:
    path = tmp_path / "research"
    path.mkdir()

    def git(*args: str) -> str:
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=CloudAI Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            cwd=path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-b", "main")
    (path / "kernel.py").write_text("value = 1\n")
    (path / "evaluate.py").write_text("# fixed evaluator\n")
    git("add", ".")
    git("commit", "-m", "baseline")
    return GitRepo(
        url="https://github.com/example/research.git",
        commit=git("rev-parse", "HEAD"),
        editable=True,
        modifiable_files=["kernel.py"],
        frozen_files=["evaluate.py"],
        installed_path=path,
        mount_as="/workspace/research",
    ), git


@pytest.fixture(scope="session", autouse=True)
def cleanup():
    yield

    for f in {"env_vars.sh", "hostfile.txt", "start_server_wrapper.sh"}:
        (Path.cwd() / f).unlink(missing_ok=True)


@pytest.fixture
def write_parseable_test() -> Callable[[Path, str], None]:
    def write(path: Path, name: str) -> None:
        path.write_text(
            f'name = "{name}"\ndescription = "{name}"\ntest_template_name = "Sleep"\n\n[cmd_args]\nseconds = 1\n'
        )

    return write


@pytest.fixture
def write_unregistered_agent_test() -> Callable[[Path, str], None]:
    def write(path: Path, name: str) -> None:
        path.write_text(
            f'name = "{name}"\n'
            f'description = "{name}"\n'
            'test_template_name = "Sleep"\n'
            'agent = "agent_from_an_extra_nobody_installed"\n'
            "\n"
            "[cmd_args]\n"
            "seconds = 1\n"
        )

    return write


@pytest.fixture
def write_scenario() -> Callable[[Path, str], None]:
    def write(path: Path, test_name: str) -> None:
        path.write_text(f'name = "{path.stem}"\n\n[[Tests]]\nid = "Tests.1"\ntest_name = "{test_name}"\n')

    return write


@pytest.fixture
def slurm_system(tmp_path: Path) -> SlurmSystem:
    system = SlurmSystem(
        name="test_system",
        install_path=tmp_path / "install",
        output_path=tmp_path / "output",
        cache_docker_images_locally=True,
        default_partition="main",
        gpus_per_node=8,
        status_retry_pause_seconds=0,
        partitions=[
            SlurmPartition(
                name="main",
                groups=[
                    SlurmGroup(name="group1", nodes=["node-[033-048]"]),
                    SlurmGroup(name="group2", nodes=["node-[049-064]"]),
                ],
            ),
            SlurmPartition(
                name="backup",
                groups=[
                    SlurmGroup(name="group1", nodes=["node0[1-4]"]),
                    SlurmGroup(name="group2", nodes=["node0[5-8]"]),
                ],
            ),
        ],
    )
    system.scheduler = "slurm"
    system.monitor_interval = 0
    system.supports_gpu_directives_cache = True
    return system


@pytest.fixture
def k8s_system(tmp_path: Path) -> KubernetesSystem:
    kube_config = tmp_path / "kubeconfig"
    config = {
        "apiVersion": "v1",
        "kind": "Config",
        "current-context": "test-context",
        "clusters": [{"name": "test-cluster", "cluster": {"server": "https://test-server:6443"}}],
        "contexts": [{"name": "test-context", "context": {"cluster": "test-cluster", "user": "test-user"}}],
        "users": [{"name": "test-user", "user": {"token": "test-token"}}],
    }
    kube_config.write_text(yaml.dump(config))

    system = KubernetesSystem(
        name="test_kubernetes_system",
        install_path=tmp_path / "install",
        output_path=tmp_path / "output",
        scheduler="kubernetes",
        global_env_vars={},
        monitor_interval=1,
        gpus_per_node=8,
        use_host_network=True,
        default_namespace="test-namespace",
        kube_config_path=kube_config,
    )
    return system


@pytest.fixture
def runai_system(tmp_path: Path) -> RunAISystem:
    system = RunAISystem(
        name="test_runai_system",
        install_path=tmp_path / "install",
        output_path=tmp_path / "output",
        base_url="http://runai.example.com",
        app_id="test_app_id",
        app_secret="test_app_secret",
        project_id="test_project_id",
        cluster_id="test_cluster_id",
        scheduler="runai",
        global_env_vars={},
        monitor_interval=60,
        user_email="test_user@example.com",
    )
    return system


@pytest.fixture
def standalone_system(tmp_path: Path) -> StandaloneSystem:
    return StandaloneSystem(
        name="standalone",
        scheduler="standalone",
        install_path=tmp_path / "install",
        output_path=tmp_path / "output",
    )


@pytest.fixture
def base_tr(tmp_path: Path) -> TestRun:
    return TestRun(
        name="tr-name",
        test=TestDefinition(name="n", description="d", test_template_name="tt", cmd_args=CmdArgs()),
        num_nodes=1,
        nodes=[],
        output_path=tmp_path / "output" / "tr-name",
    )


def create_test_directories(slurm_system: SlurmSystem, test_run: TestRun) -> None:
    test_dir = slurm_system.output_path / test_run.name
    for iteration in range(test_run.iterations):
        folder = test_dir / str(iteration)
        folder.mkdir(exist_ok=True, parents=True)
        if test_run.is_dse_job:
            with open(folder / "trajectory.csv", "w") as _f_csv:
                csw_writer = csv.writer(_f_csv)
                csw_writer.writerow(["step", "action", "reward", "observation"])

                for step in range(test_run.test.agent_steps):
                    step_folder = folder / str(step)
                    step_folder.mkdir(exist_ok=True, parents=True)
                    trd = TestRunDetails.from_test_run(test_run, "", "")
                    csw_writer.writerow([step, {}, step * 2.1, [step]])
                    with open(step_folder / CommandGenStrategy.TEST_RUN_DUMP_FILE_NAME, "w") as _f_trd:
                        toml.dump(trd.model_dump(), _f_trd)


@pytest.fixture
def benchmark_tr(slurm_system: SlurmSystem) -> TestRun:
    test_definition = NCCLTestDefinition(
        name="nccl",
        description="NCCL test",
        test_template_name="NcclTest",
        cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
    )
    tr = TestRun(name="benchmark", test=test_definition, num_nodes=1, nodes=["node1"], iterations=3)
    create_test_directories(slurm_system, tr)
    return tr


@pytest.fixture
def dse_tr(slurm_system: SlurmSystem) -> TestRun:
    test_definition = NCCLTestDefinition(
        name="nccl",
        description="NCCL test",
        test_template_name="NcclTest",
        cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
        extra_env_vars={"VAR1": ["value1", "value2"]},
        agent_steps=12,
    )

    tr = TestRun(name="dse", test=test_definition, num_nodes=1, nodes=["node1"], iterations=12)
    create_test_directories(slurm_system, tr)
    return tr


@pytest.fixture
def nccl_tr(tmp_path: Path) -> TestRun:
    test = NCCLTestDefinition(
        name="nccl",
        description="desc",
        test_template_name="t",
        cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
    )
    tr = TestRun(name="nccl_test", test=test, num_nodes=2, nodes=[], output_path=tmp_path)

    stdout_content = """# Rank  0 Group  0 Pid 1000 on node1 device  0 [0xaa] NVIDIA H100
# Rank  1 Group  0 Pid 1001 on node1 device  1 [0xbb] NVIDIA H100
# Rank  2 Group  0 Pid 1002 on node1 device  2 [0xcc] NVIDIA H100
# Rank  3 Group  0 Pid 1003 on node1 device  3 [0xdd] NVIDIA H100
# Rank  4 Group  0 Pid 1004 on node1 device  4 [0xee] NVIDIA H100
# Rank  5 Group  0 Pid 1005 on node1 device  5 [0xff] NVIDIA H100
# Rank  6 Group  0 Pid 1006 on node1 device  6 [0x11] NVIDIA H100
# Rank  7 Group  0 Pid 1007 on node1 device  7 [0x22] NVIDIA H100
# Rank  8 Group  0 Pid 2000 on node2 device  0 [0xaa] NVIDIA H100
# Rank  9 Group  0 Pid 2001 on node2 device  1 [0xbb] NVIDIA H100
# Rank 10 Group  0 Pid 2002 on node2 device  2 [0xcc] NVIDIA H100
# Rank 11 Group  0 Pid 2003 on node2 device  3 [0xdd] NVIDIA H100
# Rank 12 Group  0 Pid 2004 on node2 device  4 [0xee] NVIDIA H100
# Rank 13 Group  0 Pid 2005 on node2 device  5 [0xff] NVIDIA H100
# Rank 14 Group  0 Pid 2006 on node2 device  6 [0x11] NVIDIA H100
# Rank 15 Group  0 Pid 2007 on node2 device  7 [0x22] NVIDIA H100
#
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
     1000000       1000000     float     sum      -1    1.11   10.10   20.20      0    1.12   10.11   20.21      0
     2000000       2000000     float     sum      -1    2.22   20.20   30.30      0    2.23   20.21   30.31      0
     12000000      12000000     float     sum      -1   13.13  120.30  130.40      0   13.14  120.31  130.41      0
# Avg bus bandwidth    : 111.111
"""
    (tr.output_path / "stdout.txt").write_text(stdout_content)

    return tr


@pytest.fixture
def recorded_reader_report(dse_tr, slurm_system):
    dse_tr.iterations = 1
    directory = slurm_system.output_path / dse_tr.name / "0"
    for step in (0, 1):
        step_dir = directory / str(step)
        (step_dir / "stdout.txt").write_text("# Out of bounds values# Avg bus bandwidth")
        job = SlurmJobMetadata(
            job_id=12345,
            name=step_dir.name,
            state="COMPLETED",
            start_time="2026-03-24T12:00:00",
            end_time="2026-03-24T12:05:00",
            elapsed_time_sec=60,
            exit_code="0:0",
            srun_cmd="srun echo test",
            test_cmd="echo test",
            is_single_sbatch=False,
            job_root=step_dir,
            job_steps=[],
        )
        (step_dir / "slurm-job.toml").write_text(toml.dumps(job.model_dump(mode="json")))
    reporter = DSEReporter(
        slurm_system,
        TestScenario(name="reader-scenario", test_runs=[dse_tr]),
        slurm_system.output_path,
        ReportConfig(),
    )
    reporter.load_test_runs()
    return reporter, directory
