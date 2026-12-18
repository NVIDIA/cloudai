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
import re
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
import toml
from pydantic import ValidationError

from cloudai.core import BaseJob, JobIdRetrievalError, TestRun
from cloudai.models.scenario import ReportConfig
from cloudai.systems.slurm import (
    SlurmAPIConfig,
    SlurmCommandGenStrategy,
    SlurmJob,
    SlurmNode,
    SlurmNodeState,
    SlurmSystem,
    parse_node_list,
)
from cloudai.systems.slurm.docker_image_cache_manager import DockerImageCacheManager
from cloudai.systems.slurm.slurm_metadata import SlurmStepMetadata
from cloudai.systems.slurm.slurm_rest_client import SlurmRestClient
from cloudai.workloads.nccl_test import NCCLCmdArgs, NCCLTestDefinition


@pytest.fixture(params=["v0.0.38", "v0.0.40", "v0.0.41", "v0.0.42"])
def rest_slurm_api_config(request: pytest.FixtureRequest) -> SlurmAPIConfig:
    return SlurmAPIConfig(
        url="https://slurm.example.com/",
        version=request.param,
        headers={
            "X-SLURM-USER-NAME": "${SLURM_USER}",
            "X-SLURM-USER-TOKEN": "${SLURM_JWT}",
        },
        verify_certs=False,
    )


@pytest.fixture
def rest_slurm_system(slurm_system: SlurmSystem, rest_slurm_api_config: SlurmAPIConfig) -> SlurmSystem:
    slurm_system.slurm_api = rest_slurm_api_config
    return slurm_system


@pytest.mark.parametrize(
    "import_args,expected_minutes",
    [
        ([], None),
        (["--time=00:20:30"], 21),
        (["-t 20"], 20),
        (["-t20"], 20),
        (["--time=0"], 0),
    ],
)
def test_slurm_api_import_time_limit(
    rest_slurm_system: SlurmSystem,
    rest_slurm_api_config: SlurmAPIConfig,
    import_args: list[str],
    expected_minutes: int | None,
):
    system = rest_slurm_system
    system.supports_gpu_directives_cache = False
    system.extra_sbatch_args = ["--segment 2", "--time=02:00:00"]
    system.docker_image_import_extra_sbatch_args = [*import_args, '--reservation "-t"']
    system.install_path.mkdir(parents=True, exist_ok=True)
    script_path, _ = DockerImageCacheManager(system)._write_import_script(
        "docker.io/hello-world", system.install_path / "image.sqsh"
    )

    with patch.object(SlurmRestClient, "_request", return_value={"job_id": 123}) as request:
        assert system.submit_sbatch(script_path, "Docker image import") == 123

    job = request.call_args.kwargs["payload"]["job"]
    assert job["reservation"] == "-t"
    if expected_minutes is None:
        assert "time_limit" not in job
    else:
        expected = (
            expected_minutes
            if rest_slurm_api_config.version == "v0.0.38"
            else {"set": True, "number": expected_minutes}
        )
        assert job["time_limit"] == expected


def test_slurm_api_request_expands_headers(
    rest_slurm_system: SlurmSystem, rest_slurm_api_config: SlurmAPIConfig, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SLURM_USER", "cloudai")
    monkeypatch.setenv("SLURM_JWT", "secret")
    response = Mock()
    response.json.return_value = {"nodes": [], "errors": [], "warnings": []}

    with patch("cloudai.systems.slurm.slurm_rest_client.requests.request", return_value=response) as request:
        rest_slurm_system._rest_client.get_nodes()

    request.assert_called_once_with(
        "GET",
        f"https://slurm.example.com/slurm/{rest_slurm_api_config.version}/nodes/",
        headers={"X-SLURM-USER-NAME": "cloudai", "X-SLURM-USER-TOKEN": "secret"},
        json=None,
        timeout=30,
        verify=False,
    )


@pytest.mark.parametrize(
    "memory,megabytes", [("0", 0), ("64", 64), ("1025K", 2), ("2M", 2), ("8g", 8192), ("1T", 1048576)]
)
@pytest.mark.parametrize("gpus_per_node", [True, False])
@pytest.mark.parametrize("open_mode", ["append", "truncate"])
@pytest.mark.parametrize(
    "distribution,distribution_environment",
    [
        ("block", {"SLURM_DISTRIBUTION": "block"}),
        ("plane=4", {"SLURM_DISTRIBUTION": "plane", "SLURM_DIST_PLANESIZE": "4"}),
        ("arbitrary", {"SLURM_DISTRIBUTION": "arbitrary", "SLURM_ARBITRARY_NODELIST": "node[01-02]"}),
    ],
)
def test_submit_job_through_slurm_api(
    rest_slurm_system: SlurmSystem,
    rest_slurm_api_config: SlurmAPIConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gpus_per_node: bool,
    distribution: str,
    distribution_environment: dict[str, str],
    memory: str,
    megabytes: int,
    open_mode: str,
):
    monkeypatch.setenv("CLOUDAI_TEST_SESSION_ENV", "preserved")
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "1")
    monkeypatch.setenv("SLURM_DISTRIBUTION", "cyclic")
    if gpus_per_node:
        monkeypatch.setenv("SLURM_GPUS_PER_NODE", "1")
    else:
        monkeypatch.delenv("SLURM_GPUS_PER_NODE", raising=False)
    script = """#!/bin/bash
# generated by CloudAI
#SBATCH --job-name=rest-test --output=/shared/stdout.txt
#SBATCH --error=/shared/stderr.txt
#SBATCH --partition=gpu
#SBATCH --account=cloudai
#SBATCH --reservation=nightly
#SBATCH --distribution=block
#SBATCH -N 2
#SBATCH --nodelist=node[01-02]
#SBATCH --exclude=node03,node04
#SBATCH --gpus-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:20:30
#SBATCH --exclusive
#SBATCH --open-mode=append
#SBATCH --mem=MEMORY

srun --container-image=image.sqsh benchmark
""".replace("MEMORY", memory)
    if not gpus_per_node:
        script = script.replace("#SBATCH --gpus-per-node=8\n", "")
    script = script.replace("--distribution=block", f"--distribution={distribution}")
    script = script.replace("--open-mode=append", f"--open-mode={open_mode}")
    script_path = tmp_path / "job.sbatch"
    script_path.write_text(script)

    with patch.object(SlurmRestClient, "_request", return_value={"job_id": 123}) as request:
        job_id = rest_slurm_system.submit_job(f"sbatch {script_path}", "rest-test")

    assert job_id == 123
    payload = request.call_args.kwargs["payload"]
    expected_environment = {**os.environ, "SLURM_NTASKS_PER_NODE": "8"}
    if gpus_per_node:
        expected_environment["SLURM_GPUS_PER_NODE"] = "8"
    if rest_slurm_api_config.version in {"v0.0.38", "v0.0.40"}:
        expected_environment.update(distribution_environment)
    expected_job = {
        "name": "rest-test",
        "standard_output": "/shared/stdout.txt",
        "standard_error": "/shared/stderr.txt",
        "partition": "gpu",
        "account": "cloudai",
        "reservation": "nightly",
        "distribution": distribution,
        "nodes": [2, 2],
        "required_nodes": "node[01-02]",
        "excluded_nodes": "node03,node04",
        "gres": "gpu:8",
        "tasks_per_node": 8,
        "time_limit": 21,
        "exclusive": "exclusive",
        "open_mode": open_mode,
        "memory_per_node": megabytes,
        "current_working_directory": str(tmp_path),
        "environment": expected_environment,
    }
    if rest_slurm_api_config.version == "v0.0.38":
        expected_payload = {"script": script, "job": expected_job}
    else:
        expected_job.update(
            nodes="2-2",
            time_limit={"set": True, "number": 21},
            memory_per_node={"set": True, "number": megabytes},
            open_mode=[open_mode.upper()],
            environment=[f"{name}={value}" for name, value in expected_environment.items()],
            required_nodes=["node01", "node02"],
            excluded_nodes=["node03", "node04"],
            tres_per_node="gres:gpu:8",
            script=script,
        )
        del expected_job["gres"]
        expected_payload = {"job": expected_job}
    assert payload == expected_payload


@pytest.mark.parametrize("directive", ["--qos=high", "--mem=1.5G", "--mem=-1"])
def test_slurm_api_rejects_unsupported_sbatch_directive(rest_slurm_system: SlurmSystem, tmp_path: Path, directive: str):
    script_path = tmp_path / "job.sbatch"
    script_path.write_text(f"#!/bin/bash\n#SBATCH {directive}\nsrun true\n")

    with (
        patch.object(SlurmRestClient, "_request") as request,
        pytest.raises(JobIdRetrievalError, match="Failed to submit job through Slurm REST API"),
    ):
        rest_slurm_system.submit_sbatch(script_path, "rest-test")

    request.assert_not_called()


def test_slurm_api_rejects_non_sbatch_launcher(rest_slurm_system: SlurmSystem):
    with pytest.raises(JobIdRetrievalError, match="Failed to submit job through Slurm REST API"):
        rest_slurm_system.submit_job("python launcher.py", "launcher")


@pytest.mark.parametrize("accounting", [False, True])
@pytest.mark.parametrize(
    "state,exit_code,expected_exit_code,start,end",
    [
        ("FAILED", 256, "1:0", 100, 120),
        ("CANCELLED", 15, "0:15", 100, 120),
        ("COMPLETED", 0, "0:0", 100, 120),
        ("PENDING", 0, "0:0", 0, 0),
        ("RUNNING", 0, "0:0", 100, 0),
    ],
)
def test_slurm_api_job_lifecycle(
    rest_slurm_system: SlurmSystem,
    state: str,
    exit_code: int,
    expected_exit_code: str,
    start: int,
    end: int,
    accounting: bool,
    monkeypatch: pytest.MonkeyPatch,
    rest_slurm_api_config: SlurmAPIConfig,
):
    monkeypatch.setenv("SLURM_USER", "test-user")
    monkeypatch.setenv("SLURM_JWT", "test-token")
    response = {
        "meta": {"slurm": {"cluster": "rest-cluster"}},
        "jobs": [
            {
                "job_id": 42,
                "name": "rest-test",
                "job_state": state,
                "exit_code": exit_code,
                "start_time": start,
                "end_time": end,
                "nodes": "node[01-02]",
            }
        ],
    }
    if rest_slurm_api_config.version != "v0.0.38":
        return_code, signal = (int(value) for value in expected_exit_code.split(":"))
        exit_status = {"FAILED": "ERROR", "CANCELLED": "SIGNALED", "COMPLETED": "SUCCESS"}.get(state, "PENDING")
        response["jobs"][0].update(
            job_state=[state, "COMPLETING"] if state != "PENDING" else [state],
            exit_code={
                "status": exit_status,
                "return_code": {"set": bool(end), "infinite": False, "number": return_code},
                "signal": {"id": {"set": bool(end), "infinite": False, "number": signal}},
            },
            start_time={"set": bool(start), "infinite": False, "number": start},
            end_time={"set": bool(end), "infinite": False, "number": end},
        )
    if accounting:
        accounting_job = response["jobs"][0].copy()
        accounting_job.update(
            state={"current": accounting_job.pop("job_state")},
            time={"start": accounting_job.pop("start_time"), "end": accounting_job.pop("end_time")},
            cluster="rest-cluster",
            submit_line="sbatch job.sbatch",
        )
        response = {"jobs": [accounting_job]}
    found = Mock(status_code=200)
    found.json.return_value = response
    missing = Mock(status_code=404)
    missing.json.return_value = {"errors": [{"error_number": 2017}]}
    responses = [missing, found] if accounting else [found]
    job = SlurmJob(test_run=Mock(), id=42)

    with patch("cloudai.systems.slurm.slurm_rest_client.requests.request", side_effect=responses * 4) as request:
        assert rest_slurm_system.is_job_running(job) is (state == "RUNNING")
        assert rest_slurm_system.is_job_completed(job) is (state not in {"PENDING", "RUNNING"})
        assert rest_slurm_system.complete_job(job) == ["node01", "node02"]
        metadata = rest_slurm_system.get_job_status(job)

    services = ["slurm", "slurmdb"] if accounting else ["slurm"]
    expected_requests = [
        ("GET", f"https://slurm.example.com/{service}/{rest_slurm_api_config.version}/job/42") for service in services
    ]
    assert [item.args[:2] for item in request.call_args_list] == expected_requests * 4
    assert [(item.step_id, item.name, item.state) for item in metadata] == [("", "rest-test", state)]
    assert metadata[0].exit_code == expected_exit_code
    assert metadata[0].elapsed_time_sec == max(end - start, 0)
    assert metadata[0].start_time == ("1970-01-01T00:01:40Z" if start else "")
    assert metadata[0].end_time == ("1970-01-01T00:02:00Z" if end else "")
    assert metadata[0].cluster_name == "rest-cluster"
    assert metadata[0].submit_line == ("sbatch job.sbatch" if accounting else "")


def test_slurm_api_missing_accounting_records(rest_slurm_system: SlurmSystem):
    client = rest_slurm_system._rest_client
    with (
        patch.object(client, "_request", return_value={"jobs": []}) as request,
        patch("cloudai.systems.slurm.slurm_rest_client.time.sleep") as sleep,
        pytest.raises(RuntimeError, match="absent from both live and accounting records"),
    ):
        client.get_job_state(42, retry_threshold=2)

    assert request.call_args_list == [
        call("GET", "slurm", "job/42", retry_threshold=2),
        call("GET", "slurmdb", "job/42", retry_threshold=2),
        call("GET", "slurmdb", "job/42", retry_threshold=2),
    ]
    sleep.assert_called_once_with(client._retry_pause_seconds)


def test_slurm_api_nodes_cancel_and_validation(rest_slurm_system: SlurmSystem, rest_slurm_api_config: SlurmAPIConfig):
    nodes_response = {
        "nodes": [
            {
                "name": "node01",
                "partitions": ["main"],
                "state": "idle",
                "state_flags": ["DRAIN"],
                "gres": "gpu:8",
            },
            {
                "name": "node02",
                "partitions": ["main", "backup"],
                "state": "allocated",
                "state_flags": [],
            },
        ]
    }
    jobs_response = {
        "jobs": [
            {
                "job_id": 42,
                "partition": "main",
                "job_state": "RUNNING",
                "nodes": "node02",
                "user_name": "cloudai",
            }
        ]
    }
    if rest_slurm_api_config.version != "v0.0.38":
        for node in nodes_response["nodes"]:
            node["state"] = [node["state"].upper(), *node.pop("state_flags")]
        jobs_response["jobs"][0]["job_state"] = ["RUNNING", "CONFIGURING"]

    def request(_method: str, service: str, path: str, **_kwargs):
        if service == "slurm" and path == "nodes/":
            return nodes_response
        if service == "slurm" and path == "jobs/":
            return jobs_response
        return {}

    rest_slurm_system.supports_gpu_directives_cache = None
    with (
        patch.object(SlurmRestClient, "_request", side_effect=request) as rest_request,
    ):
        assert rest_slurm_system.supports_gpu_directives is True
        assert [(node.name, node.partition, node.state) for node in rest_slurm_system.nodes_from_sinfo()] == [
            ("node01", "main", SlurmNodeState.DRAINED),
            ("node02", "main", SlurmNodeState.ALLOCATED),
            ("node02", "backup", SlurmNodeState.ALLOCATED),
        ]
        assert rest_slurm_system.nodes_from_squeue() == [
            SlurmNode(name="node02", partition="main", state=SlurmNodeState.ALLOCATED, user="cloudai")
        ]
        rest_slurm_system.scancel(42)
        rest_slurm_system.validate_install_environment()

    assert rest_request.call_args_list[-2:] == [
        call("DELETE", "slurm", "job/42"),
        call("GET", "slurm", "ping/"),
    ]


def test_slurm_api_validation_requires_git(rest_slurm_system: SlurmSystem):
    with (
        patch("cloudai.systems.slurm.slurm_system.shutil.which", return_value=None),
        pytest.raises(EnvironmentError, match="Required binary 'git' is not installed"),
    ):
        rest_slurm_system.validate_install_environment()


@patch("cloudai.systems.slurm.slurm_system.CommandShell.execute")
def test_submit_job_returns_parsed_job_id(mock_execute: Mock, slurm_system: SlurmSystem):
    process = Mock()
    process.communicate.return_value = ("Submitted batch job 123", "")
    mock_execute.return_value = process

    assert slurm_system.submit_job("sbatch script.sh", "test") == 123
    mock_execute.assert_called_once_with("sbatch script.sh")


@patch("cloudai.systems.slurm.slurm_system.CommandShell.execute")
def test_submit_job_raises_semantic_error(mock_execute: Mock, slurm_system: SlurmSystem):
    process = Mock()
    process.communicate.return_value = ("", "submission failed")
    mock_execute.return_value = process

    with pytest.raises(JobIdRetrievalError, match="Failed to retrieve job ID"):
        slurm_system.submit_job("sbatch script.sh", "test")


@pytest.mark.parametrize(
    "squeue_output,expected_nodes",
    [
        ("", []),
        ("partition|RUNNING|nodeA[001-002]|user", ["nodeA001", "nodeA002"]),
        (
            "p|RUNNING|nodeA[001-002]|user\np|RUNNING|nodeA[003-004]|user",
            ["nodeA001", "nodeA002", "nodeA003", "nodeA004"],
        ),
        ("partition|||user", []),  # nodes were not assigned yet
    ],
)
def test_nodes_from_squeue(slurm_system: SlurmSystem, squeue_output: str, expected_nodes: list[str]):
    with patch("cloudai.systems.slurm.SlurmSystem.fetch_command_output", return_value=(squeue_output, "")):
        nodes = slurm_system.nodes_from_squeue()
        assert [n.name for n in nodes] == expected_nodes
        assert all(n.state == SlurmNodeState.ALLOCATED for n in nodes)
        assert all(n.user == "user" for n in nodes)


def test_nodes_from_sinfo(slurm_system: SlurmSystem) -> None:
    sinfo_output = """main|inval||node-036
    main|drain||node-[045-046,059,061-062]
    main|resv||node-[034-035]
    main|alloc|user|node-[033,037-044,047-058,060,063-064]
    backup|idle|Unknown|node[01-08]
    empty_queue|||
    invalid_line
    """
    with patch("cloudai.systems.slurm.SlurmSystem.fetch_command_output", return_value=(sinfo_output, "")):
        all_nodes = slurm_system.nodes_from_sinfo()

    all_nodes_set = set(all_nodes)

    specs = {
        "inval": ("node-036", SlurmNodeState.INVALID_REGISTRATION, "", "main"),
        "drain": ("node-[045-046,059,061-062]", SlurmNodeState.DRAINED, "", "main"),
        "resv": ("node-[034-035]", SlurmNodeState.RESERVED, "", "main"),
        "alloc": ("node-[033,037-044,047-058,060,063-064]", SlurmNodeState.ALLOCATED, "user", "main"),
        "idle": ("node[01-08]", SlurmNodeState.IDLE, "Unknown", "backup"),
    }
    node_count = 0
    diff = all_nodes_set
    for key, (nodelist, state, user, partition) in specs.items():
        nodes = [
            SlurmNode(name=name, partition=partition, state=state, user=user) for name in parse_node_list(nodelist)
        ]
        node_count += len(nodes)
        for node in nodes:
            assert node in all_nodes_set, f"{key} node {node} not found in nodes"
        diff -= set(nodes)

    assert len(diff) == 0, f"Nodes not found in specs: {diff}"
    assert len(all_nodes) == node_count, f"Parsed {len(all_nodes)} nodes, expected {node_count}"


def test_update_nodes_state_and_user(slurm_system: SlurmSystem) -> None:
    for partition in slurm_system.partitions:
        partition.slurm_nodes.clear()

    assert len(slurm_system.partitions) == 2
    assert len(slurm_system.partitions[0].slurm_nodes) == 0
    assert len(slurm_system.partitions[1].slurm_nodes) == 0

    # insert new is False by default
    node = SlurmNode(name="node-036", partition="main", state=SlurmNodeState.IDLE)
    slurm_system.update_nodes_state_and_user([node])
    assert len(slurm_system.partitions[0].slurm_nodes) == 0
    assert len(slurm_system.partitions[1].slurm_nodes) == 0

    slurm_system.update_nodes_state_and_user([node], insert_new=True)
    assert len(slurm_system.partitions[0].slurm_nodes) == 1
    assert slurm_system.partitions[0].slurm_nodes[0] == node

    # existing is updated by default
    upd_node = SlurmNode(name="node-036", partition="main", state=SlurmNodeState.DRAINED)
    assert slurm_system.partitions[0].slurm_nodes[0].state != upd_node.state
    slurm_system.update_nodes_state_and_user([upd_node])
    assert slurm_system.partitions[0].slurm_nodes[0].state == upd_node.state

    # update non-default partition, previous state is preserved
    node2 = SlurmNode(name="node-backup-001", partition="backup", state=SlurmNodeState.IDLE)
    slurm_system.update_nodes_state_and_user([node2], insert_new=True)
    assert len(slurm_system.partitions[0].slurm_nodes) == 1
    assert slurm_system.partitions[0].slurm_nodes[0] == node
    assert len(slurm_system.partitions[1].slurm_nodes) == 1
    assert slurm_system.partitions[1].slurm_nodes[0] == node2


@pytest.fixture
def grouped_nodes() -> dict[SlurmNodeState, list[SlurmNode]]:
    """
    Helper function to set up a mock Slurm system with nodes and their states.
    """
    partition_name = "main"

    grouped_nodes = {
        SlurmNodeState.IDLE: [
            SlurmNode(name="node01", partition=partition_name, state=SlurmNodeState.IDLE),
            SlurmNode(name="node02", partition=partition_name, state=SlurmNodeState.IDLE),
        ],
        SlurmNodeState.COMPLETING: [
            SlurmNode(name="node04", partition=partition_name, state=SlurmNodeState.COMPLETING)
        ],
        SlurmNodeState.ALLOCATED: [SlurmNode(name="node05", partition=partition_name, state=SlurmNodeState.ALLOCATED)],
        SlurmNodeState.RESERVED: [SlurmNode(name="node06", partition=partition_name, state=SlurmNodeState.RESERVED)],
    }

    return grouped_nodes


def test_get_available_nodes_exceeding_limit_no_callstack(slurm_system: SlurmSystem, caplog):
    group_name = "group1"
    partition_name = "main"
    num_nodes = 5
    empty_grouped_nodes = {
        SlurmNodeState.IDLE: [],
        SlurmNodeState.COMPLETING: [],
        SlurmNodeState.ALLOCATED: [],
    }

    mod_path = "cloudai.systems.slurm.slurm_system.SlurmSystem"
    with (
        patch(f"{mod_path}.update", return_value=None) as mock_update,
        patch(f"{mod_path}.group_nodes_by_state", return_value=empty_grouped_nodes) as mock_group_nodes_by_state,
    ):
        slurm_system.get_available_nodes_from_group(partition_name, group_name, num_nodes)

    mock_update.assert_called_once()
    mock_group_nodes_by_state.assert_called_once()
    args, kwargs = mock_group_nodes_by_state.call_args
    assert args == (partition_name, group_name)
    assert kwargs in ({}, {"exclude_nodes": None})

    log_message = "CloudAI is requesting 5 nodes from the group 'group1', but only 0 nodes are available."
    assert log_message in caplog.text


def test_allocate_nodes_max_avail(slurm_system: SlurmSystem, grouped_nodes: dict[SlurmNodeState, list[SlurmNode]]):
    group_name = "group_name"

    available_nodes = slurm_system.allocate_nodes(grouped_nodes, "max_avail", group_name)
    expected_node_names = [
        grouped_nodes[SlurmNodeState.IDLE][0].name,
        grouped_nodes[SlurmNodeState.IDLE][1].name,
        grouped_nodes[SlurmNodeState.COMPLETING][0].name,
        grouped_nodes[SlurmNodeState.RESERVED][0].name,
    ]
    returned_node_names = [node.name for node in available_nodes]

    assert set(returned_node_names) == set(expected_node_names), (
        "Should return all available nodes except ALLOCATED nodes"
    )
    allocated_node_name = grouped_nodes[SlurmNodeState.ALLOCATED][0].name
    assert allocated_node_name not in returned_node_names, "ALLOCATED node should not be included"


def test_allocate_nodes_num_nodes_integers(
    slurm_system: SlurmSystem, grouped_nodes: dict[SlurmNodeState, list[SlurmNode]]
):
    group_name = "group_name"

    available_nodes = slurm_system.allocate_nodes(grouped_nodes, 1, group_name)
    expected_node_names = [grouped_nodes[SlurmNodeState.IDLE][0].name]

    returned_node_names = [node.name for node in available_nodes]

    assert len(returned_node_names) == len(expected_node_names), "Should return 1 available node"


def test_allocate_nodes_exceeding_limit(
    slurm_system: SlurmSystem, grouped_nodes: dict[SlurmNodeState, list[SlurmNode]]
):
    group_name = "group_name"
    num_nodes = 6
    available_nodes = 5

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"CloudAI is requesting {num_nodes} nodes from the group '{group_name}', but only "
            f"{available_nodes} nodes are available. Please review the available nodes in the system "
            f"and ensure there are enough resources to meet the requested node count. Additionally, "
            f"verify that the system can accommodate the number of nodes required by the test scenario."
        ),
    ):
        slurm_system.allocate_nodes(grouped_nodes, num_nodes, group_name)


@pytest.mark.parametrize(
    "states,completed",
    [
        ("RESIZING\nCOMPLETED", True),
        ("COMPLETED\nRESIZING", True),
        ("RESIZING\nRUNNING", False),
        ("COMPLETING", False),
        ("OUT_OF_MEMORY", True),
        ("CANCELLED by 123", True),
    ],
)
def test_planned_job_tracks_the_allocation(slurm_system, states, completed):
    job = SlurmJob(test_run=Mock(), id=1, monitor_allocation=True)
    command = Mock(returncode=0)
    command.communicate.return_value = (states, "")
    slurm_system.cmd_shell.execute = Mock(return_value=command)
    assert slurm_system.is_job_completed(job) is completed
    slurm_system.cmd_shell.execute.assert_called_once_with("sacct -j 1 --format=State%32 --allocations --noheader")


@pytest.mark.parametrize(
    "stdout,stderr,is_completed",
    [
        ("COMPLETED", "", True),
        ("FAILED", "", True),
        ("CANCELLED", "", True),
        ("TIMEOUT", "", True),
        ("RUNNING", "", False),
        ("PENDING", "", False),
        ("COMPLETED RUNNING", "", False),
        ("RUNNING COMPLETED", "", False),
        ("COMPLETED COMPLETED", "", True),
        ("", "error", False),
    ],
)
def test_is_job_completed(stdout: str, stderr: str, is_completed: bool, slurm_system: SlurmSystem):
    job = BaseJob(test_run=Mock(), id=1)
    pp = Mock()
    pp.communicate = Mock(return_value=(stdout, stderr))
    slurm_system.cmd_shell.execute = Mock(return_value=pp)

    if stderr:
        with pytest.raises(RuntimeError):
            slurm_system.is_job_completed(job)
    else:
        assert slurm_system.is_job_completed(job) is is_completed


@pytest.mark.parametrize(
    "stdout,stderr,is_running",
    [
        ("RUNNING", "", True),
        ("PENDING", "", False),
        ("COMPLETED", "", False),
        ("FAILED", "", False),
        ("CANCELLED", "", False),
        ("TIMEOUT", "", False),
        ("", "error", False),
        ("   RUNNING \n   RUNNING \n   RUNNING \n COMPLETED \n    FAILED \n   RUNNING \n", "", True),
    ],
)
def test_is_job_running(stdout: str, stderr: str, is_running: bool, slurm_system: SlurmSystem):
    job = BaseJob(test_run=Mock(), id=1)
    pp = Mock()
    pp.communicate = Mock(return_value=(stdout, stderr))
    slurm_system.cmd_shell.execute = Mock(return_value=pp)

    if stderr:
        with pytest.raises(RuntimeError):
            slurm_system.is_job_running(job)
    else:
        assert slurm_system.is_job_running(job) is is_running


def test_is_job_running_with_retries(slurm_system: SlurmSystem):
    job = BaseJob(test_run=Mock(), id=1)
    command = f"sacct -j {job.id} --format=State --noheader"

    pp = Mock()
    pp.communicate = Mock(side_effect=[("", "Socket timed out"), ("", "slurm_load_jobs error"), ("RUNNING", "")])
    slurm_system.cmd_shell.execute = Mock(return_value=pp)

    assert slurm_system.is_job_running(job, retry_threshold=3) is True
    assert slurm_system.cmd_shell.execute.call_count == 3
    slurm_system.cmd_shell.execute.assert_called_with(command)


def test_no_pause_after_final_retry(slurm_system: SlurmSystem):
    job = BaseJob(test_run=Mock(), id=1)

    pp = Mock()
    pp.communicate = Mock(return_value=("", "Socket timed out"))
    slurm_system.cmd_shell.execute = Mock(return_value=pp)

    with patch("cloudai.systems.slurm.slurm_system.time.sleep") as sleep_mock, pytest.raises(RuntimeError):
        slurm_system.is_job_running(job, retry_threshold=3)
    assert sleep_mock.call_count == 2  # after attempts 1 and 2, not after the final one


def test_blank_extra_transient_pattern_never_matches(slurm_system: SlurmSystem):
    slurm_system.extra_transient_status_errors = ["", "   "]
    assert slurm_system._is_transient_status_error("COMPLETED") is False


def test_blank_extra_transient_pattern_rejected_at_boundary(slurm_system: SlurmSystem):
    data = slurm_system.model_dump()
    data["extra_transient_status_errors"] = ["  "]
    with pytest.raises(ValidationError):
        SlurmSystem.model_validate(data)


def test_is_job_running_retries_extra_transient_patterns(slurm_system: SlurmSystem):
    slurm_system.extra_transient_status_errors = ["slurm-proxy:"]
    job = BaseJob(test_run=Mock(), id=1)

    pp = Mock()
    pp.communicate = Mock(side_effect=[("", "slurm-proxy: transport hiccup"), ("RUNNING", "")])
    slurm_system.cmd_shell.execute = Mock(return_value=pp)

    assert slurm_system.is_job_running(job, retry_threshold=3) is True
    assert slurm_system.cmd_shell.execute.call_count == 2


def test_is_job_running_exceeds_retries(slurm_system: SlurmSystem):
    job = BaseJob(test_run=Mock(), id=1)
    command = f"sacct -j {job.id} --format=State --noheader"

    # test known error in srderr
    pp = Mock()
    pp.communicate = Mock(return_value=("", "Socket timed out"))
    slurm_system.cmd_shell.execute = Mock(return_value=pp)
    with pytest.raises(RuntimeError):
        slurm_system.is_job_running(job)
    assert slurm_system.cmd_shell.execute.call_count == 3
    slurm_system.cmd_shell.execute.assert_called_with(command)

    # test unknown error in stderr
    pp.communicate = Mock(return_value=("", "FAILED"))
    slurm_system.cmd_shell.execute = Mock(return_value=pp)
    with pytest.raises(RuntimeError):
        slurm_system.is_job_running(job, retry_threshold=3)
    assert slurm_system.cmd_shell.execute.call_count == 1


def test_model_dump(slurm_system: SlurmSystem):
    sys_dict = slurm_system.model_dump()
    assert type(sys_dict["install_path"]) is str
    assert sys_dict["install_path"] == str(slurm_system.install_path)
    assert type(sys_dict["output_path"]) is str
    assert sys_dict["output_path"] == str(slurm_system.output_path)
    assert "cmd_shell" not in sys_dict
    recreated = SlurmSystem.model_validate(sys_dict)
    assert recreated.model_dump() == sys_dict


def test_default_partition_is_required():
    with pytest.raises(ValueError):
        SlurmSystem(name="", install_path=Path.cwd(), output_path=Path.cwd(), partitions=[])  # type: ignore


class TestParseNodes:
    def test_single_node(self, slurm_system: SlurmSystem):
        nodes = slurm_system.parse_nodes(["node01"])
        assert nodes == ["node01"]

    def test_two_nodes(self, slurm_system: SlurmSystem):
        nodes = slurm_system.parse_nodes(["node01", "node02"])
        assert nodes == ["node01", "node02"]

    def test_range(self, slurm_system: SlurmSystem):
        nodes = slurm_system.parse_nodes(["node0[1-3]"])
        assert nodes == ["node01", "node02", "node03"]

    def test_with_commas(self, slurm_system: SlurmSystem):
        nodes = slurm_system.parse_nodes(["node01,node02,node03"])
        assert nodes == ["node01", "node02", "node03"]

    @pytest.mark.parametrize("spec", ["part:", "part:group", "unknown:grp:1", "main:unknown:1"])
    def test_colon_invalid_syntax(self, slurm_system: SlurmSystem, spec: str):
        with pytest.raises(ValueError):
            slurm_system.parse_nodes([spec])


class TestGetNodesBySpec:
    def test_empty_nodes_list(self, slurm_system: SlurmSystem):
        num_nodes, node_list = slurm_system.get_nodes_by_spec(3, [])
        assert num_nodes == 3
        assert node_list == []

    @pytest.mark.parametrize(
        "in_nnodes,in_nodes,exp_nnodes,exp_nodes",
        [
            (2, ["node0[1-3]"], 3, ["node01", "node02", "node03"]),
            (4, ["node01,node02"], 2, ["node01", "node02"]),
            (1, ["node01,node02"], 2, ["node01", "node02"]),
        ],
    )
    @patch("cloudai.systems.slurm.slurm_system.SlurmSystem.parse_nodes")
    def test_explicit_node_names(
        self,
        mock_parse_nodes: Mock,
        slurm_system: SlurmSystem,
        in_nnodes: int,
        in_nodes: list[str],
        exp_nnodes: int,
        exp_nodes: list[str],
    ):
        mock_parse_nodes.return_value = exp_nodes

        num_nodes, node_list = slurm_system.get_nodes_by_spec(in_nnodes, in_nodes)

        mock_parse_nodes.assert_called_once_with(in_nodes, exclude_nodes=None)
        assert num_nodes == exp_nnodes
        assert node_list == exp_nodes

    @patch("cloudai.systems.slurm.slurm_system.SlurmSystem.parse_nodes")
    def test_raises_when_all_nodes_excluded(self, mock_parse_nodes: Mock, slurm_system: SlurmSystem):
        mock_parse_nodes.return_value = []
        exclude = ["node01", "node02"]

        with pytest.raises(ValueError, match="after excluding nodes"):
            slurm_system.get_nodes_by_spec(2, ["node0[1-2]"], exclude_nodes=exclude)

    @patch("cloudai.systems.slurm.slurm_system.SlurmSystem.parse_nodes")
    def test_raises_when_parse_nodes_returns_empty_for_nonempty_specs(
        self, mock_parse_nodes: Mock, slurm_system: SlurmSystem
    ):
        mock_parse_nodes.return_value = []

        with pytest.raises(ValueError, match="no nodes are available"):
            slurm_system.get_nodes_by_spec(1, ["main:group1:3"])

    def test_empty_nodes_with_exclude_still_returns_unconstrained(self, slurm_system: SlurmSystem):
        num_nodes, node_list = slurm_system.get_nodes_by_spec(3, [], exclude_nodes=["node01"])
        assert num_nodes == 3
        assert node_list == []


class ConcreteSlurmStrategy(SlurmCommandGenStrategy):
    def _container_mounts(self) -> list[str]:
        return []

    def generate_test_command(self):
        return ["test_command"]

    def job_name(self) -> str:
        return "job_name"


@pytest.fixture
def test_run(slurm_system: SlurmSystem) -> TestRun:
    test_run = TestRun(
        name="test_run",
        test=NCCLTestDefinition(
            name="test_run",
            description="test_run",
            test_template_name="nccl",
            cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
        ),
        num_nodes=2,
        nodes=["main:group1:2"],
        output_path=slurm_system.output_path,
    )

    test_run.output_path.mkdir(parents=True, exist_ok=True)

    return test_run


class TestSlurmCommandGenStrategyCache:
    @patch("cloudai.systems.slurm.SlurmSystem.get_nodes_by_spec")
    def test_strategy_caching(self, mock_get_nodes: Mock, slurm_system: SlurmSystem, test_run: TestRun):
        mock_get_nodes.return_value = (2, ["node01", "node02"])

        strategy = ConcreteSlurmStrategy(slurm_system, test_run)

        # First call to get nodes
        res = strategy.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 1
        assert res == (2, ["node01", "node02"])

        # Second call with same parameters should use cache
        res = strategy.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 1
        assert res == (2, ["node01", "node02"])

        # Different node spec should call get_nodes_by_spec again
        test_run.num_nodes = 1
        test_run.nodes = []
        strategy.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 2

        test_run.num_nodes = 2
        test_run.nodes = ["node01", "node03"]
        strategy.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 3

    @patch("cloudai.systems.slurm.SlurmSystem.get_nodes_by_spec")
    def test_per_test_isolation(self, mock_get_nodes: Mock, slurm_system: SlurmSystem, test_run: TestRun):
        mock_get_nodes.side_effect = [(2, ["node01", "node02"]), (2, ["node03", "node04"])]

        # Simulate two different test cases
        strategy1, strategy2 = (
            ConcreteSlurmStrategy(slurm_system, test_run),
            ConcreteSlurmStrategy(slurm_system, test_run),
        )

        assert mock_get_nodes.call_count == 0

        res = strategy1.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 1
        assert res == (2, ["node01", "node02"])

        res = strategy2.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 2
        assert res == (2, ["node03", "node04"])

        assert strategy1._node_spec_cache != strategy2._node_spec_cache, "Caches should be different"

    @patch("cloudai.systems.slurm.SlurmSystem.get_nodes_by_spec")
    def test_per_iteration_isolation(self, mock_get_nodes: Mock, slurm_system: SlurmSystem, test_run: TestRun):
        mock_get_nodes.side_effect = [(2, ["node01", "node02"]), (2, ["node03", "node04"])]

        strategy = ConcreteSlurmStrategy(slurm_system, test_run)

        res = strategy.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 1
        assert res == (2, ["node01", "node02"])

        strategy.test_run.current_iteration = 1
        res = strategy.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 2
        assert res == (2, ["node03", "node04"])

    @patch("cloudai.systems.slurm.SlurmSystem.get_nodes_by_spec")
    def test_per_step_isolation(self, mock_get_nodes: Mock, slurm_system: SlurmSystem, test_run: TestRun):
        mock_get_nodes.side_effect = [(2, ["node01", "node02"]), (2, ["node03", "node04"])]

        strategy = ConcreteSlurmStrategy(slurm_system, test_run)

        res = strategy.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 1
        assert res == (2, ["node01", "node02"])

        strategy.test_run.step = 1
        res = strategy.get_cached_nodes_spec()
        assert mock_get_nodes.call_count == 2
        assert res == (2, ["node03", "node04"])


@pytest.mark.parametrize(
    "scontrol_output,expected_support",
    [
        # Case 1: GresTypes includes gpu - should be supported
        (
            """Configuration data as of 2023-06-14T16:28:09
GresTypes               = gpu""",
            True,
        ),
        # Case 2: GresTypes is (null) - should NOT be supported
        (
            """Configuration data as of 2023-06-14T16:28:09
GresTypes               = (null)""",
            False,
        ),
        # Case 3: GresTypes does not include gpu - should NOT be supported
        (
            """Configuration data as of 2023-06-14T16:28:09
GresTypes               = cpu""",
            False,
        ),
        # Case 4: GresTypes includes multiple types including gpu - should be supported
        (
            """Configuration data as of 2023-06-14T16:28:09
GresTypes               = cpu,gpu,fpga""",
            True,
        ),
    ],
)
@patch("cloudai.systems.slurm.slurm_system.SlurmSystem.fetch_command_output")
def test_supports_gpu_directives(
    mock_fetch_command_output, scontrol_output: str, expected_support: bool, slurm_system: SlurmSystem
):
    slurm_system.supports_gpu_directives_cache = None
    mock_fetch_command_output.return_value = (scontrol_output, "")
    assert slurm_system.supports_gpu_directives == expected_support


@patch("cloudai.systems.slurm.slurm_system.SlurmSystem.fetch_command_output")
def test_supports_gpu_directives_defaults_to_true_on_probe_error(
    mock_fetch_command_output, slurm_system: SlurmSystem, caplog: pytest.LogCaptureFixture
):
    slurm_system.supports_gpu_directives_cache = None
    stderr = "scontrol failed"
    mock_fetch_command_output.return_value = ("", stderr)

    with caplog.at_level("WARNING"):
        assert slurm_system.supports_gpu_directives is True

    assert slurm_system.supports_gpu_directives_cache is True
    assert f"Error checking GPU support: {stderr}" in caplog.text
    mock_fetch_command_output.assert_called_once_with("scontrol show config")


@pytest.mark.parametrize(
    "cache_value",
    [True, False],
)
@patch("cloudai.systems.slurm.slurm_system.SlurmSystem.fetch_command_output")
def test_supports_gpu_directives_cache(mock_fetch_command_output, cache_value: bool, slurm_system: SlurmSystem):
    slurm_system.supports_gpu_directives_cache = cache_value
    assert slurm_system.supports_gpu_directives is cache_value
    mock_fetch_command_output.assert_not_called()


@pytest.mark.parametrize("enable,expected", [("true", True), ("false", False)])
def test_reports_spec_is_parsed(enable: str, expected: bool):
    spec = f"""
name = "example-cluster"
scheduler = "slurm"
install_path = "i"
output_path = "r"
default_partition = "p"
[[partitions]]
name = "p"

[reports]
per_test = {{ enable = {enable} }}
"""
    slurm = SlurmSystem.model_validate(toml.loads(spec))
    assert slurm.reports is not None
    assert isinstance(slurm.reports["per_test"], ReportConfig)
    assert slurm.reports["per_test"].enable is expected


def test_env_vars_order():
    spec = """
name = "example-cluster"
scheduler = "slurm"
install_path = "i"
output_path = "r"
default_partition = "p"
global_env_vars = { "Z_VAR" = "z", "A_VAR" = "a", "M_VAR" = "m" }

[[partitions]]
name = "p"
"""
    slurm = SlurmSystem.model_validate(toml.loads(spec))
    test_run = TestRun(
        name="test_run",
        test=NCCLTestDefinition(
            name="test_run",
            description="test_run",
            test_template_name="nccl",
            cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
        ),
        num_nodes=1,
        nodes=[],
        output_path=Path("r"),
    )

    strategy = ConcreteSlurmStrategy(slurm, test_run)
    env_vars_str = strategy._format_env_vars(slurm.global_env_vars)

    expected_order = ["Z_VAR", "A_VAR", "M_VAR"]
    actual_order = [line.split("=")[0].replace("export ", "") for line in env_vars_str.split("\n")]
    assert actual_order == expected_order


@pytest.mark.parametrize("stdout,stderr, expected", [("", "error", None)])
def test_get_job_status(slurm_system: SlurmSystem, stdout: str, stderr: str, expected: tuple):
    job = BaseJob(test_run=Mock(), id=1)
    pp = Mock()
    pp.communicate = Mock(return_value=(stdout, stderr))
    slurm_system.cmd_shell.execute = Mock(return_value=pp)

    if stderr:
        with pytest.raises(RuntimeError):
            slurm_system.get_job_status(job)
    else:
        assert slurm_system.get_job_status(job) == expected
    slurm_system.cmd_shell.execute.assert_called_with(
        "TZ=UTC SLURM_TIME_FORMAT='%Y-%m-%dT%H:%M:%SZ' "
        "sacct -j 1 --format=JobID,JobName,State,ExitCode,Start,End,ElapsedRAW,Cluster,SubmitLine "
        "--delimiter='|' -p --noheader"
    )


sacct_output = (
    "2623913,job,COMPLETED,0:0,2025-05-09T01:34:52,2025-05-09T01:59:27,1475,cluster,"
    "sbatch sbatch_script.sh,\n"
    """2623913.batch,batch,COMPLETED,0:0,2025-05-09T01:34:52,2025-05-09T01:59:27,1475,cluster,,
2623913.extern,extern,COMPLETED,0:0,2025-05-09T01:34:52,2025-05-09T01:59:27,1475,cluster,,
2623913.0,bash,COMPLETED,0:0,2025-05-09T01:35:24,2025-05-09T01:35:58,34,cluster,srun --export=ALL --mpi=pmix ...,
2623913.1,bash,COMPLETED,0:0,2025-05-09T01:35:58,2025-05-09T01:36:16,18,cluster,srun --export=ALL --mpi=pmix ...,
2623913.2,all_reduce_perf_mpi,COMPLETED,0:0,2025-05-09T01:36:16,2025-05-09T01:37:02,46,cluster,srun -N2 ...,
2623913.3,all_reduce_perf_mpi,COMPLETED,0:0,2025-05-09T01:37:02,2025-05-09T01:37:59,57,cluster,srun -N2 ...,
"""
)
sacct_output2 = (
    "2968718|job:run|COMPLETED|0:0|2025-06-16T07:40:16|2025-06-16T07:49:08|532|cluster|"
    "sbatch run_submission.sh|\n"
    """2968718.batch|batch|COMPLETED|0:0|2025-06-16T07:40:16|2025-06-16T07:49:08|532|cluster||
2968718.extern|extern|COMPLETED|0:0|2025-06-16T07:40:16|2025-06-16T07:49:08|532|cluster||
2968718.0|bash|COMPLETED|0:0|2025-06-16T07:40:54|2025-06-16T07:49:11|497|cluster|srun long cmd
with
  multiple
  lines |
"""
)


@pytest.mark.parametrize("sacct_output,delimiter,expected_nsteps", [(sacct_output, ",", 7), (sacct_output2, "|", 4)])
def test_slurm_job_metadata_from_sacct_output(sacct_output: str, delimiter: str, expected_nsteps: int):
    job_metadata = SlurmStepMetadata.from_sacct_output(sacct_output, delimiter=delimiter)
    assert len(job_metadata) == expected_nsteps
    assert {item.cluster_name for item in job_metadata} == {"cluster"}


@pytest.mark.parametrize(
    "sinfo_nodes,squeue_nodes,expected_nodes",
    [
        ([], [], []),
        # sinfo nodes are always added
        (
            [SlurmNode(name="node01", partition="main", state=SlurmNodeState.IDLE)],
            [],
            [SlurmNode(name="node01", partition="main", state=SlurmNodeState.IDLE)],
        ),
        # squeue nodes only update the state
        ([], [SlurmNode(name="node01", partition="main", state=SlurmNodeState.ALLOCATED)], []),
        (
            [SlurmNode(name="node01", partition="main", state=SlurmNodeState.ALLOCATED)],
            [SlurmNode(name="node01", partition="main", state=SlurmNodeState.DRAINED)],
            [SlurmNode(name="node01", partition="main", state=SlurmNodeState.DRAINED)],
        ),
    ],
)
def test_update(
    slurm_system: SlurmSystem,
    sinfo_nodes: list[SlurmNode],
    squeue_nodes: list[SlurmNode],
    expected_nodes: list[SlurmNode],
):
    for partition in slurm_system.partitions:
        partition.slurm_nodes.clear()

    mod_path = "cloudai.systems.slurm.slurm_system.SlurmSystem"
    with (
        patch(f"{mod_path}.nodes_from_sinfo", return_value=sinfo_nodes) as mock_nodes_from_sinfo,
        patch(f"{mod_path}.nodes_from_squeue", return_value=squeue_nodes) as mock_nodes_from_squeue,
    ):
        slurm_system.update()
        mock_nodes_from_sinfo.assert_called_once()
        mock_nodes_from_squeue.assert_called_once()

        all_nodes_set = set([node for p in slurm_system.partitions for node in p.slurm_nodes])
        assert all_nodes_set == set(expected_nodes)


class TestHfHomePath:
    @pytest.fixture
    def system_args(self, tmp_path: Path) -> dict:
        return {
            "name": "test_system",
            "install_path": tmp_path / "install",
            "output_path": tmp_path / "output",
            "partitions": [],
            "default_partition": "main",
        }

    def test_default(self, system_args: dict):
        system = SlurmSystem(**system_args)
        assert system.hf_home_path == system_args["install_path"] / "huggingface"

    def test_custom(self, system_args: dict):
        system = SlurmSystem(**system_args, hf_home_path=system_args["output_path"] / "custom")
        assert system.hf_home_path == system_args["output_path"] / "custom"
