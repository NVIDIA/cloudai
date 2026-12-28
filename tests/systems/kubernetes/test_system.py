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

import json
import subprocess
from pathlib import Path
from typing import ClassVar, Dict, List
from unittest.mock import MagicMock, Mock, patch

import pytest
from kubernetes import client

from cloudai.core import TestRun
from cloudai.systems.kubernetes.kubernetes_job import KubernetesJob
from cloudai.systems.kubernetes.kubernetes_system import KubernetesSystem
from cloudai.workloads.ai_dynamo.ai_dynamo import AIDynamoArgs, AIDynamoCmdArgs, AIDynamoTestDefinition


@pytest.fixture
def k8s_dynamo_job(base_tr: TestRun) -> KubernetesJob:
    return KubernetesJob(test_run=base_tr, id=1, name="k8s-dynamo-job", kind="dynamographdeployment")


def test_initialization(k8s_system):
    """Test that all attributes and Kubernetes API clients are properly initialized."""
    assert k8s_system.name == "test_kubernetes_system"
    assert isinstance(k8s_system.install_path, Path)
    assert isinstance(k8s_system.output_path, Path)
    assert k8s_system.kube_config_path.exists()
    assert k8s_system.default_namespace == "test-namespace"
    assert k8s_system.scheduler == "kubernetes"
    assert k8s_system.global_env_vars == {}
    assert k8s_system.monitor_interval == 1

    assert isinstance(k8s_system.core_v1, client.CoreV1Api)
    assert isinstance(k8s_system.batch_v1, client.BatchV1Api)
    assert isinstance(k8s_system.custom_objects_api, client.CustomObjectsApi)


@pytest.mark.parametrize("use_fallback", [False, True])
def test_kubectl_uses_loaded_config(
    k8s_system: KubernetesSystem, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_fallback: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KUBECONFIG", str(k8s_system.kube_config_path))
    configured = Path("custom config")
    expected = tmp_path / ".kube" / "config" if use_fallback else configured.resolve()
    expected.parent.mkdir(exist_ok=True)
    expected.write_bytes(k8s_system.kube_config_path.read_bytes())
    with patch.object(Path, "home", return_value=tmp_path):
        system = KubernetesSystem(**k8s_system.model_dump(exclude={"kube_config_path"}), kube_config_path=configured)

    monkeypatch.chdir(tmp_path.parent)
    with patch("subprocess.run", return_value=Mock(stdout='{"items": []}')) as run:
        system.get_network_attachment_definitions()
    assert run.call_args.args[0][:3] == ["kubectl", "--kubeconfig", str(expected)]


def test_genai_perf_uses_kubeconfig(k8s_system: KubernetesSystem, k8s_dynamo_job: KubernetesJob) -> None:
    k8s_dynamo_job.test_run.test = AIDynamoTestDefinition(
        name="dynamo",
        description="Test Dynamo",
        test_template_name="AIDynamo",
        cmd_args=AIDynamoCmdArgs(docker_image_url="example/image", dynamo=AIDynamoArgs()),
    )
    k8s_dynamo_job.test_run.output_path.mkdir(parents=True)
    with (
        patch.object(k8s_system, "_get_dynamo_pod_by_role", return_value="frontend"),
        patch("subprocess.run", return_value=Mock(returncode=0, stdout="", stderr="")) as run,
    ):
        k8s_system._run_genai_perf(k8s_dynamo_job)

    prefix = ["kubectl", "--kubeconfig", str(k8s_system.kube_config_path.resolve())]
    assert [call.args[0][:4] for call in run.call_args_list] == [
        [*prefix, command] for command in ("cp", "exec", "exec", "cp")
    ]


@pytest.mark.parametrize(
    "pod_output,expected_result",
    [
        # Test case 1: No vLLM pods
        ("NAME  READY  STATUS\npod1  1/1    Running", False),
        # Test case 2: vLLM pod running and ready
        ("NAME                READY   STATUS\nvllm-v1-agg-pod  1/1     Running", True),
        # Test case 3: vLLM pod not ready
        ("NAME                READY   STATUS\nvllm-v1-agg-pod  0/1     Running", False),
        # Test case 4: vLLM pod terminating
        ("NAME                READY   STATUS\nvllm-v1-agg-pod  1/1     Terminating", False),
        # Test case 5: Multiple pods, vLLM pod ready
        (
            "NAME                READY   STATUS\n"
            "pod1                1/1     Running\n"
            "vllm-v1-agg-pod    1/1     Running",
            True,
        ),
        # Test case 6: Multiple vLLM pods, all must be ready
        (
            "NAME                READY   STATUS\n"
            "vllm-v1-agg-pod1   1/1     Running\n"
            "vllm-v1-agg-pod2   0/1     Running",
            False,
        ),
    ],
)
def test_are_vllm_pods_ready(
    k8s_system: KubernetesSystem, pod_output: str, expected_result: bool, k8s_dynamo_job: KubernetesJob
) -> None:
    """Test the are_vllm_pods_ready method with various pod states."""
    with patch("subprocess.run") as mock_run:
        mock_process = MagicMock()
        mock_process.stdout = pod_output
        mock_process.returncode = 0
        mock_run.return_value = mock_process

        k8s_dynamo_job.name = "vllm-v1-agg"

        assert k8s_system.are_vllm_pods_ready(k8s_dynamo_job) == expected_result
        assert mock_run.call_args.args[0][:3] == ["kubectl", "--kubeconfig", str(k8s_system.kube_config_path.resolve())]


@pytest.mark.parametrize(
    "conditions,expected_result",
    [
        # Test case 1: Empty conditions list
        ([], True),
        # Test case 2: Ready condition is True
        ([{"type": "Ready", "status": "True"}], True),
        # Test case 3: Ready condition is False
        ([{"type": "Ready", "status": "False"}], True),
        # Test case 4: Failed condition is True
        ([{"type": "Failed", "status": "True"}], False),
        # Test case 5: Failed condition is False
        ([{"type": "Failed", "status": "False"}], True),
        # Test case 6: Multiple conditions with Ready True
        (
            [
                {"type": "Created", "status": "True"},
                {"type": "Ready", "status": "True"},
                {"type": "Running", "status": "True"},
            ],
            True,
        ),
        # Test case 7: Multiple conditions with Failed True
        (
            [
                {"type": "Created", "status": "True"},
                {"type": "Failed", "status": "True"},
                {"type": "Running", "status": "False"},
            ],
            False,
        ),
        # Test case 8: Other conditions only
        (
            [
                {"type": "Created", "status": "True"},
                {"type": "Running", "status": "True"},
            ],
            True,
        ),
    ],
)
def test_check_deployment_conditions(
    k8s_system: KubernetesSystem, conditions: List[Dict[str, str]], expected_result: bool
) -> None:
    assert k8s_system._check_deployment_conditions(conditions) == expected_result


def test_delete_batch_job(k8s_system: KubernetesSystem):
    job_name = "test-job"

    with patch.object(k8s_system.batch_v1, "delete_namespaced_job", return_value=Mock()) as mock_delete:
        k8s_system._delete_batch_job(job_name)

        mock_delete.assert_called_once_with(
            name=job_name,
            namespace=k8s_system.default_namespace,
            body=client.V1DeleteOptions(propagation_policy="Foreground", grace_period_seconds=5),
        )


@pytest.mark.parametrize("job_name", ["test-dgd", "test-dgd; echo unexpected"])
def test_delete_dynamo_graph_deployment(k8s_system: KubernetesSystem, job_name: str):

    with patch("subprocess.run") as mock_run:
        mock_process = Mock()
        mock_process.returncode = 0
        mock_run.return_value = mock_process

        k8s_system._delete_dynamo_graph_deployment(job_name)

        mock_run.assert_called_once_with(
            [
                "kubectl",
                "--kubeconfig",
                str(k8s_system.kube_config_path.resolve()),
                "delete",
                "dgd",
                job_name,
                "-n",
                k8s_system.default_namespace,
            ],
            capture_output=True,
            text=True,
        )


@pytest.mark.parametrize("job_kind", ["mpijob", "job", "dynamographdeployment", "unknown"])
def test_delete_job(k8s_system: KubernetesSystem, job_kind: str):
    job_name = "test-job"

    if job_kind == "unknown":
        with pytest.raises(ValueError):
            k8s_system.delete_job(job_name, job_kind)
    elif job_kind == "mpijob":
        k8s_system._delete_mpi_job = Mock()
        k8s_system.delete_job(job_name, job_kind)
        assert k8s_system._delete_mpi_job.called
    elif job_kind == "job":
        k8s_system._delete_batch_job = Mock()
        k8s_system.delete_job(job_name, job_kind)
        assert k8s_system._delete_batch_job.called
    elif job_kind == "dynamographdeployment":
        k8s_system._delete_dynamo_graph_deployment = Mock()
        k8s_system.delete_job(job_name, job_kind)
        assert k8s_system._delete_dynamo_graph_deployment.called
    else:
        raise AssertionError(f"Unhandled job kind in test: {job_kind}")


def _net_attach_def_json(*pairs: tuple[str, str]) -> str:
    items = [{"metadata": {"namespace": ns, "name": n}} for ns, n in pairs]
    return json.dumps({"items": items})


class TestGetNetworkAttachmentDefinitions:
    @pytest.mark.parametrize(
        "pairs, expected",
        [
            ([], []),
            ([("default", "rail-0"), ("default", "rail-1")], ["default/rail-0", "default/rail-1"]),
            (
                [("default", "nic0-rail0-plane0"), ("kube-system", "nic1-rail1-plane0")],
                ["default/nic0-rail0-plane0", "kube-system/nic1-rail1-plane0"],
            ),
        ],
        ids=["empty", "same-namespace", "multiple-namespaces"],
    )
    def test_success(self, k8s_system: KubernetesSystem, pairs: list, expected: list) -> None:
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=_net_attach_def_json(*pairs), returncode=0)
            assert k8s_system.get_network_attachment_definitions() == expected

    @pytest.mark.parametrize(
        "side_effect, stdout",
        [
            (subprocess.CalledProcessError(1, "kubectl", stderr="No CRD found"), None),
            (None, "not valid json"),
        ],
        ids=["kubectl-failure", "invalid-json"],
    )
    def test_returns_empty_on_error(
        self, k8s_system: KubernetesSystem, side_effect: Exception | None, stdout: str | None
    ) -> None:
        with patch("subprocess.run") as mock_run:
            if side_effect:
                mock_run.side_effect = side_effect
            else:
                mock_run.return_value = MagicMock(stdout=stdout, returncode=0)
            assert k8s_system.get_network_attachment_definitions() == []


class TestResolveCniNetworks:
    NETS: ClassVar[list[str]] = ["default/rail-0", "default/rail-1"]

    @pytest.mark.parametrize(
        "use_host_network, discovered, expected",
        [
            (True, NETS, None),  # forced host network — ignores discovered nets
            (None, NETS, NETS),  # auto — uses CNI when available
            (None, [], None),  # auto — falls back to host network when none found
            (False, NETS, NETS),  # require CNI — uses discovered nets
        ],
        ids=["forced-host", "auto-cni", "auto-fallback", "require-cni"],
    )
    def test_resolve(
        self, k8s_system: KubernetesSystem, use_host_network: bool | None, discovered: list, expected: list | None
    ) -> None:
        k8s_system.use_host_network = use_host_network
        with patch.object(KubernetesSystem, "get_network_attachment_definitions", return_value=discovered):
            assert k8s_system.resolve_cni_networks() == expected

    def test_require_cni_raises_when_none_found(self, k8s_system: KubernetesSystem) -> None:
        k8s_system.use_host_network = False
        with (
            patch.object(KubernetesSystem, "get_network_attachment_definitions", return_value=[]),
            pytest.raises(RuntimeError, match="NetworkAttachmentDefinitions"),
        ):
            k8s_system.resolve_cni_networks()
