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
from typing import Literal

from pydantic import Field, field_validator

import cloudai.metrics as metrics
from cloudai.core import DockerImage, Installable, JobStatusResult, System, TestRun
from cloudai.models.workload import CmdArgs, TestDefinition
from cloudai.workloads.nixl_ep_v2.results import EPV2Results, load_results

RESULTS_FILE = "nixl-ep-v2-results.json"
PLAN_FILE = "nixl-ep-v2-plan.json"
EXIT_CODE_FILE = "nixl-ep-v2-exit-code.txt"


def parse_plan(value: str) -> list[list[int]]:
    plan = json.loads(value)
    if not isinstance(plan, list) or not plan:
        raise ValueError("EPv2 plan must contain at least one phase")
    for phase in plan:
        if (
            not isinstance(phase, list)
            or not phase
            or any(type(rank) is not int or rank < 0 for rank in phase)
            or len(set(phase)) != len(phase)
        ):
            raise ValueError("Each EPv2 phase needs distinct nonnegative ranks")
    return plan


class NixlEPV2CmdArgs(CmdArgs):
    """EPv2 driver arguments; additional fields pass through as CLI options."""

    docker_image_url: str
    elastic_script: str = "/workspace/nixl/runtime/ep/tests/elastic/test_elastic_ep.py"
    python_executable: str = "python3"
    num_processes_per_node: int | list[int] = Field(default=4, description="Physical GPU slots per allocated node.")
    plan: str | list[str] = Field(description="JSON list of active public rank IDs for each phase.")
    max_scaleout_ranks: int | list[int] = 1
    max_scaleup_ranks: int | list[int] = Field(
        default=0, description="Declared positions per NVLink domain; 0 derives from plan IDs."
    )
    store_port: int = Field(default=8361, ge=1, le=65535)
    benchmark: bool | list[bool] = False
    kineto: bool | list[bool] = False
    skip_perf_test: bool | list[bool] = False
    perf_phases: str | list[str] = ""
    dtype: Literal["bf16", "fp8", "nvfp4"] | list[Literal["bf16", "fp8", "nvfp4"]] = "bf16"

    @field_validator("num_processes_per_node")
    @classmethod
    def positive_workers(cls, value: int | list[int]) -> int | list[int]:
        if any(n < 1 for n in (value if isinstance(value, list) else [value])):
            raise ValueError("num_processes_per_node must be positive")
        return value

    @field_validator("plan")
    @classmethod
    def valid_plan(cls, value: str | list[str]) -> str | list[str]:
        for plan in value if isinstance(value, list) else [value]:
            parse_plan(plan)
        return value

    @field_validator("max_scaleout_ranks", "max_scaleup_ranks")
    @classmethod
    def nonnegative_topology(cls, value: int | list[int]) -> int | list[int]:
        if any(n < 0 for n in (value if isinstance(value, list) else [value])):
            raise ValueError("Topology maxima must be nonnegative")
        return value


class NixlEPV2TestDefinition(TestDefinition):
    """NIXL EPv2 elastic example using the schema-v2 supervisor protocol."""

    cmd_args: NixlEPV2CmdArgs
    _docker_image: DockerImage | None = None

    @property
    def docker_image(self) -> DockerImage:
        if self._docker_image is None:
            self._docker_image = DockerImage(url=self.cmd_args.docker_image_url)
        return self._docker_image

    @property
    def installables(self) -> list[Installable]:
        return [self.docker_image, *self.git_repos]

    def was_run_successful(self, tr: TestRun) -> JobStatusResult:
        try:
            self.read_results(tr)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return JobStatusResult(is_successful=False, error_message=f"NIXL EPv2: {exc}")
        return JobStatusResult(is_successful=True)

    def read_results(self, tr: TestRun) -> EPV2Results:
        exit_code = int((tr.output_path / EXIT_CODE_FILE).read_text().strip())
        if exit_code:
            raise ValueError(f"EPv2 launch exited with code {exit_code}; see node logs and stderr.txt")
        results = load_results(tr.output_path / RESULTS_FILE)
        results.check_run(self.cmd_args.model_dump(), tr.nnodes)
        launches = json.loads((tr.output_path / "nixl-ep-v2-launches.json").read_text())
        results.check_launches(launches, self.cmd_args.num_processes_per_node, tr.nnodes)
        return results

    def metric_observations(self, system: System, tr: TestRun) -> list[metrics.MetricObservation]:
        del system
        try:
            rows = self.read_results(tr).rows()
        except (OSError, ValueError, TypeError, KeyError):
            return []
        observations = []
        for row in rows:
            name = row["Metric"]
            definition = (
                metrics.ACCURACY
                if name == "Correctness"
                else metrics.BANDWIDTH
                if name.endswith("gbps")
                else metrics.LATENCY
            )
            value = row["Value"] * (1000 if name.endswith("_ms") else 1)
            observations.append(
                metrics.MetricObservation(
                    definition,
                    value,
                    {
                        "phase": str(row["Phase"]),
                        "rank": row["Rank"],
                        "execution_mode": row["Mode"],
                        "backend": "nixl_ep_v2",
                        "operation": f"{row['Kind']}.{name}",
                    },
                )
            )
        return observations
