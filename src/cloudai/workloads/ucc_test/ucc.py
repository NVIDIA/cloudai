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

from typing import Literal, Optional, Union

from cloudai.core import DockerImage, Installable, JobStatusResult, TestRun
from cloudai.models.workload import CmdArgs, TestDefinition


class UCCCmdArgs(CmdArgs):
    """UCC test command arguments."""

    docker_image_url: str
    collective: Union[
        Literal[
            "allgather",
            "allgatherv",
            "allreduce",
            "alltoall",
            "alltoallv",
            "barrier",
            "bcast",
            "gather",
            "gatherv",
            "reduce",
            "reduce_scatter",
            "reduce_scatterv",
            "scatter",
            "scatterv",
            "memcpy",
            "reducedt",
            "reducedt_strided",
        ],
        list[
            Literal[
                "allgather",
                "allgatherv",
                "allreduce",
                "alltoall",
                "alltoallv",
                "barrier",
                "bcast",
                "gather",
                "gatherv",
                "reduce",
                "reduce_scatter",
                "reduce_scatterv",
                "scatter",
                "scatterv",
                "memcpy",
                "reducedt",
                "reducedt_strided",
            ]
        ],
    ] = "alltoall"
    b: Union[int, list[int]] = 1
    e: Union[str, list[str]] = "8M"
    gen: Union[str, list[str], None] = None
    use_deepep_matrix: bool = False


class UCCTestDefinition(TestDefinition):
    """Test object for UCC."""

    cmd_args: UCCCmdArgs
    _docker_image: Optional[DockerImage] = None

    @property
    def docker_image(self) -> DockerImage:
        if not self._docker_image:
            self._docker_image = DockerImage(url=self.cmd_args.docker_image_url)
        return self._docker_image

    @property
    def installables(self) -> list[Installable]:
        return [self.docker_image]

    def was_run_successful(self, tr: TestRun) -> JobStatusResult:
        from .report_generation_strategy import parse_ucc_output

        stdout_path = tr.output_path / "stdout.txt"
        if not stdout_path.is_file():
            return JobStatusResult(is_successful=False, error_message=f"UCC output file not found: {stdout_path}")

        for log_path in (stdout_path, tr.output_path / "stderr.txt"):
            if log_path.is_file() and "Benchmark failed with status" in log_path.read_text():
                return JobStatusResult(is_successful=False, error_message=f"UCC benchmark failure in {log_path}")

        data = parse_ucc_output(stdout_path)
        if data is None:
            return JobStatusResult(
                is_successful=False,
                error_message=f"No UCC result rows found in {stdout_path}. Check stdout.txt and stderr.txt for errors.",
            )

        try:
            data[["Time Avg (us)", "Time Min (us)", "Time Max (us)"]].astype(float)
        except ValueError:
            return JobStatusResult(is_successful=False, error_message=f"Invalid UCC timing results in {stdout_path}")

        return JobStatusResult(is_successful=True)
