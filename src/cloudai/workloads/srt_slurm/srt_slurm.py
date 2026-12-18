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

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from cloudai.core import HFModel, Installable, JobStatusResult, TestRun
from cloudai.models.workload import CmdArgs, TestDefinition

from .installable import SRTSlurmExecutable
from .results import load_srt_slurm_results


class SRTSlurmCmdArgs(CmdArgs):
    """An existing srt-slurm recipe and the values CloudAI may tune."""

    recipe_path: Path
    cluster_config: Path
    execution_mode: Literal["apply", "render"] = "apply"
    cleanup_timeout_seconds: int = Field(default=120, gt=0)
    # A custom AgentX command owns its concurrency loop, outside the SRT schema.
    agentx_concurrencies: list[int] | None = None
    result_format: Literal["sa-bench", "agentx"] = "sa-bench"
    # native passes typed --set arguments to srtctl; render writes a per-trial
    # recipe copy for older CLIs without --set, replacing existing keys only.
    recipe_override_mode: Literal["native", "render"] = "native"
    recipe_overrides: dict[str, Any] = Field(default_factory=dict)

    def excluded_cmd_args(self) -> list[str]:
        return [
            "cmd_args.recipe_path",
            "cmd_args.cluster_config",
            "cmd_args.result_format",
            "cmd_args.execution_mode",
            "cmd_args.agentx_concurrencies",
            "cmd_args.cleanup_timeout_seconds",
            "cmd_args.recipe_override_mode",
        ]


class SRTSlurmHFModel(BaseModel):
    """An optional model prerequisite, independently configured from the SRT recipe."""

    model_name: str
    revision: str | None = None


class SRTSlurmTestDefinition(TestDefinition):
    """Run one declarative srt-slurm recipe as one CloudAI trial."""

    cmd_args: SRTSlurmCmdArgs
    hf_models: list[str | SRTSlurmHFModel] = Field(
        default_factory=list, description="Optional Hugging Face models to install."
    )
    _srtctl: SRTSlurmExecutable | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def exclude_recipe_structure_from_dse(self) -> "SRTSlurmTestDefinition":
        self.dse_excluded_args = list(dict.fromkeys([*self.dse_excluded_args, *self.cmd_args.excluded_cmd_args()]))
        return self

    @property
    def srtctl(self) -> SRTSlurmExecutable:
        if self._srtctl is None:
            repo = next(
                (
                    repo
                    for repo in self.git_repos
                    if repo.url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git") == "srt-slurm"
                ),
                None,
            )
            if repo is None:
                raise ValueError("SRTSlurm requires a repository named 'srt-slurm' in git_repos.")
            self._srtctl = SRTSlurmExecutable(git_repo=repo)
        return self._srtctl

    @property
    def srtctl_path(self) -> Path:
        if self.srtctl.venv_path is None:
            raise RuntimeError("srt-slurm must be installed before generating its command.")
        return self.srtctl.venv_path.absolute() / "bin" / "srtctl"

    @property
    def installables(self) -> list[Installable]:
        srtctl = self.srtctl
        return [
            srtctl,
            *(repo for repo in self.git_repos if repo is not srtctl.git_repo),
            *(
                HFModel(model_name=model) if isinstance(model, str) else HFModel(**model.model_dump())
                for model in self.hf_models
            ),
        ]

    @staticmethod
    def job_id_path(tr: TestRun) -> Path:
        """Locate the saved job ID used for result lookup and later report regeneration."""
        return tr.output_path / "srt_job_id.txt"

    def job_output_path(self, tr: TestRun) -> Path | None:
        """Return the submitted job's output directory, without guessing its identity."""
        # TestRun has no runtime SlurmJob ID; avoid guessing among old submission directories.
        try:
            job_id = self.job_id_path(tr).read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not job_id.isdigit():
            return None
        return tr.output_path / "srt_slurm_outputs" / job_id

    def metadata_path(self, tr: TestRun) -> Path | None:
        output = self.job_output_path(tr)
        return output / f"{output.name}.json" if output else None

    def rollup_path(self, tr: TestRun) -> Path | None:
        logs = self.logs_path(tr)
        return logs / "benchmark-rollup.json" if logs else None

    def was_run_successful(self, tr: TestRun) -> JobStatusResult:
        try:
            results = load_srt_slurm_results(self, tr)
        except ValueError as error:
            return JobStatusResult(is_successful=False, error_message=str(error))
        if not results:
            return JobStatusResult(is_successful=False, error_message="No usable job-local srt-slurm results found.")
        return JobStatusResult(is_successful=True)

    def logs_path(self, tr: TestRun) -> Path | None:
        output = self.job_output_path(tr)
        return output / "logs" if output else None
