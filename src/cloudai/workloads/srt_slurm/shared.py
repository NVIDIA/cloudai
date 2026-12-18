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

import datetime
import json
import re
import shlex
import shutil
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from cloudai.core import JobStatusResult, TestRun
from cloudai.systems.slurm import SlurmSystem
from cloudai.systems.slurm.slurm_command_gen_strategy import SingleSbatchPlan
from cloudai.util import format_time_limit, parse_time_limit

from .results import checked_results, digest, execution_receipt, gpu_counts
from .srt_slurm import SRTSlurmTestDefinition


class Allocation(BaseModel):
    """Only the scheduler fields exported by shared render schema 2."""

    model_config = ConfigDict(extra="forbid", strict=True)
    account: str | None
    partition: str | None
    time_limit: str | None
    ntasks_per_node: PositiveInt
    gpus_per_node: PositiveInt
    request_gpus: bool
    exclusive: bool
    segment: bool
    directives: dict[str, str]

    def time_seconds(self) -> int:
        """Slurm accepts minutes, minutes:seconds, hours:minutes:seconds and days-hours[:minutes[:seconds]]."""
        if self.time_limit is None:
            return 0
        if not re.fullmatch(r"(?:\d+-)?\d+(?::\d+){0,2}", self.time_limit):
            raise ValueError(f"Invalid Slurm time limit: {self.time_limit}")
        days, dash, time = self.time_limit.rpartition("-")
        parts = time.split(":")
        if dash:
            parts.extend(["0"] * (3 - len(parts)))
        elif len(parts) == 1:
            parts.append("0")
        seconds = int(days) * 86400 if dash else 0
        seconds += sum(int(field) * 60**index for index, field in enumerate(reversed(parts)))
        if seconds == 0:
            raise ValueError("Shared SRT requires a finite Slurm time limit")
        return seconds

    def _extra_directives(self, system: SlurmSystem) -> dict[str, str]:
        args = dict(self.directives)
        if self.exclusive:
            args.setdefault("exclusive", "")
        if system.distribution and args.setdefault("distribution", system.distribution) != system.distribution:
            raise ValueError("Conflicting Slurm distribution")
        for arg in system.extra_sbatch_args:
            key, _, value = arg.removeprefix("--").partition("=")
            if not arg.startswith("--") or (key in args and args[key] != value):
                raise ValueError(f"Invalid or conflicting extra_sbatch_args entry {arg!r}")
            args[key] = value
        flags = {"exclusive", "no-requeue"}
        values = {"cpus-per-task", "mem", "mem-per-cpu", "constraint", "qos", "reservation", "distribution"}
        if "mem" in args and "mem-per-cpu" in args:
            raise ValueError("Conflicting Slurm memory requirements")
        for key, value in args.items():
            if not (
                (key in flags and not value) or (key in values and re.fullmatch(r"[A-Za-z0-9_.&|,\[\]*:-]+", value))
            ):
                raise ValueError(f"Unsupported shared Slurm directive --{key}={value}")
        args["no-requeue"] = ""
        return args

    def headers(self, system: SlurmSystem, nodes: int) -> list[str]:
        for key, expected in (
            ("partition", system.default_partition),
            ("account", system.account),
            ("gpus_per_node", system.gpus_per_node),
            ("ntasks_per_node", system.ntasks_per_node),
        ):
            value = getattr(self, key)
            if value is not None and value != expected and (expected is not None or key == "account"):
                raise ValueError(f"SRT {key}={value} conflicts with CloudAI {expected}")
        args = self._extra_directives(system)
        args["ntasks-per-node"] = str(self.ntasks_per_node)
        args["ntasks"] = str(self.ntasks_per_node * nodes)
        if self.request_gpus:
            if not system.supports_gpu_directives:
                raise ValueError("SRT requires Slurm GPU directives")
            args["gpus-per-node"] = str(self.gpus_per_node)
        if self.segment:
            args["segment"] = str(nodes)
        return [f"#SBATCH --{key}" + (f"={value}" if value else "") for key, value in sorted(args.items())]


class Placement(BaseModel):
    """Node and GPU assignments for a named SRT process."""

    node: str | None
    gpus: list[NonNegativeInt] | None


class LaunchPlan(BaseModel):
    """Compare placement independently of commands, images and environment."""

    schema_version: Literal[1]
    processes: dict[str, Placement] = Field(min_length=1)


class Render(BaseModel):
    """Fields required before admitting a rendered script."""

    model_config = ConfigDict(strict=True)
    schema_version: Literal[2]
    heterogeneous: Literal[False]
    total_nodes: PositiveInt
    frontend_node_index: int
    client_node_index: int
    srtctl_source: str
    script: str
    benchmark_type: str
    concurrencies: list[PositiveInt]
    allocation: Allocation
    metadata: dict[str, Any]

    def prepare(self, system: SlurmSystem, tr: TestRun, repo: Path, revision: str) -> tuple[list[str], dict, int]:
        tdef = cast(SRTSlurmTestDefinition, tr.test)
        root = tr.output_path.absolute()
        folder = root / "srt_render"
        if Path(self.srtctl_source) != repo or Path(self.script) != folder.resolve() / "sbatch_script.sh":
            raise ValueError("SRT render points outside the pinned checkout or prepared directory")
        if self.total_nodes != tr.nnodes:
            raise ValueError(f"SRT requires {self.total_nodes} nodes, CloudAI requests {tr.nnodes}")
        resources = self.metadata.get("resources")
        if not isinstance(resources, dict) or resources.get("gpus_per_node") != self.allocation.gpus_per_node:
            raise ValueError("Missing or inconsistent SRT serving resources")
        gpu_counts(resources, folder / "render.json")
        path = folder / "launch_plan.yaml"
        if not path.is_file():
            raise ValueError(f"Shared SRT execution requires a launch plan at {path}")
        plan = LaunchPlan.model_validate(yaml.safe_load(path.read_text()), strict=True)
        expected = self.concurrencies
        if tdef.cmd_args.result_format == "agentx" and self.benchmark_type == "custom":
            expected = tdef.cmd_args.agentx_concurrencies or []
        elif self.benchmark_type != "sa-bench" or tdef.cmd_args.result_format != "sa-bench":
            raise ValueError("Expected sa-bench or an AgentX custom command")
        if not expected or min(expected) < 1 or len(set(expected)) != len(expected):
            raise ValueError("Provide distinct positive benchmark.concurrencies or agentx_concurrencies")
        seconds = int(parse_time_limit(tr.time_limit or "").total_seconds())
        if seconds <= 0 or seconds < self.allocation.time_seconds():
            raise ValueError("Each time_limit must be positive and cover the SRT time limit")
        cleanup = tdef.cmd_args.cleanup_timeout_seconds
        files = [
            folder / name
            for name in (
                "config.yaml",
                "cluster.yaml",
                "source.yaml",
                "render.json",
                "launch_plan.yaml",
                "sbatch_script.sh",
            )
        ]
        inputs = {
            "identity": {"case": tr.name, "iteration": tr.current_iteration, "step": tr.step},
            "seconds": seconds,
            "cleanup_seconds": cleanup,
            "expected": sorted(expected),
            "format": tdef.cmd_args.result_format,
            "resources": resources,
            "repo": str(repo),
            "revision": revision,
            "declared_revision": tdef.srtctl.git_repo.commit,
            "files": {str(path.relative_to(root)): digest(path) for path in [*files, root / "run_srtctl.sh"]},
        }
        (folder / "inputs.json").write_text(json.dumps(inputs, indent=2))
        shape = {
            "nodes": self.total_nodes,
            "frontend": self.frontend_node_index,
            "client": self.client_node_index,
            "resources": resources,
            "processes": plan.processes,
        }
        return self.allocation.headers(system, tr.nnodes), shape, seconds + cleanup


def _result(tr: TestRun, job_id: str) -> tuple[JobStatusResult, datetime.datetime | None, datetime.datetime | None]:
    start = finish = None
    try:
        receipt = execution_receipt(tr, job_id)
        if receipt["state"] == "not_started":
            return JobStatusResult(False, receipt["error"] or "Not started"), None, None
        start = datetime.datetime.fromisoformat(receipt["start"])
        finish = datetime.datetime.fromisoformat(receipt["finish"])
        if receipt["state"] != "completed":
            return JobStatusResult(False, receipt["error"] or "SRT execution failed"), start, finish
        if (tr.output_path / "srt_job_id.txt").read_text().strip() != job_id:
            return JobStatusResult(False, "Mismatched SRT parent job ID"), start, finish
        checked_results(tr.output_path, job_id)
        return JobStatusResult(True), start, finish
    except (OSError, ValueError) as exc:
        return JobStatusResult(False, str(exc)), start, finish


def batch_plan(root: Path, runs: list[TestRun], prepared: list[tuple[list[str], dict, int]]) -> SingleSbatchPlan:
    headers, placement, _ = prepared[0]
    if any((args, shape) != (headers, placement) for args, shape, _ in prepared):
        raise ValueError("All SRT executions must have identical allocation requirements and role placement")
    total = datetime.timedelta(seconds=sum(seconds for _, _, seconds in prepared), minutes=2)
    # The compute host may have a different architecture from CloudAI's virtualenv.
    runtime = root / "srt_runner"
    (runtime / "runtime").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("results.py"), runtime / "results.py")
    shutil.copyfile(Path(__file__).parent / "runtime" / "execute.py", runtime / "runtime" / "execute.py")
    command = shlex.join(
        [
            "/usr/bin/python3",
            "-Es",
            "-m",
            "srt_runner.runtime.execute",
            *(str(tr.output_path.absolute()) for tr in runs),
        ]
    )
    return SingleSbatchPlan(
        runs=runs,
        directives=[*headers, f"#SBATCH --time={format_time_limit(total)}"],
        command=f"cd {shlex.quote(str(root.absolute()))} && exec {command}",
        result=_result,
    )
