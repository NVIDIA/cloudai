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
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PhaseResult(BaseModel):
    """One active worker's correctness and optional timing record."""

    model_config = ConfigDict(extra="allow", strict=True)
    phase: int
    ranks: list[int]
    mode: Literal["direct", "hybrid"]
    extent: list[int]
    eager_num_recv: int = Field(ge=0)
    graph_num_recv: int = Field(ge=0)
    graph_rerouted_num_recv: int = Field(ge=0)
    host_id: str | None = None
    gpu_uuid: str | None = None
    pid: int | None = None
    graph_capture_phase: int | None = None
    graph_id: int | None = None
    performance: dict[str, Any] | None


class RankResult(BaseModel):
    """All active phases from one public world rank, including its rejoining workers."""

    model_config = ConfigDict(extra="allow", strict=True)
    world_rank: int
    phases: list[PhaseResult]


def require_measurements(record: dict, names: tuple[str | int, ...]) -> None:
    if not isinstance(record, dict):
        raise ValueError("EPv2 measurements must be objects")
    for name in names:
        value = record.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Missing or invalid EPv2 measurement: {name}")


class EPV2Results(BaseModel):
    """Schema-v2 driver results, kept separate from CloudAI's launch manifest."""

    model_config = ConfigDict(extra="allow", strict=True)
    schema_version: Literal[2]
    config: dict[str, Any]
    plan: list[list[int]]
    ranks: list[RankResult]

    def check_run(self, args: dict[str, Any], nnodes: int) -> None:
        maximum = self.config["maximum_world"]
        if not isinstance(maximum, list) or len(maximum) != 2 or any(type(n) is not int or n < 1 for n in maximum):
            raise ValueError("Invalid EPv2 maximum_world")
        domains, positions = maximum
        requested_positions = args.get("max_scaleup_ranks", 0) or (
            max(rank for phase in json.loads(args["plan"]) for rank in phase) // args["max_scaleout_ranks"] + 1
        )
        if [args["max_scaleout_ranks"], requested_positions] != maximum:
            raise ValueError("EPv2 maximum_world differs from requested topology")
        present = set().union(*json.loads(args["plan"]))
        if len(present) > args["num_processes_per_node"] * nnodes or max(present) >= domains * positions:
            raise ValueError("EPv2 plan exceeds the allocated workers or declared topology")
        if len(self.ranks) != len(present) or {r.world_rank for r in self.ranks} != present:
            raise ValueError("Missing, duplicate, or unexpected EPv2 worker records")
        self._check_config(args)
        if args.get("plan") and self.plan != json.loads(args["plan"]):
            raise ValueError("EPv2 resolved plan differs from the requested plan")
        if not self.plan:
            raise ValueError("EPv2 results contain an empty plan")
        self._check_phases(present, maximum)

    def _check_config(self, args: dict[str, Any]) -> None:
        excluded = {
            "docker_image_url",
            "elastic_script",
            "python_executable",
            "store_port",
            "plan",
            "save_output",
            "num_processes_per_node",
            "max_scaleup_ranks",
        }
        for key, value in args.items():
            if key in excluded:
                continue
            name = "num_processes" if key == "num_processes_per_node" else key
            if self.config.get(name) != value:
                raise ValueError(f"EPv2 recorded configuration differs for {name}")

    def _check_phases(self, present: set[int], maximum: list[int]) -> None:
        for phase in self.plan:
            if not phase or len(set(phase)) != len(phase) or not set(phase) <= present:
                raise ValueError("Invalid active ranks in EPv2 resolved plan")
        topology = {}
        for rank in self.ranks:
            expected = {p for p, active in enumerate(self.plan) if rank.world_rank in active}
            if len(rank.phases) != len(expected) or {p.phase for p in rank.phases} != expected:
                raise ValueError(f"Missing, duplicate, or unexpected phases for rank {rank.world_rank}")
            for record in rank.phases:
                phase = self.plan[record.phase]
                if (
                    record.ranks != phase
                    or len(record.extent) != 2
                    or any(not 1 <= n <= bound for n, bound in zip(record.extent, maximum, strict=True))
                ):
                    raise ValueError(f"EPv2 phase {record.phase} topology differs from the plan")
                if maximum[0] == 1 and record.mode != "direct":
                    raise ValueError("Single-domain EPv2 phase must use direct mode")
                identity = (record.mode, record.extent)
                if record.phase in topology and topology[record.phase] != identity:
                    raise ValueError("EPv2 workers disagree about phase topology or mode")
                topology[record.phase] = identity
                self._check_performance(record)

    def _check_performance(self, record: PhaseResult) -> None:
        selected = {int(p) for p in self.config.get("perf_phases", "").split(",") if p.strip()}
        events = (self.config.get("benchmark", False) or record.phase in selected) and not self.config.get(
            "skip_perf_test", False
        )
        kernels = self.config.get("kineto", False) or record.phase in selected
        perf = record.performance or {}
        if events or "events" in perf:
            event_results = perf.get("events", {})
            if not isinstance(event_results, dict):
                raise ValueError("EPv2 event measurements must be objects")
            for name in ("dispatch", "combine", "pair"):
                require_measurements(event_results.get(name, {}), ("avg_us", "min_us", "max_us"))
            if perf["events"]["pair"]["avg_us"] > 0:
                require_measurements(perf, ("pair_payload_gbps", "remote_payload_gbps"))
        for name in ("pair_payload_gbps", "remote_payload_gbps"):
            if name in perf:
                require_measurements(perf, (name,))
        if kernels or "kineto" in perf:
            require_measurements(perf.get("kineto", {}), ("dispatch_us", "copy_us", "combine_us", "reduce_us"))

    def check_launches(self, launches: list[dict], workers_per_node: int | list[int], nnodes: int) -> None:
        expected = {
            (rank, phase)
            for phase, ranks in enumerate(self.plan)
            for rank in ranks
            if phase == 0 or rank not in self.plan[phase - 1]
        }
        admitted = {}
        node_slots: dict[str, set[str]] = {}
        for launch in launches:
            if launch["exit_code"] != 0 or len(launch["workers"]) != len(launch["expected"]):
                raise ValueError("EPv2 supervisor did not finish all its workers successfully")
            for worker in launch["workers"]:
                key = (worker["rank"], worker["first_phase"])
                if key in admitted:
                    raise ValueError("Duplicate EPv2 worker admission")
                admitted[key] = (launch["node"], worker["gpu"], worker["pid"])
                node_slots.setdefault(launch["node"], set()).add(worker["gpu"])
        if set(admitted) != expected:
            raise ValueError("Missing or unexpected EPv2 worker admissions")
        if (
            not isinstance(workers_per_node, int)
            or len(node_slots) > nnodes
            or any(len(slots) > workers_per_node for slots in node_slots.values())
        ):
            raise ValueError("EPv2 supervisors exceeded the allocated GPU slots")
        self._check_worker_locations(admitted)

    def _check_worker_locations(self, admitted: dict) -> None:
        hosts, gpus, owners = {}, {}, {}
        for rank in self.ranks:
            first = -1
            previous = -2
            graph = None
            for record in sorted(rank.phases, key=lambda p: p.phase):
                if previous + 1 != record.phase:
                    first = record.phase
                    graph = record.graph_id
                node, gpu, pid = admitted[(rank.world_rank, first)]
                if (
                    record.pid != pid
                    or record.graph_capture_phase != first
                    or record.graph_id != graph
                    or not record.host_id
                    or not record.gpu_uuid
                    or record.graph_id is None
                ):
                    raise ValueError("EPv2 worker identity or retained graph differs from its admission")
                if hosts.setdefault(node, record.host_id) != record.host_id:
                    raise ValueError("EPv2 node location changed between phases")
                slot = (node, gpu)
                if gpus.setdefault(slot, record.gpu_uuid) != record.gpu_uuid:
                    raise ValueError("EPv2 GPU location changed between phases")
                if owners.setdefault(slot, rank.world_rank) != rank.world_rank:
                    raise ValueError("EPv2 public ranks shared a reserved GPU slot")
                previous = record.phase
        if len(set(hosts.values())) != len(hosts) or len(set(gpus.values())) != len(gpus):
            raise ValueError("EPv2 supervisors shared physical nodes or GPUs unexpectedly")

    def rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for rank in self.ranks:
            for phase in rank.phases:
                base = {"Rank": rank.world_rank, "Phase": phase.phase, "Mode": phase.mode, "Kind": "phase"}
                rows.append({**base, "Metric": "Correctness", "Value": 1.0})
                perf = phase.performance or {}
                for key in ("pair_payload_gbps", "remote_payload_gbps"):
                    if key in perf:
                        rows.append({**base, "Metric": key, "Value": perf[key]})
                rows.extend(self._timing_rows(base, perf))
        return rows

    @staticmethod
    def _timing_rows(base: dict, perf: dict) -> list[dict[str, Any]]:
        rows = []
        for source in ("events", "kineto"):
            for operation, value in perf.get(source, {}).items():
                values = value if isinstance(value, dict) else {"us": value}
                if source == "kineto":
                    operation = operation.removesuffix("_us")
                for statistic, number in values.items():
                    rows.append({**base, "Metric": f"{source}.{operation}.{statistic}", "Value": number})
        return rows


def load_results(path: Path) -> EPV2Results:
    return EPV2Results.model_validate(json.loads(path.read_text()))
