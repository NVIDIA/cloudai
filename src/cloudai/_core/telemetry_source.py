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

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cloudai.models.telemetry import TelemetryConfig

# Written to <run directory>/telemetry/ by the system: when the workload started and ended, on how many nodes.
TELEMETRY_WINDOW_FILE = "window.toml"


@dataclass(frozen=True)
class TelemetrySample:
    """One counter value from one device on one node."""

    timestamp: datetime
    node: str
    device: str
    value: float


class TelemetrySource(ABC):
    """
    A source of system counters collected next to a workload.

    A source keeps its raw output in ``<run directory>/telemetry/<name>/`` and knows how to parse it. Live sources
    return a command from ``node_command`` that the system runs on every job node while the workload runs.
    Post-mortem sources override ``collect_after_job`` to fetch the counters from a store once the job has ended.
    """

    def __init__(self, name: str, config: TelemetryConfig, run_path: Path) -> None:
        self.name = name
        self.config = config
        self.run_path = run_path

    @property
    def output_dir(self) -> Path:
        """Directory holding the raw output of this source for one run."""
        return self.run_path / "telemetry" / self.name

    def node_command(self) -> str | None:
        """Return the per-node sampling command writing raw samples to stdout, or None if not a live source."""
        return None

    def collect_after_job(self, nodes: list[str], start: datetime, end: datetime) -> None:  # noqa: B027
        """
        Fetch counters into ``output_dir`` before the runner resumes polling other jobs.

        The runner logs exceptions and continues with the next source. Limit how long the hook can block.

        Args:
            nodes: Names of the nodes the job ran on.
            start: Start of the workload window, with a time zone.
            end: End of the workload window, with a time zone.
        """

    @abstractmethod
    def samples(self, counter: str) -> list[TelemetrySample]:
        """
        Return all samples of a counter found in the raw output, or an empty list if there are none.

        Raises:
            ValueError: if a source can tell that the raw output is incomplete.
        """
