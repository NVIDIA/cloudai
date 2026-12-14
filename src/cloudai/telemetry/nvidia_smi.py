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

import math
import re
from datetime import datetime
from pathlib import Path

from pydantic import field_validator

from cloudai.core import TelemetryConfig, TelemetrySample, TelemetrySource

NODE_FILE_PREFIX = "node-"
TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M:%S.%f"
COUNTER_NAME = re.compile(r"[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*")
FIXED_FIELDS = ("timestamp", "index", "uuid")


class NvidiaSmiTelemetryConfig(TelemetryConfig):
    """Configuration of the ``nvidia_smi`` telemetry source."""

    @field_validator("counters")
    @classmethod
    def check_counter_names(cls, value: list[str]) -> list[str]:
        for counter in value:
            if not COUNTER_NAME.fullmatch(counter):
                raise ValueError(f"'{counter}' is not a valid nvidia-smi --query-gpu field name.")
            if counter in FIXED_FIELDS:
                raise ValueError(f"'{counter}' is always collected and cannot be listed as a counter.")
        if len(set(value)) != len(value):
            raise ValueError("Counters are listed more than once.")
        return value


class NvidiaSmiTelemetrySource(TelemetrySource):
    """
    GPU counters sampled with ``nvidia-smi`` on every job node.

    Counters are ``nvidia-smi --query-gpu`` field names (see ``nvidia-smi --help-query-gpu``). The raw output is
    the CSV nvidia-smi prints, one ``node-<hostname>.csv`` file per node.
    """

    def node_command(self) -> str:
        config = self.config
        fields = ",".join(["timestamp", "index", "uuid", *config.counters])
        return f"nvidia-smi --query-gpu={fields} --format=csv -lms {config.interval_ms}"

    def samples(self, counter: str) -> list[TelemetrySample]:
        result: list[TelemetrySample] = []
        for path in sorted(self.output_dir.glob(f"{NODE_FILE_PREFIX}*.csv")):
            result.extend(self._file_samples(path, counter))
        return result

    def _file_samples(self, path: Path, counter: str) -> list[TelemetrySample]:
        text = path.read_text()
        lines = text.splitlines()
        if not text.endswith("\n"):
            lines = lines[:-1]  # the sampler was stopped in the middle of a line; a cut value still parses
        if not lines:
            return []

        # Header cells carry the unit ("power.draw [W]"), value cells too ("222.57 W").
        header = [cell.strip().split(" [")[0] for cell in lines[0].split(",")]
        if counter not in header or "timestamp" not in header or "index" not in header:
            return []
        value_idx, time_idx, device_idx = header.index(counter), header.index("timestamp"), header.index("index")

        node = path.stem[len(NODE_FILE_PREFIX) :]
        result: list[TelemetrySample] = []
        silent: set[str] = set()
        for line in lines[1:]:
            cells = [cell.strip() for cell in line.split(",")]
            if len(cells) != len(header):
                continue
            try:
                timestamp = datetime.strptime(cells[time_idx], TIMESTAMP_FORMAT)
                value = float(cells[value_idx].split()[0])
            except (ValueError, IndexError):
                silent.add(cells[device_idx])  # e.g. "[N/A]" for a counter the GPU does not report
                continue
            if not math.isfinite(value):
                silent.add(cells[device_idx])
                continue
            result.append(TelemetrySample(timestamp=timestamp, node=node, device=cells[device_idx], value=value))
        silent -= {sample.device for sample in result}
        if silent:
            # Leaving such a GPU out would turn a sum or a mean over GPUs into one over fewer GPUs.
            raise ValueError(f"GPU {', '.join(sorted(silent))} on {node} reports no value for '{counter}'")
        return result
