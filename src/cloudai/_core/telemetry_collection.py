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

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import toml

from .registry import Registry
from .telemetry_source import TELEMETRY_WINDOW_FILE

if TYPE_CHECKING:
    from .test_scenario import TestRun


def read_window(run_path: Path) -> tuple[datetime, datetime]:
    """Read the workload times with the UTC offsets recorded on the cluster."""
    window = toml.load(run_path / "telemetry" / TELEMETRY_WINDOW_FILE)
    start, end = window.get("start"), window.get("end")  # no "end" means the job did not get past the workload
    if not isinstance(start, datetime) or not isinstance(end, datetime):
        raise ValueError(f"{TELEMETRY_WINDOW_FILE} does not hold a start and an end time")
    if start.tzinfo is None or end.tzinfo is None or end < start:
        raise ValueError(f"{TELEMETRY_WINDOW_FILE} needs ordered timestamps with UTC offsets")
    return start, end


def collect_telemetry_after_job(test_run: TestRun, nodes: list[str]) -> None:
    """Query only the recorded workload window. Allocation times can include hooks or other cases."""
    sources = {name: config for name, config in test_run.telemetry.items() if config.enable}
    if not sources or not (test_run.output_path / "telemetry").is_dir():
        return
    try:
        start, end = read_window(test_run.output_path)
    except (ValueError, OSError, toml.TomlDecodeError) as e:
        logging.warning(f"Skipping post-job telemetry for {test_run.name}: {e}")
        return

    for name, config in sources.items():
        try:
            Registry().telemetry_source(name, config, test_run.output_path).collect_after_job(nodes.copy(), start, end)
        except Exception as e:
            logging.warning(f"Telemetry source '{name}' failed to collect for {test_run.name}: {e}")
