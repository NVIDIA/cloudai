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
    """
    Return the workload window of a run as recorded by the job, with its time zone.

    Raises:
        ValueError: if the file does not hold a start and an end time.
    """
    window = toml.load(run_path / "telemetry" / TELEMETRY_WINDOW_FILE)
    start, end = window.get("start"), window.get("end")  # no "end" means the job did not get past the workload
    if not isinstance(start, datetime) or not isinstance(end, datetime):
        raise ValueError(f"{TELEMETRY_WINDOW_FILE} does not hold a start and an end time")
    return start, end


def collect_telemetry_after_job(
    test_run: TestRun, nodes: list[str], fallback_window: tuple[datetime, datetime] | None = None
) -> None:
    """
    Let every enabled telemetry source of a finished run fetch its counters; a failure is logged, never raised.

    Args:
        test_run: The run that has finished.
        nodes: Names of the nodes the job ran on.
        fallback_window: Start and end of the job, used when the job did not record a workload window.
    """
    sources = {name: config for name, config in test_run.telemetry.items() if config.enable}
    if not sources:
        return
    try:
        start, end = read_window(test_run.output_path)
    except (ValueError, OSError, toml.TomlDecodeError) as e:
        if fallback_window is None:
            logging.warning(f"No workload window for {test_run.name}, telemetry is not collected after the job: {e}")
            return
        start, end = fallback_window

    for name, config in sources.items():
        try:
            Registry().telemetry_source(name, config, test_run.output_path).collect_after_job(nodes, start, end)
        except Exception as e:
            logging.warning(f"Telemetry source '{name}' failed to collect for {test_run.name}: {e}")
