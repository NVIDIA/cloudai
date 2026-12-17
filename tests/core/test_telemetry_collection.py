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

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from cloudai.core import TestDefinition, TestRun, collect_telemetry_after_job
from cloudai.models.workload import CmdArgs
from cloudai.telemetry import NvidiaSmiTelemetryConfig, NvidiaSmiTelemetrySource

TZ = timezone(timedelta(hours=2))
WINDOW = (datetime(2026, 12, 8, 20, 0, 0, tzinfo=TZ), datetime(2026, 12, 8, 20, 0, 10, 500000, tzinfo=TZ))
WINDOW_TOML = "num_nodes = 2\nstart = 2026-12-08T20:00:00.000+02:00\nend = 2026-12-08T20:00:10.500+02:00\n"


@pytest.fixture
def tr(tmp_path: Path) -> TestRun:
    return TestRun(
        name="test",
        test=TestDefinition(name="test", description="", test_template_name="Test", cmd_args=CmdArgs()),
        num_nodes=2,
        nodes=[],
        output_path=tmp_path,
        telemetry={"nvidia_smi": NvidiaSmiTelemetryConfig(enable=True, counters=["power.draw"])},
    )


def write_window(tr: TestRun, text: str) -> None:
    (tr.output_path / "telemetry").mkdir()
    (tr.output_path / "telemetry" / "window.toml").write_text(text)


def test_collect_after_job_uses_the_recorded_window(tr: TestRun) -> None:
    write_window(tr, WINDOW_TOML)

    with patch.object(NvidiaSmiTelemetrySource, "collect_after_job") as collect:
        collect_telemetry_after_job(tr, ["node01", "node02"])

    collect.assert_called_once_with(["node01", "node02"], *WINDOW)


@pytest.mark.parametrize(
    "window",
    [
        None,
        "num_nodes = 2\nstart = 2026-12-08T20:00:00.000+02:00\n",
        'start = "20:00"\nend = "20:10"\n',
        "start =",
        WINDOW_TOML.replace("+02:00", ""),
        WINDOW_TOML.replace("00.000", "11.000"),
    ],
    ids=["no file", "no end", "not times", "not TOML", "local time", "reversed"],
)
def test_collect_after_job_skips_invalid_windows(tr: TestRun, window: str | None) -> None:
    if window is not None:
        write_window(tr, window)

    with patch.object(NvidiaSmiTelemetrySource, "collect_after_job") as collect:
        collect_telemetry_after_job(tr, ["node01"])

    collect.assert_not_called()


def test_collect_after_job_skips_disabled_sources(tr: TestRun) -> None:
    write_window(tr, WINDOW_TOML)
    tr.telemetry["nvidia_smi"].enable = False

    with patch.object(NvidiaSmiTelemetrySource, "collect_after_job") as collect:
        collect_telemetry_after_job(tr, ["node01"])

    collect.assert_not_called()


def test_failure_is_isolated_to_one_source(tr: TestRun, caplog: pytest.LogCaptureFixture) -> None:
    tr.telemetry["other"] = NvidiaSmiTelemetryConfig(type="nvidia_smi", enable=True, counters=["power.draw"])

    write_window(tr, WINDOW_TOML)
    allocated = ["node01"]

    seen = []

    def collect(nodes: list[str], *args: datetime) -> None:
        seen.append(nodes.pop())
        if len(seen) == 1:
            raise RuntimeError("boom")

    with patch.object(NvidiaSmiTelemetrySource, "collect_after_job", side_effect=collect) as hook:
        collect_telemetry_after_job(tr, allocated)

    assert allocated == ["node01"]
    assert hook.call_count == 2
    assert seen == ["node01", "node01"]
    assert "Telemetry source 'nvidia_smi' failed to collect for test: boom" in caplog.text
