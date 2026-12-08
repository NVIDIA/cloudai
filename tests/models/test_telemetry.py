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

import pytest
from pydantic import ValidationError

from cloudai.core import TelemetryConfig, TestScenarioParser
from cloudai.models.scenario import TestScenarioModel
from cloudai.models.telemetry import parse_telemetry_spec
from cloudai.systems.slurm import SlurmSystem
from cloudai.telemetry import NvidiaSmiTelemetryConfig
from cloudai.workloads.nccl_test import NCCLCmdArgs, NCCLTestDefinition

NVIDIA_SMI = {"enable": True, "interval_ms": 500, "counters": ["power.draw"]}
SCENARIO = {"name": "s", "Tests": [{"id": "1", "test_name": "t"}]}


def test_defaults_to_disabled() -> None:
    cfg = TelemetryConfig(counters=["c"])
    assert cfg.enable is False
    assert cfg.interval_ms == 1000


def test_counters_are_required_for_every_source() -> None:
    with pytest.raises(ValidationError):
        TelemetryConfig()  # pyright: ignore[reportCallIssue]


def test_none_parses_to_empty() -> None:
    assert parse_telemetry_spec(None) == {}


def test_source_defaults_to_table_name() -> None:
    parsed = parse_telemetry_spec({"nvidia_smi": NVIDIA_SMI})
    assert parsed == {
        "nvidia_smi": NvidiaSmiTelemetryConfig(type="nvidia_smi", enable=True, interval_ms=500, counters=["power.draw"])
    }


def test_type_selects_source() -> None:
    parsed = parse_telemetry_spec({"gpus": {"type": "nvidia_smi", **NVIDIA_SMI}})
    assert isinstance(parsed["gpus"], NvidiaSmiTelemetryConfig)
    assert parsed["gpus"].type == "nvidia_smi"


def test_unknown_source_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"Telemetry source 'unknown' \(table 'unknown'\) not found in the registry"):
        parse_telemetry_spec({"unknown": {"enable": True}})


@pytest.mark.parametrize(
    "override",
    [{"unknown": 1}, {"interval_ms": 0}, {"counters": []}, {"counters": ["power.draw; rm -rf /"]}],
)
def test_invalid_config_is_rejected(override: dict) -> None:
    with pytest.raises(ValueError, match="Error validating telemetry configuration 'nvidia_smi'"):
        parse_telemetry_spec({"nvidia_smi": {**NVIDIA_SMI, **override}})


def test_system_parses_telemetry(tmp_path: Path) -> None:
    system = SlurmSystem.model_validate(
        {
            "name": "s",
            "install_path": tmp_path,
            "output_path": tmp_path,
            "default_partition": "p",
            "partitions": [],
            "telemetry": {"nvidia_smi": NVIDIA_SMI},
        }
    )
    assert isinstance(system.telemetry["nvidia_smi"], NvidiaSmiTelemetryConfig)


def test_system_has_no_telemetry_by_default(slurm_system: SlurmSystem) -> None:
    assert slurm_system.telemetry == {}


def test_scenario_model_parses_telemetry() -> None:
    model = TestScenarioModel.model_validate({**SCENARIO, "telemetry": {"nvidia_smi": NVIDIA_SMI}})
    assert isinstance(model.telemetry["nvidia_smi"], NvidiaSmiTelemetryConfig)
    assert TestScenarioModel.model_validate(SCENARIO).telemetry == {}


def test_scenario_telemetry_reaches_test_scenario(slurm_system: SlurmSystem) -> None:
    tdef = NCCLTestDefinition(
        name="t", description="d", test_template_name="NcclTest", cmd_args=NCCLCmdArgs(docker_image_url="fake://url")
    )
    parser = TestScenarioParser(Path(""), slurm_system, {"t": tdef}, {})

    scenario = parser._parse_data({**SCENARIO, "telemetry": {"nvidia_smi": NVIDIA_SMI}})

    assert isinstance(scenario.telemetry["nvidia_smi"], NvidiaSmiTelemetryConfig)
    assert parser._parse_data(SCENARIO).telemetry == {}
