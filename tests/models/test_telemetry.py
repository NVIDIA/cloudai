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

from cloudai.core import Registry, TelemetryConfig, TestScenarioParser, TestScenarioParsingError
from cloudai.models.scenario import TestScenarioModel
from cloudai.models.telemetry import parse_telemetry_spec
from cloudai.systems.slurm import SlurmSystem
from cloudai.telemetry import NvidiaSmiTelemetryConfig, NvidiaSmiTelemetrySource
from cloudai.workloads.nccl_test import NCCLCmdArgs, NCCLTestDefinition

NVIDIA_SMI = {"enable": True, "interval_ms": 500, "counters": ["power.draw"]}
SCENARIO = {"name": "s", "Tests": [{"id": "1", "test_name": "t"}]}


def test_defaults_to_disabled() -> None:
    cfg = TelemetryConfig(counters=["c"])
    assert cfg.enable is False
    assert cfg.interval_ms == 1000


def test_counters_are_required_for_an_enabled_source() -> None:
    with pytest.raises(ValidationError, match="needs at least one entry in 'counters'"):
        TelemetryConfig(enable=True)
    assert TelemetryConfig(enable=False).counters == []


def test_source_is_switched_off_without_counters() -> None:
    assert parse_telemetry_spec({"nvidia_smi": {"enable": False}})["nvidia_smi"].enable is False


@pytest.mark.parametrize("name", ["../../escape", "gpu power; touch x", "a:b", "", ".", "..", "-n"])
def test_unsafe_table_name_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="Invalid telemetry table name"):
        parse_telemetry_spec({name: {"type": "nvidia_smi", **NVIDIA_SMI}})


@pytest.mark.parametrize("name", ["nvidia_smi", "gpu-power", "gpus.v2", "_x", "0"])
def test_safe_table_name_is_accepted(name: str) -> None:
    assert list(parse_telemetry_spec({name: {"type": "nvidia_smi", **NVIDIA_SMI}})) == [name]


def test_flat_telemetry_table_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"Telemetry entry 'enable' is not a table, expected \[telemetry.enable\]"):
        parse_telemetry_spec({"enable": True})
    with pytest.raises(ValueError, match=r"one \[telemetry.<name>\] table per source"):
        parse_telemetry_spec([1])  # pyright: ignore[reportArgumentType]


def test_source_specific_fields_survive_model_dump(tmp_path: Path) -> None:
    class PluginConfig(TelemetryConfig):
        endpoint: str

    Registry().update_telemetry_source("plugin", NvidiaSmiTelemetrySource, PluginConfig)
    try:
        telemetry = {"plugin": {"counters": ["c"], "endpoint": "http://store:9090"}}
        system = SlurmSystem.model_validate(
            {
                "name": "s",
                "install_path": tmp_path,
                "output_path": tmp_path,
                "default_partition": "p",
                "partitions": [],
                "telemetry": telemetry,
            }
        )
        scenario = TestScenarioModel.model_validate({**SCENARIO, "telemetry": telemetry})
    finally:
        del Registry().telemetry_sources["plugin"], Registry().telemetry_configs["plugin"]

    assert system.model_dump()["telemetry"]["plugin"]["endpoint"] == "http://store:9090"
    assert scenario.model_dump()["telemetry"]["plugin"]["endpoint"] == "http://store:9090"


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


def test_table_not_named_after_its_source_is_told_to_set_type() -> None:
    with pytest.raises(ValueError, match="Set 'type' when the table is not named after its source"):
        parse_telemetry_spec({"gpus": {"enable": False}})

    with pytest.raises(ValueError, match=r"Available sources: [\w, ]+\.$"):
        parse_telemetry_spec({"gpus": {"type": "unknown", "enable": False}})


@pytest.mark.parametrize(
    "override",
    [
        {"unknown": 1},
        {"interval_ms": 0},
        {"counters": []},
        {"counters": ["power.draw; rm -rf /"]},
        {"counters": ["."]},
        {"counters": ["power.draw", "uuid"]},
        {"counters": ["power.draw", "power.draw"]},
    ],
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


def test_test_run_telemetry_is_system_overridden_by_scenario(slurm_system: SlurmSystem) -> None:
    tdef = NCCLTestDefinition(
        name="t", description="d", test_template_name="NcclTest", cmd_args=NCCLCmdArgs(docker_image_url="fake://url")
    )
    slurm_system.telemetry = parse_telemetry_spec(
        {"nvidia_smi": NVIDIA_SMI, "gpus": {"type": "nvidia_smi", "counters": ["memory.used"]}}
    )
    parser = TestScenarioParser(Path(""), slurm_system, {"t": tdef}, {})

    tr = parser._parse_data({**SCENARIO, "telemetry": {"nvidia_smi": {"counters": ["fan.speed"]}}}).test_runs[0]

    assert tr.telemetry == {
        "nvidia_smi": NvidiaSmiTelemetryConfig(type="nvidia_smi", counters=["fan.speed"]),
        "gpus": NvidiaSmiTelemetryConfig(type="nvidia_smi", counters=["memory.used"]),
    }
    assert parser._parse_data(SCENARIO).test_runs[0].telemetry == slurm_system.telemetry


def test_scenario_switches_off_a_system_source(slurm_system: SlurmSystem) -> None:
    tdef = NCCLTestDefinition(
        name="t", description="d", test_template_name="NcclTest", cmd_args=NCCLCmdArgs(docker_image_url="fake://url")
    )
    slurm_system.telemetry = parse_telemetry_spec({"nvidia_smi": NVIDIA_SMI})
    parser = TestScenarioParser(Path(""), slurm_system, {"t": tdef}, {})

    tr = parser._parse_data({**SCENARIO, "telemetry": {"nvidia_smi": {"enable": False}}}).test_runs[0]

    assert tr.telemetry["nvidia_smi"].enable is False


@pytest.mark.parametrize(
    "metric,error",
    [
        ("telemetry:nvidia_smi:power.draw:sum:mean", None),
        ("default", None),
        ("telemetry:nvidia_smi:power.draw:sum:median", "Unknown reduction over time 'median'"),
        ("telemetry:dcgm:power.draw:mean", "telemetry source 'dcgm' is not enabled for this run"),
        ("telemetry:gpus:memory.used:mean", "telemetry source 'gpus' is not enabled for this run"),
        ("telemetry:nvidia_smi:fan.speed:mean", "counter 'fan.speed' is not in the 'counters'"),
    ],
)
def test_telemetry_agent_metrics_are_checked_when_the_scenario_is_loaded(
    slurm_system: SlurmSystem, metric: str, error: str | None
) -> None:
    tdef = NCCLTestDefinition(
        name="t", description="d", test_template_name="NcclTest", cmd_args=NCCLCmdArgs(docker_image_url="fake://url")
    )
    tdef.agent_metrics = [metric]
    slurm_system.telemetry = parse_telemetry_spec(
        {"nvidia_smi": NVIDIA_SMI, "gpus": {"type": "nvidia_smi", "counters": ["memory.used"]}}
    )
    parser = TestScenarioParser(Path(""), slurm_system, {"t": tdef}, {})

    if error is None:
        assert parser._parse_data(SCENARIO).test_runs[0].test.agent_metrics == [metric]
        return
    with pytest.raises(TestScenarioParsingError, match=f"Test '1' cannot use '{metric}' in agent_metrics: .*{error}"):
        parser._parse_data(SCENARIO)
