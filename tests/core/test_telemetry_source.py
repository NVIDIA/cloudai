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

from cloudai.core import Registry, TelemetryConfig, TelemetrySample, TelemetrySource


class MySource(TelemetrySource):
    def samples(self, counter: str) -> list[TelemetrySample]:
        return []


@pytest.fixture
def registry():
    registry = Registry()
    sources, configs = dict(registry.telemetry_sources), dict(registry.telemetry_configs)
    yield registry
    registry.telemetry_sources.clear()
    registry.telemetry_sources.update(sources)
    registry.telemetry_configs.clear()
    registry.telemetry_configs.update(configs)


def test_output_dir_and_default_node_command(tmp_path: Path) -> None:
    source = MySource("my", TelemetryConfig(counters=["c"]), tmp_path)
    assert source.output_dir == tmp_path / "telemetry" / "my"
    assert source.node_command() is None


def test_add_telemetry_source(registry: Registry) -> None:
    registry.add_telemetry_source("my", MySource, TelemetryConfig)
    assert registry.telemetry_sources["my"] is MySource
    assert registry.telemetry_configs["my"] is TelemetryConfig


def test_add_telemetry_source_duplicate(registry: Registry) -> None:
    registry.add_telemetry_source("my", MySource, TelemetryConfig)
    with pytest.raises(ValueError, match="Duplicating telemetry source implementation for 'my'"):
        registry.add_telemetry_source("my", MySource, TelemetryConfig)


def test_update_telemetry_source(registry: Registry) -> None:
    class Another(MySource):
        pass

    registry.add_telemetry_source("my", MySource, TelemetryConfig)
    registry.update_telemetry_source("my", Another, TelemetryConfig)
    assert registry.telemetry_sources["my"] is Another


def test_registry_creates_the_source_of_a_table(registry: Registry, tmp_path: Path) -> None:
    registry.add_telemetry_source("my", MySource, TelemetryConfig)

    by_name = registry.telemetry_source("my", TelemetryConfig(), tmp_path)
    by_type = registry.telemetry_source("other", TelemetryConfig(type="my"), tmp_path)

    assert isinstance(by_name, MySource) and isinstance(by_type, MySource)
    assert by_type.output_dir == tmp_path / "telemetry" / "other"
