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

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from typing_extensions import Self

# Not from cloudai.core: that module imports System, which imports this one.
from cloudai._core.registry import Registry
from cloudai._core.telemetry_source import TELEMETRY_WINDOW_FILE

# A table name becomes a directory name, a part of shell commands and a part of metric names.
TABLE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


class TelemetryConfig(BaseModel):
    """Configuration shared by all telemetry sources."""

    model_config = ConfigDict(extra="forbid")

    type: str | None = Field(default=None, description="Name of the source. Defaults to the table name.")
    enable: bool = Field(default=False, description="Collect from this source.")
    interval_ms: int = Field(default=1000, gt=0, description="Time between two samples, in milliseconds.")
    counters: list[str] = Field(
        default_factory=list,
        description="Counters to collect, named as the source names them. Each source validates its own names.",
    )

    @model_validator(mode="after")
    def check_enabled_source_has_counters(self) -> Self:
        if self.enable and not self.counters:
            raise ValueError("An enabled telemetry source needs at least one entry in 'counters'.")
        return self


def parse_telemetry_spec(value: dict[str, Any] | None) -> dict[str, TelemetryConfig]:
    """
    Parse ``[telemetry.<name>]`` tables into the config models of their sources.

    The source is selected by the ``type`` field and defaults to the table name.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Telemetry is configured with one [telemetry.<name>] table per source.")

    parsed: dict[str, TelemetryConfig] = {}
    for name, cfg in value.items():
        if not isinstance(name, str) or not TABLE_NAME.fullmatch(name):
            raise ValueError(
                f"Invalid telemetry table name '{name}': use letters, digits, '_', '.' and '-', "
                "starting with a letter, a digit or '_'."
            )
        if name == TELEMETRY_WINDOW_FILE:
            raise ValueError(
                f"Invalid telemetry table name '{name}': it is the name of the file that holds the workload window."
            )
        if isinstance(cfg, TelemetryConfig):
            parsed[name] = cfg
            continue
        if not isinstance(cfg, dict):
            raise ValueError(f"Telemetry entry '{name}' is not a table, expected [telemetry.{name}] with its fields.")

        source_type = cfg.get("type") or name
        config_cls = Registry().telemetry_configs.get(source_type)
        if not config_cls:
            hint = "" if cfg.get("type") else " Set 'type' when the table is not named after its source."
            raise ValueError(
                f"Telemetry source '{source_type}' (table '{name}') not found in the registry. "
                f"Available sources: {', '.join(Registry().telemetry_configs.keys())}.{hint}"
            )
        try:
            parsed[name] = config_cls.model_validate({**cfg, "type": source_type})
        except ValidationError as e:
            raise ValueError(f"Error validating telemetry configuration '{name}' as {config_cls.__name__}: {e}") from e
    return parsed
