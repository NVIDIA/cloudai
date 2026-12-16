# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import warnings
from typing import TYPE_CHECKING, Any, Callable, ClassVar, List, Set, Tuple, Type, cast

if TYPE_CHECKING:
    from pathlib import Path

    from ..configurator.base_agent import BaseAgent
    from ..models.scenario import ReportConfig
    from ..models.telemetry import TelemetryConfig
    from ..models.workload import TestDefinition
    from ..reporter import Reporter
    from .base_installer import BaseInstaller
    from .base_runner import BaseRunner
    from .command_gen_strategy import CommandGenStrategy
    from .grading_strategy import GradingStrategy
    from .json_gen_strategy import JsonGenStrategy
    from .report_generation_strategy import ReportGenerationStrategy
    from .system import System
    from .telemetry_source import TelemetrySource

RewardFunction = Callable[[List[float]], float]


class Singleton(type):
    """Singleton metaclass."""

    _instance = None

    def __new__(cls, name, bases, dct):
        if not isinstance(cls._instance, cls):
            cls._instance = super().__new__(cls, name, bases, dct)
        return cls._instance


class Registry(metaclass=Singleton):
    """Registry for implementations mappings."""

    runners_map: ClassVar[dict[str, Type[BaseRunner]]] = {}
    installers_map: ClassVar[dict[str, Type[BaseInstaller]]] = {}
    systems_map: ClassVar[dict[str, Type[System]]] = {}
    test_definitions_map: ClassVar[dict[str, Type[TestDefinition]]] = {}
    agents_map: ClassVar[dict[str, Type[BaseAgent]]] = {}
    agent_entrypoints_map: ClassVar[dict[str, Any]] = {}
    reports_map: ClassVar[dict[Type[TestDefinition], Set[Type[ReportGenerationStrategy]]]] = {}
    scenario_reports: ClassVar[dict[str, type[Reporter]]] = {}
    report_configs: ClassVar[dict[str, ReportConfig]] = {}
    telemetry_sources: ClassVar[dict[str, type[TelemetrySource]]] = {}
    telemetry_configs: ClassVar[dict[str, type[TelemetryConfig]]] = {}
    reward_functions_map: ClassVar[dict[str, RewardFunction]] = {}
    reward_function_entrypoints_map: ClassVar[dict[str, Any]] = {}
    command_gen_strategies_map: ClassVar[dict[tuple[Type[System], Type[TestDefinition]], Type[CommandGenStrategy]]] = {}
    json_gen_strategies_map: ClassVar[dict[tuple[Type[System], Type[TestDefinition]], Type[JsonGenStrategy]]] = {}
    grading_strategies_map: ClassVar[dict[Tuple[Type[System], Type[TestDefinition]], Type[GradingStrategy]]] = {}

    def add_runner(self, name: str, value: Type[BaseRunner]) -> None:
        """
        Add a new runner implementation mapping.

        Args:
            name (str): The name of the runner.
            value (Type[BaseRunner]): The runner implementation.

        Raises:
            ValueError: If the runner implementation already exists.
        """
        if name in self.runners_map:
            raise ValueError(f"Duplicating implementation for '{name}', use 'update()' for replacement.")
        self.update_runner(name, value)

    def update_runner(self, name: str, value: Type[BaseRunner]) -> None:
        """
        Create or replace runner implementation mapping.

        Args:
            name (str): The name of the runner.
            value (Type[BaseRunner]): The runner implementation.
        """
        self.runners_map[name] = value

    def add_grading_strategy(
        self, system_type: Type[System], tdef_type: Type[TestDefinition], strategy: Type[GradingStrategy]
    ) -> None:
        key = (system_type, tdef_type)
        if key in self.grading_strategies_map:
            raise ValueError(f"Duplicating implementation for '{key}', use 'update()' for replacement.")
        self.update_grading_strategy(key, strategy)

    def update_grading_strategy(
        self, key: Tuple[Type[System], Type[TestDefinition]], value: Type[GradingStrategy]
    ) -> None:
        self.grading_strategies_map[key] = value

    def get_grading_strategy(self, system_type: Type[System], tdef_type: Type[TestDefinition]) -> Type[GradingStrategy]:
        if (system_type, tdef_type) not in self.grading_strategies_map:
            raise KeyError(f"Grading gen strategy for '{system_type.__name__}, {tdef_type.__name__}' not found.")
        return self.grading_strategies_map[(system_type, tdef_type)]

    def add_installer(self, name: str, value: Type[BaseInstaller]) -> None:
        """
        Add a new installer implementation mapping.

        Args:
            name (str): The name of the installer.
            value (Type[BaseInstaller]): The installer implementation.

        Raises:
            ValueError: If the installer implementation already exists.
        """
        if name in self.installers_map:
            raise ValueError(f"Duplicating implementation for '{name}', use 'update()' for replacement.")
        self.update_installer(name, value)

    def update_installer(self, name: str, value: Type[BaseInstaller]) -> None:
        """
        Create or replace installer implementation mapping.

        Args:
            name (str): The name of the installer.
            value (Type[BaseInstaller]): The installer implementation.
        """
        self.installers_map[name] = value

    def add_system(self, name: str, value: Type[System]) -> None:
        """
        Add a new system implementation mapping.

        Args:
            name (str): The name of the system.
            value (Type[System]): The system implementation.

        Raises:
            ValueError: If the system implementation already exists.
        """
        if name in self.systems_map:
            raise ValueError(f"Duplicating implementation for '{name}', use 'update()' for replacement.")
        self.update_system(name, value)

    def update_system(self, name: str, value: Type[System]) -> None:
        """
        Create or replace system implementation mapping.

        Args:
            name (str): The name of the system.
            value (Type[System]): The system implementation.
        """
        self.systems_map[name] = value

    def add_test_definition(self, name: str, value: Type[TestDefinition]) -> None:
        """
        Add a new test definition implementation mapping.

        Args:
            name (str): The name of the test definition.
            value (Type[TestDefinition]): The test definition implementation.

        Raises:
            ValueError: If the test definition implementation already exists.
        """
        if name in self.test_definitions_map:
            raise ValueError(f"Duplicating implementation for '{name}', use 'update()' for replacement.")
        self.update_test_definition(name, value)

    def update_test_definition(self, name: str, value: Type[TestDefinition]) -> None:
        """
        Create or replace test definition implementation mapping.

        Args:
            name (str): The name of the test definition.
            value (Type[TestDefinition]): The test definition implementation.
        """
        self.test_definitions_map[name] = value

    def add_agent(self, name: str, value: Type[BaseAgent]) -> None:
        """
        Add a new agent implementation mapping.

        Args:
            name (str): The name of the agent.
            value (Type[BaseAgent]): The agent implementation.

        Raises:
            ValueError: If the agent implementation already exists.
        """
        if self.has_agent(name):
            raise ValueError(f"Duplicating implementation for '{name}', use 'update()' for replacement.")
        self.update_agent(name, value)

    def update_agent(self, name: str, value: Type[BaseAgent]) -> None:
        """
        Create or replace agent implementation mapping.

        Args:
            name (str): The name of the agent.
            value (Type[BaseAgent]): The agent implementation.
        """
        self.agents_map[name] = value
        self.agent_entrypoints_map.pop(name, None)

    def add_entrypoint_agent(self, name: str, value: Any) -> None:
        """
        Add a lazily loaded entry point agent mapping.

        Args:
            name (str): The name of the agent.
            value (Any): The importlib.metadata entry point for the agent.

        Raises:
            ValueError: If the agent implementation already exists.
        """
        if self.has_agent(name):
            raise ValueError(f"Duplicating implementation for '{name}', use 'update()' for replacement.")
        self.agent_entrypoints_map[name] = value

    def has_agent(self, name: str) -> bool:
        """Return whether an agent is registered or available as a lazy entry point."""
        return name in self.agents_map or name in self.agent_entrypoints_map

    def agent_names(self) -> list[str]:
        """Return all registered agent names, including unresolved entry point agents."""
        return sorted(set(self.agents_map) | set(self.agent_entrypoints_map))

    def get_agent(self, name: str) -> Type[BaseAgent]:
        """Resolve an agent class by name, loading entry point agents on first use."""
        if name in self.agents_map:
            return self.agents_map[name]

        if name not in self.agent_entrypoints_map:
            raise KeyError(f"Agent '{name}' not found. Available agents: {self.agent_names()}")

        ep = self.agent_entrypoints_map[name]
        cls = ep.load()

        from cloudai.configurator.base_agent import BaseAgent

        if not issubclass(cls, BaseAgent):
            warnings.warn(
                f"Skipping entrypoint: {name} -> {ep.value} class={cls} (not a subclass of BaseAgent)", stacklevel=2
            )
            raise TypeError(f"Entry point agent '{name}' resolved to {cls}, which is not a subclass of BaseAgent.")

        self.update_agent(name, cls)
        return cls

    def add_report(self, tdef_type: Type[TestDefinition], value: Type[ReportGenerationStrategy]) -> None:
        existing_reports = self.reports_map.get(tdef_type, set())
        existing_reports.add(value)
        self.update_report(tdef_type, existing_reports)

    def update_report(self, tdef_type: Type[TestDefinition], reports: Set[Type[ReportGenerationStrategy]]) -> None:
        self.reports_map[tdef_type] = reports

    def add_scenario_report(self, name: str, report: type[Reporter], config: ReportConfig) -> None:
        if name in self.scenario_reports:
            raise ValueError(
                f"Duplicating scenario report implementation for '{name}', use 'update()' for replacement."
            )
        self.update_scenario_report(name, report, config)

    def update_scenario_report(self, name: str, report: type[Reporter], config: ReportConfig) -> None:
        self.scenario_reports[name] = report
        self.report_configs[name] = config

    def ordered_scenario_reports(self) -> list[tuple[str, type[Reporter]]]:
        def report_order(k: str) -> int:
            return {
                "per_test": 0,  # first
                "status": 2,
                "dse": 3,
                "tarball": 4,
                "s3": 5,  # last, must observe every other report's output
            }.get(k, 1)

        return sorted(self.scenario_reports.items(), key=lambda kv: report_order(kv[0]))

    def add_telemetry_source(self, name: str, source: type[TelemetrySource], config: type[TelemetryConfig]) -> None:
        if name in self.telemetry_sources:
            raise ValueError(
                f"Duplicating telemetry source implementation for '{name}', "
                "use 'update_telemetry_source()' for replacement."
            )
        self.update_telemetry_source(name, source, config)

    def update_telemetry_source(self, name: str, source: type[TelemetrySource], config: type[TelemetryConfig]) -> None:
        self.telemetry_sources[name] = source
        self.telemetry_configs[name] = config

    def telemetry_source(self, name: str, config: TelemetryConfig, run_path: Path) -> TelemetrySource:
        """Create the source configured by a ``[telemetry.<name>]`` table for one run directory."""
        return self.telemetry_sources[config.type or name](name, config, run_path)

    def add_reward_function(self, name: str, value: RewardFunction) -> None:
        if self.has_reward_function(name):
            raise ValueError(f"Duplicating implementation for '{name}', use 'update()' for replacement.")
        self.update_reward_function(name, value)

    def update_reward_function(self, name: str, value: RewardFunction) -> None:
        self.reward_functions_map[name] = value
        self.reward_function_entrypoints_map.pop(name, None)

    def add_entrypoint_reward_function(self, name: str, value: Any) -> None:
        if self.has_reward_function(name):
            raise ValueError(f"Duplicating implementation for '{name}', use 'update()' for replacement.")
        self.reward_function_entrypoints_map[name] = value

    def has_reward_function(self, name: str) -> bool:
        return name in self.reward_functions_map or name in self.reward_function_entrypoints_map

    def reward_function_names(self) -> list[str]:
        return sorted(set(self.reward_functions_map) | set(self.reward_function_entrypoints_map))

    def get_reward_function(self, name: str) -> RewardFunction:
        if name in self.reward_functions_map:
            return self.reward_functions_map[name]

        if name not in self.reward_function_entrypoints_map:
            raise KeyError(f"Reward function '{name}' not found. Available functions: {self.reward_function_names()}")

        ep = self.reward_function_entrypoints_map[name]
        reward_function = cast(RewardFunction, ep.load())

        if not callable(reward_function):
            warnings.warn(
                f"Skipping entrypoint: {name} -> {ep.value} object={reward_function} (not callable)", stacklevel=2
            )
            raise TypeError(
                f"Entry point reward function '{name}' resolved to {reward_function}, which is not callable."
            )

        self.update_reward_function(name, reward_function)
        return reward_function

    def add_command_gen_strategy(
        self, system_type: Type[System], tdef_type: Type[TestDefinition], value: Type[CommandGenStrategy]
    ) -> None:
        if (system_type, tdef_type) in self.command_gen_strategies_map:
            raise ValueError(
                f"Duplicating implementation for '{system_type.__name__}, {tdef_type.__name__}', use 'update()' "
                "for replacement."
            )
        self.update_command_gen_strategy(system_type, tdef_type, value)

    def update_command_gen_strategy(
        self, system_type: Type[System], tdef_type: Type[TestDefinition], value: Type[CommandGenStrategy]
    ) -> None:
        self.command_gen_strategies_map[(system_type, tdef_type)] = value

    def get_command_gen_strategy(
        self, system_type: Type[System], tdef_type: Type[TestDefinition]
    ) -> Type[CommandGenStrategy]:
        if (system_type, tdef_type) not in self.command_gen_strategies_map:
            raise KeyError(f"Command gen strategy for '{system_type.__name__}, {tdef_type.__name__}' not found.")
        return self.command_gen_strategies_map[(system_type, tdef_type)]

    def add_json_gen_strategy(
        self, system_type: Type[System], tdef_type: Type[TestDefinition], value: Type[JsonGenStrategy]
    ) -> None:
        if (system_type, tdef_type) in self.json_gen_strategies_map:
            raise ValueError(
                f"Duplicating implementation for '{system_type.__name__}, {tdef_type.__name__}', use 'update()' "
                "for replacement."
            )
        self.update_json_gen_strategy(system_type, tdef_type, value)

    def update_json_gen_strategy(
        self, system_type: Type[System], tdef_type: Type[TestDefinition], value: Type[JsonGenStrategy]
    ) -> None:
        self.json_gen_strategies_map[(system_type, tdef_type)] = value

    def get_json_gen_strategy(
        self, system_type: Type[System], tdef_type: Type[TestDefinition]
    ) -> Type[JsonGenStrategy]:
        if (system_type, tdef_type) not in self.json_gen_strategies_map:
            raise KeyError(f"JSON gen strategy for '{system_type.__name__}, {tdef_type.__name__}' not found.")
        return self.json_gen_strategies_map[(system_type, tdef_type)]
