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

import copy
import importlib
import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from cloudai import registration
from cloudai.configurator import BaseAgent
from cloudai.core import (
    BaseInstaller,
    BaseRunner,
    CommandGenStrategy,
    GradingStrategy,
    JsonGenStrategy,
    Registry,
    Reporter,
    ReportGenerationStrategy,
    System,
)
from cloudai.models.scenario import ReportConfig
from cloudai.models.workload import TestDefinition
from cloudai.util import lazy_imports


def mock_entrypoint(name: str, value: str, result: Any) -> Mock:
    entrypoint = Mock(spec=importlib.metadata.EntryPoint)
    entrypoint.name = name
    entrypoint.value = value
    entrypoint.load.return_value = result
    return entrypoint


class MyTestDefinition(TestDefinition):
    pass


@pytest.fixture(scope="class")
def registry():
    registry = Registry()

    strategies_map = copy.copy(registry.grading_strategies_map)
    scenario_reports = copy.copy(registry.scenario_reports)
    report_configs = copy.copy(registry.report_configs)
    agent_entrypoints_map = copy.copy(registry.agent_entrypoints_map)

    registry.scenario_reports.clear()

    yield registry

    # Clean up the registry after the test, we check exact list of reports in other tests
    if MyTestDefinition in registry.reports_map:
        del registry.reports_map[MyTestDefinition]
    for name, report in scenario_reports.items():
        registry.update_scenario_report(name, report, report_configs[name])

    registry.grading_strategies_map.clear()
    registry.grading_strategies_map.update(strategies_map)
    registry.agent_entrypoints_map.clear()
    registry.agent_entrypoints_map.update(agent_entrypoints_map)


class MyRunner(BaseRunner):
    pass


class AnotherRunner(BaseRunner):
    pass


class TestRegistry__RunnersMap:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the runners_map attribute.
    """

    def test_add_runner(self, registry: Registry):
        registry.add_runner("runner", MyRunner)
        assert registry.runners_map["runner"] == MyRunner

    def test_add_runner_duplicate(self, registry: Registry):
        with pytest.raises(ValueError) as exc_info:
            registry.add_runner("runner", MyRunner)
        assert "Duplicating implementation for 'runner'" in str(exc_info.value)

    def test_update_runner(self, registry: Registry):
        registry.update_runner("runner", AnotherRunner)
        assert registry.runners_map["runner"] == AnotherRunner


class MyStrategy(GradingStrategy):
    pass


class MySystem(System):
    pass


class AnotherSystem(System):
    pass


class AnotherStrategy(GradingStrategy):
    pass


class TestRegistry__GradingStrategies:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the strategies_map attribute.
    """

    def test_add_strategy(self, registry: Registry):
        registry.add_grading_strategy(MySystem, MyTestDefinition, MyStrategy)
        assert registry.grading_strategies_map[(MySystem, MyTestDefinition)] == MyStrategy
        assert registry.get_grading_strategy(MySystem, MyTestDefinition) == MyStrategy

    def test_add_strategy_duplicate(self, registry: Registry):
        with pytest.raises(ValueError) as exc_info:
            registry.add_grading_strategy(MySystem, MyTestDefinition, MyStrategy)
        assert "Duplicating implementation for" in str(exc_info.value)

    def test_update_strategy(self, registry: Registry):
        registry.update_grading_strategy((MySystem, MyTestDefinition), AnotherStrategy)
        assert registry.grading_strategies_map[(MySystem, MyTestDefinition)] == AnotherStrategy

    def test_get_grading_strategy_not_found(self, registry: Registry):
        with pytest.raises(KeyError) as exc_info:
            registry.get_grading_strategy(MySystem, AnotherTestDefinition)
        assert exc_info.match("Grading gen strategy for 'MySystem, AnotherTestDefinition' not found.")


class MyInstaller(BaseInstaller):
    pass


class AnotherInstaller(BaseInstaller):
    pass


class TestRegistry__Installers:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the installers_map attribute.
    """

    def test_add_installer(self, registry: Registry):
        registry.add_installer("installer", MyInstaller)
        assert registry.installers_map["installer"] == MyInstaller

    def test_add_installer_duplicate(self, registry: Registry):
        with pytest.raises(ValueError) as exc_info:
            registry.add_installer("installer", MyInstaller)
        assert "Duplicating implementation for 'installer'" in str(exc_info.value)

    def test_update_installer(self, registry: Registry):
        registry.update_installer("installer", AnotherInstaller)
        assert registry.installers_map["installer"] == AnotherInstaller


class AnotherTestDefinition(TestDefinition):
    pass


class TestRegistry__TestDefinitions:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the test_definitions_map attribute.
    """

    def test_add_test_definition(self, registry: Registry):
        registry.add_test_definition("test_definition", MyTestDefinition)
        assert registry.test_definitions_map["test_definition"] == MyTestDefinition

    def test_add_test_definition_duplicate(self, registry: Registry):
        with pytest.raises(ValueError) as exc_info:
            registry.add_test_definition("test_definition", MyTestDefinition)
        assert "Duplicating implementation for 'test_definition'" in str(exc_info.value)

    def test_update_test_definition(self, registry: Registry):
        registry.update_test_definition("test_definition", AnotherTestDefinition)
        assert registry.test_definitions_map["test_definition"] == AnotherTestDefinition


class MyAgent(BaseAgent):
    pass


class AnotherAgent(BaseAgent):
    pass


class TestRegistry__AgentsMap:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the agents_map attribute.
    """

    def test_add_agent(self, registry: Registry):
        registry.add_agent("agent", MyAgent)
        assert registry.agents_map["agent"] == MyAgent

    def test_add_agent_duplicate(self, registry: Registry):
        with pytest.raises(ValueError) as exc_info:
            registry.add_agent("agent", MyAgent)
        assert "Duplicating implementation for 'agent'" in str(exc_info.value)

    def test_update_agent(self, registry: Registry):
        registry.update_agent("agent", AnotherAgent)
        assert registry.agents_map["agent"] == AnotherAgent


class MyReport(ReportGenerationStrategy):
    pass


class AnotherReport(ReportGenerationStrategy):
    pass


class TestRegistry__ReportsMap:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the reports_map attribute.
    """

    def test_add_report(self, registry: Registry):
        registry.add_report(MyTestDefinition, MyReport)
        assert registry.reports_map[MyTestDefinition] == {MyReport}

    def test_duplicate_is_fine(self, registry: Registry):
        registry.add_report(MyTestDefinition, MyReport)
        registry.add_report(MyTestDefinition, MyReport)
        assert registry.reports_map[MyTestDefinition] == {MyReport}

    def test_add_multiple_reports(self, registry: Registry):
        registry.add_report(MyTestDefinition, MyReport)
        registry.add_report(MyTestDefinition, AnotherReport)
        assert registry.reports_map[MyTestDefinition] == {MyReport, AnotherReport}

    def test_update_report(self, registry: Registry):
        registry.update_report(MyTestDefinition, {AnotherReport})
        assert registry.reports_map[MyTestDefinition] == {AnotherReport}


class MyReporter(Reporter):
    def generate(self) -> None:
        pass


class AnotherReporter(Reporter):
    def generate(self) -> None:
        pass


class TestRegistry__ScenarioReports:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the scenario_reports attribute.
    """

    def test_add_scenario_report(self, registry: Registry):
        registry.add_scenario_report("my", MyReporter, ReportConfig())
        assert registry.scenario_reports == {"my": MyReporter}

    def test_duplicate_is_must_use_update(self, registry: Registry):
        with pytest.raises(ValueError) as exc_info:
            registry.add_scenario_report("my", MyReporter, ReportConfig())
        assert (
            str(exc_info.value)
            == "Duplicating scenario report implementation for 'my', use 'update()' for replacement."
        )
        registry.update_scenario_report("my", MyReporter, ReportConfig())
        assert registry.scenario_reports == {"my": MyReporter}

    def test_update_scenario_report(self, registry: Registry):
        registry.update_scenario_report("another", AnotherReporter, ReportConfig())
        assert registry.scenario_reports["another"] == AnotherReporter


class AnotherCommandGenStrategy(CommandGenStrategy):
    pass


class TestRegistry__CommandGenStrategiesMap:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the command_gen_strategies_map attribute.
    """

    def test_add_command_gen_strategy(self, registry: Registry):
        registry.add_command_gen_strategy(MySystem, MyTestDefinition, CommandGenStrategy)
        assert registry.command_gen_strategies_map[(MySystem, MyTestDefinition)] == CommandGenStrategy
        assert registry.get_command_gen_strategy(MySystem, MyTestDefinition) == CommandGenStrategy

    def test_add_command_gen_strategy_duplicate(self, registry: Registry):
        with pytest.raises(ValueError) as exc_info:
            registry.add_command_gen_strategy(MySystem, MyTestDefinition, CommandGenStrategy)
        assert str(exc_info.value) == (
            "Duplicating implementation for 'MySystem, MyTestDefinition', use 'update()' for replacement."
        )

    def test_update_command_gen_strategy(self, registry: Registry):
        registry.update_command_gen_strategy(MySystem, MyTestDefinition, AnotherCommandGenStrategy)
        assert registry.command_gen_strategies_map[(MySystem, MyTestDefinition)] == AnotherCommandGenStrategy

    def test_get_command_gen_strategy_not_found(self, registry: Registry):
        with pytest.raises(KeyError) as exc_info:
            registry.get_command_gen_strategy(MySystem, AnotherTestDefinition)
        assert exc_info.match("Command gen strategy for 'MySystem, AnotherTestDefinition' not found.")


class AnotherJsonGenStrategy(JsonGenStrategy):
    pass


class TestRegistry__JsonGenStrategiesMap:
    """This test verifies Registry class functionality.

    Since Registry is a Singleton, the order of cases is important.
    Only covers the json_gen_strategies_map attribute.
    """

    def test_add_json_gen_strategy(self, registry: Registry):
        registry.add_json_gen_strategy(MySystem, MyTestDefinition, JsonGenStrategy)
        assert registry.json_gen_strategies_map[(MySystem, MyTestDefinition)] == JsonGenStrategy
        assert registry.get_json_gen_strategy(MySystem, MyTestDefinition) == JsonGenStrategy

    def test_add_json_gen_strategy_duplicate(self, registry: Registry):
        with pytest.raises(ValueError) as exc_info:
            registry.add_json_gen_strategy(MySystem, MyTestDefinition, JsonGenStrategy)
        assert str(exc_info.value) == (
            "Duplicating implementation for 'MySystem, MyTestDefinition', use 'update()' for replacement."
        )

    def test_update_json_gen_strategy(self, registry: Registry):
        registry.update_json_gen_strategy(MySystem, MyTestDefinition, AnotherJsonGenStrategy)
        assert registry.json_gen_strategies_map[(MySystem, MyTestDefinition)] == AnotherJsonGenStrategy

    def test_get_json_gen_strategy_not_found(self, registry: Registry):
        with pytest.raises(KeyError) as exc_info:
            registry.get_json_gen_strategy(MySystem, AnotherTestDefinition)
        assert exc_info.match("JSON gen strategy for 'MySystem, AnotherTestDefinition' not found.")


def test_entrypoint_agent_type_verified():
    registry = Registry()
    old_agent = registry.agents_map.pop("name", None)
    old_ep = registry.agent_entrypoints_map.pop("name", None)
    try:
        with patch(
            "cloudai.registration.entry_points",
            return_value=[mock_entrypoint("name", "builtins:str", str)],
        ):
            registration.register_entrypoint_agents()

        with (
            pytest.warns(UserWarning, match="(not a subclass of BaseAgent)"),
            pytest.raises(TypeError, match="not a subclass of BaseAgent"),
        ):
            registry.get_agent("name")
    finally:
        registry.agent_entrypoints_map.pop("name", None)
        if old_agent is not None:
            registry.update_agent("name", old_agent)
        if old_ep is not None:
            registry.add_agent("name", old_ep)


def test_entrypoint_agent_registration_is_lazy():
    registry = Registry()
    old_agent = registry.agents_map.pop("lazy_agent", None)
    old_ep = registry.agent_entrypoints_map.pop("lazy_agent", None)
    ep = mock_entrypoint("lazy_agent", "test_registry:MyAgent", MyAgent)

    try:
        with patch("cloudai.registration.entry_points", return_value=[ep]):
            registration.register_entrypoint_agents()

        assert ep.load.call_count == 0
        assert registry.has_agent("lazy_agent")
        assert registry.get_agent("lazy_agent") is MyAgent
        assert ep.load.call_count == 1
        assert registry.agents_map["lazy_agent"] is MyAgent
        assert "lazy_agent" not in registry.agent_entrypoints_map
    finally:
        registry.agents_map.pop("lazy_agent", None)
        registry.agent_entrypoints_map.pop("lazy_agent", None)
        if old_agent is not None:
            registry.update_agent("lazy_agent", old_agent)
        if old_ep is not None:
            registry.add_agent("lazy_agent", old_ep)


def test_lazy_agent_import_path_defers_and_caches_module(tmp_path):
    package_dir = tmp_path / "lazy_extension_fixture"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("")
    (package_dir / "agent_module.py").write_text(
        "from cloudai.core import BaseAgent, BaseAgentConfig\n"
        "class LazyExtensionAgent(BaseAgent):\n"
        "    @staticmethod\n"
        "    def get_config_class(): return BaseAgentConfig\n"
        "    def configure(self, config): pass\n"
        "    def select_action(self, observation=None): return None\n"
        "    def update_policy(self, feedback): pass\n"
    )
    agent_name = "lazy_extension_fixture_agent"
    module_name = "lazy_extension_fixture.agent_module"
    registry = Registry()
    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    try:
        registry.add_agent(
            agent_name,
            importlib.metadata.EntryPoint(
                name=agent_name, value=f"{module_name}:LazyExtensionAgent", group="cloudai.agents"
            ),
        )
        assert module_name not in sys.modules
        agent_class = registry.get_agent(agent_name)
        assert agent_class.__name__ == "LazyExtensionAgent"
        assert registry.get_agent(agent_name) is agent_class
    finally:
        registry.agents_map.pop(agent_name, None)
        registry.agent_entrypoints_map.pop(agent_name, None)
        sys.path.remove(str(tmp_path))
        sys.modules.pop(module_name, None)
        sys.modules.pop("lazy_extension_fixture", None)


@pytest.mark.parametrize("previous", ["eager", "deferred", "absent"])
@pytest.mark.parametrize("kind", ["agent", "reward_function"])
def test_entrypoint_override_replaces_registration_and_caches_on_first_use(monkeypatch, kind, previous):
    registry = Registry()
    eager_map_name = "agents_map" if kind == "agent" else "reward_functions_map"
    deferred_map_name = "agent_entrypoints_map" if kind == "agent" else "reward_function_entrypoints_map"
    eager = {"override": MyAgent} if previous == "eager" else {}
    deferred = {"override": mock_entrypoint("override", "old.module:Previous", None)} if previous == "deferred" else {}
    monkeypatch.setattr(Registry, eager_map_name, eager)
    monkeypatch.setattr(Registry, deferred_map_name, deferred)
    replacement_path = "cloudai.configurator.grid_search:GridSearchAgent"
    if kind == "reward_function":
        replacement_path = "cloudai.configurator.reward_functions:identity_reward"
    entrypoint = importlib.metadata.EntryPoint(name="override", value=replacement_path, group="test")
    with patch.object(importlib.metadata.EntryPoint, "load", autospec=True, wraps=None) as load:
        load.return_value = MyAgent if kind == "agent" else sum
        if previous != "absent":
            with pytest.raises(ValueError, match="Duplicating implementation"):
                getattr(registry, f"add_{kind}")("override", entrypoint)
        getattr(registry, f"update_{kind}")("override", entrypoint)
        load.assert_not_called()
        assert "override" not in eager
        assert deferred["override"] is entrypoint
        replacement = getattr(registry, f"get_{kind}")("override")
        assert getattr(registry, f"get_{kind}")("override") is replacement
        load.assert_called_once_with(entrypoint)
        assert eager["override"] is replacement
        assert "override" not in deferred


def test_extension_setup_receives_real_registry_and_shared_lazy_imports():
    extension_name = "extension_setup_test_agent"
    calls = []

    class MockEP:
        name = "test_extension"

        def load(self):
            def setup(registry, *, lazy_imports):
                calls.append((registry, lazy_imports))
                registry.add_agent(
                    extension_name,
                    importlib.metadata.EntryPoint(
                        name=extension_name, value="test_registry:MyAgent", group="cloudai.agents"
                    ),
                )

            return setup

    registry = Registry()
    old_agent = registry.agents_map.pop(extension_name, None)
    old_ep = registry.agent_entrypoints_map.pop(extension_name, None)
    try:
        with patch("cloudai.registration.entry_points", return_value=[MockEP()]) as mocked_entry_points:
            registration.register_extensions(registry)

        mocked_entry_points.assert_called_once_with(group="cloudai.extensions")
        assert calls == [(registry, lazy_imports.lazy)]
        assert registry.has_agent(extension_name)
    finally:
        registry.agents_map.pop(extension_name, None)
        registry.agent_entrypoints_map.pop(extension_name, None)
        if old_agent is not None:
            registry.update_agent(extension_name, old_agent)
        if old_ep is not None:
            registry.add_agent(extension_name, old_ep)


def test_extension_lazy_import_alias_defers_and_caches_module(tmp_path):
    package_dir = tmp_path / "lazy_module_fixture"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("value = 'loaded'\n")
    alias = "extension_lazy_module_fixture"
    module_name = "lazy_module_fixture"
    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    try:
        lazy_imports.lazy.register(alias, module_name)
        assert module_name not in sys.modules
        module = getattr(lazy_imports.lazy, alias)
        assert module.value == "loaded"
        assert getattr(lazy_imports.lazy, alias) is module
    finally:
        lazy_imports.lazy._extension_imports.pop(alias, None)
        lazy_imports.lazy._extension_modules.pop(alias, None)
        sys.path.remove(str(tmp_path))
        sys.modules.pop(module_name, None)


def test_lazy_entrypoint_agent_avoids_import_order_circular_import(tmp_path):
    package_dir = tmp_path / "external_pkg"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text(
        'from .agent_module import CircularImportAgent\n\n__all__ = ["CircularImportAgent"]\n'
    )
    (package_dir / "agent_module.py").write_text(
        "from cloudai.core import BaseAgent, BaseAgentConfig\n"
        "\n"
        "class CircularImportAgent(BaseAgent):\n"
        "    @staticmethod\n"
        "    def get_config_class():\n"
        "        return BaseAgentConfig\n"
        "\n"
        "    def configure(self, config):\n"
        "        pass\n"
        "\n"
        "    def select_action(self, observation=None):\n"
        "        return None\n"
        "\n"
        "    def update_policy(self, _feedback):\n"
        "        pass\n"
    )
    dist_info_dir = tmp_path / "external_pkg-1.0.dist-info"
    dist_info_dir.mkdir()
    (dist_info_dir / "METADATA").write_text("Name: external-pkg\nVersion: 1.0\n")
    (dist_info_dir / "entry_points.txt").write_text(
        "[cloudai.agents]\ncircular_import_test_agent = external_pkg.agent_module:CircularImportAgent\n"
    )

    env = os.environ.copy()
    src_path = str((Path(__file__).resolve().parents[1] / "src").resolve())
    pythonpath = os.pathsep.join([str(tmp_path), src_path, env.get("PYTHONPATH", "")])
    env["PYTHONPATH"] = pythonpath

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from external_pkg import agent_module; "
            "from cloudai.core import Registry; "
            "from cloudai.registration import register_all; register_all(); "
            "assert Registry().get_agent('circular_import_test_agent') is agent_module.CircularImportAgent; "
            "print(agent_module.CircularImportAgent.__name__)",
        ],
        check=False,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "CircularImportAgent"


@pytest.mark.parametrize(
    "entrypoint", ["explicit", "cli", "validate_scenario", "run_experiment", "list_experiments", "get_experiment"]
)
def test_extensions_initialize_at_runtime_entrypoints(tmp_path, entrypoint):
    package_dir = tmp_path / "external_extension"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("from .agent import CustomAgent\n")
    (package_dir / "agent.py").write_text(
        "from cloudai.core import GridSearchAgent\nclass CustomAgent(GridSearchAgent): pass\n"
    )
    (package_dir / "plugin.py").write_text(
        "from external_extension import CustomAgent\n"
        "calls = 0\n"
        "def setup(registry, *, lazy_imports):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    registry.update_agent('grid_search', CustomAgent)\n"
    )
    dist_info_dir = tmp_path / "external_extension-1.0.dist-info"
    dist_info_dir.mkdir()
    (dist_info_dir / "METADATA").write_text("Name: external-extension\nVersion: 1.0\n")
    (dist_info_dir / "entry_points.txt").write_text(
        "[cloudai.extensions]\nexternal_extension = external_extension.plugin:setup\n"
    )

    env = os.environ.copy()
    src_path = str((Path(__file__).resolve().parents[1] / "src").resolve())
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), src_path, env.get("PYTHONPATH", "")])
    script = f"""
import pathlib
import sys
import external_extension
import cloudai.api
import cloudai.cli
import cloudai.core
import cloudai.registration

registry = cloudai.core.Registry()
assert not registry.systems_map
assert not registry.agent_names()
assert "external_extension.plugin" not in sys.modules
entrypoint = {entrypoint!r}
if entrypoint == "explicit":
    cloudai.registration.register_all()
elif entrypoint == "cli":
    from click.testing import CliRunner
    result = CliRunner().invoke(cloudai.cli.main, ["--help"])
    assert result.exit_code == 0, result.output
else:
    missing = pathlib.Path({str(tmp_path / "missing.toml")!r})
    args = (missing,) if entrypoint == "list_experiments" else (missing, missing)
    try:
        getattr(cloudai.api, entrypoint)(*args)
    except (OSError, cloudai.core.SystemConfigParsingError):
        pass
assert "standalone" in registry.systems_map
assert registry.get_agent("grid_search") is external_extension.CustomAgent
cloudai.registration.register_all()
from external_extension import plugin
assert plugin.calls == 1
print("ok")
"""
    result = subprocess.run([sys.executable, "-c", script], check=False, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_registration_failure_is_not_retried(monkeypatch):
    monkeypatch.setattr(registration, "_registration_state", "new")
    with patch.object(registration, "_register_builtins", side_effect=ValueError("broken")) as initialize:
        with pytest.raises(ValueError, match="broken"):
            registration.register_all()
        with pytest.raises(RuntimeError, match="failed"):
            registration.register_all()
        initialize.assert_called_once_with()


def test_recursive_registration_fails_clearly(monkeypatch):
    monkeypatch.setattr(registration, "_registration_state", "new")
    with (
        patch.object(registration, "_register_builtins", side_effect=registration.register_all),
        pytest.raises(RuntimeError, match="running"),
    ):
        registration.register_all()


def test_entrypoint_reward_function_registration_is_lazy():
    def reward(values: list[float]) -> float:
        return sum(values)

    registry = Registry()
    old_reward = registry.reward_functions_map.pop("lazy_reward", None)
    old_ep = registry.reward_function_entrypoints_map.pop("lazy_reward", None)
    ep = mock_entrypoint("lazy_reward", "reward_package:reward", reward)

    try:
        with patch("cloudai.registration.entry_points", return_value=[ep]) as mocked_entry_points:
            registration.register_entrypoint_reward_functions()

        mocked_entry_points.assert_called_once_with(group="cloudai.reward_functions")
        assert ep.load.call_count == 0
        assert registry.has_reward_function("lazy_reward")
        assert "lazy_reward" in registry.reward_function_names()
        assert registry.get_reward_function("lazy_reward") is reward
        assert ep.load.call_count == 1
        assert registry.get_reward_function("lazy_reward") is reward
        assert ep.load.call_count == 1
        assert "lazy_reward" not in registry.reward_function_entrypoints_map
    finally:
        registry.reward_functions_map.pop("lazy_reward", None)
        registry.reward_function_entrypoints_map.pop("lazy_reward", None)
        if old_reward is not None:
            registry.update_reward_function("lazy_reward", old_reward)
        if old_ep is not None:
            registry.add_reward_function("lazy_reward", old_ep)


def test_entrypoint_reward_function_type_verified():
    registry = Registry()
    old_reward = registry.reward_functions_map.pop("invalid_reward", None)
    old_ep = registry.reward_function_entrypoints_map.pop("invalid_reward", None)

    try:
        registry.add_reward_function(
            "invalid_reward", mock_entrypoint("invalid_reward", "reward_package:not_callable", 42)
        )
        with (
            pytest.warns(UserWarning, match="not callable"),
            pytest.raises(TypeError, match="not callable"),
        ):
            registry.get_reward_function("invalid_reward")
    finally:
        registry.reward_functions_map.pop("invalid_reward", None)
        registry.reward_function_entrypoints_map.pop("invalid_reward", None)
        if old_reward is not None:
            registry.update_reward_function("invalid_reward", old_reward)
        if old_ep is not None:
            registry.add_reward_function("invalid_reward", old_ep)


def test_entrypoint_reward_function_duplicate_and_update_behavior():
    registry = Registry()
    names = ["concrete_reward", "entrypoint_reward"]
    old_rewards = {name: registry.reward_functions_map.pop(name, None) for name in names}
    old_eps = {name: registry.reward_function_entrypoints_map.pop(name, None) for name in names}

    def replacement(values: list[float]) -> float:
        return sum(values)

    try:
        registry.add_reward_function("concrete_reward", replacement)
        with pytest.raises(ValueError, match="Duplicating implementation"):
            registry.add_reward_function("concrete_reward", mock_entrypoint("reward", "builtins:sum", sum))

        registry.add_reward_function("entrypoint_reward", mock_entrypoint("reward", "builtins:sum", sum))
        with pytest.raises(ValueError, match="Duplicating implementation"):
            registry.add_reward_function("entrypoint_reward", mock_entrypoint("reward", "builtins:sum", sum))
        with pytest.raises(ValueError, match="Duplicating implementation"):
            registry.add_reward_function("entrypoint_reward", replacement)

        registry.update_reward_function("entrypoint_reward", replacement)
        assert registry.get_reward_function("entrypoint_reward") is replacement
        assert "entrypoint_reward" not in registry.reward_function_entrypoints_map
    finally:
        for name in names:
            registry.reward_functions_map.pop(name, None)
            registry.reward_function_entrypoints_map.pop(name, None)
            if old_rewards[name] is not None:
                registry.update_reward_function(name, old_rewards[name])  # type: ignore
            old_ep = old_eps[name]
            if old_ep is not None:
                registry.add_reward_function(name, old_ep)


def test_lazy_entrypoint_reward_function_avoids_import_order_circular_import(tmp_path):
    package_dir = tmp_path / "external_reward_pkg"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text(
        'from .reward_module import circular_import_reward\n\n__all__ = ["circular_import_reward"]\n'
    )
    (package_dir / "reward_module.py").write_text(
        "from cloudai.core import Registry\n\ndef circular_import_reward(values):\n    return float(sum(values))\n"
    )
    dist_info_dir = tmp_path / "external_reward_pkg-1.0.dist-info"
    dist_info_dir.mkdir()
    (dist_info_dir / "METADATA").write_text("Name: external-reward-pkg\nVersion: 1.0\n")
    (dist_info_dir / "entry_points.txt").write_text(
        "[cloudai.reward_functions]\n"
        "circular_import_reward = external_reward_pkg.reward_module:circular_import_reward\n"
    )

    env = os.environ.copy()
    src_path = str((Path(__file__).resolve().parents[1] / "src").resolve())
    pythonpath = os.pathsep.join([str(tmp_path), src_path, env.get("PYTHONPATH", "")])
    env["PYTHONPATH"] = pythonpath

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cloudai.core import Registry; "
            "from cloudai.registration import register_all; register_all(); "
            "print(Registry().get_reward_function('circular_import_reward')([1, 2]))",
        ],
        check=False,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "3.0"
