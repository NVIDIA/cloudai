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

import logging
from pathlib import Path
from typing import Optional

import toml
from pydantic import ValidationError

from cloudai.models.workload import TestDefinition

from ._core.exceptions import (
    MissingTestError,
    SystemConfigParsingError,
    TestConfigParsingError,
    TestScenarioParsingError,
    format_validation_error,
)
from ._core.registry import Registry
from ._core.system import System
from ._core.test_scenario import ConfigPaths, TestScenario
from .test_parser import TestConfigFailure, TestParser, failure_declaring, raise_on_any_failure
from .test_scenario_parser import TestScenarioParser
from .toml_utils import format_toml_decode_error

HOOK_ROOT = Path("conf/hook")


class Parser:
    """Main parser for parsing all types of configurations."""

    def __init__(self, system_config_path: Path, hook_root: Path = HOOK_ROOT, *, exit_on_error: bool = True) -> None:
        """
        Initialize a Parser instance.

        Args:
            system_config_path (str): The file path for system configurations.
            hook_root (Path): Directory containing hook scenarios and tests.
            exit_on_error (bool): Exit on parsing errors instead of raising them.
        """
        logging.debug(f"Initializing parser with: {system_config_path=}")
        self.system_config_path = system_config_path
        self.exit_on_error = exit_on_error
        self.hook_root = hook_root
        self.hook_test_root = hook_root / "test"
        self._system: Optional[System] = None

    @property
    def system(self) -> System:
        if self._system:
            return self._system

        try:
            self._system = self.parse_system(self.system_config_path)
        except SystemConfigParsingError:
            if not self.exit_on_error:
                raise
            exit(1)  # exit right away to keep error message readable for users
        return self._system

    def parse(
        self, test_path: Path | None = None, test_scenario_path: Path | None = None
    ) -> tuple[System, list[TestDefinition], TestScenario | None]:
        """
        Parse configurations for system, test templates, and test scenarios.

        Args:
            test_path (Optional[Path]): Directory containing test definitions.
            test_scenario_path (Optional[Path]): The file path for the main test scenario.
                If None, all tests are included.

        Returns:
            Tuple[System, List[Test], Optional[TestScenario]]: A tuple containing the system object, a list of filtered
                test template objects, and the main test scenario object if provided.
        """
        if test_path is not None:
            if not test_path.exists():
                raise FileNotFoundError(f"Test path '{test_path}' not found.")
            if not test_path.is_dir():
                raise NotADirectoryError(f"tests_dir '{test_path}' is not a directory.")

        try:
            return self._parse(test_path, test_scenario_path)
        except (SystemConfigParsingError, TestConfigParsingError, TestScenarioParsingError) as e:
            if not self.exit_on_error:
                raise
            if isinstance(e, TestConfigParsingError):
                logging.error(str(e))
            raise SystemExit(1) from None

    def _parse(
        self, test_path: Path | None, test_scenario_path: Path | None
    ) -> tuple[System, list[TestDefinition], TestScenario | None]:
        tests: list[TestDefinition] = []
        test_parse_failures: dict[Path, TestConfigFailure] = {}
        if test_path is not None:
            tests, test_parse_failures = TestParser(list(test_path.glob("*.toml")), self.system).parse_all()

        if not self.hook_root.exists():
            logging.debug(f"Hook root path '{self.hook_root}' does not exist.")

        hook_tests = (
            self.parse_tests(list(self.hook_test_root.glob("*.toml")), self.system)
            if self.hook_test_root.exists()
            else []
        )

        if not test_scenario_path:
            raise_on_any_failure(test_parse_failures)
            all_tests = list({test.name: test for test in tests + hook_tests}.values())
            return self.system, all_tests, None

        test_mapping = {t.name: t for t in tests}
        hook_test_scenario_mapping = {}
        if self.hook_root.exists() and list(self.hook_root.glob("*.toml")):
            hook_test_scenario_mapping = self.parse_hooks(
                list(self.hook_root.glob("*.toml")), self.system, {t.name: t for t in hook_tests}
            )

        if test_parse_failures:
            logging.warning(
                f"{len(test_parse_failures)} test config(s) under '{test_path}' could not be parsed and are not "
                "available to this scenario. Run verify-configs for the details."
            )
            for failure in test_parse_failures.values():
                logging.debug(f"Unparseable test config. {failure.error}")

        try:
            test_scenario = self.parse_test_scenario(
                test_scenario_path, self.system, test_mapping, hook_test_scenario_mapping
            )
        except MissingTestError as e:
            referenced = failure_declaring(test_parse_failures, e.test_name)
            if referenced is None:
                raise
            raise referenced.error from e

        test_scenario.config_paths = ConfigPaths(
            system_path=self.system_config_path.resolve(),
            tests_dir_path=test_path.resolve() if test_path is not None else None,
            test_scenario_path=test_scenario_path.resolve(),
        )

        scenario_tests = {tr.test.name for tr in test_scenario.test_runs}
        hook_scenario_tests = {
            tr.test.name for hook_scenario in hook_test_scenario_mapping.values() for tr in hook_scenario.test_runs
        }

        relevant_test_names = scenario_tests.union(hook_scenario_tests)
        filtered_tests = [t for t in tests if t.name in relevant_test_names] + hook_tests
        filtered_tests = list({test.name: test for test in filtered_tests}.values())

        return self.system, filtered_tests, test_scenario

    @staticmethod
    def parse_hooks(
        hook_tomls: list[Path], system: System, test_mapping: dict[str, TestDefinition]
    ) -> dict[str, TestScenario]:
        hook_mapping = {}
        for hook_test_scenario_path in hook_tomls:
            hook_scenario = Parser.parse_test_scenario(hook_test_scenario_path, system, test_mapping)
            hook_mapping[hook_scenario.name] = hook_scenario
        return hook_mapping

    @staticmethod
    def parse_test_scenario(
        test_scenario_path: Path,
        system: System,
        test_mapping: dict[str, TestDefinition],
        hook_mapping: dict[str, TestScenario] | None = None,
    ) -> TestScenario:
        if hook_mapping is None:
            hook_mapping = {}

        test_scenario_parser = TestScenarioParser(test_scenario_path, system, test_mapping, hook_mapping)
        test_scenario = test_scenario_parser.parse()
        return test_scenario

    @staticmethod
    def parse_tests(test_tomls: list[Path], system: System) -> list[TestDefinition]:
        tests, failures = TestParser(test_tomls, system).parse_all()
        raise_on_any_failure(failures)
        return tests

    @staticmethod
    def parse_system(system_config_path: Path) -> System:
        registry = Registry()
        with Path(system_config_path).open() as f:
            logging.debug(f"Opened system config file: {system_config_path}")
            try:
                data = toml.load(f)
            except toml.TomlDecodeError as e:
                message = format_toml_decode_error(system_config_path, e, "system config")
                logging.error(message)
                raise SystemConfigParsingError(message) from e
            scheduler: Optional[str] = data.get("scheduler")
            if scheduler is None:
                logging.error(f"Missing 'scheduler' key in {system_config_path}")
                raise SystemConfigParsingError(f"Missing 'scheduler' key in {system_config_path}")

            if scheduler not in registry.systems_map:
                logging.error(
                    f"Unsupported system type '{scheduler}' in {system_config_path}. "
                    f"Should be one of: {', '.join(registry.systems_map.keys())}"
                )
                raise SystemConfigParsingError(
                    f"Unsupported system type '{scheduler}' in {system_config_path}. "
                    f"Supported types: {', '.join(registry.systems_map.keys())}"
                )

        try:
            system = registry.systems_map[scheduler](**data)
        except ValidationError as e:
            for err in e.errors(include_url=False):
                logging.error(f"Failed to parse system definition: {system_config_path}")
                err_msg = format_validation_error(err)
                logging.error(err_msg)
            raise SystemConfigParsingError("Failed to parse system definition") from e

        return system
