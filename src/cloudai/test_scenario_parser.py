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
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Type

import toml
from pydantic import ValidationError

import cloudai.metrics
from cloudai.util import deep_merge, format_time_limit, parse_time_limit

from .core import (
    MissingTestError,
    Registry,
    ReportGenerationStrategy,
    System,
    TestDependency,
    TestRun,
    TestScenario,
    TestScenarioParsingError,
    check_telemetry_metric,
    format_validation_error,
    is_telemetry_metric,
)
from .models.scenario import TestRunModel, TestScenarioModel
from .models.telemetry import TelemetryConfig
from .models.workload import TestDefinition
from .test_parser import TestParser, load_test_toml_file
from .toml_utils import format_toml_decode_error


def get_reporters(test_info: TestRunModel, tdef: TestDefinition) -> Set[Type[ReportGenerationStrategy]]:
    reporters = copy.deepcopy(Registry().reports_map.get(type(tdef), set()))

    from .workloads.nccl_test import NCCLTestDefinition, NcclTestPredictionReportGenerationStrategy

    if isinstance(tdef, NCCLTestDefinition) and tdef.predictor is not None:
        reporters.add(NcclTestPredictionReportGenerationStrategy)

    return reporters


def calculate_total_time_limit(test_hooks: List[TestScenario], time_limit: Optional[str] = None) -> Optional[str]:
    if not time_limit:
        return None

    total_time = parse_time_limit(time_limit)
    total_time += sum(
        (
            parse_time_limit(test_run.time_limit)
            for hook in test_hooks
            for test_run in hook.test_runs
            if test_run.time_limit
        ),
        timedelta(),
    )

    return format_time_limit(total_time)


class TestScenarioParser:
    """
    Parser for TestScenario objects.

    Attributes
        file_path (Path): Path to the TOML configuration file.
        test_mapping: Mapping of test names to Test objects.
    """

    __test__ = False

    def __init__(
        self,
        file_path: Path,
        system: System,
        test_mapping: dict[str, TestDefinition],
        hook_mapping: dict[str, TestScenario],
    ) -> None:
        self.file_path = file_path
        self.system = system
        self.test_mapping: Mapping[str, TestDefinition] = test_mapping
        self.hook_mapping = hook_mapping

    def parse(self) -> TestScenario:
        """
        Parse the TOML file and return a TestScenario object.

        Returns
            TestScenario: The parsed TestScenario object.
        """
        with self.file_path.open("r") as file:
            data = load_scenario_toml_file(file, self.file_path)
            return self._parse_data(data)

    def _parse_data(self, data: Dict[str, Any]) -> TestScenario:
        """
        Parse data for a TestScenario object.

        Args:
            data (Dict[str, Any]): Data from a TOML file.

        Returns:
            TestScenario: Parsed TestScenario object.
        """
        try:
            ts_model = TestScenarioModel.model_validate(data)
        except ValidationError as e:
            msg = f"Failed to parse Test Scenario definition: {self.file_path}"
            for err in e.errors(include_url=False):
                msg += f"\n\t{format_validation_error(err)}"
            logging.error(msg)
            raise TestScenarioParsingError(msg) from e

        total_weight = sum(tr.weight for tr in ts_model.tests)
        normalized_weight = 0 if total_weight == 0 else 100 / total_weight

        pre_test, post_test = None, None
        if ts_model.pre_test:
            pre_test = self.hook_mapping.get(ts_model.pre_test)
            if pre_test is None:
                msg = (
                    f"Pre-test hook '{ts_model.pre_test}' not found in hook mapping. "
                    "A corresponding hook should exist under 'conf/hook'. "
                    "Ensure that a proper hook directory is set under the working directory."
                )
                logging.error(msg)
                raise TestScenarioParsingError(msg)

        if ts_model.post_test:
            post_test = self.hook_mapping.get(ts_model.post_test)
            if post_test is None:
                msg = (
                    f"Post-test hook '{ts_model.post_test}' not found in hook mapping. "
                    "A corresponding hook should exist under 'conf/hook'. "
                    "Ensure that a proper hook directory is set under the working directory."
                )
                logging.error(msg)
                raise TestScenarioParsingError(msg)

        # verify-configs parses scenarios against a mocked System without a scheduler.
        scheduler = getattr(self.system, "scheduler", None)
        if (
            (pre_test is not None or post_test is not None)
            and isinstance(scheduler, str)
            and scheduler.lower() != "slurm"
        ):
            logging.warning(
                f"Scenario '{ts_model.name}' sets pre_test/post_test hooks, but hook execution is only "
                f"implemented for the Slurm scheduler. The '{scheduler}' scheduler will run "
                "the scenario's own tests normally and silently skip the configured hooks."
            )

        test_runs_by_id: dict[str, TestRun] = {
            trm.id: self._create_test_run(trm, normalized_weight, pre_test, post_test, ts_model.sol, ts_model.telemetry)
            for trm in ts_model.tests
        }

        tests_data: dict[str, TestRunModel] = {trm.id: trm for trm in ts_model.tests}
        for section, tr in test_runs_by_id.items():
            test_info = tests_data[section]
            tr.dependencies = {
                dep.type: TestDependency(test_run=test_runs_by_id[dep.id]) for dep in test_info.dependencies
            }

        return TestScenario(
            name=ts_model.name,
            test_runs=list(test_runs_by_id.values()),
            job_status_check=ts_model.job_status_check,
            reports=ts_model.reports,
        )

    def _create_test_run(
        self,
        test_info: TestRunModel,
        normalized_weight: float,
        pre_test: Optional[TestScenario] = None,
        post_test: Optional[TestScenario] = None,
        scenario_sol: cloudai.metrics.MetricSOLConfig | None = None,
        scenario_telemetry: dict[str, TelemetryConfig] | None = None,
    ) -> TestRun:
        """
        Create a section-specific Test object by copying from the test mapping.

        Args:
            test_info (Dict[str, Any]): Information of the test.
            normalized_weight (float): Normalized weight for the test.
            pre_test (Optional[TestScenario]): TestScenario object representing the pre-test sequence.
            post_test (Optional[TestScenario]): TestScenario object representing the post-test sequence.
            scenario_sol: Scenario-level metric SOL configuration.
            scenario_telemetry: Scenario-level telemetry sources, overriding the system's by name.

        Returns:
            Test: Copied and updated Test object for the section.

        Raises:
            ValueError: If the test or nodes are not found within the system.
        """
        tdef = self._prepare_tdef(test_info)

        hooks = [hook for hook in [pre_test, post_test] if hook is not None]
        total_time_limit = calculate_total_time_limit(test_hooks=hooks, time_limit=test_info.time_limit)

        metric_sol = test_info.sol if isinstance(test_info.sol, dict) else None
        legacy_sol = test_info.sol if isinstance(test_info.sol, (float, int)) else None

        tr = TestRun(
            test_info.id,
            tdef,
            num_nodes=test_info.num_nodes or 1,
            iterations=test_info.iterations,
            nodes=test_info.nodes,
            pin_nodes=test_info.pin_nodes,
            time_limit=total_time_limit,
            sol=legacy_sol,
            metric_sol=cloudai.metrics.merge_sol_configs(self.system.sol, scenario_sol, metric_sol),
            weight=test_info.weight * normalized_weight,
            ideal_perf=test_info.ideal_perf,
            pre_test=pre_test,
            post_test=post_test,
            reports=get_reporters(test_info, tdef),
            extra_srun_args=test_info.extra_srun_args,
            exclude_nodes=test_info.exclude_nodes,
            num_nodes_explicit="num_nodes" in test_info.model_fields_set,
            telemetry={**self.system.telemetry, **(scenario_telemetry or {})},
        )
        self._check_telemetry_metrics(tr)

        return tr

    def _check_telemetry_metrics(self, tr: TestRun) -> None:
        for metric in tr.test.agent_metrics:
            if not is_telemetry_metric(metric):
                continue
            try:
                check_telemetry_metric(metric, tr.telemetry)
            except ValueError as e:
                msg = f"Test '{tr.name}' cannot use '{metric}' in agent_metrics: {e}"
                logging.error(msg)
                raise TestScenarioParsingError(msg) from e

    def _prepare_tdef(self, test_info: TestRunModel) -> TestDefinition:
        tp = TestParser([self.file_path], self.system)
        tp.current_file = self.file_path

        if test_info.test_name:
            if test_info.test_name not in self.test_mapping:
                raise MissingTestError(test_info.test_name)
            test = self.test_mapping[test_info.test_name]

            test_defined = test.model_dump(by_alias=True)
            tc_defined = test_info.tdef_model_dump(by_alias=True)
            merged_data = deep_merge(test_defined, tc_defined)
            test = tp.load_test_definition(merged_data)
        elif test_info.path:
            resolved_path = (self.file_path.parent / test_info.path).resolve()
            if not resolved_path.is_file():
                msg = (
                    f"Test case '{test_info.id}' references path '{test_info.path}', "
                    f"which resolves to '{resolved_path}', but that file does not exist."
                )
                logging.error(msg)
                raise TestScenarioParsingError(msg)
            tp.current_file = resolved_path
            with resolved_path.open() as fh:
                test_defined = load_test_toml_file(fh, resolved_path)
            tc_defined = test_info.tdef_model_dump(by_alias=True)
            merged_data = deep_merge(test_defined, tc_defined)
            test = tp.load_test_definition(merged_data)
        elif test_info.test_template_name:  # test fully defined in the scenario
            test = tp._parse_data(test_info.tdef_model_dump(by_alias=True))
        else:
            # this should never happen, because we check for this in the modelvalidator
            raise ValueError(
                f"Test case '{test_info.id}' has none of 'test_name', 'path', or 'test_template_name' set."
            )

        return test


def load_scenario_toml_file(fh, file_path: Path) -> Dict[str, Any]:
    try:
        return toml.load(fh)
    except toml.TomlDecodeError as e:
        message = format_toml_decode_error(file_path, e, "test scenario")
        logging.error(message)
        raise TestScenarioParsingError(message) from e
