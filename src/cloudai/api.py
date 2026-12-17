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

import collections.abc
import pathlib

import pydantic

import cloudai.core
import cloudai.handlers
import cloudai.models.output
import cloudai.registration


def validate_scenario(
    scenario: pathlib.Path,
    system: pathlib.Path,
    *,
    tests_dir: pathlib.Path | None = None,
    hook_dir: pathlib.Path | None = None,
) -> None:
    """
    Validate scenario configuration using the same loading checks as run_experiment.

    Return None on success and raise configuration errors on failure. This does
    not create a runner, install workload dependencies, or submit jobs.

    Raises:
        RuntimeError: If registry or extension initialization fails.
        OSError: If a configuration file cannot be read or tests_dir is missing.
        cloudai.core.SystemConfigParsingError: If the system configuration is invalid.
        cloudai.core.TestConfigParsingError: If a required workload definition is invalid.
        cloudai.core.TestScenarioParsingError: If the scenario configuration is invalid.
        cloudai.core.MissingTestError: If a referenced test is not defined.
        ValueError: If the tests directory contains duplicate test names.
    """
    cloudai.registration.register_all()
    cloudai.handlers.load_experiment(
        scenario.expanduser().resolve(),
        system.expanduser().resolve(),
        tests_dir=tests_dir,
        hook_dir=hook_dir,
    )


def run_experiment(
    scenario: pathlib.Path,
    system: pathlib.Path,
    *,
    mode: str = "run",
    single_sbatch: bool = False,
    tests_dir: pathlib.Path | None = None,
    hook_dir: pathlib.Path | None = None,
    on_start: (
        collections.abc.Callable[[cloudai.models.output.Experiment, collections.abc.Callable[[], None]], None] | None
    ) = None,
) -> cloudai.models.output.Experiment:
    """
    Run a scenario synchronously and return its experiment snapshot.

    Configuration and setup errors raise exceptions. Workload failures are
    reflected in the returned experiment status.
    """
    cloudai.registration.register_all()
    parsed_system, tests, parsed_scenario = cloudai.handlers.load_experiment(
        scenario.expanduser().resolve(),
        system.expanduser().resolve(),
        tests_dir=tests_dir,
        hook_dir=hook_dir,
    )
    runner = cloudai.handlers.create_experiment_runner(
        parsed_system,
        parsed_scenario,
        mode=mode,
        single_sbatch=single_sbatch,
    )
    cloudai.handlers.execute_experiment(runner, tests, on_start=on_start)
    return runner.runner.experiment_output.snapshot()


def list_experiments(system: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    """List saved experiment IDs and result directories for a system."""
    cloudai.registration.register_all()
    output_dir = cloudai.core.Parser.parse_system(system.expanduser().resolve()).output_path.expanduser().resolve()
    if not output_dir.exists():
        return []
    if not output_dir.is_dir():
        raise NotADirectoryError(output_dir)

    return [
        (experiment_file.parent.name, experiment_file.parent)
        for experiment_file in sorted(output_dir.glob("*/experiment.json"))
        if experiment_file.is_file()
    ]


def get_experiment(exp_id: str | pathlib.Path, system: str | pathlib.Path) -> cloudai.models.output.Experiment:
    """Load an experiment by ID or result directory."""
    cloudai.registration.register_all()
    parsed_system = cloudai.core.Parser.parse_system(pathlib.Path(system).expanduser().resolve())
    system_output = parsed_system.output_path.expanduser().resolve()

    experiment_path = system_output / exp_id if isinstance(exp_id, str) else exp_id
    experiment_path = experiment_path.expanduser().resolve()
    experiment_file = experiment_path / "experiment.json"
    if experiment_path.parent != system_output or not experiment_path.is_dir() or not experiment_file.is_file():
        raise ValueError(f"Invalid experiment ID: {experiment_path!r}")

    try:
        experiment_data = experiment_file.read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid experiment ID: {experiment_path!r}") from error

    try:
        exp = cloudai.models.output.Experiment.model_validate_json(experiment_data)
    except pydantic.ValidationError as error:
        raise ValueError(f"Cannot read experiment: {experiment_path!r}") from error

    return exp
