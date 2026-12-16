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

import argparse
import collections.abc
import copy
import logging
import threading
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional
from unittest.mock import Mock

import toml
import yaml

import cloudai.models.output
from cloudai.configurator.env_params import validate_domain_randomization_active
from cloudai.core import (
    BaseAgent,
    BaseInstaller,
    CloudAIGymEnv,
    Installable,
    JobSubmissionError,
    MissingTestError,
    Parser,
    Registry,
    Runner,
    System,
    TestParser,
    TestRun,
    TestScenario,
    TestScenarioParsingError,
)
from cloudai.models.scenario import ReportConfig
from cloudai.models.workload import TestDefinition
from cloudai.parser import HOOK_ROOT
from cloudai.systems.slurm import SingleSbatchRunner, SlurmSystem
from cloudai.test_parser import TestConfigFailure, failure_declaring, load_test_toml_file
from cloudai.toml_utils import format_toml_decode_error
from cloudai.util import prepare_output_dir


def _log_installation_dirs(prefix: str, system: System) -> None:
    logging.info(f"{prefix} '{system.install_path.absolute()}'. HF cache is {system.hf_home_path.absolute()}.")


def handle_install_and_uninstall(args: argparse.Namespace) -> int:
    """
    Manage the installation or uninstallation process for CloudAI.

    Based on user-specified mode, utilizing the Installer class.

    Args:
        args (argparse.Namespace): The parsed command-line arguments.
    """
    parser = Parser(args.system_config, args.hook_dir or HOOK_ROOT)
    system, tests, scenario = parser.parse(args.tests_dir, args.test_scenario)

    system.update()
    logging.info(f"System Name: {system.name}")
    logging.info(f"Scheduler: {system.scheduler}")

    rc = 0
    if args.mode == "install":
        try:
            _ensure_installation(system, tests, scenario, mode="install")
        except InstallationError:
            rc = 1
    elif args.mode == "uninstall":
        installables, installer = prepare_installation(system, tests, scenario)
        logging.info("Uninstalling test templates.")
        result = installer.uninstall(installables)
        if result.success:
            logging.info("Uninstallation successful.")
        else:
            logging.error(result.message)
            rc = 1

    return rc


def prepare_installation(
    system: System, tests: list[TestDefinition], scenario: Optional[TestScenario]
) -> tuple[list[Installable], BaseInstaller]:
    installables: list[Installable] = []
    if scenario:
        installables.extend(_scenario_installables(scenario))
    else:
        for test in tests:
            logging.debug(f"{test.name} has {len(test.installables)} installables.")
            installables.extend(test.installables)

    registry = Registry()
    installer_class = registry.installers_map.get(system.scheduler, BaseInstaller)
    if installer_class is None:
        raise NotImplementedError(f"No installer available for scheduler: {system.scheduler}")
    installer = installer_class(system)

    return installables, installer


def _scenario_installables(scenario: TestScenario) -> list[Installable]:
    installables: list[Installable] = []
    for test_run in scenario.test_runs:
        logging.debug(f"{test_run.test.name} has {len(test_run.test.installables)} installables.")
        installables.extend(test_run.test.installables)
        for hook in (test_run.pre_test, test_run.post_test):
            if hook is not None:
                installables.extend(_scenario_installables(hook))
    return installables


def _validate_parallel_dse_config(test_run: TestRun, system: System, max_parallelism: int) -> str | None:
    if max_parallelism <= 1:
        return None
    if system.scheduler == "kubernetes":
        return "Parallel DSE trials are not supported on Kubernetes: trial resources are not isolated."
    if test_run.pin_nodes:
        return f"'pin_nodes' is not supported with 'max_parallelism' greater than 1 (test '{test_run.name}')."
    return None


def _validate_codegen_config(test_run: TestRun, agent_class: type[BaseAgent], max_parallelism: int) -> str | None:
    if not test_run.is_codegen_job:
        return None
    if not agent_class.supports_code_mutations:
        return f"Agent '{test_run.test.agent}' does not support code mutations."
    if test_run.param_space:
        return "Codegen trials require scalar workload parameters and num_nodes."
    if max_parallelism != 1:
        return "Codegen trials require max_parallelism=1 to keep the mounted checkout stable."
    return None


def handle_dse_job(runner: Runner) -> int:
    registry = Registry()

    has_dependencies = any(tr.dependencies for tr in runner.runner.test_scenario.test_runs)
    if has_dependencies:
        logging.error(
            "Dependencies are not supported for DSE jobs, all cases run consecutively. "
            "Please remove dependencies and re-run."
        )
        return 1

    err = 0
    try:
        for tr in runner.runner.test_scenario.test_runs:
            if runner.runner.shutting_down:
                break
            test_run = copy.deepcopy(tr)
            agent_type = test_run.test.agent
            if not registry.has_agent(agent_type):
                logging.error(
                    f"No agent available for type: {agent_type}. Please make sure {agent_type} "
                    f"is a valid agent type. Available agents: {registry.agent_names()}"
                )
                err = 1
                continue
            agent_class = registry.get_agent(agent_type)

            agent_config_data = test_run.test.agent_config or {}
            agent_config = agent_class.get_config_class()(**agent_config_data)
            parallel_error = _validate_codegen_config(test_run, agent_class, agent_config.max_parallelism) or (
                _validate_parallel_dse_config(test_run, runner.runner.system, agent_config.max_parallelism)
            )
            if parallel_error:
                logging.error(parallel_error)
                err = 1
                continue
            env = CloudAIGymEnv(
                test_run=test_run,
                runner=runner.runner,
                rewards=agent_config.rewards,
                max_consecutive_rejected_proposals=agent_config.max_consecutive_rejected_proposals,
                max_parallelism=agent_config.max_parallelism,
            )
            if agent_config.start_action == "first" and not test_run.is_codegen_job:
                logging.info(f"Using deterministic first sweep for the chosen agent: {env.first_sweep}.")

            agent = agent_class(env, agent_config)
            logging.debug(f"Created agent {agent.__class__.__name__}.")
            if agent_config.max_parallelism > 1 and type(agent).select_batch is BaseAgent.select_batch:
                logging.warning(
                    f"Agent '{agent_type}' proposes one action at a time; "
                    f"max_parallelism={agent_config.max_parallelism} has no effect."
                )

            env.update_output()
            try:
                err |= agent.run()
            finally:
                env.update_output()
    except JobSubmissionError:
        raise
    except Exception as exc:
        logging.exception("DSE job aborted by an unexpected error; generating reports before failing.")
        _record_run_failure(runner.runner.scenario_root, exc)
        raise

    logging.info("DSE is cancelled." if runner.runner.shutting_down else "All jobs are complete.")
    return 1 if runner.runner.shutting_down else err


def handle_codegen_job(runner: Runner) -> int:
    """Validate codegen scenario restrictions and reuse the search loop."""
    if isinstance(runner.runner, SingleSbatchRunner):
        logging.error("Codegen jobs are not supported with single-sbatch execution.")
        return 1
    if not all(tr.is_codegen_job for tr in runner.runner.test_scenario.test_runs):
        logging.error("Mixing codegen and other job types is not allowed.")
        return 1
    return handle_dse_job(runner)


def _record_run_failure(result_dir: Path, error: BaseException) -> None:
    """Persist an aborting error into the results dir so the failure is documented with the reports."""
    failure_path = result_dir / "dse_failure.txt"
    tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    try:
        result_dir.mkdir(parents=True, exist_ok=True)
        failure_path.write_text(f"DSE job aborted by an unexpected {type(error).__name__}: {error}\n\n{tb}")
        logging.info(f"Documented the aborting error in {failure_path}")
    except OSError:
        logging.exception(f"Failed to write failure report to {failure_path}")


def generate_reports(
    system: System,
    test_scenario: TestScenario,
    result_dir: Path,
    error: BaseException | None = None,
) -> None:
    registry = Registry()

    if error is not None:
        _record_run_failure(result_dir, error)

    for name, reporter_class in registry.ordered_scenario_reports():
        logging.debug(f"Generating report '{name}' ({reporter_class.__name__})")

        cfg = registry.report_configs.get(name, ReportConfig(enable=False))
        if scenario_cfg := test_scenario.reports.get(name):
            cfg = scenario_cfg
        elif system.reports and name in system.reports:
            cfg = system.reports[name]
        logging.debug(f"Report '{name}' config is: {cfg.model_dump_json(indent=None)}")

        if not cfg.enable:
            logging.debug(f"Skipping report {name} because it is disabled.")
            continue

        try:
            reporter = reporter_class(system, test_scenario, result_dir, cfg)
            reporter.generate()
        except Exception as e:
            logging.warning(f"Error generating report '{name}', see debug log for details")
            logging.debug(e, exc_info=True)


class InstallationError(RuntimeError):
    """Workload prerequisites could not be installed."""


def load_experiment(
    scenario_path: Path,
    system_path: Path,
    *,
    tests_dir: Path | None = None,
    hook_dir: Path | None = None,
) -> tuple[System, list[TestDefinition], TestScenario]:
    """Parse a scenario for programmatic execution without process exits."""
    parser = Parser(system_path, hook_dir or HOOK_ROOT, exit_on_error=False)
    system, tests, scenario = parser.parse(tests_dir, scenario_path)
    if scenario is None:
        raise TestScenarioParsingError("A test scenario is required.")
    validate_domain_randomization_active(scenario)
    return system, tests, scenario


def create_experiment_runner(
    system: System,
    scenario: TestScenario,
    *,
    mode: str = "run",
    single_sbatch: bool = False,
) -> Runner:
    """Prepare the system and create a runner for one experiment."""
    if single_sbatch and not isinstance(system, SlurmSystem):
        raise ValueError("Single sbatch is only supported for Slurm systems.")
    if not prepare_output_dir(system.output_path):
        raise OSError(f"Cannot prepare output directory: {system.output_path}")
    if mode == "dry-run":
        system.monitor_interval = 1
    system.update()
    runner_class = SingleSbatchRunner if single_sbatch else Registry().runners_map.get(system.scheduler.lower())
    return Runner(mode, system, scenario, runner_class=runner_class)


def _ensure_installation(
    system: System,
    tests: list[TestDefinition],
    scenario: TestScenario | None,
    *,
    mode: str,
    enable_cache_without_check: bool = False,
) -> None:
    logging.info("Checking if workloads components are installed.")
    installables, installer = prepare_installation(system, tests, scenario)
    if enable_cache_without_check:
        result = installer.mark_as_installed(installables)
    else:
        result = installer.is_installed(installables)
    if mode == "dry-run":
        result = installer.mark_as_installed(installables)
        if not result.success:
            logging.warning("Failed to mark workloads components as installed for dry-run.")
        return
    if result.success:
        _log_installation_dirs("CloudAI is already installed into", system)
        return

    logging.info("Not all workloads components are installed. Installing...")
    result = installer.install(installables)
    if not result.success:
        logging.error("Failed to install workloads components.")
        logging.error(result.message)
        raise InstallationError(result.message)
    _log_installation_dirs("CloudAI is successfully installed into", system)


def execute_experiment(
    runner: Runner,
    tests: list[TestDefinition],
    *,
    enable_cache_without_check: bool = False,
    on_start: (
        collections.abc.Callable[[cloudai.models.output.Experiment, collections.abc.Callable[[], None]], None] | None
    ) = None,
) -> bool:
    """Install prerequisites, execute the scenario, and finalize its output."""
    system = runner.runner.system
    scenario = runner.runner.test_scenario
    successful = False
    cancellation_lock = threading.RLock()
    active = True

    def cancel() -> None:
        with cancellation_lock:
            if active:
                runner.runner.shutdown()

    try:
        runner.runner.experiment_output.write()
        if on_start is not None:
            on_start(runner.runner.experiment_output.snapshot(), cancel)
        if runner.runner.shutting_down:
            return False
        logging.info(f"System Name: {system.name}")
        logging.info(f"Scheduler: {system.scheduler}")
        logging.info(f"Test Scenario Name: {scenario.name}")
        _ensure_installation(
            system, tests, scenario, mode=runner.runner.mode, enable_cache_without_check=enable_cache_without_check
        )
        if runner.runner.shutting_down:
            return False

        logging.info(scenario.pretty_print())
        logging.info(f"Scenario results will be stored at: {runner.runner.scenario_root}")
        has_codegen = any(tr.is_codegen_job for tr in scenario.test_runs)
        has_dse = any(tr.is_dse_job for tr in scenario.test_runs)
        if has_codegen:
            successful = handle_codegen_job(runner) == 0
        elif isinstance(runner.runner, SingleSbatchRunner) or not has_dse:
            successful = runner.run()
        elif all(tr.is_dse_job for tr in scenario.test_runs):
            successful = handle_dse_job(runner) == 0
        else:
            logging.error("Mixing DSE and non-DSE jobs is not allowed.")
        return successful and not runner.runner.shutting_down
    finally:
        with cancellation_lock:
            active = False
        runner.runner.finish_output(successful)
        generate_reports(system, scenario, runner.runner.scenario_root)


def handle_generate_report(args: argparse.Namespace) -> int:
    """
    Generate a report based on the existing configuration and test results.

    Args:
        args (argparse.Namespace): The parsed command-line arguments.
    """
    parser = Parser(args.system_config, args.hook_dir or HOOK_ROOT)
    system, _, test_scenario = parser.parse(args.tests_dir, args.test_scenario)
    assert test_scenario is not None

    generate_reports(system, test_scenario, args.result_dir)

    logging.debug("Report generation completed.")

    return 0


def expand_file_list(root: Path, glob: str = "*.toml") -> tuple[int, List[Path]]:
    if not root.exists():
        logging.error(f"{root} does not exist.")
        return (1, [])

    test_tomls = [root]
    if root.is_dir():
        test_tomls = list(root.glob(glob))
        if not test_tomls:
            logging.error(f"No TOMLs found in {root}")
            return (1, [])

    return (0, test_tomls)


@contextmanager
def _ensure_kube_config_exists(system_toml_path: Path, content: str):
    try:
        config_dict = toml.loads(content)
    except toml.TomlDecodeError as e:
        logging.error(format_toml_decode_error(system_toml_path, e, "system config"))
        raise

    kube_config_path_str = config_dict.get("kube_config_path")
    kube_config_path = Path(kube_config_path_str) if kube_config_path_str else Path.home() / ".kube" / "config"

    created_file = False
    created_dir = False

    if not kube_config_path.exists():
        logging.warning(f"Kube config file '{kube_config_path}' not found. Creating a dummy one.")
        if not kube_config_path.parent.exists():
            kube_config_path.parent.mkdir(parents=True, exist_ok=True)
            created_dir = True

        dummy_config = {
            "apiVersion": "v1",
            "kind": "Config",
            "preferences": {},
            "clusters": [{"name": "dummy-cluster", "cluster": {"server": "https://dummy-server"}}],
            "users": [{"name": "dummy-user", "user": {"token": "dummy-token"}}],
            "contexts": [{"name": "dummy-context", "context": {"cluster": "dummy-cluster", "user": "dummy-user"}}],
            "current-context": "dummy-context",
        }
        kube_config_path.write_text(yaml.dump(dummy_config))
        created_file = True
    else:
        logging.debug(f"Kube config '{kube_config_path}' already exists. Skipping creation.")

    try:
        yield kube_config_path
    finally:
        if created_file:
            try:
                kube_config_path.unlink()
                logging.debug(f"Deleted temporary kube config: {kube_config_path}")
            except Exception as e:
                logging.warning(f"Failed to remove temporary kube config '{kube_config_path}': {e}")
        if created_dir:
            try:
                kube_config_path.parent.rmdir()
                logging.debug(f"Deleted kube config directory: {kube_config_path.parent}")
            except OSError:
                pass


def verify_system_configs(system_tomls: List[Path]) -> int:
    nfailed = 0

    for system_toml in system_tomls:
        logging.debug(f"Verifying System: {system_toml}...")
        content = system_toml.read_text()

        if 'scheduler = "kubernetes"' in content:
            try:
                with _ensure_kube_config_exists(system_toml, content):
                    Parser.parse_system(system_toml)
            except Exception as e:
                logging.error(f"Failed to verify system config {system_toml}: {e}")
                logging.debug("", exc_info=True)
                nfailed += 1
        else:
            try:
                Parser.parse_system(system_toml)
            except Exception as e:
                logging.error(f"Failed to verify system config {system_toml}: {e}")
                logging.debug("", exc_info=True)
                nfailed += 1

    if nfailed:
        logging.error(f"{nfailed} out of {len(system_tomls)} system configurations have issues.")
    else:
        logging.info(f"Checked systems: {len(system_tomls)}, all passed")

    return nfailed


def verify_test_configs(test_tomls: List[Path]) -> int:
    nfailed = 0
    tp = TestParser([], None)  # type: ignore
    for test_toml in test_tomls:
        logging.debug(f"Verifying Test: {test_toml}...")
        try:
            with test_toml.open() as fh:
                tp.current_file = test_toml
                tp.load_test_definition(load_test_toml_file(fh, test_toml))
        except Exception as e:
            logging.error(f"Failed to verify Test: {test_toml}: {e}")
            logging.debug("", exc_info=True)
            nfailed += 1

    if nfailed:
        logging.error(f"{nfailed} out of {len(test_tomls)} test configurations have issues.")
    else:
        logging.info(f"Checked tests: {len(test_tomls)}, all passed")

    return nfailed


def verify_test_scenarios(
    scenario_tomls: List[Path], test_tomls: list[Path], hook_tomls: List[Path], hook_test_tomls: list[Path]
) -> int:
    system = Mock(spec=System, sol={}, telemetry={})
    nfailed = 0
    test_mapping: dict[str, TestDefinition] = {}
    test_parse_failures: dict[Path, TestConfigFailure] = {}
    hooks: dict[str, TestScenario] = {}
    shared_failure: Optional[Exception] = None
    try:
        tests, test_parse_failures = TestParser(test_tomls, system).parse_all()
        test_mapping = {t.name: t for t in tests}
        hook_tests = Parser.parse_tests(hook_test_tomls, system)
        hooks = Parser.parse_hooks(hook_tomls, system, {t.name: t for t in hook_tests})
    except Exception as e:
        shared_failure = e
        logging.debug("", exc_info=True)
    for scenario_file in scenario_tomls:
        logging.debug(f"Verifying Test Scenario: {scenario_file}...")
        if shared_failure is not None:
            logging.error(f"Failed to verify Test Scenario: {scenario_file}: {shared_failure}")
            nfailed += 1
            continue
        try:
            scenario = Parser.parse_test_scenario(scenario_file, system, test_mapping, hooks)
            validate_domain_randomization_active(scenario)
        except Exception as e:
            referenced = (
                failure_declaring(test_parse_failures, e.test_name) if isinstance(e, MissingTestError) else None
            )
            logging.error(f"Failed to verify Test Scenario: {scenario_file}: {referenced.error if referenced else e}")
            logging.debug("", exc_info=True)
            nfailed += 1

    if nfailed:
        logging.error(f"{nfailed} out of {len(scenario_tomls)} test scenarios have issues.")
    else:
        logging.info(f"Checked scenarios: {len(scenario_tomls)}, all passed")

    return nfailed


def handle_verify_all_configs(args: argparse.Namespace) -> int:
    root: Path = args.configs_dir
    err, tomls = expand_file_list(root, glob="**/*.toml")
    if err:
        return err

    err, hook_tomls = expand_file_list(HOOK_ROOT, glob="**/*.toml")
    tomls += hook_tomls
    logging.info(f"Found {len(hook_tomls)} hook TOMLs (always verified)")

    files = load_tomls_by_type(tomls)

    test_tomls = files["test"]
    if args.tests_dir:
        test_tomls = list(args.tests_dir.glob("*.toml"))
    elif files["scenario"]:
        logging.warning(
            "Test configuration directory not provided, using all found test TOMLs in the specified directory."
        )

    nfailed = 0
    total_checked = 0

    if files["system"]:
        nfailed += verify_system_configs(files["system"])
        total_checked += len(files["system"])
    if test_tomls:
        nfailed += verify_test_configs(test_tomls)
        total_checked += len(test_tomls)
    if files["scenario"]:
        nfailed += verify_test_scenarios(files["scenario"], test_tomls, files["hook"], files["hook_test"])
        total_checked += len(files["scenario"])
    if files["unknown"]:
        for unknown_file in files["unknown"]:
            logging.error(
                f"Unknown configuration file '{unknown_file}': could not classify as system, test, scenario, or hook."
            )
        nfailed += len(files["unknown"])
        total_checked += len(files["unknown"])

    if nfailed:
        logging.error(f"{nfailed} out of {total_checked} configuration files have issues.")
    else:
        logging.info(f"Checked {total_checked} configuration files, all passed")

    return nfailed


def load_tomls_by_type(tomls: List[Path]) -> dict[str, List[Path]]:
    files: dict[str, List[Path]] = {
        "system": [],
        "test": [],
        "scenario": [],
        "hook_test": [],
        "hook": [],
        "unknown": [],
    }
    for toml_file in tomls:
        content = toml_file.read_text()

        is_in_hook_root = False
        try:
            toml_file.relative_to(HOOK_ROOT)
            is_in_hook_root = True
        except ValueError:
            pass

        if is_in_hook_root:
            if "test" in toml_file.parts:
                files["hook_test"].append(toml_file)
            else:
                files["hook"].append(toml_file)
            continue

        try:
            toml_content = toml.loads(content)
        except toml.TomlDecodeError:
            files["unknown"].append(toml_file)
            continue

        if not isinstance(toml_content, dict):
            files["unknown"].append(toml_file)
            continue

        if "scheduler" in toml_content:
            files["system"].append(toml_file)
        elif "test_template_name =" in content and "[[Tests]]" not in content:
            files["test"].append(toml_file)
        elif "[[Tests]]" in content:
            files["scenario"].append(toml_file)
        else:
            files["unknown"].append(toml_file)

    return files


def handle_list_registered_items(item_type: str, verbose: bool) -> int:  # noqa: C901
    registry = Registry()
    if item_type.lower() == "reports":
        print("Available scenario reports:")
        for idx, (name, report) in enumerate(sorted(registry.scenario_reports.items()), start=1):
            string = f'{idx}. "{name}" {report.__name__}'
            if verbose:
                string += f" (config={registry.report_configs[name].model_dump_json(indent=None)})"
            print(string)
    elif item_type.lower() == "agents":
        print("Available agents:")
        for idx, name in enumerate(registry.agent_names(), start=1):
            agent = registry.get_agent(name)
            string = f'{idx}. "{name}" class={agent.__name__}'
            if verbose:
                string += f"{agent.__doc__}"
            print(string)
    elif item_type.lower() == "reward-functions":
        print("Available reward functions:")
        for idx, name in enumerate(registry.reward_function_names(), start=1):
            reward_function = registry.get_reward_function(name)
            callable_name = getattr(reward_function, "__name__", type(reward_function).__name__)
            string = f'{idx}. "{name}" function={callable_name}'
            if verbose:
                documentation = getattr(reward_function, "__doc__", None)
                if documentation:
                    string += f" {documentation}"
            print(string)

    return 0
