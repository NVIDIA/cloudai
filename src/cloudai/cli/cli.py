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
import logging
import logging.config
import signal
import types
from pathlib import Path
from typing import Callable

import click

import cloudai.core
import cloudai.handlers


def register_signal_handlers(signal_handler: Callable) -> None:
    """Register the CLI's termination signals for a running experiment."""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(sig, signal_handler)


def handle_dry_run_and_run(args: argparse.Namespace) -> int:
    """Translate CLI options and experiment outcomes into a process exit code."""
    try:
        system, tests, scenario = cloudai.handlers.load_experiment(
            args.test_scenario, args.system_config, tests_dir=args.tests_dir, hook_dir=args.hook_dir
        )
        if args.output_dir is not None:
            system.output_path = args.output_dir.absolute()
        runner = cloudai.handlers.create_experiment_runner(
            system,
            scenario,
            mode=args.mode,
            single_sbatch=args.single_sbatch,
            experiment_uuid=args.experiment_uuid,
        )
    except (
        cloudai.core.MissingTestError,
        cloudai.core.SystemConfigParsingError,
        cloudai.core.TestConfigParsingError,
        cloudai.core.TestScenarioParsingError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as exc:
        logging.error(str(exc))
        return 1

    def on_start(_experiment: object, cancel: Callable[[], None]) -> None:
        def cancel_on_signal(signum: int, _frame: types.FrameType | None) -> None:
            logging.info(f"Signal {signum} received, shutting down...")
            cancel()

        register_signal_handlers(cancel_on_signal)

    try:
        successful = cloudai.handlers.execute_experiment(
            runner,
            tests,
            enable_cache_without_check=args.enable_cache_without_check,
            on_start=on_start,
        )
    except cloudai.handlers.InstallationError:
        return 1
    except cloudai.core.JobSubmissionError as exc:
        logging.error(str(exc))
        return 1

    return 0 if successful else 1


def setup_logging(log_file: str, log_level: str) -> None:
    """
    Configure logging for the application.

    Args:
        log_level (str): The logging level (e.g., DEBUG, INFO).
        log_file (str): The name of the log file.
    """
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    LOGGING_CONFIG = {
        "version": 1,
        "disable_existing_loggers": True,
        "formatters": {
            "standard": {"format": "%(asctime)s - %(levelname)s - %(message)s"},
            "short": {"format": "[%(levelname)s] %(message)s"},
        },
        "handlers": {
            "default": {
                "level": log_level.upper(),
                "formatter": "short",
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
            },
            "debug_file": {
                "level": "DEBUG",
                "formatter": "standard",
                "class": "logging.FileHandler",
                "filename": log_file,
                "mode": "w",
            },
        },
        "loggers": {
            "": {
                "handlers": ["default", "debug_file"],
                "level": "DEBUG",
                "propagate": False,
            },
            "bokeh": {
                "handlers": ["debug_file"],
                "propagate": False,
            },
            "kubernetes": {
                "handlers": [],
                "propagate": False,
            },
        },
    }
    logging.config.dictConfig(LOGGING_CONFIG)


def common_options(f):
    f = click.option(
        "--system-config",
        "system_cfg",
        required=True,
        envvar="CLOUDAI_SYSTEM_CONFIG",
        type=click.Path(exists=True, resolve_path=True, path_type=Path),
        help="System config path. Can also be set via the CLOUDAI_SYSTEM_CONFIG environment variable.",
    )(f)
    f = click.option(
        "--tests-dir",
        required=False,
        type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=False, dir_okay=True),
        help="Directory with Test configs.",
    )(f)
    f = click.option(
        "--test-scenario",
        "scenario_cfg",
        required=True,
        type=click.Path(exists=True, resolve_path=True, path_type=Path),
        help="Scenario config path.",
    )(f)
    f = click.option(
        "--hook-dir",
        required=False,
        default=None,
        type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=False, dir_okay=True),
        help="Directory with hook scenario and test configs.",
    )(f)
    return f


output_dir_opt = click.option(
    "--output-dir",
    default=None,
    required=False,
    type=click.Path(resolve_path=True, path_type=Path, writable=True, file_okay=False),
    help="Output directory",
)
experiment_uuid_opt = click.option(
    "--experiment-uuid",
    default=None,
    help="Experiment UUID recorded in experiment.json; generated automatically when omitted.",
)
cache_without_check_opt = click.option(
    "--enable-cache-without-check",
    is_flag=True,
    default=False,
    help="Enable cache without checking.",
)
single_sbatch_opt = click.option(
    "--single-sbatch", is_flag=True, default=False, help="Use single sbatch for all test runs (Slurm only)."
)


@click.group(name="CloudAI", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--log-file", default="debug.log", help="Log file path for storing verbose output.")
@click.option("--log-level", default="INFO", help="Log level for standard output.")
@click.version_option(prog_name="CloudAI")
def main(log_file, log_level):
    """CloudAI is a benchmark framework focused on grading Data Center scale AI systems."""
    setup_logging(log_file, log_level)


@main.command()
@common_options
def install(system_cfg: Path, tests_dir: Path, scenario_cfg: Path, hook_dir: Path | None):
    """Install the necessary components for workloads."""
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        mode="install",
    )
    exit(cloudai.handlers.handle_install_and_uninstall(args))


@main.command()
@common_options
def uninstall(system_cfg: Path, tests_dir: Path, scenario_cfg: Path, hook_dir: Path | None):
    """Uninstall the components used by workloads."""
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        mode="uninstall",
    )
    exit(cloudai.handlers.handle_install_and_uninstall(args))


@main.command()
@common_options
@output_dir_opt
@cache_without_check_opt
@single_sbatch_opt
@experiment_uuid_opt
def dry_run(
    system_cfg: Path,
    tests_dir: Path,
    scenario_cfg: Path,
    hook_dir: Path | None,
    output_dir: Path,
    enable_cache_without_check: bool,
    single_sbatch: bool,
    experiment_uuid: str | None,
):
    """Dry run a scenario without executing it."""
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        output_dir=output_dir,
        mode="dry-run",
        enable_cache_without_check=enable_cache_without_check,
        single_sbatch=single_sbatch,
        experiment_uuid=experiment_uuid,
    )
    exit(handle_dry_run_and_run(args))


@main.command()
@common_options
@output_dir_opt
@cache_without_check_opt
@single_sbatch_opt
@experiment_uuid_opt
def run(
    system_cfg: Path,
    tests_dir: Path,
    scenario_cfg: Path,
    hook_dir: Path | None,
    output_dir: Path,
    enable_cache_without_check: bool,
    single_sbatch: bool,
    experiment_uuid: str | None,
):
    """
    Run all the workloads from a scenario.

    It includes installing necessary components, executing the scenario, and generating reports.
    """
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        output_dir=output_dir,
        mode="run",
        enable_cache_without_check=enable_cache_without_check,
        single_sbatch=single_sbatch,
        experiment_uuid=experiment_uuid,
    )
    exit(handle_dry_run_and_run(args))


@main.command()
@common_options
@click.option(
    "--result-dir",
    required=True,
    type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=False),
    help="Path to a scenario results directory.",
)
def generate_report(system_cfg: Path, tests_dir: Path, scenario_cfg: Path, hook_dir: Path | None, result_dir: Path):
    """
    Generate a report from the results of a scenario.

    While this process is automatically executed as part of "run" command, one can also invoke it manually using this
    command.
    """
    args = argparse.Namespace(
        system_config=system_cfg,
        tests_dir=tests_dir,
        test_scenario=scenario_cfg,
        hook_dir=hook_dir,
        result_dir=result_dir,
    )
    exit(cloudai.handlers.handle_generate_report(args))


@main.command()
@click.argument(
    "configs_dir",
    type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=True, dir_okay=True),
)
@click.option(
    "--tests-dir",
    type=click.Path(exists=True, resolve_path=True, path_type=Path, file_okay=False, dir_okay=True),
    help="Directory with Test configs.",
)
def verify_configs(configs_dir: Path, tests_dir: Path):
    """Verify the configuration TOML files."""
    args = argparse.Namespace(configs_dir=configs_dir, tests_dir=tests_dir)
    raise click.exceptions.Exit(1 if cloudai.handlers.handle_verify_all_configs(args) else 0)


@main.command()
@click.argument("type", type=click.Choice(["reports", "agents", "reward-functions"], case_sensitive=False))
@click.option("-v", "--verbose", is_flag=True, default=False, help="Verbose output.")
def list(type: str, verbose: bool):
    """List available in Registry items."""
    cloudai.handlers.handle_list_registered_items(type, verbose)
