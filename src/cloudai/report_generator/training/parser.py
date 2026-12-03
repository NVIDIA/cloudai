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

"""
Training report parsers: a workload's run artifacts -> TrainingResults.

STEP mappings are a plain field -> tag dict (value column); per-field unit scale is applied via SCALE.
"""

import ast
import fnmatch
import json
import logging
import socket
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Optional

import toml
import yaml

from cloudai.core import System, TestRun, TestScenario
from cloudai.systems.slurm import SlurmJobMetadata

from .mappings import (
    MEGATRON_BRIDGE_MODEL_CONFIG,
    MEGATRON_BRIDGE_SCALE,
    MEGATRON_BRIDGE_STEPS,
    MEGATRON_BRIDGE_TEST_CONFIG,
    MEGATRON_MODEL_CONFIG,
    MEGATRON_STEPS,
    MEGATRON_TEST_CONFIG,
    NEMO_MODEL_CONFIG,
    NEMO_STEPS,
    NEMO_TEST_CONFIG,
)
from .models import OPTIONAL_STEP_FIELDS, Scalar, StepAggregation, TrainingConfig, TrainingResults, TrainingStep
from .tb_reader import read_scalars, read_text


class TrainingParser(ABC):
    """Base parser: a workload's run artifacts -> TrainingResults."""

    STEP_MAPPING: ClassVar[dict[str, str]]  # TrainingStep field -> TB scalar tag (read from the value column)
    SCALE: ClassVar[dict[str, float]] = {}  # TrainingStep field -> unit factor (e.g. m-bridge gigabytes -> bytes)
    MODEL_CONFIG_MAPPING: ClassVar[dict[str, list[str]]]  # TrainingConfig field -> paths in the framework's config
    TEST_CONFIG_MAPPING: ClassVar[dict[str, list[str]]] = {}  # TrainingConfig field -> paths in the TestDefinition

    @abstractmethod
    def get_tb_dir(self, tr: TestRun) -> Path:
        """Directory holding the run's TensorBoard event files."""

    @abstractmethod
    def get_config_path(self, tr: TestRun) -> Optional[Path]:
        """Config artifact path used by the parser, or None when it cannot be found."""

    @abstractmethod
    def get_model_config(self, tr: TestRun) -> dict:
        """Read the framework's resolved config artifact into a (possibly nested) dict."""

    @abstractmethod
    def get_model_name(self, tr: TestRun) -> str:
        """CloudAI-sourced model identity for the run."""

    @staticmethod
    def _has_tb_event_files(tb_dir: Path) -> bool:
        # TensorBoard documents event files as having "tfevents" in the filename.
        return any(path.is_file() for path in tb_dir.rglob("*tfevents*"))

    def can_parse(self, tr: TestRun) -> bool:
        """Return True when the run produced the TB events and config artifact this parser needs."""
        name = type(self).__name__

        # Verify there's an existing TensorBoard directory containing at least one event file.
        tb_dir = self.get_tb_dir(tr)
        if not (tb_dir.is_dir() and self._has_tb_event_files(tb_dir)):
            logging.warning(f"{name}: no TensorBoard events at '{tb_dir}'; skipping training report")
            return False

        # If the workload expects a configuration file, verify that it exists.
        config_path = self.get_config_path(tr)
        if config_path is None or not config_path.is_file():
            logging.warning(f"{name}: config artifact not found under '{tr.output_path}'; skipping training report")
            return False

        # If the configuration file is structured, verify that it parses into a non-empty mapping.
        if config_path.suffix.lower() in {".json", ".yaml", ".yml"}:
            try:
                config = self.get_model_config(tr)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
                logging.warning(f"{name}: invalid config artifact at '{config_path}' ({exc}); skipping training report")
                return False
            if not isinstance(config, dict) or not config:
                logging.warning(
                    f"{name}: empty or invalid config artifact at '{config_path}'; skipping training report"
                )
                return False
        return True

    def parse(self, tr: TestRun, system: System, test_scenario: TestScenario) -> TrainingResults:
        """Read TB scalars + the config artifact and assemble TrainingResults."""
        steps: list[TrainingStep] = self._build_steps(self._read_scalars(tr))
        config: TrainingConfig = self._build_config(tr, system, test_scenario)
        aggregation = self._aggregate(steps, config)
        return TrainingResults(config=config, steps=steps, aggregation=aggregation)

    def _aggregate(self, steps: list[TrainingStep], config: TrainingConfig) -> Optional[StepAggregation]:
        """Per-metric stats over the filtered steps (first N + profiling window dropped); None if none remain."""
        filtered = self._filter_steps(steps, config)
        return StepAggregation.from_steps(filtered) if filtered else None

    @staticmethod
    def _filter_steps(steps: list[TrainingStep], config: TrainingConfig) -> list[TrainingStep]:
        """Drop the first exclude_start_steps, then the profiling window + exclude_post_profiling_steps after it."""
        steps = steps[config.exclude_start_steps :]
        if (
            config.profiling_enabled
            and config.profiling_start_step is not None
            and config.profiling_stop_step is not None
        ):
            lo, hi = config.profiling_start_step, config.profiling_stop_step + config.exclude_post_profiling_steps
            steps = [s for s in steps if not (lo <= s.iteration <= hi)]
        return steps

    def _build_steps(self, scalars: list[Scalar]) -> list[TrainingStep]:
        """list[Scalar] -> list[TrainingStep] via STEP_MAPPING; drop a step only if a required tag is missing."""
        steps = (self._build_step(step, group) for step, group in self._group_by_step(scalars).items())
        return [s for s in steps if s is not None]

    def _build_step(self, step: int, step_scalars: list[Scalar]) -> Optional[TrainingStep]:
        """Build one TrainingStep, or None when a required (non-optional) TB tag is missing."""
        scalars_dict = {scalar.tag: scalar.value for scalar in step_scalars}
        missing = [
            tag
            for field, tag in self.STEP_MAPPING.items()
            if field not in OPTIONAL_STEP_FIELDS and tag not in scalars_dict
        ]
        if missing:
            logging.warning(f"{type(self).__name__}: skipping step {step}, missing required TB tags {missing}")
            return None
        field_values: dict[str, Any] = {
            field: scalars_dict[tag] * self.SCALE.get(field, 1)
            for field, tag in self.STEP_MAPPING.items()
            if tag in scalars_dict
        }
        return TrainingStep(iteration=step, **field_values)

    def _build_config(self, tr: TestRun, system: System, test_scenario: TestScenario) -> TrainingConfig:
        """Map the framework + test config into TrainingConfig, then fill the CloudAI-computed fields."""
        env_vars = {**getattr(system, "global_env_vars", {}), **tr.test.extra_env_vars}
        config_paths = test_scenario.config_paths
        num_nodes, nodes = self._get_used_nodes(tr)
        config = TrainingConfig(
            test_id=tr.name,
            test_name=tr.test.name,
            description=tr.test.description,
            test_scenario_name=test_scenario.name,
            test_template_name=tr.test.test_template_name,
            system_path=str(config_paths.system_path) if config_paths is not None else "",
            tests_dir_path=str(config_paths.tests_dir_path) if config_paths and config_paths.tests_dir_path else "",
            test_scenario_path=str(config_paths.test_scenario_path) if config_paths is not None else "",
            cloudai_execution_node=socket.gethostname(),
            env_vars=env_vars,
            num_nodes=num_nodes,
            nodes=nodes,
            **self._resolve_model_config(tr),
            **self._resolve_test_config(tr),
        )

        # Hardware
        gpus_per_node = getattr(system, "gpus_per_node", None) or getattr(system, "ntasks_per_node", None)
        config.gpus_per_node = gpus_per_node
        if gpus_per_node:
            world_size = config.num_nodes * gpus_per_node
            config.world_size = world_size
            config.data_parallel_size = self._compute_data_parallel_size(config, world_size)
        else:
            logging.warning(
                f"{type(self).__name__}: system has no gpus_per_node/ntasks_per_node; "
                "world_size and data_parallel_size left unset"
            )

        config.clique_size = self._get_clique_size(config.env_vars)

        # Model architecture
        config.model_name = self.get_model_name(tr)
        return config

    @staticmethod
    def _get_used_nodes(tr: TestRun) -> tuple[int, list[str]]:
        slurm_job_path = tr.output_path / "slurm-job.toml"
        if not slurm_job_path.is_file():
            return tr.nnodes, list(tr.nodes)

        try:
            with slurm_job_path.open() as f:
                metadata = SlurmJobMetadata.model_validate(toml.load(f))
        except Exception as exc:
            logging.warning("Could not load Slurm allocation from '%s': %s", slurm_job_path, exc)
            return tr.nnodes, list(tr.nodes)

        if not metadata.nodes:
            return tr.nnodes, list(tr.nodes)

        return len(metadata.nodes), list(metadata.nodes)

    @staticmethod
    def _get_clique_size(env_vars: dict[str, Any]) -> Optional[int]:
        clique_size = env_vars.get("CLIQUE_SIZE")
        try:
            return int(clique_size) if clique_size is not None else None
        except (TypeError, ValueError):
            return None

    def _read_scalars(self, tr: TestRun) -> list[Scalar]:
        """Read the run's scalar events (subclasses may drop workload-specific noise)."""
        return read_scalars(self.get_tb_dir(tr))

    @staticmethod
    def _group_by_step(scalars: list[Scalar]) -> dict[int, list[Scalar]]:
        """Group flat scalar events by step (one list of events per step), ordered by step."""
        by_step: dict[int, list[Scalar]] = {}
        for scalar in scalars:
            if scalar.step not in by_step:
                by_step[scalar.step] = []
            by_step[scalar.step].append(scalar)
        return dict(sorted(by_step.items()))

    @staticmethod
    def _get_from_dict(source: dict, path: str) -> Any:
        """Read a dotted path; a '*' segment globs that key against the current dict's keys (first match)."""
        value: Any = source
        for part in path.split("."):
            if not isinstance(value, dict):
                return None
            if "*" not in part:
                value = value.get(part)
                continue
            matches = fnmatch.filter(value, part)
            if len(matches) > 1:
                logging.warning(f"Multiple config values match '{part}' ({matches}); using '{matches[0]}'.")
            value = value[matches[0]] if matches else None
        return value

    @classmethod
    def _get_first(cls, source: dict, paths: list[str]) -> Any:
        """Read the first candidate path that yields a non-None value; None when none do."""
        for path in paths:
            value = cls._get_from_dict(source, path)
            if value is not None:
                return value
        return None

    def _compute_data_parallel_size(self, config: TrainingConfig, world_size: int) -> Optional[int]:
        """world_size / (tensor*pipeline*context parallel), or None when it can't be derived. EP is carved out of DP."""
        cls = type(self).__name__
        tp = config.tensor_parallel_size
        pp = config.pipeline_parallel_size or 1
        cp = config.context_parallel_size or 1
        if not tp:
            logging.warning(
                f"{cls}: tensor_parallel_size missing/invalid in parsed config (got {tp!r}); "
                "data_parallel_size left unset"
            )
            return None
        parallel = tp * pp * cp
        if world_size % parallel != 0:
            logging.warning(
                f"{cls}: world_size {world_size} not a multiple of tp*pp*cp={parallel}; "
                "data_parallel_size left unset, check topology"
            )
            return None
        return world_size // parallel

    def _resolve_model_config(self, tr: TestRun) -> dict[str, Any]:
        """Resolve MODEL_CONFIG_MAPPING against the framework's resolved config (values already native)."""
        source = self.get_model_config(tr)
        return {field: self._get_first(source, paths) for field, paths in self.MODEL_CONFIG_MAPPING.items()}

    def _resolve_test_config(self, tr: TestRun) -> dict[str, Any]:
        """Resolve TEST_CONFIG_MAPPING against the run's TestDefinition; coerce values, drop misses (keep defaults)."""
        source = tr.test.model_dump()
        return {
            field: self._parse_literal(value)
            for field, paths in self.TEST_CONFIG_MAPPING.items()
            if (value := self._get_first(source, paths)) is not None
        }

    @staticmethod
    def _parse_literal(value: Any) -> Any:
        """Parse a string value to its native type ("20" -> 20, "True" -> True); pass non-strings through."""
        if not isinstance(value, str):
            return value
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value


class NeMoRunParser(TrainingParser):
    """NeMoRun: config from nemo_config.json, steps from TB scalars."""

    STEP_MAPPING = NEMO_STEPS
    MODEL_CONFIG_MAPPING = NEMO_MODEL_CONFIG
    TEST_CONFIG_MAPPING = NEMO_TEST_CONFIG
    CONFIG_FILE = "nemo_config.json"

    def get_tb_dir(self, tr: TestRun) -> Path:
        return tr.output_path / "tb_logs" / "default"

    def get_config_path(self, tr: TestRun) -> Path:
        return tr.output_path / self.CONFIG_FILE

    def get_model_config(self, tr: TestRun) -> dict:
        return json.loads(self.get_config_path(tr).read_text())

    def get_model_name(self, tr: TestRun) -> str:
        return tr.test.cmd_args.recipe_name


# Megatron re-logs core metrics against sample count under this suffix; both Megatron parsers drop them.
SAMPLE_AXIS_SUFFIX = " vs samples"


class MegatronParser(TrainingParser):
    """MegatronRun: config from TB text summaries, steps from TB scalars."""

    STEP_MAPPING = MEGATRON_STEPS
    MODEL_CONFIG_MAPPING = MEGATRON_MODEL_CONFIG
    TEST_CONFIG_MAPPING = MEGATRON_TEST_CONFIG

    def get_config_path(self, tr: TestRun) -> Optional[Path]:
        # Megatron's config lives in the TB text stream, not a separate file; return any TB entry so the
        # can_parse() artifact check passes whenever the TB dir has content.
        return next(self.get_tb_dir(tr).iterdir(), None)

    def _read_scalars(self, tr: TestRun) -> list[Scalar]:
        return [s for s in super()._read_scalars(tr) if not s.tag.endswith(SAMPLE_AXIS_SUFFIX)]

    def get_tb_dir(self, tr: TestRun) -> Path:
        return tr.output_path / "tensorboard"

    def get_model_config(self, tr: TestRun) -> dict:
        # TB text config is all strings; _parse_literal turns "64" -> 64, "True" -> True, leaves bare words as str.
        return {tag: self._parse_literal(value) for tag, value in read_text(self.get_tb_dir(tr)).items()}

    def get_model_name(self, tr: TestRun) -> str:
        return tr.test.name


class MegatronBridgeParser(TrainingParser):
    """MegatronBridge: config from ConfigContainer.yaml, steps from TB scalars (deep nemo-run path)."""

    STEP_MAPPING = MEGATRON_BRIDGE_STEPS
    SCALE = MEGATRON_BRIDGE_SCALE
    MODEL_CONFIG_MAPPING = MEGATRON_BRIDGE_MODEL_CONFIG
    TEST_CONFIG_MAPPING = MEGATRON_BRIDGE_TEST_CONFIG
    CONFIG_FILE = "ConfigContainer.yaml"

    def _read_scalars(self, tr: TestRun) -> list[Scalar]:
        return [s for s in super()._read_scalars(tr) if not s.tag.endswith(SAMPLE_AXIS_SUFFIX)]

    def get_tb_dir(self, tr: TestRun) -> Path:
        hits = sorted(tr.output_path.glob("**/tb_logs"))
        return hits[0] if hits else tr.output_path / "tb_logs"

    def get_config_path(self, tr: TestRun) -> Optional[Path]:
        hits = sorted(tr.output_path.glob(f"**/configs/{self.CONFIG_FILE}"))
        return hits[0] if hits else None

    def get_model_config(self, tr: TestRun) -> dict:
        path = self.get_config_path(tr)
        return yaml.safe_load(path.read_text()) if path else {}

    def get_model_name(self, tr: TestRun) -> str:
        return tr.test.cmd_args.model_recipe_name
