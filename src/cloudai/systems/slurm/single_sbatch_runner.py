# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Generator, Optional, cast

import cloudai.models.output
import cloudai.output
from cloudai.configurator import CloudAIGymEnv
from cloudai.configurator.env_params import EnvParams
from cloudai.core import BaseJob, JobFailureError, JobStatusResult, Registry, System, TestRun, TestScenario
from cloudai.util import format_time_limit, parse_time_limit

from .slurm_command_gen_strategy import SingleSbatchPlan, SlurmCommandGenStrategy
from .slurm_metadata import SlurmJobMetadata, SlurmStepMetadata
from .slurm_runner import SlurmJob, SlurmRunner
from .slurm_system import SlurmSystem


class SingleSbatchRunner(SlurmRunner):
    """Slurm runner that puts all tests from a scenario into a single sbatch job."""

    # One allocation covers several cases and has no per-case workload windows.
    supports_telemetry = False

    def __init__(self, mode: str, system: System, test_scenario: TestScenario, output_path: Path) -> None:
        super().__init__(mode, system, test_scenario, output_path)
        self.system = cast(SlurmSystem, system)
        self.job_name = "cloudai-single-sbatch"
        self._plan: SingleSbatchPlan | None = None
        self._cancel_error: Exception | None = None
        for tr in test_scenario.test_runs:
            if not tr.is_dse_job:
                continue
            if tr.test.agent != "grid_search":
                raise ValueError("Single-sbatch DSE supports only grid_search")
            if "max_consecutive_rejected_proposals" in (tr.test.agent_config or {}):
                raise ValueError("max_consecutive_rejected_proposals is unsupported for single-sbatch DSE")
            if (tr.test.agent_config or {}).get("max_parallelism", 1) != 1:
                raise ValueError("Single-sbatch DSE supports only max_parallelism = 1")

    def get_sbatch_directives(self) -> list[str]:
        max_nodes, node_list = self.extract_sbatch_nodes_spec()

        batch_script_content: list[str] = [
            f"#SBATCH --nodelist={','.join(node_list)}" if node_list else f"#SBATCH -N {max_nodes}",
            f"#SBATCH --job-name={self.job_name}",
            f"#SBATCH --output={self.scenario_root.absolute() / 'common.out'}",
            f"#SBATCH --error={self.scenario_root.absolute() / 'common.err'}",
            f"#SBATCH --partition={self.system.default_partition}",
        ]
        if self._plan:
            if self.system.account:
                batch_script_content.append(f"#SBATCH --account={self.system.account}")
            return [*batch_script_content, *self._plan.directives]
        time_limit = self.build_time_limit()
        if time_limit:
            batch_script_content.append(f"#SBATCH --time={time_limit}")
        if self.system.account:
            batch_script_content.append(f"#SBATCH --account={self.system.account}")
        if self.system.distribution:
            batch_script_content.append(f"#SBATCH --distribution={self.system.distribution}")
        if self.system.gpus_per_node and self.system.supports_gpu_directives:
            batch_script_content.append(f"#SBATCH --gpus-per-node={self.system.gpus_per_node}")
            batch_script_content.append(f"#SBATCH --gres=gpu:{self.system.gpus_per_node}")
        if self.system.ntasks_per_node:
            batch_script_content.append(f"#SBATCH --ntasks-per-node={self.system.ntasks_per_node}")

        for arg in self.system.extra_sbatch_args:
            batch_script_content.append(f"#SBATCH {arg}")

        return batch_script_content

    def build_time_limit(self) -> Optional[str]:
        total_trs, trs_with_time_limit = 0, 0
        total_time_limit: timedelta = timedelta(seconds=0)
        for tr in self.all_trs:
            total_trs += 1
            if tr.time_limit:
                trs_with_time_limit += 1
                total_time_limit += parse_time_limit(tr.time_limit)

        if trs_with_time_limit == 0:
            return None

        if trs_with_time_limit != 0 and trs_with_time_limit != total_trs:
            raise ValueError("All tests must have a time limit or none of them must have a time limit")

        return format_time_limit(total_time_limit)

    def extract_sbatch_nodes_spec(self) -> tuple[int, list[str]]:
        max_nodes = 1
        all_node_lists: list[str] = []
        for tr in self.all_trs:
            max_nodes = max(max_nodes, tr.nnodes)
            all_node_lists.extend(tr.nodes)

        _, node_list = self.system.get_nodes_by_spec(max_nodes, all_node_lists)
        if node_list:
            if max_nodes <= len(node_list):
                max_nodes = len(node_list)
            else:
                raise ValueError(
                    f"Number of nodes in the nodes list ({len(node_list)}) does not cover the max number "
                    f"of nodes ({max_nodes})"
                )

        return max_nodes, node_list

    def aux_commands(self) -> list[str]:
        tr = copy.deepcopy(next(self.all_trs))
        tr.output_path = self.scenario_root
        max_nodes, _ = self.extract_sbatch_nodes_spec()
        tr.num_nodes = max_nodes
        cmd_gen = cast(SlurmCommandGenStrategy, self.get_cmd_gen_strategy(self.system, tr))
        return [cmd_gen._metadata_cmd(), cmd_gen._ranks_mapping_cmd()]

    def get_single_tr_block(self, tr: TestRun) -> str:
        cmd_gen = cast(SlurmCommandGenStrategy, self.get_cmd_gen_strategy(self.system, tr))
        srun_cmd = cmd_gen.gen_srun_command()
        nnodes, node_list = self.system.get_nodes_by_spec(tr.nnodes, tr.nodes)
        node_arg = f"--nodelist={','.join(node_list)}" if node_list else f"-N{nnodes}"
        extra_args = (
            f"{node_arg} --output={tr.output_path.absolute()}/stdout.txt --error={tr.output_path.absolute()}/stderr.txt"
        )
        srun_cmd = srun_cmd.replace("srun", f"srun {extra_args}")
        if cmd_gen.final_env_vars.get("ENABLE_VBOOST") == "1":
            vboost_cmd = cmd_gen._enable_vboost_cmd().replace("srun ", f"srun {node_arg} ", 1)
            srun_cmd = f"{vboost_cmd}\n{srun_cmd}"

        return srun_cmd

    def unroll_dse(self, tr: TestRun) -> Generator[TestRun, None, None]:
        params = EnvParams.from_test(tr.test)
        for idx, combination in enumerate(tr.all_combinations, start=1):
            sampled_env_params = params.sample(idx) if params is not None else {}
            next_tr = tr.apply_params_set(combination, env_params=sampled_env_params)
            next_tr.step = idx
            next_tr.output_path = self.get_job_output_path(next_tr)

            if next_tr.test.constraint_check(next_tr, self.system):
                yield next_tr

    def get_global_env_vars(self) -> str:
        vars: list[str] = ["export SLURM_JOB_MASTER_NODE=$(scontrol show hostname $SLURM_JOB_NODELIST | head -n 1)"]
        tr = self.test_scenario.test_runs[0]
        cmd_gen = cast(SlurmCommandGenStrategy, self.get_cmd_gen_strategy(self.system, tr))
        for key, value in cmd_gen.final_env_vars.items():
            vars.append(f"export {key}={value}")
        return "\n".join(vars)

    def gen_sbatch_content(self) -> str:
        if self._plan is None:
            first = self.test_scenario.test_runs[0]
            strategy = self.get_cmd_gen_strategy(self.system, first)
            if isinstance(strategy, SlurmCommandGenStrategy):
                self._plan = strategy.prepare_single_sbatch(self.all_trs, self.scenario_root)
        if self._plan:
            # sbatch gives environment options precedence over script directives.
            overrides = sorted(key for key in os.environ if key.startswith("SBATCH_"))
            if overrides:
                raise ValueError(f"Unset Slurm submission overrides before using a prepared plan: {overrides}")
            return "\n".join(["#!/bin/bash", *self.get_sbatch_directives(), "", self._plan.command, ""])
        content: list[str] = ["#!/bin/bash", *self.get_sbatch_directives(), ""]
        content.extend(self.aux_commands())
        content.append("")

        content.append(self.get_global_env_vars())
        content.append("")

        tr = self.test_scenario.test_runs[0]
        if tr.pre_test:
            content.append(self.add_pre_tests(tr.pre_test, tr))

        for tr in self.all_trs:
            self.on_job_submit(tr)
            content.append(self.get_single_tr_block(tr))
            content.append("")

        return "\n".join(content)

    def add_pre_tests(self, pre_tc: TestScenario, base_tr: TestRun) -> str:
        content = []
        cmd_gen = cast(SlurmCommandGenStrategy, self.get_cmd_gen_strategy(self.system, base_tr))
        content.append(cmd_gen.gen_pre_test(pre_tc, self.scenario_root))
        content.append("if [ $PRE_TEST_SUCCESS -ne 1 ]; then")
        content.append("    exit 1")
        content.append("fi")
        content.append("")
        return "\n".join(content)

    @property
    def all_trs(self) -> Generator[TestRun, None, None]:
        if self._plan:
            yield from self._plan.runs
            return
        for tr in self.test_scenario.test_runs:
            if tr.is_dse_job:
                for _tr in self.unroll_dse(tr):
                    yield _tr
            else:
                tr.output_path = self.get_job_output_path(tr)
                yield tr

    def _warn_if_telemetry_enabled(self) -> None:
        sources = [tr.telemetry for tr in self.test_scenario.test_runs]
        enabled = sorted({name for tables in sources for name, config in tables.items() if config.enable})
        if enabled:
            logging.warning(
                f"Skipping telemetry ({', '.join(enabled)}) in single-sbatch mode. Run one job per case to collect it."
            )

    def shutdown(self) -> None:
        try:
            super().shutdown()
        except Exception as exc:
            if self._plan is None:
                raise
            # A failed cancellation does not release the allocation. Continue polling.
            self._cancel_error = exc

    def _wait_for_allocation(self, job: SlurmJob) -> None:
        tr = job.test_run
        self.testrun_to_job_map[tr] = job
        if self.shutting_down:
            self.shutdown()
        while self.jobs:
            try:
                finished = list(self.poll_jobs())
            except (RuntimeError, OSError) as exc:
                # poll_jobs also asks whether the job has started. A failed
                # accounting query is not evidence that the allocation ended.
                logging.warning("Cannot confirm Slurm allocation %s, retrying: %s", job.id, exc)
                time.sleep(max(self.system.monitor_interval, 1))
                continue
            for _, result in finished:
                if self._cancel_error:
                    raise JobFailureError(tr.name, str(self._cancel_error)) from self._cancel_error
                if not result.is_successful or self.shutting_down:
                    raise JobFailureError(tr.name, result.error_message or "Allocation cancelled")
            if self.jobs:
                time.sleep(self.system.monitor_interval)

    def run(self):
        if self.shutting_down:
            return

        self._warn_if_telemetry_enabled()
        self.scenario_root.mkdir(parents=True, exist_ok=True)
        tr = self.test_scenario.test_runs[0]
        job = self._submit_test(tr)
        self.jobs.append(job)
        self.update_run_output(job)

        if self._plan:
            self._wait_for_allocation(job)
            self.handle_dse()
            return

        if self.shutting_down:
            self.system.kill(job)

        is_completed = False
        try:
            while not is_completed:
                if self.shutting_down:
                    break
                is_completed = True if self.mode == "dry-run" else self.system.is_job_completed(job)
                time.sleep(self.system.monitor_interval)
        finally:
            self.jobs.remove(job)

        self.on_job_completion(job)
        # A non-None result triggers final per-run inspection; each workload determines its own success.
        self.update_run_output(job, JobStatusResult(is_successful=is_completed))
        self.handle_dse()

    def handle_dse(self):
        registry = Registry()
        for tr in self.test_scenario.test_runs:
            if not tr.is_dse_job:
                continue

            agent_class = registry.get_agent(tr.test.agent)
            agent_config_data = tr.test.agent_config or {}
            agent_config = agent_class.get_config_class()(**agent_config_data)
            gym = CloudAIGymEnv(
                tr,
                self,
                rewards=agent_config.rewards,
                max_consecutive_rejected_proposals=agent_config.max_consecutive_rejected_proposals,
            )

            try:
                combinations = tr.all_combinations
                for next_tr in self._plan.runs if self._plan else self.unroll_dse(tr):
                    if next_tr.name != tr.name:
                        continue
                    idx = next_tr.step
                    combination = combinations[idx - 1]
                    sampled_env_params = gym.params.sample(idx) if gym.params is not None else {}
                    gym.test_run = next_tr
                    observation = gym.get_observation()
                    reward = gym.compute_reward(observation)
                    gym.trajectory.append(
                        step=idx,
                        action=combination,
                        reward=reward,
                        observation=observation,
                        env_params=sampled_env_params,
                    )
            finally:
                gym.update_output()

    def completed_test_runs(self, job: BaseJob) -> list[TestRun]:
        return list(self.all_trs)

    def get_job_status(self, job: BaseJob) -> JobStatusResult:
        if self._plan is None:
            return super().get_job_status(job)
        metadata = cast(SlurmJob, job).metadata
        if metadata is None:
            return JobStatusResult(False, f"Missing Slurm accounting for allocation {job.id}")
        if metadata.state != "COMPLETED" or metadata.exit_code not in {"0", "0:0"}:
            return JobStatusResult(False, f"Allocation {job.id} ended in {metadata.state} ({metadata.exit_code})")
        for tr in self.all_trs:
            result, _, _ = self._plan.result(tr, str(job.id))
            if not result.is_successful:
                return result
        return JobStatusResult(True)

    def _planned_run(self, plan: SingleSbatchPlan, job: SlurmJob, tr: TestRun) -> cloudai.models.output.Run | None:
        outcome, start, finish = plan.result(tr, str(job.id))
        run = super().get_run_output(job, tr, outcome)
        if run is not None:
            run.start, run.finish = start, finish
            run.duration = cloudai.output.elapsed_seconds(start, finish)
            if self.shutting_down and not outcome.is_successful:
                run.status = "cancelled"
        return run

    def get_run_output(
        self, job: BaseJob, tr: TestRun, result: JobStatusResult | None = None
    ) -> cloudai.models.output.Run | None:
        run_job = copy.copy(cast(SlurmJob, job))
        allocation_metadata = run_job.metadata
        run_job.metadata = None
        if self._plan and result is not None:
            return self._planned_run(self._plan, run_job, tr)
        output_arg = f"--output={tr.output_path.absolute()}/stdout.txt"
        steps = (
            [step for step in allocation_metadata.job_steps if output_arg in step.submit_line.split()]
            if allocation_metadata is not None
            else []
        )
        if result is not None:
            if not steps and not (tr.output_path / "stdout.txt").exists():
                result = None
            else:
                try:
                    result = tr.test.was_run_successful(tr)
                except Exception as exc:
                    logging.warning("Cannot determine output status for %s: %s", tr.output_path, exc)
                    return None
        run = super().get_run_output(run_job, tr, result)
        if run is None:
            return None
        if run.status == "failed" and any(step.state.startswith("CANCELLED") for step in steps):
            run.status = "cancelled"
        starts = [self._output_timestamp(step.start_time) for step in steps]
        finishes = [self._output_timestamp(step.end_time) for step in steps]
        if starts and all(start is not None for start in starts):
            run.start = min(start for start in starts if start is not None)
        if finishes and all(finish is not None for finish in finishes):
            run.finish = max(finish for finish in finishes if finish is not None)
        run.duration = cloudai.output.elapsed_seconds(run.start, run.finish)
        if run.duration is None and len(steps) == 1:
            run.duration = steps[0].elapsed_time_sec
        return run

    def _submit_test(self, tr: TestRun) -> SlurmJob:
        with open(self.scenario_root / "cloudai_sbatch_script.sh", "w") as f:
            f.write(self.gen_sbatch_content())

        job_id = 0
        if self.shutting_down:
            raise JobFailureError(tr.name, "Cancelled before submission")
        if self.mode == "run":
            script_path = self.scenario_root / "cloudai_sbatch_script.sh"
            job_id = self.system.submit_sbatch(script_path, tr.name)
        logging.info(f"Submitted slurm job: {job_id}")
        return SlurmJob(tr, id=job_id, monitor_allocation=self._plan is not None)

    def _get_job_metadata(
        self, job: SlurmJob, steps_metadata: list[SlurmStepMetadata]
    ) -> tuple[Path, SlurmJobMetadata]:
        if self._plan:
            current = [step for step in steps_metadata if step.state != "RESIZING"]
            steps_metadata = current or steps_metadata
        return self.scenario_root / "slurm-job.toml", SlurmJobMetadata(
            job_id=int(job.id),
            name=steps_metadata[0].name,
            state=steps_metadata[0].state,
            exit_code=steps_metadata[0].exit_code,
            start_time=steps_metadata[0].start_time,
            end_time=steps_metadata[0].end_time,
            elapsed_time_sec=steps_metadata[0].elapsed_time_sec,
            job_steps=steps_metadata[1:],
            srun_cmd="n/a for single sbatch run",
            test_cmd="n/a for single sbatch run",
            is_single_sbatch=True,
            job_root=self.scenario_root.absolute(),
            nodes=job.nodes,
        )
