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

from copy import deepcopy
from pathlib import Path
from typing import cast
from unittest.mock import call, patch

import pytest
from pydantic import ConfigDict

from cloudai.core import (
    BaseJob,
    BaseRunner,
    JobStatusResult,
    System,
    TestDefinition,
    TestDependency,
    TestRun,
    TestScenario,
)
from cloudai.models.output import Experiment
from cloudai.models.workload import CmdArgs
from cloudai.systems.slurm import SlurmSystem


class MyRunner(BaseRunner):
    def __init__(self, mode: str, system: System, test_scenario: TestScenario, output_path: Path):
        super().__init__(mode, system, test_scenario, output_path)
        self.runner_job_status_result = JobStatusResult(is_successful=True)
        self.submitted_trs: list[TestRun] = []
        self.killed_by_dependency: list[BaseJob] = []

    def get_runner_job_status(self, job: BaseJob) -> JobStatusResult:
        return self.runner_job_status_result

    def _submit_test(self, tr: TestRun) -> BaseJob:
        self.submitted_trs.append(tr)
        return BaseJob(tr, 0)

    def delayed_submit_test(self, tr: TestRun, delay: int = 0):
        super().delayed_submit_test(tr, 0)

    def delayed_kill_job(self, job: BaseJob, delay: int = 0):
        self.killed_by_dependency.append(job)


class MyWorkload(TestDefinition):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    workload_status_result: JobStatusResult = JobStatusResult(is_successful=True)

    def was_run_successful(self, tr: TestRun) -> JobStatusResult:
        return self.workload_status_result


@pytest.fixture
def test_scenario(slurm_system: SlurmSystem) -> TestScenario:
    test = MyWorkload(name="n", description="d", test_template_name="wrk", cmd_args=CmdArgs())
    test_scenario = TestScenario(
        name="Test Scenario",
        test_runs=[TestRun("tr-name", test, 1, [], output_path=slurm_system.output_path / "tr-name")],
    )
    return test_scenario


@pytest.fixture
def runner(slurm_system: SlurmSystem, test_scenario: TestScenario) -> MyRunner:
    return MyRunner(
        mode="dry-run", system=slurm_system, test_scenario=test_scenario, output_path=slurm_system.output_path
    )


@pytest.mark.parametrize("mode", ["run", "dry-run"])
@pytest.mark.parametrize("error", [OSError, KeyError, ImportError])
def test_username_lookup_failure_does_not_block_initialization(
    slurm_system: SlurmSystem,
    test_scenario: TestScenario,
    tmp_path: Path,
    mode: str,
    error: type[Exception],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with patch("getpass.getuser", side_effect=error("Username unavailable")):
        runner = MyRunner(mode, slurm_system, test_scenario, tmp_path)
    runner.experiment_output.write()

    stored = Experiment.model_validate_json((tmp_path / "experiment.json").read_text())
    assert stored.user == ""
    assert stored.status == "running"
    assert stored.tests
    assert "Cannot determine the current username" in caplog.text


@pytest.mark.parametrize("polls_until_complete", [1, 2, 3])
def test_run_sleeps_only_while_jobs_remain(runner: MyRunner, polls_until_complete: int) -> None:
    runner.monitor_interval = 60
    polls = 0

    def monitor_jobs() -> None:
        nonlocal polls
        polls += 1
        if polls == polls_until_complete:
            runner.jobs.clear()

    with (
        patch.object(runner, "check_start_post_init_dependencies"),
        patch.object(runner, "monitor_jobs", side_effect=monitor_jobs),
        patch("cloudai._core.base_runner.time.sleep") as sleep,
    ):
        runner.run()

    assert polls == polls_until_complete
    assert not runner.jobs
    assert sleep.call_args_list == [call(runner.monitor_interval)] * (polls_until_complete - 1)


class TestGetJobStatus:
    def test_both_successful(self, runner: MyRunner):
        job = BaseJob(runner.test_scenario.test_runs[0], 0)
        assert runner.get_job_status(job).is_successful

    def test_runner_job_failed(self, runner: MyRunner):
        job = BaseJob(runner.test_scenario.test_runs[0], 0)
        runner.runner_job_status_result = JobStatusResult(is_successful=False, error_message="runner job failed")
        res = runner.get_job_status(job)
        assert not res.is_successful
        assert res.error_message == "runner job failed"

    def test_workload_job_failed(self, runner: MyRunner):
        tr = runner.test_scenario.test_runs[0]
        job = BaseJob(tr, 0)
        tdef = cast(MyWorkload, tr.test)
        tdef.workload_status_result = JobStatusResult(is_successful=False, error_message="workload job failed")
        res = runner.get_job_status(job)
        assert not res.is_successful
        assert res.error_message == "workload job failed"

    def test_both_failed_runner_status_reported(self, runner: MyRunner):
        tr = runner.test_scenario.test_runs[0]
        job = BaseJob(tr, 0)
        tdef = cast(MyWorkload, tr.test)
        tdef.workload_status_result = JobStatusResult(is_successful=False, error_message="workload job failed")
        runner.runner_job_status_result = JobStatusResult(is_successful=False, error_message="runner job failed")
        res = runner.get_job_status(job)
        assert res == runner.runner_job_status_result


class TestHandleDependencies:
    """
    Tests for BaseRunner.handle_dependencies method.

    Both main and dependent TestRuns use the same MyWorkload test definition to reproduce an issue when jobs
    comparison was done incorrectly.
    """

    @pytest.fixture
    def tr_main(self, runner: MyRunner) -> TestRun:
        return runner.test_scenario.test_runs[0]

    def test_no_dependencies(self, runner: MyRunner, tr_main: TestRun):
        runner.handle_dependencies(BaseJob(tr_main, 0))
        assert len(runner.submitted_trs) == 0

    def test_start_post_comp(self, runner: MyRunner, tr_main: TestRun):
        tr_dep = deepcopy(tr_main)
        tr_dep.dependencies = {"start_post_comp": TestDependency(tr_main)}
        runner.test_scenario.test_runs.append(tr_dep)

        runner.handle_dependencies(BaseJob(tr_dep, 0))  # self, should not trigger anything
        assert len(runner.submitted_trs) == 0

        runner.handle_dependencies(BaseJob(tr_main, 0))
        assert len(runner.submitted_trs) == 1
        assert runner.submitted_trs[0] == tr_dep

    def test_end_post_comp(self, runner: MyRunner, tr_main: TestRun):
        tr_dep = deepcopy(tr_main)
        tr_dep.dependencies = {"end_post_comp": TestDependency(tr_main)}
        runner.test_scenario.test_runs.append(tr_dep)

        # self not running, main completed -> nothing to kill
        runner.handle_dependencies(BaseJob(tr_main, 0))
        assert len(runner.killed_by_dependency) == 0

        # self is running, main completed -> should kill
        runner.submit_test(tr_dep)

        runner.handle_dependencies(BaseJob(tr_dep, 0))  # self, should not kill
        assert len(runner.killed_by_dependency) == 0

        runner.handle_dependencies(BaseJob(tr_main, 0))
        assert len(runner.killed_by_dependency) == 1
        assert runner.killed_by_dependency[0].test_run == tr_dep
