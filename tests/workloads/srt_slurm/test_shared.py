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

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml

from cloudai.core import JobFailureError, Runner, TestRun, TestScenario
from cloudai.handlers import execute_experiment
from cloudai.systems.slurm import SingleSbatchRunner, SlurmSystem
from cloudai.workloads.srt_slurm import SRTSlurmCommandGenStrategy, SRTSlurmReportGenerationStrategy
from cloudai.workloads.srt_slurm.results import digest
from cloudai.workloads.srt_slurm.shared import Allocation


@pytest.fixture
def runs(tmp_path, make_tdef):
    tests = []
    for name in ("previous", "current"):
        test = make_tdef(tmp_path)
        test.srtctl.git_repo.commit = "1" * 40
        test.srtctl.venv_path = tmp_path / "venv"
        test.cmd_args.execution_mode = "render"
        test.extra_env_vars["ARM"] = name
        tests.append(TestRun(name=name, test=test, num_nodes=1, nodes=[], time_limit="10m"))
    return tests


@pytest.fixture
def allocation():
    return dict(
        account=None,
        partition="main",
        ntasks_per_node=1,
        gpus_per_node=8,
        request_gpus=True,
        exclusive=True,
        segment=False,
        directives={"mem": "0"},
        time_limit="00:10:00",
    )


@pytest.fixture
def render(monkeypatch, allocation, slurm_system, runs):
    repo = slurm_system.install_path / runs[0].test.srtctl.git_repo.repo_name
    (repo / ".git").mkdir(parents=True)
    binary = runs[0].test.srtctl_path
    binary.parent.mkdir(parents=True)
    binary.touch(mode=0o755)

    def prepare(command, **kwargs):
        if command[0] == "git":
            return Mock(returncode=0, stdout="1" * 40)
        script = command[-1]
        folder = Path(script.split("--to ")[1].split(" -o ")[0])
        (folder / "config.yaml").write_text("schema: 2")
        (folder / "sbatch_script.sh").touch()
        plan = {"schema_version": 1, "processes": {"agg/0/0": {"node": "node0", "gpus": [0]}}}
        (folder / "launch_plan.yaml").write_text(yaml.safe_dump(plan))
        resources = dict(gpus_per_node=8, agg_workers=1, gpus_per_agg=1, prefill_workers=0, decode_workers=0)
        manifest = dict(
            schema_version=2,
            heterogeneous=False,
            total_nodes=1,
            frontend_node_index=0,
            client_node_index=0,
            srtctl_source=yaml.safe_load((folder / "cluster.yaml").read_text())["srtctl_root"],
            script=str(folder / "sbatch_script.sh"),
            benchmark_type="sa-bench",
            concurrencies=[1, 4],
            allocation=allocation,
            metadata={"resources": resources},
        )
        process.adjust(folder, manifest)
        (folder / "render.json").write_text(json.dumps(manifest))
        return Mock(returncode=0)

    process = Mock(side_effect=prepare)
    monkeypatch.setattr("subprocess.run", process)
    return process


def test_prepares_once_before_headers_and_reuses_concrete_steps(runs, slurm_system, render):
    tr = runs[0]
    tr.test.cmd_args.recipe_overrides = {"benchmark": {"isl": [128, 256]}}
    scenario = TestScenario(name="grid", test_runs=[tr])
    runner = SingleSbatchRunner("dry-run", slurm_system, scenario, slurm_system.output_path)
    script = runner.gen_sbatch_content()
    assert runner.gen_sbatch_content() == script
    assert "#SBATCH --time=00:26:00" in script
    assert "#SBATCH --mem=0" in script
    assert "#SBATCH --exclusive" in script
    assert "srun " not in script and "sbatch " not in script
    commands = [call.args[0][-1] for call in render.call_args_list if call.args[0][0] == "bash"]
    assert len(commands) == 2
    for idx, (run, value) in enumerate(zip(runner.all_trs, (128, 256), strict=True)):
        assert f"--set benchmark.isl={value}" in commands[idx]
        assert "render --shared-allocation" in commands[idx]
        assert run.output_path.name == str(idx + 1)
        assert "execution_mode" in (run.output_path / "test-run.toml").read_text()
        assert str(run.output_path / "srt_render" / "cluster.yaml") in commands[idx]


@pytest.mark.parametrize(
    "key,value",
    [
        ("account", "unexpected"),
        ("partition", "backup"),
        ("gpus_per_node", 4),
        ("directives", {"dependency": "afterok:1"}),
        ("directives", {"time": "00:01:00"}),
    ],
)
def test_reject_conflicts(slurm_system, allocation, key, value):
    with pytest.raises(ValueError):
        Allocation(**{**allocation, key: value}).headers(slurm_system, 1)


@pytest.mark.parametrize("limit,seconds", [("10", 600), ("10:00", 600), ("1-02", 93600), ("1-02:30", 95400)])
def test_slurm_duration_is_independent_of_cloudai_time_syntax(allocation, limit, seconds):
    assert Allocation(**{**allocation, "time_limit": limit}).time_seconds() == seconds


def test_shared_dry_run_requires_installed_checkout(runs, slurm_system):
    scenario = TestScenario(name="comparison", test_runs=runs)
    runner = SingleSbatchRunner("dry-run", slurm_system, scenario, slurm_system.output_path)
    with pytest.raises(ValueError, match="cloudai install"):
        runner.run()


def test_reject_scheduler_overrides(runs, render, slurm_system, monkeypatch):
    scenario = TestScenario(name="comparison", test_runs=runs)
    runner = SingleSbatchRunner("run", slurm_system, scenario, slurm_system.output_path)
    monkeypatch.setenv("SBATCH_PARTITION", "backup")
    with patch.object(SlurmSystem, "submit_sbatch") as submit, pytest.raises(ValueError, match="SBATCH_PARTITION"):
        runner.run()
    submit.assert_not_called()


def test_reject_mixed_modes_and_missing_single_sbatch(runs, slurm_system):
    runs[1].test.cmd_args.execution_mode = "apply"
    strategy = SRTSlurmCommandGenStrategy(slurm_system, runs[0])
    with pytest.raises(ValueError, match="--single-sbatch"):
        strategy.gen_exec_command()
    with pytest.raises(ValueError, match="every case"):
        strategy.prepare_single_sbatch(runs, slurm_system.output_path)


@pytest.mark.parametrize("failure", ["schema", "placement", "pin", "flag", "iterations", "time"])
def test_refuses_unsupported_comparison_before_submission(slurm_system, runs, render, failure):
    def adjust(folder, manifest):
        if failure == "schema":
            manifest["schema_version"] = 1
        if failure == "placement" and "current" in folder.parts:
            plan = folder / "launch_plan.yaml"
            plan.write_text(plan.read_text().replace("node0", "node1"))

    render.adjust.side_effect = adjust
    if failure == "pin":
        runs[0].test.srtctl.git_repo.commit = "main"
    if failure == "flag":
        runs[0].test.extra_cmd_args = {"serve-only": ""}
    if failure == "iterations":
        runs[0].iterations = 2
    if failure == "time":
        runs[0].time_limit = "5m"
    scenario = TestScenario(name="comparison", test_runs=runs)
    runner = SingleSbatchRunner("run", slurm_system, scenario, slurm_system.output_path)
    with patch.object(SlurmSystem, "submit_sbatch") as submit, pytest.raises(ValueError):
        runner.run()
    submit.assert_not_called()


def test_cancellation_error_waits_for_terminal_parent(slurm_system, runs, render):
    scenario = TestScenario(name="comparison", test_runs=runs)
    runner = SingleSbatchRunner("run", slurm_system, scenario, slurm_system.output_path)

    scancel = Mock(returncode=1)
    scancel.communicate.return_value = ("", "permission denied")
    slurm_system.cmd_shell.execute = Mock(return_value=scancel)

    def completed(job):
        assert runner.jobs == [job]
        if not runner.shutting_down:
            runner.shutdown()
            return False
        return True

    with (
        patch.object(SlurmSystem, "submit_sbatch", return_value=123),
        patch.object(SlurmSystem, "is_job_completed", side_effect=completed) as poll,
        patch.object(SlurmSystem, "is_job_running", return_value=False),
        patch.object(runner, "on_job_completion"),
        patch("time.sleep"),
        pytest.raises(JobFailureError, match="scancel failed"),
    ):
        runner.run()
    assert slurm_system.cmd_shell.execute.call_count == 2
    slurm_system.cmd_shell.execute.assert_called_with("scancel 123")
    assert poll.call_count == 2
    assert not runner.jobs
    assert (runner.scenario_root / "cancel-123").is_file()


def test_query_errors_retry_but_completion_errors_propagate(slurm_system, runs, render):
    scenario = TestScenario(name="comparison", test_runs=runs)
    runner = SingleSbatchRunner("run", slurm_system, scenario, slurm_system.output_path)
    process = Mock(returncode=0)
    process.communicate.side_effect = [RuntimeError("sacct"), UnicodeError("invalid diagnostic"), ("COMPLETED", "")]
    slurm_system.cmd_shell.execute = Mock(return_value=process)
    with (
        patch.object(SlurmSystem, "submit_sbatch", return_value=123),
        patch.object(runner, "on_job_completion", side_effect=OSError("disk full")) as complete,
        patch("time.sleep"),
        pytest.raises(OSError, match="disk full"),
    ):
        runner.run()
    assert process.communicate.call_count == 3
    complete.assert_called_once()


def _record(tr, state):
    root = tr.output_path
    path = root / "srt_render" / "inputs.json"
    inputs = json.loads(path.read_text())
    receipt = dict(
        identity=inputs["identity"],
        job_id="123",
        nodes="node0",
        inputs_sha256=digest(path),
        state=state,
        error="" if state == "completed" else "Teardown failed" if state == "failed" else "Previous failed",
    )
    if state != "not_started":
        receipt.update(
            start="2026-01-01T00:00:00+00:00", finish="2026-01-01T00:00:20+00:00", exit_code=0, steps=[], reaped=True
        )
        if state == "completed":
            (root / "srt_job_id.txt").write_text("123")
        job = root / "srt_slurm_outputs/123"
        (job / "logs").mkdir(parents=True)
        (job / "123.json").write_text(
            json.dumps({"job_id": "123", "resources": {**inputs["resources"], "cpu_check": {}}})
        )
        (job / "cleanup.json").write_text(json.dumps({"job_id": "123", "reaped": True}))
        (job / "recipe.lock.yaml").write_text("version: 2")
        rows = [{"max_concurrency": c, "output_throughput": c * 2} for c in (1, 4)]
        (job / "logs/benchmark-rollup.json").write_text(json.dumps({"runs": rows}))
    (root / "srt_execution.json").write_text(json.dumps(receipt))


@pytest.mark.parametrize("success", [True, False])
def test_one_parent_reports_each_outcome_and_propagates_failure(slurm_system, runs, render, success):
    runner = Runner(
        "run", slurm_system, TestScenario(name="comparison", test_runs=runs), runner_class=SingleSbatchRunner
    )

    def submit(script, name):
        _record(runs[0], "completed" if success else "failed")
        _record(runs[1], "completed" if success else "not_started")
        return 123

    with (
        patch("cloudai.handlers._ensure_installation"),
        patch("cloudai.handlers.generate_reports"),
        patch.object(SlurmSystem, "submit_sbatch", side_effect=submit) as sbatch,
        patch.object(SlurmSystem, "is_job_completed", return_value=True),
        patch("time.sleep"),
        patch.object(
            runner.runner,
            "on_job_completion",
            side_effect=lambda job: setattr(job, "metadata", Mock(state="COMPLETED", exit_code="0:0")),
        ),
    ):
        assert execute_experiment(runner, []) is success
    sbatch.assert_called_once()
    assert not runner.runner.jobs
    data = json.loads((runner.runner.scenario_root / "experiment.json").read_text())
    status = "completed" if success else "failed"
    assert data["status"] == status
    first, second = [test["runs"][0] for test in data["tests"]]
    assert first["status"] == second["status"] == status
    assert first["jobid"] == second["jobid"] == "123"
    assert first["duration"] == 20
    if not success:
        assert second.get("start") is None and second["error_message"] == "Previous failed"
    report = SRTSlurmReportGenerationStrategy(slurm_system, runs[0])
    assert len(report.results()) == (2 if success else 0)
    if success:
        report.generate_report()
        assert len((runs[0].output_path / "srt_slurm_results.csv").read_text().splitlines()) == 3
        path = runs[0].output_path / "srt_execution.json"
        saved = json.loads(path.read_text())
        for invalid in ({"steps": ["123.1"]}, {"job_id": "456"}, {"inputs_sha256": "stale"}, {"exit_code": 1}):
            path.write_text(json.dumps(saved | invalid))
            assert not report.results()
        path.write_text("{")
        assert not report.results()
        path.write_text(json.dumps(saved))
        rollup = runs[0].output_path / "srt_slurm_outputs/123/logs/benchmark-rollup.json"
        rollup.write_text(json.dumps({"runs": [{"max_concurrency": 1, "output_throughput": 2}]}))
        assert not report.results()
