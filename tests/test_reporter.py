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
import csv
import html
import os
import re
import shutil
import tarfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as ET
import pytest
import toml

import cloudai.configurator.trajectory as trajectory_module
import cloudai.models.output
from cloudai import TestRun, TestScenario
from cloudai.core import CommandGenStrategy, GitRepo, JobStatusResult, Registry, Reporter, System
from cloudai.handlers import generate_reports
from cloudai.models.scenario import ReportConfig, TestRunDetails
from cloudai.report_generator.dse_report import build_dse_summaries
from cloudai.report_generator.util import load_system_metadata
from cloudai.reporter import (
    DSEReporter,
    JUnitReporter,
    PerTestReporter,
    ReportItem,
    StatusReporter,
    TarballReporter,
)
from cloudai.systems.slurm.slurm_metadata import (
    MetadataCUDA,
    MetadataMPI,
    MetadataNCCL,
    MetadataNetwork,
    MetadataSlurm,
    MetadataSystem,
    SlurmJobMetadata,
    SlurmStepMetadata,
    SlurmSystemMetadata,
)
from cloudai.systems.slurm.slurm_system import SlurmSystem
from cloudai.systems.standalone.standalone_system import StandaloneSystem
from cloudai.workloads.nccl_test import NCCLCmdArgs, NCCLTestDefinition


class TestLoadTestTuns:
    def test_load_test_runs_behcnmark_sorted(self, slurm_system: SlurmSystem, benchmark_tr: TestRun) -> None:
        reporter = PerTestReporter(
            slurm_system,
            TestScenario(name="test_scenario", test_runs=[benchmark_tr]),
            slurm_system.output_path,
            ReportConfig(),
        )
        reporter.load_test_runs()

        assert len(reporter.trs) == benchmark_tr.iterations
        for i, tr in enumerate(reporter.trs):
            assert tr.name == benchmark_tr.name
            assert tr.current_iteration == i
            assert tr.step == 0
            assert tr.output_path == slurm_system.output_path / benchmark_tr.name / str(i)

    def test_load_test_runs_dse_sorted(self, slurm_system: SlurmSystem, dse_tr: TestRun) -> None:
        reporter = PerTestReporter(
            slurm_system,
            TestScenario(name="test_scenario", test_runs=[dse_tr]),
            slurm_system.output_path,
            ReportConfig(),
        )
        reporter.load_test_runs()

        assert len(reporter.trs) == dse_tr.test.agent_steps * dse_tr.iterations
        for i, tr in enumerate(reporter.trs):
            exp_iter = i // dse_tr.test.agent_steps
            exp_step = i % dse_tr.test.agent_steps
            assert tr.name == dse_tr.name
            assert tr.current_iteration == exp_iter
            assert tr.step == exp_step
            assert tr.output_path == slurm_system.output_path / dse_tr.name / str(exp_iter) / str(exp_step)


def test_create_tarball_preserves_full_name(tmp_path: Path, slurm_system: SlurmSystem) -> None:
    results_dir = tmp_path / "nemo2.0_llama3_70b_fp8_2025-04-16_14-27-45"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "dummy.txt").write_text("test content")

    reporter = TarballReporter(slurm_system, TestScenario(name="dummy", test_runs=[]), results_dir, ReportConfig())
    reporter.create_tarball(results_dir)

    tarball_path = tmp_path / "nemo2.0_llama3_70b_fp8_2025-04-16_14-27-45.tgz"
    assert tarball_path.exists()
    assert tarfile.is_tarfile(tarball_path)

    with tarfile.open(tarball_path, "r:gz") as tar:
        assert f"{results_dir.name}/dummy.txt" in tar.getnames()


@pytest.mark.parametrize("failing_step", ["taropen", "add"])  # initializing the archive, writing to it
def test_create_tarball_failure_leaves_no_tarball(
    tmp_path: Path, slurm_system: SlurmSystem, monkeypatch: pytest.MonkeyPatch, failing_step: str
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    reporter = TarballReporter(slurm_system, TestScenario(name="dummy", test_runs=[]), results_dir, ReportConfig())

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(tarfile.TarFile, failing_step, fail)
    with pytest.raises(OSError, match="disk full"):
        reporter.create_tarball(results_dir)

    assert not list(tmp_path.glob("results.tgz*"))


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses filesystem permissions")
def test_create_tarball_keeps_archive_it_cannot_open(tmp_path: Path, slurm_system: SlurmSystem) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    reporter = TarballReporter(slurm_system, TestScenario(name="dummy", test_runs=[]), results_dir, ReportConfig())
    reporter.create_tarball(results_dir)
    tarball_path = tmp_path / "results.tgz"
    archive = tarball_path.read_bytes()
    tarball_path.chmod(0o444)

    with pytest.raises(PermissionError):
        reporter.create_tarball(results_dir)

    assert tarball_path.read_bytes() == archive


def test_create_tarball_rebuild_keeps_permissions(tmp_path: Path, slurm_system: SlurmSystem) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    reporter = TarballReporter(slurm_system, TestScenario(name="dummy", test_runs=[]), results_dir, ReportConfig())
    reporter.create_tarball(results_dir)
    tarball_path = tmp_path / "results.tgz"
    tarball_path.chmod(0o600)

    reporter.create_tarball(results_dir)

    assert tarball_path.stat().st_mode & 0o777 == 0o600


def test_create_tarball_overlapping_creations_both_complete(
    tmp_path: Path, slurm_system: SlurmSystem, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "dummy.txt").write_text("dummy")
    reporter = TarballReporter(slurm_system, TestScenario(name="dummy", test_runs=[]), results_dir, ReportConfig())
    add = tarfile.TarFile.add
    calls = 0

    def add_during_another_creation(self: tarfile.TarFile, *args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            reporter.create_tarball(results_dir)
        add(self, *args, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "add", add_during_another_creation)
    reporter.create_tarball(results_dir)

    with tarfile.open(tmp_path / "results.tgz", "r:gz") as tar:
        assert "results/dummy.txt" in tar.getnames()
    assert [path.name for path in tmp_path.glob("results.tgz*")] == ["results.tgz"]


@pytest.mark.parametrize(
    "system",
    [
        SlurmSystem(name="slurm", install_path=Path.cwd(), output_path=Path.cwd(), partitions=[], default_partition=""),
        StandaloneSystem(name="standalone", install_path=Path.cwd(), output_path=Path.cwd()),
    ],
)
def test_template_file_path(system: System) -> None:
    reporter = StatusReporter(
        system, TestScenario(name="test_scenario", test_runs=[]), system.output_path, ReportConfig()
    )
    assert (reporter.template_file_path / reporter.template_file).exists()


MY_REPORT_CALLED = 0


class MyReporter(Reporter):
    def generate(self) -> None:
        global MY_REPORT_CALLED
        MY_REPORT_CALLED += 1


class TestGenerateReport:
    @pytest.fixture(autouse=True, scope="class")
    def setup(self):
        reg = Registry()
        orig_reports = copy.deepcopy(reg.scenario_reports)
        orig_configs = copy.deepcopy(reg.report_configs)
        reg.scenario_reports.clear()
        reg.report_configs.clear()

        reg.add_scenario_report("sr1", MyReporter, ReportConfig(enable=True))

        yield

        reg.scenario_reports.clear()
        reg.scenario_reports.update(orig_reports)
        reg.report_configs.clear()
        reg.report_configs.update(orig_configs)

    @pytest.fixture(autouse=True)
    def reset(self):
        global MY_REPORT_CALLED
        MY_REPORT_CALLED = 0

    def test_default_flow(self, slurm_system: SlurmSystem) -> None:
        generate_reports(slurm_system, TestScenario(name="ts", test_runs=[]), slurm_system.output_path)
        assert MY_REPORT_CALLED == 1

    def test_disabled_by_default(self, slurm_system: SlurmSystem) -> None:
        Registry().update_scenario_report("sr1", MyReporter, ReportConfig(enable=False))
        generate_reports(slurm_system, TestScenario(name="ts", test_runs=[]), slurm_system.output_path)
        assert MY_REPORT_CALLED == 0

    def test_disabled_on_system_level(self, slurm_system: SlurmSystem) -> None:
        slurm_system.reports = {"sr1": ReportConfig(enable=False)}
        generate_reports(slurm_system, TestScenario(name="ts", test_runs=[]), slurm_system.output_path)
        assert MY_REPORT_CALLED == 0


class TestGenerateReportPriority:
    @pytest.fixture(autouse=True)
    def setup(self):
        reg = Registry()
        orig_reports = copy.deepcopy(reg.scenario_reports)
        orig_configs = copy.deepcopy(reg.report_configs)
        reg.scenario_reports.clear()
        reg.report_configs.clear()

        global MY_REPORT_CALLED
        MY_REPORT_CALLED = 0

        yield

        reg.scenario_reports.clear()
        reg.scenario_reports.update(orig_reports)
        reg.report_configs.clear()
        reg.report_configs.update(orig_configs)

    def test_non_registered_report_is_ignored(self, slurm_system: SlurmSystem) -> None:
        generate_reports(slurm_system, TestScenario(name="ts", test_runs=[]), slurm_system.output_path)
        assert MY_REPORT_CALLED == 0

    def test_report_is_enabled_on_system_level(self, slurm_system: SlurmSystem) -> None:
        Registry().add_scenario_report("sr1", MyReporter, ReportConfig(enable=True))
        slurm_system.reports = {"sr1": ReportConfig(enable=True)}
        generate_reports(slurm_system, TestScenario(name="ts", test_runs=[]), slurm_system.output_path)
        assert MY_REPORT_CALLED == 1

    def test_report_is_enabled_on_scenario_level(self, slurm_system: SlurmSystem) -> None:
        Registry().add_scenario_report("sr1", MyReporter, ReportConfig(enable=True))
        slurm_system.reports = {}
        generate_reports(
            slurm_system,
            TestScenario(name="ts", test_runs=[], reports={"sr1": ReportConfig(enable=True)}),
            slurm_system.output_path,
        )
        assert MY_REPORT_CALLED == 1

    def test_report_scenario_has_highest_priority(self, slurm_system: SlurmSystem) -> None:
        Registry().add_scenario_report("sr1", MyReporter, ReportConfig(enable=True))
        slurm_system.reports = {"sr1": ReportConfig(enable=False)}
        generate_reports(
            slurm_system,
            TestScenario(name="ts", test_runs=[], reports={"sr1": ReportConfig(enable=True)}),
            slurm_system.output_path,
        )
        assert MY_REPORT_CALLED == 1


@pytest.fixture
def slurm_metadata() -> SlurmSystemMetadata:
    return SlurmSystemMetadata(
        user="user",
        system=MetadataSystem(
            os_type="os_type",
            os_version="os_version",
            linux_kernel_version="linux_kernel_version",
            gpu_arch_type="gpu_arch_type",
            cpu_model_name="cpu_model_name",
            cpu_arch_type="cpu_arch_type",
        ),
        mpi=MetadataMPI(
            mpi_type="mpi_type",
            mpi_version="mpi_version",
            hpcx_version="hpcx_version",
        ),
        cuda=MetadataCUDA(
            cuda_build_version="cuda_build_version",
            cuda_runtime_version="cuda_runtime_version",
            cuda_driver_version="cuda_driver_version",
        ),
        network=MetadataNetwork(
            nics="nics",
            switch_type="switch_type",
            network_name="network_name",
            mofed_version="mofed_version",
            libfabric_version="libfabric_version",
        ),
        nccl=MetadataNCCL(
            version="1.1.1",
            commit_sha="abcdef15",
        ),
        slurm=MetadataSlurm(
            cluster_name="cluster_name",
            node_list="node1,node2",
            num_nodes="2",
            ntasks_per_node="8",
            ntasks="16",
            job_id="123456",
        ),
    )


class TestSlurmReportItem:
    def test_no_metadata_folder(self, slurm_system: SlurmSystem) -> None:
        run_dir = slurm_system.output_path / "run_dir"
        run_dir.mkdir(parents=True, exist_ok=True)
        tr = TestRun(
            name="run_dir",
            test=NCCLTestDefinition(
                name="nccl",
                description="NCCL test",
                test_template_name="NcclTest",
                cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
            ),
            num_nodes=1,
            nodes=["node1"],
            output_path=run_dir,
        )

        [report_item] = ReportItem.from_test_runs([tr], slurm_system.output_path)
        assert report_item.nodes is None

    def test_no_metadata_files(self, slurm_system: SlurmSystem) -> None:
        run_dir = slurm_system.output_path / "run_dir"
        (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
        tr = TestRun(
            name="run_dir",
            test=NCCLTestDefinition(
                name="nccl",
                description="NCCL test",
                test_template_name="NcclTest",
                cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
            ),
            num_nodes=1,
            nodes=["node1"],
            output_path=run_dir,
        )

        [report_item] = ReportItem.from_test_runs([tr], slurm_system.output_path)
        assert report_item.nodes is None

    def test_metadata_file_in_run_dir(self, slurm_system: SlurmSystem, slurm_metadata: SlurmSystemMetadata) -> None:
        run_dir = slurm_system.output_path / "run_dir"
        (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
        with open(run_dir / "metadata" / "node-0.toml", "w") as f:
            toml.dump(slurm_metadata.model_dump(), f)
        tr = TestRun(
            name="run_dir",
            test=NCCLTestDefinition(
                name="nccl",
                description="NCCL test",
                test_template_name="NcclTest",
                cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
            ),
            num_nodes=1,
            nodes=["node1"],
            output_path=run_dir,
        )

        [report_item] = ReportItem.from_test_runs([tr], slurm_system.output_path)
        assert report_item.nodes == slurm_metadata.slurm.node_list

    def test_metadata_for_single_sbatch(self, slurm_system: SlurmSystem, slurm_metadata: SlurmSystemMetadata) -> None:
        run_dir = slurm_system.output_path / "run_dir"
        run_dir.mkdir(parents=True, exist_ok=True)
        (slurm_system.output_path / "metadata").mkdir(parents=True, exist_ok=True)
        with open(slurm_system.output_path / "metadata" / "node-0.toml", "w") as f:
            toml.dump(slurm_metadata.model_dump(), f)
        tr = TestRun(
            name="run_dir",
            test=NCCLTestDefinition(
                name="nccl",
                description="NCCL test",
                test_template_name="NcclTest",
                cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
            ),
            num_nodes=1,
            nodes=["node1"],
            output_path=run_dir,
        )

        [report_item] = ReportItem.from_test_runs([tr], slurm_system.output_path)
        assert report_item.nodes == slurm_metadata.slurm.node_list

    def test_records_passing_status(self, slurm_system: SlurmSystem, monkeypatch: pytest.MonkeyPatch) -> None:
        run_dir = slurm_system.output_path / "run_dir"
        run_dir.mkdir(parents=True, exist_ok=True)
        tr = TestRun(
            name="run_dir",
            test=NCCLTestDefinition(
                name="nccl",
                description="NCCL test",
                test_template_name="NcclTest",
                cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
            ),
            num_nodes=1,
            nodes=["node1"],
            output_path=run_dir,
        )
        monkeypatch.setattr(type(tr.test), "was_run_successful", lambda self, tr: JobStatusResult(True, ""))

        [report_item] = ReportItem.from_test_runs([tr], slurm_system.output_path)
        assert report_item.is_successful is True
        assert report_item.error_message == ""

    def test_records_failing_status_and_message(
        self, slurm_system: SlurmSystem, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir = slurm_system.output_path / "run_dir"
        run_dir.mkdir(parents=True, exist_ok=True)
        tr = TestRun(
            name="run_dir",
            test=NCCLTestDefinition(
                name="nccl",
                description="NCCL test",
                test_template_name="NcclTest",
                cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl"),
            ),
            num_nodes=1,
            nodes=["node1"],
            output_path=run_dir,
        )
        monkeypatch.setattr(
            type(tr.test), "was_run_successful", lambda self, tr: JobStatusResult(False, "command failed")
        )

        [report_item] = ReportItem.from_test_runs([tr], slurm_system.output_path)
        assert report_item.is_successful is False
        assert report_item.error_message == "command failed"


@pytest.mark.parametrize("invalid_snapshot", [False, True])
def test_scenario_report_shows_pass_fail_status(
    slurm_system: SlurmSystem,
    benchmark_tr: TestRun,
    monkeypatch: pytest.MonkeyPatch,
    invalid_snapshot: bool,
) -> None:
    """Regression test for the bug where the saved HTML report never recorded pass/fail,
    only the terminal summary did."""
    monkeypatch.setattr(
        type(benchmark_tr.test), "was_run_successful", lambda self, tr: JobStatusResult(False, "command failed")
    )

    if invalid_snapshot:
        (slurm_system.output_path / "experiment.json").write_text("invalid JSON")

    reporter = StatusReporter(
        slurm_system,
        TestScenario(name="test-scenario", test_runs=[benchmark_tr]),
        slurm_system.output_path,
        ReportConfig(),
    )
    reporter.generate()

    report_html = (slurm_system.output_path / "test-scenario.html").read_text()
    assert "FAILED" in report_html
    assert "command failed" in report_html


@pytest.mark.parametrize(
    ("saved_status", "expected_label"),
    [
        ("completed", "PASSED"),
        ("failed", "FAILED"),
        ("cancelled", "CANCELLED"),
        ("pending", "PENDING"),
        ("running", "RUNNING"),
        ("unknown", "UNKNOWN"),
    ],
)
def test_scenario_report_uses_saved_run_statuses(
    slurm_system: SlurmSystem,
    benchmark_tr: TestRun,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    saved_status: cloudai.models.output.Status,
    expected_label: str,
) -> None:
    monkeypatch.setattr(
        type(benchmark_tr.test), "was_run_successful", lambda *_: pytest.fail("Saved status must be authoritative")
    )
    # Reports can be regenerated after copying results to another directory.
    saved_root = Path("/results/original")
    experiment = cloudai.models.output.Experiment(
        id="experiment",
        name="scenario",
        system_name="system",
        status="cancelled",
        path=str(saved_root),
        tests=[
            cloudai.models.output.Test(
                id=benchmark_tr.name,
                name=benchmark_tr.name,
                path=str(saved_root / benchmark_tr.name),
                runs=[
                    cloudai.models.output.Run(
                        path=str(saved_root / benchmark_tr.name / str(iteration)),
                        jobid=str(iteration),
                        status=status,
                        error_message="workload failed <details>" if status == "failed" else "",
                    )
                    for iteration, status in enumerate(("completed", saved_status))
                ],
            )
        ],
    )
    (slurm_system.output_path / "experiment.json").write_text(experiment.model_dump_json())
    reporter = StatusReporter(
        slurm_system,
        TestScenario(name="scenario", test_runs=[benchmark_tr]),
        slurm_system.output_path,
        ReportConfig(),
    )
    with caplog.at_level("INFO"):
        reporter.generate()

    report_html = (slurm_system.output_path / "scenario.html").read_text()
    assert "PASSED" in report_html  # The completed iteration stays completed despite experiment cancellation.
    assert expected_label in report_html
    if saved_status == "failed":
        assert "workload failed &lt;details&gt;" in report_html
        assert "workload failed <details>" in caplog.text
    assert "UNKNOWN" in report_html  # An execution absent from the snapshot has no known outcome.
    assert caplog.text.count("PASSED") == 1 + int(saved_status == "completed")
    assert expected_label in caplog.text
    assert caplog.text.count("UNKNOWN") == 1 + int(saved_status == "unknown")


def test_scenario_report_escapes_error_message(
    slurm_system: SlurmSystem, benchmark_tr: TestRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Error messages are attacker/tool-controlled output and must be escaped before
    being embedded in the saved HTML report."""
    monkeypatch.setattr(
        type(benchmark_tr.test),
        "was_run_successful",
        lambda self, tr: JobStatusResult(False, "<script>alert(1)</script>"),
    )

    reporter = StatusReporter(
        slurm_system,
        TestScenario(name="test-scenario", test_runs=[benchmark_tr]),
        slurm_system.output_path,
        ReportConfig(),
    )
    reporter.generate()

    report_html = (slurm_system.output_path / "test-scenario.html").read_text()
    assert "<script>alert(1)</script>" not in report_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in report_html


def test_report_order() -> None:
    reports = Registry().ordered_scenario_reports()
    assert reports[0][0] == "per_test"
    assert reports[-4][0] == "status"
    assert reports[-3][0] == "dse"
    assert reports[-2][0] == "tarball"
    assert reports[-1][0] == "s3"


def test_junit_reporter_generates_testcases_with_status_logs_and_duration(
    slurm_system: SlurmSystem, benchmark_tr: TestRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dirs = [slurm_system.output_path / benchmark_tr.name / str(i) for i in range(benchmark_tr.iterations)]
    for i, run_dir in enumerate(run_dirs):
        (run_dir / "stdout.txt").write_text(f"stdout {i}\n")
        (run_dir / "stderr.txt").write_text(f"stderr {i}\n")
        _write_slurm_job(run_dir, i + 1)

    statuses = {
        run_dirs[0]: (True, ""),
        run_dirs[1]: (False, "benchmark failed\x01"),
        run_dirs[2]: (True, ""),
    }

    def was_run_successful(tr: TestRun):
        successful, message = statuses[tr.output_path]
        return JobStatusResult(successful, message)

    monkeypatch.setattr(type(benchmark_tr.test), "was_run_successful", lambda self, tr: was_run_successful(tr))
    reporter = JUnitReporter(
        slurm_system,
        TestScenario(name="test-scenario", test_runs=[benchmark_tr]),
        slurm_system.output_path,
        ReportConfig(),
    )
    reporter.generate()

    root = ET.parse(slurm_system.output_path / "junit.xml").getroot()
    assert root is not None
    suite = root.find("testsuite")
    assert root.attrib == {
        "name": "test-scenario",
        "tests": "3",
        "failures": "1",
        "errors": "0",
        "skipped": "0",
        "time": "6.000",
    }
    assert suite is not None
    cases = suite.findall("testcase")
    assert [case.attrib for case in cases] == [
        {"name": "benchmark", "classname": "test-scenario", "time": "1.000"},
        {"name": "benchmark iter=1", "classname": "test-scenario", "time": "2.000"},
        {"name": "benchmark iter=2", "classname": "test-scenario", "time": "3.000"},
    ]
    assert cases[0].findtext("system-out") == "stdout 0\n"
    failure = cases[1].find("failure")
    assert failure is not None
    assert failure.attrib["message"] == "benchmark failed"
    assert cases[1].findtext("system-err") == "stderr 1\n"


def _write_slurm_job(step_dir: Path, elapsed_time_sec: int) -> None:
    metadata = SlurmJobMetadata(
        job_id=12345,
        name=step_dir.name,
        state="COMPLETED",
        start_time="2026-03-24T12:00:00",
        end_time="2026-03-24T12:05:00",
        elapsed_time_sec=elapsed_time_sec,
        exit_code="0:0",
        srun_cmd="srun echo test",
        test_cmd="echo test",
        is_single_sbatch=False,
        job_root=step_dir,
        job_steps=[
            SlurmStepMetadata(
                job_id=12345,
                step_id="0",
                name=step_dir.name,
                state="COMPLETED",
                start_time="2026-03-24T12:00:00",
                end_time="2026-03-24T12:05:00",
                elapsed_time_sec=elapsed_time_sec,
                exit_code="0:0",
                submit_line="srun echo test",
            )
        ],
    )
    with (step_dir / "slurm-job.toml").open("w") as f:
        toml.dump(metadata.model_dump(mode="json"), f)


def _write_slurm_system_metadata(step_dir: Path, slurm_metadata: SlurmSystemMetadata) -> None:
    metadata_dir = step_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    with (metadata_dir / "node-0.toml").open("w") as f:
        toml.dump(slurm_metadata.model_dump(), f)


def test_load_host_only_metadata(tmp_path: Path, slurm_metadata: SlurmSystemMetadata):
    data = slurm_metadata.model_dump()
    for section in ("mpi", "cuda", "nccl"):
        del data[section]
    del data["network"]["libfabric_version"]
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    with (metadata_dir / "node-0.toml").open("w") as f:
        toml.dump(data, f)
    loaded = load_system_metadata(tmp_path, tmp_path)
    assert loaded is not None
    assert loaded.slurm == slurm_metadata.slurm
    assert loaded.system == slurm_metadata.system
    assert loaded.mpi is None


def _create_dse_iteration(
    case: TestRun,
    iteration: int,
    results_root: Path,
    slurm_metadata: SlurmSystemMetadata,
    steps: list[dict[str, Any]],
) -> None:
    iteration_dir = results_root / case.name / str(iteration)
    iteration_dir.mkdir(parents=True, exist_ok=True)

    with (iteration_dir / "trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "action", "reward", "observation"])
        for step in steps:
            step_no = step["step"]
            writer.writerow([step_no, step["action"], step["reward"], step["observation"]])

            step_dir = iteration_dir / str(step_no)
            step_dir.mkdir(parents=True, exist_ok=True)
            _write_slurm_job(step_dir, int(step["elapsed_time_sec"]))
            _write_slurm_system_metadata(step_dir, slurm_metadata)

            # NCCLTestDefinition.was_run_successful
            (step_dir / "stdout.txt").write_text("# Out of bounds values# Avg bus bandwidth")

            step_tr = case.apply_params_set(step["action"])
            step_tr.current_iteration = iteration
            step_tr.step = step_no
            step_tr.output_path = step_dir
            with (step_dir / CommandGenStrategy.TEST_RUN_DUMP_FILE_NAME).open("w") as dump_file:
                toml.dump(TestRunDetails.from_test_run(step_tr, "", "").model_dump(mode="json"), dump_file)


def test_dse_reporter_shows_node_count_search_without_exporting_a_test_definition(
    benchmark_tr: TestRun, slurm_system: SlurmSystem, slurm_metadata: SlurmSystemMetadata
) -> None:
    benchmark_tr.name = "node-count"
    benchmark_tr.num_nodes = [1, 2]
    benchmark_tr.iterations = 1
    steps = [
        {"step": n, "action": {"NUM_NODES": n}, "reward": n, "observation": [n], "elapsed_time_sec": 60} for n in (1, 2)
    ]
    root = slurm_system.output_path
    _create_dse_iteration(benchmark_tr, 0, root, slurm_metadata, steps)
    scenario = TestScenario(name="nodes", test_runs=[benchmark_tr])
    reporter = DSEReporter(slurm_system, scenario, root, ReportConfig())
    export = root / "node-count" / "0" / "node-count.toml"

    reporter.generate()
    assert "NUM_NODES" in (root / "nodes-dse-report.html").read_text()
    assert not export.exists()
    reporter.report_best_dse_config()
    assert not export.exists()


def test_best_dse_config_among_equal_rewards_is_the_earliest_step(
    slurm_system: SlurmSystem, slurm_metadata: SlurmSystemMetadata
) -> None:
    dse_case = TestRun(
        name="dse-case",
        test=NCCLTestDefinition(
            name="nccl",
            description="NCCL case",
            test_template_name="NcclTest",
            cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl", ngpus=[1, 2]),
            agent_steps=2,
        ),
        num_nodes=1,
        nodes=["node1"],
        iterations=1,
    )
    # Trials are written as they finish, so the rows are not sorted by step.
    steps = [
        {"step": 2, "action": {"ngpus": 2}, "reward": -5.0, "observation": [5], "elapsed_time_sec": 60},
        {"step": 1, "action": {"ngpus": 1}, "reward": -5.0, "observation": [5], "elapsed_time_sec": 60},
    ]
    _create_dse_iteration(
        dse_case, iteration=0, results_root=slurm_system.output_path, slurm_metadata=slurm_metadata, steps=steps
    )
    scenario = TestScenario(name="dse-ties", test_runs=[dse_case])

    DSEReporter(slurm_system, scenario, slurm_system.output_path, ReportConfig()).generate()

    best_config = toml.load(slurm_system.output_path / dse_case.name / "0" / f"{dse_case.name}.toml")
    assert best_config["cmd_args"]["ngpus"] == 1


@pytest.mark.parametrize("host_only", [False, True])
def test_dse_reporter(
    slurm_system: SlurmSystem,
    slurm_metadata: SlurmSystemMetadata,
    host_only: bool,
) -> None:
    slurm_metadata.system.gpu_arch_type = "NVIDIA H100 80GB HBM3"
    if host_only:
        slurm_metadata.mpi = slurm_metadata.cuda = slurm_metadata.nccl = None

    dse_case = TestRun(
        name="dse-case",
        test=NCCLTestDefinition(
            name="nccl",
            description="NCCL case",
            test_template_name="NcclTest",
            cmd_args=NCCLCmdArgs(docker_image_url="fake://url/nccl", ngpus=[1, 2]),
            extra_env_vars={"VAR1": ["value1", "value2"]},
            agent_steps=3,
            git_repos=[
                GitRepo(
                    url="https://github.com/NVIDIA/CloudAI.git", commit="main", installed_path=Path("/repo with spaces")
                )
            ],
        ),
        num_nodes=1,
        nodes=["node1"],
        iterations=1,
    )

    steps = [
        {
            "step": 0,
            "action": {"ngpus": 1, "extra_env_vars.VAR1": "value1"},
            "reward": -10.0,
            "observation": [10],
            "elapsed_time_sec": 60,
        },
        {
            "step": 1,
            "action": {"ngpus": 2, "extra_env_vars.VAR1": "value1"},
            "reward": -5.0,
            "observation": [5],
            "elapsed_time_sec": 120,
        },
        {
            "step": 2,
            "action": {"ngpus": 2, "extra_env_vars.VAR1": "value2"},
            "reward": -7.0,
            "observation": [7],
            "elapsed_time_sec": 180,
        },
    ]
    _create_dse_iteration(
        dse_case,
        iteration=0,
        results_root=slurm_system.output_path,
        slurm_metadata=slurm_metadata,
        steps=steps,
    )

    # Exercise the production save -> reload -> report/export lifecycle.
    for step in steps:
        step_tr = dse_case.apply_params_set(step["action"])
        step_tr.current_iteration = 0
        step_tr.step = step["step"]
        step_tr.output_path = slurm_system.output_path / dse_case.name / "0" / str(step["step"])
        strategy = Registry().get_command_gen_strategy(type(slurm_system), type(step_tr.test))
        strategy(slurm_system, step_tr).store_test_run()

    scenario = TestScenario(
        name="single-dse-scenario",
        test_runs=[dse_case],
    )
    reporter = DSEReporter(slurm_system, scenario, slurm_system.output_path, ReportConfig())
    reporter.load_test_runs()

    summaries = build_dse_summaries(
        system=slurm_system,
        results_root=slurm_system.output_path,
        loaded_test_runs=reporter.trs,
        test_cases=scenario.test_runs,
    )

    best_tr = dse_case.apply_params_set({"ngpus": 2, "extra_env_vars.VAR1": "value1"})
    best_tr.current_iteration = 0
    best_tr.step = 1
    expected = {
        "name": "dse-case-0",
        "saved_time": "2m",
        "saved_gpu_hours": "0.27",
        "saved_usd": "$0.80",
        "gpu_label": "NVIDIA H100 80GB HBM3",
        "avg_step_runtime": "2m",
        "observed_runtime": "6m",
        "efficiency_ratio": "~1.3x",
        "efficiency_steps": "3 / 4 steps",
        "best_config_path": slurm_system.output_path / dse_case.name / "0" / f"{dse_case.name}.toml",
        "show_in_report": True,
        "best_config_toml": toml.dumps(
            TestRunDetails.from_test_run(best_tr, "", "").test_definition.model_dump(mode="json")
        ),
        "parameter_rows": [
            {
                "name": "ngpus",
                "values": [
                    {"text": "1", "is_best": False},
                    {"text": "2", "is_best": True},
                ],
            },
            {
                "name": "extra_env_vars.VAR1",
                "values": [
                    {"text": "value1", "is_best": True},
                    {"text": "value2", "is_best": False},
                ],
            },
        ],
        "metric_charts": [],
        "reward_chart_data": {
            "labels": [0, 1, 2],
            "rewards": [-10.0, -5.0, -7.0],
            "observations": ["10", "5", "7"],
            "best_index": 1,
        },
    }
    assert len(summaries) == 1
    assert asdict(summaries[0]) == expected

    reporter.generate()

    assert (slurm_system.output_path / "single-dse-scenario-dse-report.html").exists()
    assert (slurm_system.output_path / dse_case.name / "0" / f"{dse_case.name}.toml").exists()

    exported = toml.load(slurm_system.output_path / dse_case.name / "0" / f"{dse_case.name}.toml")
    assert exported["git_repos"][0]["installed_path"] == "/repo with spaces"
    report = (slurm_system.output_path / "single-dse-scenario-dse-report.html").read_text()
    copied = re.search(r'<pre id="best-config-text-0">(.*?)</pre>', report, re.DOTALL)
    assert copied is not None
    assert toml.loads(html.unescape(copied.group(1)))["git_repos"][0]["installed_path"] == "/repo with spaces"

    directory = slurm_system.output_path / dse_case.name / "0"
    export = directory / f"{dse_case.name}.toml"
    export.unlink()
    for step in steps:
        (directory / str(step["step"]) / "slurm-job.toml").unlink()

    DSEReporter(slurm_system, scenario, slurm_system.output_path, ReportConfig()).report_best_dse_config()
    assert toml.load(export) == exported


@pytest.mark.parametrize(
    "artifact",
    [
        "absent",
        "orphan",
        "duplicate-header",
        "wide-row",
        "missing-metadata-step",
        "missing-observation",
        "duplicate-metadata-step",
        "core-metadata-overlap",
    ],
)
def test_best_config_export_uses_shared_integrity_boundary(recorded_reader_report, artifact):
    reporter, directory = recorded_reader_report
    source = directory / "trajectory.csv"
    if artifact == "absent":
        source.unlink()
    elif artifact == "orphan":
        source.unlink()
        (directory / "metadata.csv").write_text("step,execution.ticket\n0,T-0\n")
    elif artifact == "duplicate-header":
        source.write_text("step,action,reward,reward,observation\n0,{},1,2,[]\n")
    elif artifact == "wide-row":
        source.write_text("step,action,reward,observation\n0,{},1,[],extra\n")
    elif artifact == "missing-metadata-step":
        source.write_text("step,action,reward,observation\n0,{},1,[]\n1,{},2,[]\n")
        (directory / "metadata.csv").write_text("step,execution.ticket\n0,T-0\n")
    elif artifact == "missing-observation":
        source.write_text("step,action,reward\n0,{},1\n")
    elif artifact == "duplicate-metadata-step":
        source.write_text("step,action,reward,observation\n0,{},1,[]\n")
        (directory / "metadata.csv").write_text("step,execution.ticket\n0,T-0\n0,T-1\n")
    else:
        source.write_text("step,action,reward,observation\n0,{},1,[]\n")
        (directory / "metadata.csv").write_text("step,reward.detail\n0,forbidden\n")
    original = {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}
    if artifact == "absent":
        assert reporter.report_best_dse_config() is None
    else:
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            reporter.report_best_dse_config()
    assert {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()} == original


@pytest.mark.parametrize("name", ["reader", "nested/reader"])
def test_dse_reporter_preserves_html_when_trajectory_or_dse_configuration_is_removed(
    recorded_reader_report, name, benchmark_tr
):
    reporter: DSEReporter
    reporter, directory = recorded_reader_report
    reporter.test_scenario.name = name
    report = reporter.results_root / f"{name}-dse-report.html"
    report.parent.mkdir(exist_ok=True)
    reporter.generate()
    original = report.read_bytes()

    (directory / trajectory_module.Trajectory.file_name).unlink()
    reporter.generate()
    assert report.read_bytes() == original

    reporter.test_scenario.test_runs[:] = [benchmark_tr]
    reporter.generate()
    assert report.read_bytes() == original


@pytest.mark.parametrize("path", ["../reader", "linked/reader", "reader"])
def test_dse_reporter_protects_external_files_with_and_without_dse_cases(recorded_reader_report, path):
    reporter: DSEReporter
    reporter, directory = recorded_reader_report
    reporter.test_scenario.name = path
    root = reporter.results_root
    outside = root.parent / "reader-dse-report.html"
    outside.write_text("preserve")
    (root / "linked").symlink_to(root.parent, target_is_directory=True)
    (root / outside.name).symlink_to(outside)

    reporter.generate()
    assert outside.read_text() == "preserve"
    assert (directory / f"{reporter.test_scenario.test_runs[0].name}.toml").is_file()
    reporter.test_scenario.test_runs.clear()
    reporter.generate()
    assert outside.read_text() == "preserve"


@pytest.mark.parametrize("direct", [False, True])
def test_dse_reporter_skips_linked_best_config_in_later_iteration(recorded_reader_report, direct):
    reporter: DSEReporter
    reporter, directory = recorded_reader_report
    case = reporter.test_scenario.test_runs[0]
    case.iterations = 2
    second = shutil.copytree(directory, directory.with_name("1"), dirs_exist_ok=True)
    outside = reporter.results_root.parent / "preserve.toml"
    outside.write_text("preserve")
    (second / f"{case.name}.toml").symlink_to(outside)

    if direct:
        reporter.report_best_dse_config()
    else:
        reporter.generate()

    assert (directory / f"{case.name}.toml").is_file()
    assert outside.read_text() == "preserve"


def test_dse_reporter_exports_untimed_winner_without_a_visible_chart(recorded_reader_report):
    reporter: DSEReporter
    reporter, directory = recorded_reader_report
    case = reporter.test_scenario.test_runs[0]
    case.test.cmd_args.ngpus = [1, 2]
    for step in (0, 1):
        (directory / str(step) / "slurm-job.toml").unlink()

    reporter.generate()

    assert (directory / f"{case.name}.toml").is_file()
    assert not (reporter.results_root / f"{reporter.test_scenario.name}-dse-report.html").exists()
