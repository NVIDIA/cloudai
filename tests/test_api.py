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
import datetime
import pathlib
import signal
import tarfile

import pytest
import toml

import cloudai.api
import cloudai.core
import cloudai.models.output
from cloudai.systems.standalone import StandaloneSystem
from cloudai.systems.standalone.standalone_job import StandaloneJob
from cloudai.systems.standalone.standalone_runner import StandaloneRunner
from cloudai.workloads.sleep import SleepTestDefinition


@pytest.fixture
def system_config(standalone_system: StandaloneSystem, tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "system.toml"
    path.write_text(
        toml.dumps(
            {
                "name": standalone_system.name,
                "scheduler": "standalone",
                "install_path": str(standalone_system.install_path),
                "output_path": str(standalone_system.output_path),
                "monitor_interval": 0,
            }
        )
    )
    return path


@pytest.fixture
def scenario_config(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "scenario.toml"
    path.write_text(
        toml.dumps(
            {
                "name": "api-test",
                "Tests": [
                    {
                        "id": "sleep",
                        "name": "sleep",
                        "description": "API smoke test",
                        "test_template_name": "Sleep",
                        "cmd_args": {"seconds": 0},
                    }
                ],
            }
        )
    )
    return path


@pytest.fixture
def mock_standalone_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(StandaloneSystem, "is_job_completed", lambda *_: True)
    monkeypatch.setattr(StandaloneSystem, "is_job_running", lambda *_: False)
    monkeypatch.setattr(
        StandaloneRunner,
        "_submit_test",
        lambda self, tr: StandaloneJob(tr, id=123, start=datetime.datetime.now(datetime.timezone.utc)),
    )
    monkeypatch.setattr(
        SleepTestDefinition,
        "was_run_successful",
        lambda *_: cloudai.core.JobStatusResult(True, "test outcome"),
    )


@pytest.fixture
def saved_experiment(
    standalone_system: StandaloneSystem,
) -> tuple[cloudai.models.output.Experiment, pathlib.Path]:
    experiment_path = standalone_system.output_path / "experiment-1"
    experiment_path.mkdir(parents=True)
    experiment = cloudai.models.output.Experiment(
        id=experiment_path.name,
        name="experiment",
        system_name=standalone_system.name,
        status="completed",
        path=str(experiment_path),
    )
    (experiment_path / "experiment.json").write_text(experiment.model_dump_json())
    return experiment, experiment_path


@pytest.mark.parametrize("referenced_tests", [False, True])
def test_validate_scenario(
    system_config: pathlib.Path,
    scenario_config: pathlib.Path,
    standalone_system: StandaloneSystem,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    referenced_tests: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(StandaloneSystem, "update", lambda *_: pytest.fail("Validation must not prepare execution"))
    tests_dir, hook_dir = None, None
    if referenced_tests:
        tests_dir, hook_dir = pathlib.Path("tests"), pathlib.Path("hooks")
        tests_dir.mkdir()
        hook_dir.mkdir()
        scenario_data = toml.loads(scenario_config.read_text())
        test_data = scenario_data["Tests"][0]
        test_data.pop("id")
        (tests_dir / "sleep.toml").write_text(toml.dumps(test_data))
        (hook_dir / "prepare.toml").write_text(
            toml.dumps({"name": "prepare", "Tests": [{"id": "prepare", **test_data}]})
        )
        scenario_data.update(pre_test="prepare", Tests=[{"id": "sleep", "test_name": "sleep"}])
        scenario_config.write_text(toml.dumps(scenario_data))

    cloudai.api.validate_scenario(
        pathlib.Path(scenario_config.name), pathlib.Path(system_config.name), tests_dir=tests_dir, hook_dir=hook_dir
    )

    assert not standalone_system.output_path.exists()
    assert not standalone_system.install_path.exists()


@pytest.mark.parametrize(
    ("mode", "cancel_on_start", "expected_status", "expected_runs"),
    [
        ("run", False, "completed", 1),
        ("run", False, "failed", 1),
        ("dry-run", False, "completed", 0),
        ("run", True, "cancelled", 0),
    ],
)
@pytest.mark.parametrize("experiment_id", [None, "today", "_today-2026", "сегодня_运行-\uff12\uff10\uff12\uff16"])
@pytest.mark.usefixtures("mock_standalone_execution")
def test_run_experiment(
    mode: str,
    experiment_id: str | None,
    cancel_on_start: bool,
    expected_status: str,
    expected_runs: int,
    system_config: pathlib.Path,
    scenario_config: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signal_handler = signal.getsignal(signal.SIGINT)
    if expected_status == "failed":
        monkeypatch.setattr(
            SleepTestDefinition, "was_run_successful", lambda *_: cloudai.core.JobStatusResult(False, "test failed")
        )
    started_experiments: list[cloudai.models.output.Experiment] = []
    started_outputs: list[cloudai.models.output.Experiment] = []

    def on_start(
        started: cloudai.models.output.Experiment,
        cancel: collections.abc.Callable[[], None],
    ) -> None:
        started_experiments.append(started)
        started_outputs.append(cloudai.api.get_experiment(started.id, system_config))
        if cancel_on_start:
            cancel()

    experiment = cloudai.api.run_experiment(
        scenario_config,
        system_config,
        mode=mode,
        experiment_id=experiment_id,
        on_start=on_start,
    )

    assert len(started_experiments) == 1
    assert started_experiments[0].status == "running"
    assert started_experiments[0].id == experiment.id
    assert started_outputs[0].status == "running"
    assert started_outputs[0].id == experiment.id
    assert started_outputs[0].tests[0].runs == []
    assert experiment.status == expected_status
    assert len(experiment.tests[0].runs) == expected_runs
    assert experiment.id == pathlib.Path(experiment.path).name
    if experiment_id is not None:
        assert experiment.id == experiment_id
    else:
        assert experiment.id.startswith("api-test_")
    assert signal.getsignal(signal.SIGINT) == signal_handler

    if expected_status == "failed":
        results_root = pathlib.Path(experiment.path)
        local = cloudai.models.output.Experiment.model_validate_json((results_root / "experiment.json").read_text())
        with tarfile.open(f"{results_root}.tgz", "r:gz") as tar:
            archived_file = tar.extractfile(f"{results_root.name}/experiment.json")
            assert archived_file is not None
            archived = cloudai.models.output.Experiment.model_validate_json(archived_file.read())
        assert archived == local == experiment
        assert archived.finish is not None


def test_run_experiment_rejects_single_sbatch_for_standalone(
    system_config: pathlib.Path,
    scenario_config: pathlib.Path,
) -> None:
    with pytest.raises(ValueError, match="Single sbatch is only supported for Slurm systems"):
        cloudai.api.run_experiment(scenario_config, system_config, single_sbatch=True)


@pytest.mark.parametrize("api_function", [cloudai.api.run_experiment, cloudai.api.validate_scenario])
def test_api_rejects_invalid_scenario(
    system_config: pathlib.Path,
    scenario_config: pathlib.Path,
    api_function: collections.abc.Callable,
) -> None:
    scenario_config.write_text('name = "invalid"\n')

    with pytest.raises(cloudai.core.TestScenarioParsingError) as exc_info:
        api_function(scenario_config, system_config)

    assert str(exc_info.value) == (
        f"Failed to parse Test Scenario definition: {scenario_config.resolve()}\n\tField 'Tests': Field required"
    )


def test_validate_scenario_rejects_invalid_system(system_config: pathlib.Path, scenario_config: pathlib.Path) -> None:
    system_config.write_text('name = "invalid"\n')

    with pytest.raises(cloudai.core.SystemConfigParsingError):
        cloudai.api.validate_scenario(scenario_config, system_config)


def test_list_experiments(system_config: pathlib.Path, standalone_system: StandaloneSystem) -> None:
    assert cloudai.api.list_experiments(system_config) == []
    experiment_paths = [standalone_system.output_path / name for name in ("experiment-1", "experiment-2")]
    for path in experiment_paths:
        path.mkdir(parents=True)
        (path / "experiment.json").write_text("not parsed")
    (standalone_system.output_path / "ignored").mkdir()

    assert cloudai.api.list_experiments(system_config) == [(path.name, path.resolve()) for path in experiment_paths]


@pytest.mark.parametrize("reference", ["id", "path"])
def test_get_experiment(
    reference: str,
    system_config: pathlib.Path,
    saved_experiment: tuple[cloudai.models.output.Experiment, pathlib.Path],
) -> None:
    experiment, experiment_path = saved_experiment
    exp_id = experiment.id if reference == "id" else experiment_path

    assert cloudai.api.get_experiment(exp_id, system_config) == experiment


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("json-path", "Invalid experiment ID"),
        ("missing", "Invalid experiment ID"),
        ("traversal", "Invalid experiment ID"),
        ("malformed", "Cannot read experiment"),
    ],
)
def test_get_experiment_rejects_invalid_input(
    reference: str,
    message: str,
    system_config: pathlib.Path,
    saved_experiment: tuple[cloudai.models.output.Experiment, pathlib.Path],
) -> None:
    _, experiment_path = saved_experiment
    if reference == "json-path":
        exp_id: str | pathlib.Path = experiment_path / "experiment.json"
    elif reference == "missing":
        exp_id = "missing"
    elif reference == "traversal":
        exp_id = "../other"
    else:
        malformed_path = experiment_path.parent / "malformed"
        malformed_path.mkdir()
        (malformed_path / "experiment.json").write_text("not JSON")
        exp_id = malformed_path

    with pytest.raises(ValueError, match=message):
        cloudai.api.get_experiment(exp_id, system_config)


@pytest.mark.parametrize(
    "experiment_id",
    [
        "",
        ".",
        "..",
        "../other",
        "nested/id",
        "/absolute",
        "nested\\id",
        "bad\0id",
        "my run",
        "today's-run",
        'today"',
        "today\nexit 1\n#",
        "today\rexit",
        "today\t",
        "today;echo",
        "today$(id)",
        "today`id`",
        "today&",
        "today|",
        "today>file",
        "today<file",
        "today*",
        "today?",
        "today[0]",
        "today%j",
        "today.tgz",
        "-today",
        "--help",
        "-",
        "today\u2028exit",
    ],
)
def test_run_experiment_rejects_invalid_id(
    system_config: pathlib.Path, scenario_config: pathlib.Path, experiment_id: str
) -> None:
    with pytest.raises(ValueError, match="Experiment ID must"):
        cloudai.api.run_experiment(scenario_config, system_config, experiment_id=experiment_id)


@pytest.mark.usefixtures("mock_standalone_execution")
def test_run_experiment_rejects_existing_id(system_config: pathlib.Path, scenario_config: pathlib.Path) -> None:
    experiment = cloudai.api.run_experiment(scenario_config, system_config, mode="dry-run", experiment_id="today")
    experiment_file = pathlib.Path(experiment.path) / "experiment.json"
    original = experiment_file.read_bytes()

    with pytest.raises(FileExistsError):
        cloudai.api.run_experiment(scenario_config, system_config, mode="dry-run", experiment_id="today")

    assert experiment_file.read_bytes() == original
    assert cloudai.api.get_experiment("today", system_config) == experiment
    assert cloudai.api.list_experiments(system_config) == [("today", pathlib.Path(experiment.path))]
