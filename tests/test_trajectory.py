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

from __future__ import annotations

import ast
import builtins
import copy
import csv
import errno
import fcntl
import gc
import inspect
import io
import json
import math
import os
import pickle
import shutil
import signal
import stat
import subprocess
import sys
import threading
from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pandas as pd
import pytest

import cloudai.configurator.trajectory as trajectory_module
from cloudai.configurator import Trajectory
from cloudai.util import lazy_imports


def test_append_flattens_domains_into_dataframe_columns(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)

    row = trajectory.append(
        step=1,
        action={"model": {"layers": 8}},
        reward=0.95,
        observation={"throughput": 120.0},
        env_params={"network_speed": 100},
        logging={"gpu_power_watts": 610.0},
    )

    expected = {
        "step": 1,
        "action.model.layers": 8,
        "reward": 0.95,
        "observation.throughput": 120.0,
        "env_params.network_speed": 100,
        "logging.gpu_power_watts": 610.0,
    }
    assert row.to_dict() == expected
    assert trajectory.dataframe.to_dict(orient="records") == [expected]
    assert all(pd.api.types.is_object_dtype(dtype) for dtype in trajectory.dataframe.dtypes)

    core = pd.read_csv(trajectory.output_path)
    assert list(core.columns) == ["step", "action", "reward", "observation"]
    action = core.loc[0, "action"]
    observation = core.loc[0, "observation"]
    assert isinstance(action, str)
    assert isinstance(observation, str)
    assert literal_eval(action) == {"model": {"layers": 8}}
    assert core.loc[0, "reward"] == 0.95
    assert literal_eval(observation) == [120.0]

    metadata = pd.read_csv(trajectory.metadata_path)
    assert metadata.to_dict(orient="records") == [
        {
            "step": 1,
            "env_params.network_speed": 100,
            "logging.gpu_power_watts": 610.0,
        }
    ]


def test_dataframe_cache_tracks_rows_installed_after_an_earlier_read(tmp_path: Path) -> None:
    writer = Trajectory(iteration_dir=tmp_path)
    writer.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
    assert writer.dataframe["step"].tolist() == [1]
    entered = threading.Event()
    release = threading.Event()
    errors = []
    source = Path(inspect.getfile(Trajectory))
    parsed = ast.parse(source.read_text())
    acceptance = next(
        node for node in ast.walk(parsed) if isinstance(node, ast.FunctionDef) and node.name == "_accept_pending"
    )
    row_append = next(
        node
        for node in ast.walk(acceptance)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "_rows"
    )

    def pause(frame, event, arg):
        if frame.f_code.co_filename == str(source) and event == "line" and frame.f_lineno == row_append.lineno:
            entered.set()
            if not release.wait(5):
                raise TimeoutError("reader did not release the paused append")
        return pause

    def append():
        previous = sys.gettrace()
        try:
            sys.settrace(pause)
            writer.append(step=2, action={"x": 2}, reward=2.0, observation=[2.0])
        except Exception as error:
            errors.append(repr(error))
        finally:
            sys.settrace(previous)

    thread = threading.Thread(target=append)
    thread.start()
    try:
        assert entered.wait(5)
        earlier = writer.dataframe
        assert earlier["step"].tolist() == [1]
    finally:
        release.set()
        thread.join(8)
    assert not thread.is_alive()
    assert errors == []
    assert earlier["step"].tolist() == [1]
    assert writer.dataframe["step"].tolist() == [1, 2]
    assert [record.step for record in writer.records()] == [1, 2]
    assert [record.step for record in Trajectory.load(tmp_path).records()] == [1, 2]


@pytest.mark.parametrize("fail_newer", [False, True])
def test_dataframe_materializers_keep_their_own_complete_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_newer: bool
) -> None:
    writer = Trajectory(iteration_dir=tmp_path)
    writer.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
    entered = threading.Event()
    release = threading.Event()
    results: dict[str, pd.DataFrame] = {}
    errors = []
    failed = []
    frame_type = lazy_imports.lazy.pd.DataFrame
    original_init = inspect.getattr_static(frame_type, "__init__")

    def construct(frame, data=None, *args, **kwargs):
        steps = (
            [row["step"] for row in data]
            if isinstance(data, (list, tuple)) and data and all(isinstance(row, dict) and "step" in row for row in data)
            else None
        )
        original_init(frame, data, *args, **kwargs)
        if steps == [1] and not entered.is_set():
            entered.set()
            if not release.wait(5):
                raise TimeoutError("reader did not release the older materializer")
        elif steps == [1, 2] and fail_newer and not failed:
            failed.append(True)
            raise RuntimeError("materialization refused")

    def consume():
        try:
            results["older"] = writer.dataframe
        except Exception as error:
            errors.append(repr(error))

    with monkeypatch.context() as boundary:
        boundary.setattr(frame_type, "__init__", construct)
        thread = threading.Thread(target=consume)
        thread.start()
        try:
            assert entered.wait(5)
            writer.append(step=2, action={"x": 2}, reward=2.0, observation=[2.0])
            if fail_newer:
                with pytest.raises(RuntimeError, match="materialization refused"):
                    _ = writer.dataframe
                assert failed
            else:
                results["newer"] = writer.dataframe
                assert results["newer"]["step"].tolist() == [1, 2]
        finally:
            release.set()
            thread.join(8)
        assert not thread.is_alive()
        assert errors == []
        assert results["older"]["step"].tolist() == [1]
        if not fail_newer:
            assert results["newer"]["step"].tolist() == [1, 2]
        assert writer.dataframe["step"].tolist() == [1, 2]
        assert [record.step for record in writer.records()] == [1, 2]
        found = writer.find(action={"x": 2})
        assert found is not None and found["step"] == 2
    writer.append(step=3, action={"x": 3}, reward=3.0, observation=[3.0])
    assert writer.dataframe["step"].tolist() == [1, 2, 3]
    assert [record.step for record in Trajectory.load(tmp_path).records()] == [1, 2, 3]


def test_dataframe_and_returned_rows_are_copies(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    samples = [1, 2]
    row = trajectory.append(
        step=1,
        action={"x": 1},
        reward=1.0,
        observation={"metric": 2.0},
        logging={"samples": samples},
    )

    samples.append(3)
    row["reward"] = 99.0
    row_samples = row["logging.samples"]
    assert isinstance(row_samples, list)
    row_samples.append(4)
    dataframe = trajectory.dataframe
    dataframe.loc[0, "reward"] = 88.0
    dataframe_samples = dataframe.loc[0, "logging.samples"]
    assert isinstance(dataframe_samples, list)
    dataframe_samples.append(5)
    found = trajectory.find(action={"x": 1})
    assert found is not None
    found_samples = found["logging.samples"]
    assert isinstance(found_samples, list)
    found_samples.append(6)

    assert trajectory.dataframe.loc[0, "reward"] == 1.0
    assert trajectory.dataframe.loc[0, "logging.samples"] == [1, 2]


def test_find_matches_flattened_subset_and_preserves_exact_types(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    first = trajectory.append(
        step=1, action={"x": 1.0}, reward=1.0, observation={"metric": 1.0}, env_params={"speed": 2}
    )
    trajectory.append(step=2, action={"x": 1}, reward=2.0, observation={"metric": 2.0}, env_params={"speed": 2})

    match = trajectory.find(action={"x": 1.0}, env_params={"speed": 2})

    assert match is not None
    assert match.to_dict() == first.to_dict()
    assert trajectory.find(action={"x": True}, env_params={"speed": 2}) is None


def test_find_returns_none_for_unknown_columns(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    trajectory.append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 1.0})

    assert trajectory.find(env_params={"speed": 2}) is None


def test_find_separates_values_that_share_an_index_key(tmp_path: Path) -> None:
    """A nested mapping key of 1 and of "1" are different values and must not collide."""
    trajectory = Trajectory(iteration_dir=tmp_path)
    integer_key = trajectory.append(step=1, action=[{1: "a"}], reward=1.0, observation={"metric": 1.0})
    string_key = trajectory.append(step=2, action=[{"1": "a"}], reward=2.0, observation={"metric": 2.0})

    integer_match = trajectory.find(action=[{1: "a"}])
    string_match = trajectory.find(action=[{"1": "a"}])

    assert integer_match is not None and string_match is not None
    assert integer_match["step"] == integer_key["step"]
    assert string_match["step"] == string_key["step"]


@pytest.mark.parametrize(
    "appended, queried",
    [
        pytest.param([{1: "a"}], [{True: "a"}], id="mapping-keys-that-compare-equal"),
        pytest.param([{1}], [{1.0}], id="unhashable-members-that-compare-equal"),
    ],
)
def test_find_still_matches_values_the_index_key_could_split(tmp_path: Path, appended: Any, queried: Any) -> None:
    """A key finer than equality hides a row, and no later check can recover it."""
    trajectory = Trajectory(iteration_dir=tmp_path)
    row = trajectory.append(step=1, action=appended, reward=1.0, observation={"metric": 1.0})

    match = trajectory.find(action=queried)

    assert match is not None
    assert match["step"] == row["step"]


def test_dataframe_keeps_an_int_in_a_column_that_also_holds_floats(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    trajectory.append(step=1, action={"x": 1}, reward=1, observation={"metric": 1.0})
    trajectory.append(step=2, action={"x": 2}, reward=2.5, observation={"metric": 2.0})

    rewards = trajectory.dataframe["reward"]

    assert type(rewards.iloc[0]) is int
    assert type(rewards.iloc[1]) is float


@pytest.mark.parametrize("step", [0, True, 1.0])
def test_trajectory_rejects_invalid_steps(tmp_path: Path, step: Any) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)

    with pytest.raises(ValueError, match="positive integer"):
        trajectory.append(step=step, action={"x": 1}, reward=1.0, observation={"metric": 1.0})
    assert list(tmp_path.iterdir()) == []
    assert trajectory.records() == () and trajectory.dataframe.empty
    fresh = Trajectory(iteration_dir=tmp_path)
    fresh.append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 1.0})
    assert [record.step for record in Trajectory.load(tmp_path).records()] == [1]


def test_trajectory_rejects_non_increasing_steps(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)

    trajectory.append(step=2, action={"x": 1}, reward=1.0, observation={"metric": 1.0})
    with pytest.raises(ValueError, match="steps must increase"):
        trajectory.append(step=2, action={"x": 2}, reward=1.0, observation={"metric": 1.0})


def test_first_row_establishes_fixed_schema(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    trajectory.append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 1.0})

    with pytest.raises(ValueError, match="record fields changed"):
        trajectory.append(
            step=2,
            action={"x": 2},
            reward=2.0,
            observation={"metric": 2.0},
            logging={"power": 600.0},
        )
    paths = (trajectory.output_path, trajectory.metadata_path, tmp_path / ".trajectory.commit.json")
    committed = {path: path.read_bytes() for path in paths}
    del trajectory
    gc.collect()
    resumed = Trajectory(iteration_dir=tmp_path, mode="resume")
    with pytest.raises(ValueError, match="record fields changed"):
        resumed.append(step=2, action={"x": 2}, reward=2.0, observation={"metric": 2.0}, logging={"power": 600})
    assert {path: path.read_bytes() for path in paths} == committed
    assert len(resumed) == 1

    with pytest.raises(ValueError):
        resumed.append(step=2, action={"y": 2}, reward=2.0, observation={"metric": 2.0})
    assert {path: path.read_bytes() for path in paths} == committed
    retried_row = resumed.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
    assert retried_row["action.x"] == 1
    resumed.append(step=2, action={"x": 2}, reward=2.0, observation={"renamed": 2.0})
    assert [record["action"] for record in resumed.records()] == [{"x": 1}, {"x": 2}]
    heterogeneous = tmp_path / "heterogeneous"
    heterogeneous.mkdir()
    with (heterogeneous / "trajectory.csv").open("w", newline="") as handle:
        rows = csv.writer(handle)
        rows.writerow(["step", "action", "reward", "observation"])
        rows.writerow([1, {"x": 1}, 1, [1]])
        rows.writerow([2, {"y": 2}, 2, [2]])
    adopted = Trajectory(iteration_dir=heterogeneous, mode="adopt")
    assert [record["action"] for record in adopted.records()] == [{"x": 1}, {"y": 2}]
    del adopted
    gc.collect()
    mixed = Trajectory(iteration_dir=heterogeneous, mode="resume")
    existing = mixed.find(action={"x": 1})
    assert existing is not None and existing["step"] == 1
    mixed.append(step=3, action={"z": 3}, reward=3.0, observation=[])
    assert mixed.records()[-1]["action"] == {"z": 3}
    existing = mixed.find(action={"x": 1})
    newest = mixed.find(action={"z": 3})
    assert existing is not None and existing["step"] == 1
    assert newest is not None and newest["step"] == 3
    with pytest.raises(ValueError):
        mixed.append(step=4, action={"different": 4}, reward=4.0, observation=[])


def test_flattening_rejects_duplicate_columns(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)

    with pytest.raises(ValueError, match=r"duplicate column: action\.x"):
        trajectory.append(
            step=1,
            action={"x": 1},
            reward=1.0,
            observation={"metric": 1.0},
            **{"action.x": 2},
        )


def test_flattening_rejects_non_string_mapping_keys(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)

    with pytest.raises(TypeError, match="mapping keys must be strings"):
        trajectory.append(step=1, action={1: "x"}, reward=1.0, observation={"metric": 1.0})


@pytest.mark.parametrize("missing", ["action", "reward", "observation"])
def test_append_requires_core_values(tmp_path: Path, missing: str) -> None:
    values = {"action": {"x": 1}, "reward": 1.0, "observation": {"metric": 2.0}}
    del values[missing]

    with pytest.raises(TypeError, match=missing):
        Trajectory(iteration_dir=tmp_path).append(step=1, **values)

    assert not (tmp_path / "trajectory.csv").exists()


def test_warm_start_dataframe_is_copied_and_not_replayed(tmp_path: Path) -> None:
    samples = [1, 2]
    dataframe = pd.DataFrame(
        [
            {
                "step": 1,
                "action.x": 1,
                "reward": 1.0,
                "observation.metric": 2.0,
                "logging.samples": samples,
            }
        ],
        dtype=object,
    )
    trajectory = Trajectory(dataframe=dataframe, iteration_dir=tmp_path)
    dataframe.loc[0, "reward"] = 99.0
    samples.append(3)

    assert len(trajectory) == 1
    assert trajectory.dataframe.loc[0, "reward"] == 1.0
    assert trajectory.dataframe.loc[0, "logging.samples"] == [1, 2]
    assert not (tmp_path / "trajectory.csv").exists()
    before = trajectory.dataframe
    with pytest.raises(ValueError):
        trajectory.append(step=2, action={"y": 2}, reward=2.0, observation={"metric": 3.0}, logging={"samples": [4, 5]})
    assert trajectory.dataframe.equals(before)
    assert list(tmp_path.iterdir()) == []
    row = trajectory.append(
        step=2, action={"x": 2}, reward=2.0, observation={"metric": 3.0}, logging={"samples": [4, 5]}
    )
    assert row["step"] == 2 and len(trajectory) == 2
    assert [record.step for record in Trajectory.load(tmp_path).records()] == [2]
    cold_directory = tmp_path / "fresh"
    cold = Trajectory(iteration_dir=cold_directory)
    cold.append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 2.0})
    cold_before = cold.dataframe
    paths = (cold.output_path, cold.metadata_path, cold_directory / ".trajectory.commit.json")
    committed = {path: path.read_bytes() for path in paths}
    with pytest.raises(ValueError):
        cold.append(step=2, action={"y": 2}, reward=2.0, observation={"metric": 3.0})
    assert cold.dataframe.equals(cold_before)
    assert {path: path.read_bytes() for path in paths} == committed
    cold.append(step=2, action={"x": 2}, reward=2.0, observation={"metric": 3.0})
    assert [record.step for record in Trajectory.load(cold_directory).records()] == [1, 2]
    ordered_frame = before.copy(deep=True)
    ordered_frame.loc[0, "step"] = 2
    ordered_directory = tmp_path / "ordered"
    ordered = Trajectory(iteration_dir=ordered_directory, dataframe=ordered_frame)
    for step in [1, 2]:
        with pytest.raises(ValueError, match="must increase"):
            ordered.append(
                step=step, action={"x": 1}, reward=1.0, observation={"metric": 2.0}, logging={"samples": [1, 2]}
            )
        assert not ordered_directory.exists()
        assert ordered.dataframe.equals(ordered_frame)
        assert [record.step for record in ordered.records()] == [2]


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([{"action.x": 1}], "must contain a step column"),
        ([{"step": 0}], "positive integer"),
        ([{"step": 2}, {"step": 1}], "steps must increase"),
    ],
)
def test_warm_start_dataframe_validation(tmp_path: Path, records: list[dict[str, object]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Trajectory(iteration_dir=tmp_path, dataframe=pd.DataFrame(records))


def test_warm_start_dataframe_rejects_duplicate_columns(tmp_path: Path) -> None:
    dataframe = pd.DataFrame([[1, 2]], columns=["step", "step"])

    with pytest.raises(ValueError, match="columns must be unique"):
        Trajectory(iteration_dir=tmp_path, dataframe=dataframe)


def test_csv_initializes_a_precreated_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.csv"
    path.touch()

    Trajectory(iteration_dir=tmp_path).append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 2.0})

    assert path.read_text().splitlines() == [
        "step,action,reward,observation",
        "1,{'x': 1},1.0,[2.0]",
    ]


def test_csv_reuses_a_matching_header_without_duplication(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.csv"
    path.write_text("step,action,reward,observation\n")

    Trajectory(iteration_dir=tmp_path, mode="adopt").append(
        step=1, action={"x": 1}, reward=1.0, observation={"metric": 2.0}
    )

    assert path.read_text().splitlines() == [
        "step,action,reward,observation",
        "1,{'x': 1},1.0,[2.0]",
    ]


def test_csv_rejects_an_existing_mismatched_header(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.csv"
    path.write_text("step,reward,action,observation\n")

    with pytest.raises(ValueError, match="history already exists"):
        Trajectory(iteration_dir=tmp_path).append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 2.0})

    assert path.read_text() == "step,reward,action,observation\n"


def test_core_only_trajectory_creates_step_only_metadata(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)

    trajectory.append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 2.0})

    with trajectory.metadata_path.open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [{"step": "1"}]


def test_metadata_reuses_matching_header_without_duplication(tmp_path: Path) -> None:
    (tmp_path / "trajectory.csv").write_text("step,action,reward,observation\n")
    path = tmp_path / "metadata.csv"
    path.write_text("step,env_params.speed,logging.power\n")
    trajectory = Trajectory(iteration_dir=tmp_path, mode="adopt")

    trajectory.append(
        step=1,
        action={"x": 1},
        reward=1.0,
        observation={"metric": 2.0},
        env_params={"speed": 100},
        logging={"power": 600.0},
    )

    assert path.read_text().splitlines() == [
        "step,env_params.speed,logging.power",
        "1,100,600.0",
    ]


def test_metadata_initializes_a_precreated_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "metadata.csv"
    path.touch()
    trajectory = Trajectory(iteration_dir=tmp_path)

    trajectory.append(
        step=1,
        action={"x": 1},
        reward=1.0,
        observation={"metric": 2.0},
        env_params={"speed": 100},
    )

    assert path.read_text().splitlines() == ["step,env_params.speed", "1,100"]


def test_metadata_rejects_an_existing_mismatched_header_before_core_write(tmp_path: Path) -> None:
    metadata_path = tmp_path / "metadata.csv"
    original = "step,logging.power,env_params.speed\n"
    metadata_path.write_text(original)

    with pytest.raises(ValueError, match="history already exists"):
        Trajectory(iteration_dir=tmp_path).append(step=1, action={}, reward=1.0, observation=[])

    assert not (tmp_path / "trajectory.csv").exists()
    assert metadata_path.read_text() == original


def test_persistence_failure_does_not_append_to_memory(tmp_path: Path, recording_faults) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    recording_faults("core-write", tmp_path, 1)

    with pytest.raises(OSError, match="write failed"):
        trajectory.append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 2.0})

    assert len(trajectory) == 0


def test_trajectory_logs_lifecycle_and_lookup(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("DEBUG"):
        trajectory = Trajectory(iteration_dir=tmp_path)
        trajectory.append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 2.0})
        assert trajectory.find(action={"x": 1}) is not None
        assert trajectory.find(action={"x": 2}) is None

    assert "Initializing Trajectory: entries=0, columns=[]." in caplog.messages
    assert "Appended trajectory row for step 1 (total rows: 1)." in caplog.messages


def test_find_agrees_with_an_exhaustive_scan(tmp_path: Path) -> None:
    """The lookup index must select exactly the row a linear exact-match scan would.

    ``find`` is backed by a hash index rather than a scan, so the index key has to carry
    the same identity semantics as ``_values_match_exact`` -- exact type, then structure.
    This asserts the two agree on every recorded row rather than on a handful of cases.
    """
    import random

    from cloudai.configurator.trajectory import _values_match_exact

    trajectory = Trajectory(iteration_dir=tmp_path)
    random.seed(0)
    recorded = []
    for step in range(1, 201):
        action = {"x": random.randint(0, 9), "y": random.choice(["a", "b"])}
        env = {"regime": random.choice([0.0, 0.5])}
        trajectory.append(step=step, action=action, reward=step / 100, observation=[float(step)], env_params=env)
        recorded.append((action, env))

    frame = trajectory.dataframe

    def scan(action: dict, env: dict) -> object | None:
        criteria = {f"action.{k}": v for k, v in action.items()}
        criteria.update({f"env_params.{k}": v for k, v in env.items()})
        for _, row in frame.iterrows():
            if all(_values_match_exact(row[field], value) for field, value in criteria.items()):
                return row["step"]
        return None

    for action, env in recorded:
        found = trajectory.find(action=action, env_params=env)
        expected = scan(action, env)
        assert expected is not None
        assert found is not None
        assert found["step"] == expected


def test_find_still_misses_an_unrecorded_combination(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    trajectory.append(step=1, action={"x": 1}, reward=0.5, observation=[1.0], env_params={"regime": 0.0})

    assert trajectory.find(action={"x": 2}, env_params={"regime": 0.0}) is None
    assert trajectory.find(action={"x": 1}, env_params={"regime": 1.0}) is None


def test_find_sees_rows_appended_after_its_index_was_built(tmp_path: Path) -> None:
    """The index is built on first use, so later appends must keep it current."""
    trajectory = Trajectory(iteration_dir=tmp_path)
    trajectory.append(step=1, action={"x": 1}, reward=0.5, observation=[1.0])

    assert trajectory.find(action={"x": 1}) is not None
    assert trajectory.find(action={"x": 2}) is None

    trajectory.append(step=2, action={"x": 2}, reward=0.6, observation=[2.0])

    found = trajectory.find(action={"x": 2})
    assert found is not None
    assert found["step"] == 2


def test_find_returns_the_first_match_when_an_action_repeats(tmp_path: Path) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    for step in (1, 2, 3):
        trajectory.append(step=step, action={"x": 7}, reward=step / 10, observation=[float(step)])

    found = trajectory.find(action={"x": 7})
    assert found is not None
    assert found["step"] == 1


def test_lookup_cost_does_not_grow_with_trajectory_length(tmp_path: Path) -> None:
    """Guards the O(N^2) regression: per-call cost must not scale with rows already stored.

    Queries target the most recently appended rows. A linear scan short-circuits on the
    first match, so querying the front of the trajectory stays cheap however long it grows
    and would not detect the regression at all -- the cost only shows when the match is at
    the far end. The threshold is deliberately loose: this asserts a change in complexity
    class, not a timing budget.
    """
    import time

    trajectory = Trajectory(iteration_dir=tmp_path)
    for step in range(1, 201):
        trajectory.append(step=step, action={"x": step}, reward=0.1, observation=[1.0])

    start = time.perf_counter()
    for step in range(1, 201):
        trajectory.find(action={"x": step})
    small = time.perf_counter() - start

    for step in range(201, 1601):
        trajectory.append(step=step, action={"x": step}, reward=0.1, observation=[1.0])

    start = time.perf_counter()
    for step in range(1401, 1601):
        trajectory.find(action={"x": step})
    large = time.perf_counter() - start

    assert large < small * 3, f"lookup cost grew with length: {small:.4f}s -> {large:.4f}s over an 8x longer trajectory"


def test_load_reconstructs_complete_trials_from_the_real_writer(tmp_path: Path) -> None:
    written = Trajectory(iteration_dir=tmp_path)
    for step, ooo in enumerate((10, 11), start=1):
        written.append(
            step=step,
            action={"ooo": ooo},
            reward=step / 10,
            observation={"bus_bw": step * 10.0},
            env_params={"workload": "bisection", "msg_size": 1024, "drop_rate": 0.003, "network.port": 100},
            execution={"ticket": f"T-{step}"},
        )
    live = written.records()[0]
    assert live["env_params"] == {
        "workload": "bisection",
        "msg_size": 1024,
        "drop_rate": 0.003,
        "network": {"port": 100},
    }

    original_files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    loaded = Trajectory.load(tmp_path)
    records = loaded.records()

    assert [record.step for record in records] == [1, 2]
    assert [record["action"] for record in records] == [{"ooo": 10}, {"ooo": 11}]
    assert [record["reward"] for record in records] == [0.1, 0.2]
    assert [record["observation"] for record in records] == [[10.0], [20.0]]
    assert records[0]["env_params"] == {
        "workload": "bisection",
        "msg_size": "1024",
        "drop_rate": "0.003",
        "network": {"port": "100"},
    }
    assert records[0]["execution"] == {"ticket": "T-1"}
    assert records[0].source == written.output_path
    assert "observation.bus_bw" not in loaded.dataframe.columns

    found = loaded.find(action={"ooo": 11})
    assert found is not None
    assert found["step"] == 2

    assert loaded.dataframe["step"].tolist() == [record.step for record in loaded.records()]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_files


def test_load_preserves_source_metadata_until_an_explicit_projection(tmp_path: Path) -> None:
    written = Trajectory(iteration_dir=tmp_path)
    written.append(
        step=1,
        action={"ooo": 10},
        reward=1.0,
        observation=[100.0],
        env_params={"label": "001", "msg_size": 1024, "drop_rate": 0.003},
        source_row={"label": "001"},
    )

    loaded = Trajectory.load(tmp_path)
    projected = loaded.records()[0].get("env_params", decode_numbers=True)

    assert projected == {"label": 1, "msg_size": 1024, "drop_rate": 0.003}
    assert loaded.records()[0]["env_params"] == {"label": "001", "msg_size": "1024", "drop_rate": "0.003"}
    assert loaded.records()[0].get("env_params") == loaded.records()[0]["env_params"]
    assert loaded.records()[0].get("source_row") == {"label": "001"}
    assert loaded.records()[0]["source_row"] == {"label": "001"}


def test_loaded_views_and_records_do_not_share_mutable_state(tmp_path: Path) -> None:
    written = Trajectory(iteration_dir=tmp_path)
    written.append(step=1, action={"values": [1, 2]}, reward=1.0, observation=[2.0], execution={"ticket": "T-1"})

    loaded = Trajectory.load(tmp_path)
    record = loaded.records()[0]

    record["action"]["values"].append(3)
    record["execution"]["ticket"] = "changed"

    flat = loaded.dataframe
    values: object = flat.at[0, "action.values"]
    assert isinstance(values, list)
    values.append(3)

    serialized = loaded.dataframe
    serialized.loc[0, "reward"] = 9.0

    assert loaded.records()[0]["action"] == {"values": [1, 2]}
    assert loaded.records()[0]["execution"] == {"ticket": "T-1"}

    assert loaded.dataframe.loc[0, "action.values"] == [1, 2]
    assert loaded.dataframe.loc[0, "reward"] == 1.0


@pytest.mark.parametrize("domain", ["step", "action", "reward", "observation"])
def test_inline_auxiliary_columns_cannot_change_core_values(tmp_path: Path, domain: str) -> None:
    source = tmp_path / "trajectory.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation", f"{domain}.extra"])
        writer.writerow([1, {}, {}, {}, "auxiliary"])
    original = source.read_bytes()

    with pytest.raises(trajectory_module.TrajectoryLoadError, match="overlaps core domain") as failure:
        Trajectory.load(source)

    assert str(source) in str(failure.value)
    assert domain in str(failure.value)
    assert source.read_bytes() == original


def test_load_accepts_an_explicit_csv_with_its_sibling_metadata(tmp_path: Path) -> None:
    written = Trajectory(iteration_dir=tmp_path)
    written.append(step=1, action={"ooo": 10}, reward=1.0, observation=[100.0], env_params={"workload": "bisection"})
    csv_path = written.output_path.rename(tmp_path / "measurements.csv")

    loaded = Trajectory.load(csv_path)
    record = loaded.records()[0]

    assert record.source == csv_path
    assert record["env_params"] == {"workload": "bisection"}

    with csv_path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*rows[0], "env_params.inline_label", "info"])
        writer.writerow([*rows[1], "001", "primary-inline"])
    all_context = Trajectory.load(csv_path).records()[0]
    assert all_context["env_params"] == {"workload": "bisection", "inline_label": "001"}
    assert all_context["info"] == "primary-inline"
    original_files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    sidecar_only = Trajectory.load(csv_path, include_inline_metadata=False)
    sidecar_record = sidecar_only.records()[0]
    assert dict(sidecar_record) == dict(record)
    assert sidecar_only.dataframe.equals(loaded.dataframe)
    assert sidecar_record.source == csv_path and sidecar_record.step == record.step
    assert sidecar_record.get("reward", interpretation="typed") == 1.0
    assert sidecar_record.get("observation", interpretation="typed") == [100.0]
    assert sidecar_record.get("reward", interpretation="column") == 1.0
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_files

    csv_path.write_text("step,action,reward,observation,execution.ticket\n1,{},1,[],inline\n")
    (tmp_path / "metadata.csv").write_text("step,execution.ticket\n1,sidecar\n")
    original_files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(trajectory_module.TrajectoryLoadError, match=r"metadata\.csv"):
        Trajectory.load(csv_path, include_inline_metadata=False)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_files
    linked_directory = tmp_path / "custom-link"
    linked_directory.mkdir()
    linked = linked_directory / "trajectory.csv"
    linked.symlink_to(csv_path)
    (linked_directory / "metadata.csv").write_text("step,env_params.site\n1,adjacent\n")
    custom = Trajectory.load(linked).records()[0]
    assert custom["env_params"] == {"site": "adjacent"}
    assert custom["execution"] == {"ticket": "inline"}


@pytest.mark.parametrize("with_metadata", [False, True])
def test_load_accepts_a_header_only_history(tmp_path: Path, with_metadata: bool) -> None:
    (tmp_path / "trajectory.csv").write_text("step,action,reward,observation\n")
    if with_metadata:
        (tmp_path / "metadata.csv").write_text("step,env_params.workload\n")

    loaded = Trajectory.load(tmp_path)

    assert len(loaded) == 0
    assert loaded.records() == ()
    assert loaded.dataframe.empty


@pytest.mark.parametrize(
    ("core", "metadata", "artifact"),
    [
        (
            "step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0]\n2,{'ooo': 11},0.2,[20.0]\n",
            "step,env_params.workload\n1,bisection\n",
            "metadata.csv",
        ),
        (
            "step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0]\n",
            "step,env_params.workload\n1,bisection\n1,many2one\n",
            "metadata.csv",
        ),
        (
            "step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0]\n",
            "step,env_params.workload\n1,bisection\n2,many2one\n",
            "metadata.csv",
        ),
        (
            "step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0]\n",
            "step,env_params.workload\ninvalid,bisection\n",
            "metadata.csv",
        ),
        (
            "step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0]\n1,{'ooo': 11},0.2,[20.0]\n",
            None,
            "trajectory.csv",
        ),
        (
            "step,action,reward,observation\n2,{'ooo': 10},0.1,[10.0]\n1,{'ooo': 11},0.2,[20.0]\n",
            None,
            "trajectory.csv",
        ),
        ("step,action,reward,observation\n-1,{'ooo': 10},0.1,[10.0]\n", None, "trajectory.csv"),
        ("step,action,reward,observation\ninvalid,{'ooo': 10},0.1,[10.0]\n", None, "trajectory.csv"),
        ("step,reward,observation\n1,0.1,[10.0]\n", None, "trajectory.csv"),
        ("step,action,reward,reward,observation\n1,{'ooo': 10},0.1,0.2,[10.0]\n", None, "trajectory.csv"),
        (
            "step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0]\n",
            "step,env_params.workload,env_params.workload\n1,bisection,many2one\n",
            "metadata.csv",
        ),
        (
            "step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0]\n",
            "env_params.workload\nbisection\n",
            "metadata.csv",
        ),
        ("step,action,reward,observation\n1,{'ooo': 10},0.1\n", None, "trajectory.csv"),
        ("step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0],extra\n", None, "trajectory.csv"),
        ('step,action,reward,observation\n1,"unterminated\n', None, "trajectory.csv"),
        pytest.param(
            "step,action,reward,observation\n1,{},1,[]\n",
            "step,execution..ticket\n1,T\n",
            "metadata.csv",
            id="empty-metadata-path",
        ),
        pytest.param(
            "step,action,reward,observation\n1,{},1,[]\n",
            "step,execution.ticket,execution.ticket.detail\n1,T,D\n",
            "metadata.csv",
            id="scalar-metadata-path",
        ),
        pytest.param(
            "step,action,reward,observation\n1,{},1,[]\n",
            "step,execution.ticket.detail,execution.ticket\n1,D,T\n",
            "metadata.csv",
            id="reverse-metadata-path",
        ),
        pytest.param(
            "step,action,reward,observation,execution.ticket\n1,{},1,[],inline\n",
            "step,execution.ticket\n1,sidecar\n",
            "metadata.csv",
            id="inline-sidecar-duplicate",
        ),
        pytest.param(
            "step,action,reward,observation\n1,{1: 2},1,[]\n",
            None,
            "trajectory.csv",
            id="non-string-action-key",
        ),
        pytest.param(
            "step,action,reward,observation\n1,\"{'x': {'y': 1}, 'x.y': 2}\",1,[]\n",
            None,
            "trajectory.csv",
            id="flattened-action-collision",
        ),
    ],
)
def test_load_rejects_inconsistent_artifacts_before_returning_history(
    tmp_path: Path, core: str, metadata: str | None, artifact: str
) -> None:
    (tmp_path / "trajectory.csv").write_text(core)
    if metadata is not None:
        (tmp_path / "metadata.csv").write_text(metadata)
    original_files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(trajectory_module.TrajectoryLoadError, match=artifact) as failure:
        Trajectory.load(tmp_path)

    assert str(failure.value).startswith(f"Cannot load trajectory {tmp_path / artifact}:")
    assert "row " in str(failure.value) or "step " in str(failure.value)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_files


@pytest.mark.parametrize("artifact", ["trajectory.csv", "metadata.csv"])
def test_load_reports_unreadable_or_undecodable_artifact(tmp_path: Path, artifact: str) -> None:
    (tmp_path / "trajectory.csv").write_text("step,action,reward,observation\n1,{'ooo': 10},0.1,[10.0]\n")
    (tmp_path / artifact).write_bytes(b"\xff\xfe")

    with pytest.raises(trajectory_module.TrajectoryLoadError, match=artifact):
        Trajectory.load(tmp_path)


def test_load_reports_missing_required_artifact(tmp_path: Path) -> None:
    with pytest.raises(trajectory_module.TrajectoryLoadError, match=r"trajectory\.csv"):
        Trajectory.load(tmp_path)


def test_load_identifies_the_step_whose_metadata_is_missing(tmp_path: Path) -> None:
    written = Trajectory(iteration_dir=tmp_path)
    for step in (1, 2):
        written.append(
            step=step, action={"ooo": step}, reward=1.0, observation=[100.0], env_params={"workload": "bisection"}
        )
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "trajectory.csv").write_bytes(written.output_path.read_bytes())
    metadata = legacy / "metadata.csv"
    metadata.write_text("step,env_params.workload\n1,bisection\n")

    with pytest.raises(trajectory_module.TrajectoryLoadError) as failure:
        Trajectory.load(legacy)

    assert str(metadata) in str(failure.value)
    assert "step 2" in str(failure.value)
    assert "missing metadata row for trajectory step" in str(failure.value)


def test_load_accepts_an_extensionless_csv_path(tmp_path: Path) -> None:
    written = Trajectory(iteration_dir=tmp_path)
    written.append(step=1, action={"ooo": 10}, reward=1.0, observation=[100.0])
    source = written.output_path.rename(tmp_path / "history")

    loaded = Trajectory.load(source)
    record = loaded.records()[0]

    assert record.source == source
    assert record["action"] == {"ooo": 10}
    assert loaded.output_path == source


def test_load_rejects_a_history_without_an_observation_column(tmp_path: Path) -> None:
    path = tmp_path / "trajectory.csv"
    path.write_text("step,action,reward\n1,{'ooo': 10},0.1\n")
    original = path.read_bytes()

    with pytest.raises(trajectory_module.TrajectoryLoadError) as failure:
        Trajectory.load(tmp_path)

    assert str(failure.value) == f"Cannot load trajectory {path}: row 1, missing required columns: ['observation']"
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("cell", "expected"),
    [("", ""), ("None", None), ("[]", []), ("[truncated observation]", "[truncated observation]")],
)
def test_load_preserves_present_observation_cells(tmp_path: Path, cell: str, expected: Any) -> None:
    path = tmp_path / "trajectory.csv"
    path.write_text("step,action,reward,observation\n1,{'ooo': 10},-1.0," + cell + "\n")
    original = path.read_bytes()

    record = Trajectory.load(tmp_path).records()[0]

    assert record["observation"] == expected
    assert record.get("observation", "fallback") == expected
    assert record.get("observation", "fallback", decode_numbers=True) == expected
    assert record["reward"] == -1.0
    assert path.read_bytes() == original


def test_load_accepts_large_writer_fields_and_restores_csv_reader_state(tmp_path: Path) -> None:
    payload = "x" * 140000
    written = Trajectory(iteration_dir=tmp_path)
    written.append(step=1, action={"payload": payload}, reward=1.0, observation=[payload], logging={"payload": payload})
    original_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(4096)

        loaded = Trajectory.load(tmp_path)

        assert loaded.records()[0]["action"] == {"payload": payload}
        assert loaded.records()[0]["observation"] == [payload]
        assert loaded.records()[0]["logging"] == {"payload": payload}
        assert loaded.dataframe["step"].tolist() == [record.step for record in loaded.records()]
        assert csv.field_size_limit() == 4096

        markerless = tmp_path / "markerless"
        markerless.mkdir()
        (markerless / Trajectory.file_name).write_bytes(written.output_path.read_bytes())
        (markerless / Trajectory.metadata_file_name).write_text(f'step,logging.payload\n1,"{payload}",extra\n')

        with pytest.raises(trajectory_module.TrajectoryLoadError, match="row 2, expected 2 fields, got 3"):
            Trajectory.load(markerless)

        assert csv.field_size_limit() == 4096
    finally:
        csv.field_size_limit(original_limit)


def test_load_preserves_nested_nonfinite_numbers_from_the_real_writer(tmp_path: Path) -> None:
    values = [float("nan"), float("inf"), float("-inf")]
    written = Trajectory(iteration_dir=tmp_path)
    written.append(step=1, action={"values": values}, reward={"values": values}, observation=values)

    record = Trajectory.load(tmp_path).records()[0]

    for decoded in (record["action"]["values"], record["reward"]["values"], record["observation"]):
        assert math.isnan(decoded[0])
        assert decoded[1:] == [float("inf"), float("-inf")]


@pytest.mark.parametrize("expression", ["[unknown]", "[float('nan')]", "[nan.real]"])
def test_load_rejects_expressions_outside_the_literal_contract(tmp_path: Path, expression: str) -> None:
    with (tmp_path / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        writer.writerow([1, {}, 1.0, expression])

    with pytest.raises(trajectory_module.TrajectoryLoadError):
        Trajectory.load(tmp_path)


def test_load_preserves_metadata_cell_line_endings_from_the_writer(tmp_path: Path) -> None:
    note = "line1\r\nline2"
    written = Trajectory(iteration_dir=tmp_path)
    written.append(step=1, action={"ooo": 10}, reward=1.0, observation=[100.0], env_params={"note": note})
    original_files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    loaded = Trajectory.load(tmp_path)

    assert loaded.records()[0]["env_params"] == {"note": note}
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_files


def test_load_preserves_zero_based_legacy_history_and_metadata_identity(tmp_path: Path) -> None:
    core_path = tmp_path / "trajectory.csv"
    metadata_path = tmp_path / "metadata.csv"

    with core_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation", "legacy.extra"])
        writer.writerow([0, {"ooo": 10}, 1.0, [100.0], "legacy-0"])
        writer.writerow([1, {"ooo": 11}, 2.0, [200.0], "legacy-1"])

    with metadata_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "env_params.workload"])
        writer.writerow([0, "thin"])
        writer.writerow([1, "wide"])

    original_files = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    loaded = Trajectory.load(tmp_path)

    records = loaded.records()

    assert [(record.step, record["env_params"]) for record in records] == [
        (0, {"workload": "thin"}),
        (1, {"workload": "wide"}),
    ]
    assert records[0]["action"] == {"ooo": 10}
    for record in records:
        assert list(record).count("step") == 1
        assert len(record) == len(set(record)) == len(dict(record))
        assert list(record.items()).count(("step", record.step)) == 1
    assert [record.get("step", decode_numbers=True) for record in records] == [0, 1]
    assert loaded.dataframe["legacy.extra"].tolist() == ["legacy-0", "legacy-1"]

    found = loaded.find(action={"ooo": 10}, env_params={"workload": "thin"})
    assert found is not None
    assert found["step"] == 0

    assert loaded.dataframe["step"].tolist() == [record.step for record in loaded.records()]
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == original_files


@pytest.fixture(params=[False, True], ids=["live", "loaded"])
def readonly_record(request: pytest.FixtureRequest, tmp_path: Path):
    expected = {
        "step": 1,
        "action": {"values": ["1", "2.5", "auto"], "label": "001"},
        "reward": 0.5,
        "observation": [2.0],
        "env_params": {"message_size": "1024"},
        "execution": {"ticket": "T-1"},
        "source": {"archive": "prior"},
    }

    def create():
        trajectory = Trajectory(iteration_dir=tmp_path)
        trajectory.append(**expected)
        if request.param:
            trajectory = Trajectory.load(tmp_path)

        return trajectory.records()[0], MappingProxyType(expected)

    return create


def test_record_reads_match_a_readonly_dictionary(readonly_record, tmp_path: Path) -> None:
    record, expected = readonly_record()

    assert record.source == tmp_path / "trajectory.csv"
    assert record["source"] == {"archive": "prior"}
    assert dict(record) == {**record} == expected
    assert record == expected and expected == record
    assert list(record) == list(record.keys()) == list(expected)
    assert list(record.items()) == list(expected.items())
    assert list(record.values()) == list(expected.values())
    assert len(record) == len(expected) and bool(record) == bool(expected)
    for key in expected:
        assert key in record and record[key] == record.get(key) == expected[key]
    for missing in ("missing", "row"):
        assert missing not in record and record.get(missing) is None
        assert record.get(missing, "fallback") == "fallback"
        with pytest.raises(KeyError, match=missing):
            _ = record[missing]

    assert record.get("env_params", decode_numbers=True) == {"message_size": 1024}
    assert record.get("action", decode_numbers=True) == {"values": [1, 2.5, "auto"], "label": 1}
    assert record["env_params"] == {"message_size": "1024"}

    fallback = {"label": "001", "values": ["2"]}
    assert record.get("missing", fallback) is fallback
    assert record.get("missing", fallback, decode_numbers=True) is fallback
    assert fallback == {"label": "001", "values": ["2"]}
    assert record.get("missing", "001", decode_numbers=True) == "001"
    assert record.get("missing", decode_numbers=True) is None
    assert record.get("step", decode_numbers=True) == record.step
    assert record.get("env_params", decode_numbers=False) == record["env_params"]


def test_record_rejects_writes_and_returns_detached_nested_values(
    readonly_record,
) -> None:
    record, expected = readonly_record()
    writable: Any = record

    with pytest.raises(TypeError):
        writable["reward"] = 7.0
    with pytest.raises(TypeError):
        del writable["reward"]
    for mutator in ("clear", "pop", "popitem", "setdefault", "update"):
        assert not hasattr(record, mutator)

    for detached in (
        record["action"],
        record.get("action"),
        record.get("action", decode_numbers=True),
        dict(record.items())["action"],
        list(record.values())[1],
        dict(record)["action"],
        {**record}["action"],
    ):
        assert isinstance(detached, dict)
        detached["values"].append(3)
        assert record == expected


@pytest.mark.parametrize("source_kind", ["directory", "file"])
@pytest.mark.parametrize("artifact", ["absent", "metadata-only", "partial", "broken-metadata"])
def test_optional_history_is_empty_only_when_all_artifacts_are_absent(
    tmp_path: Path, source_kind: str, artifact: str
) -> None:
    source = tmp_path if source_kind == "directory" else tmp_path / "trajectory.csv"
    if artifact == "metadata-only":
        (tmp_path / "metadata.csv").write_text("step\n1\n")
    elif artifact == "partial":
        (tmp_path / "trajectory.csv").write_text("step,action,reward,observation\n1,")
    elif artifact == "broken-metadata":
        (tmp_path / "metadata.csv").symlink_to(tmp_path / "missing.csv")
    before = sorted(path.name for path in tmp_path.iterdir())

    if artifact == "absent":
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            Trajectory.load(source)
        loaded = Trajectory.load(source, missing_ok=True)
        assert loaded.records() == ()
        assert loaded.dataframe.empty
        with pytest.raises(RuntimeError, match="read-only"):
            loaded.append(step=1, action={}, reward=1.0, observation=[])
    else:
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            Trajectory.load(source, missing_ok=True)
    assert sorted(path.name for path in tmp_path.iterdir()) == before


def test_concurrent_large_csv_loads_restore_process_field_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, current_thread

    directories = [tmp_path / "first", tmp_path / "second"]
    for directory in directories:
        directory.mkdir()
        with (directory / Trajectory.file_name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["step", "action", "reward", "observation", "note"])
            writer.writerow([1, {"x": 1}, 10, [1.0], "x" * 200000])
    reader = csv.reader
    first_inside, second_started, second_inside, first_finished = Event(), Event(), Event(), Event()
    ambient_limit = csv.field_size_limit()
    baseline_limit = 64

    def scheduled_reader(*args, **kwargs):
        if current_thread().name.endswith("_0"):
            first_inside.set()
            assert second_started.wait(5)
            second_inside.wait(1)
        else:
            second_inside.set()
            assert first_finished.wait(5)
        return reader(*args, **kwargs)

    def load(index: int):
        if index:
            second_started.set()
        try:
            return [record.step for record in Trajectory.load(directories[index]).records()]
        finally:
            if not index:
                first_finished.set()

    try:
        csv.field_size_limit(baseline_limit)
        with monkeypatch.context() as scheduling:
            scheduling.setattr(csv, "reader", scheduled_reader)
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="trajectory-reader") as pool:
                first = pool.submit(load, 0)
                assert first_inside.wait(5)
                second = pool.submit(load, 1)
                assert first.result(timeout=10) == [1]
                assert second.result(timeout=10) == [1]
        assert csv.field_size_limit() == baseline_limit
    finally:
        csv.field_size_limit(ambient_limit)


@pytest.mark.parametrize(
    ("action", "reward", "observation"),
    [(7, {"objective": 1.0}, (1, 2)), ({"ooo": 1}, -1.0, [-1.0]), ({"ooo": 2}, 0.0, 2.0)],
)
def test_supported_legacy_core_values_do_not_require_metadata(tmp_path, action, reward, observation):
    source = tmp_path / "trajectory.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        writer.writerow([1, repr(action), repr(reward), repr(observation)])
    before = source.read_bytes()
    record = Trajectory.load(source).records()[0]
    assert record["action"] == action
    assert record["reward"] == reward
    assert record["observation"] == observation
    assert set(record) == {"step", "action", "reward", "observation"}
    assert source.read_bytes() == before
    assert not (tmp_path / "metadata.csv").exists()


@pytest.mark.parametrize(
    ("reward", "observation", "typed_reward", "typed_observation", "column_reward", "column_observation"),
    [
        ("1", "hello", 1.0, ValueError, 1, ["fallback"]),
        ("1", "'hello'", 1.0, "hello", 1, "hello"),
        ("1", "2", 1.0, 2, 1, ["fallback"]),
        ("NaN", "[nan]", float("nan"), ValueError, float("nan"), ["fallback"]),
        ("'NaN'", "[]", ValueError, [], "'NaN'", []),
        ("'3'", "[]", ValueError, [], "'3'", []),
        ("N/A", "[truncated observation]", ValueError, ValueError, float("nan"), ["fallback"]),
        ("", "2", ValueError, 2, float("nan"), ["fallback"]),
    ],
    ids=[
        "bare-label",
        "quoted-label",
        "scalar-column",
        "nonfinite-literal",
        "quoted-NaN",
        "quoted-number",
        "NA-truncated",
        "empty-reward",
    ],
)
def test_record_interpretations_preserve_cell_and_column_boundaries(
    tmp_path, reward, observation, typed_reward, typed_observation, column_reward, column_observation
):
    source = tmp_path / "trajectory.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        writer.writerow([0, "{}", reward, observation])
    record = Trajectory.load(source).records()[0]
    original_default = repr(dict(record))
    source.write_text("producer replaced this file after the snapshot")
    if typed_reward is ValueError:
        with pytest.raises(ValueError):
            record.get("reward", interpretation="typed")
    else:
        actual = record.get("reward", interpretation="typed")
        if math.isnan(typed_reward):
            assert math.isnan(actual)
        else:
            assert actual == typed_reward
    if typed_observation is ValueError:
        with pytest.raises(ValueError):
            record.get("observation", interpretation="typed")
    else:
        assert record.get("observation", interpretation="typed") == typed_observation
    actual_column = record.get("reward", interpretation="column")
    if isinstance(column_reward, float) and math.isnan(column_reward):
        assert math.isnan(actual_column)
    else:
        assert actual_column == column_reward
    assert record.get("observation", ["fallback"], interpretation="column_literal") == column_observation
    assert record.get("action", interpretation="typed") == {}
    assert repr(dict(record)) == original_default
    assert source.read_text() == "producer replaced this file after the snapshot"


def test_numeric_record_projection_is_detached_and_lookup_stable(tmp_path):
    source = tmp_path / "trajectory.csv"
    source.write_text("step,action,reward,observation\n1,{},'010',[]\n")
    (tmp_path / "metadata.csv").write_text("step,env_params.x,env_params.label\n1,nan,001\n")
    record = Trajectory.load(source).records()[0]
    first = record.get("env_params", decode_numbers=True)
    second = record.get("env_params", decode_numbers=True)
    values = {(("x", first["x"]),): 1.0}
    assert values[(("x", second["x"]),)] == 1.0
    first["x"] = "caller mutation"
    first["label"] = 999
    projected = record.get("env_params", decode_numbers=True)
    assert math.isnan(projected["x"]) and projected["label"] == 1
    assert record["env_params"] == {"x": "nan", "label": "001"}
    assert record.get("reward", decode_numbers=True) == 10
    assert record.get("reward", decode_numbers=True, interpretation="column") == "'010'"
    assert record.get("reward", decode_numbers=True) == 10
    with pytest.raises(ValueError):
        record.get("reward", decode_numbers=True, interpretation="typed")


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses filesystem permissions")
@pytest.mark.parametrize("missing_ok", [False, True])
def test_review_unsearchable_history_is_an_error(tmp_path: Path, missing_ok: bool) -> None:
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    source = blocked / "trajectory.csv"
    source.write_text("step,action,reward,observation\n1,{},1,[]\n")
    blocked.chmod(0)
    try:
        with pytest.raises(trajectory_module.TrajectoryLoadError) as failure:
            Trajectory.load(source, missing_ok=missing_ok)
        assert str(source) in str(failure.value)
        assert isinstance(failure.value.__cause__, PermissionError)
    finally:
        blocked.chmod(0o700)


@pytest.mark.parametrize("boundary", ["source-kind", "sidecar-presence"])
def test_review_filesystem_probe_errors_are_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    source = tmp_path / "trajectory.csv"
    source.write_text("step,action,reward,observation\n1,{},1,[]\n")
    denied = source if boundary == "source-kind" else tmp_path / "metadata.csv"
    operation = "is_dir" if boundary == "source-kind" else "lstat"
    original = getattr(Path, operation)

    def deny_artifact(path, *args, **kwargs):
        if path == denied:
            raise PermissionError("artifact status denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, operation, deny_artifact)
    with pytest.raises(trajectory_module.TrajectoryLoadError) as failure:
        Trajectory.load(source, missing_ok=True)
    assert str(denied) in str(failure.value)
    assert isinstance(failure.value.__cause__, PermissionError)


@pytest.mark.parametrize(("query", "step"), [({"x": 1}, 1), ({"y": 2}, 2)])
def test_review_loaded_actions_with_different_fields_remain_searchable(tmp_path: Path, query, step: int) -> None:
    source = tmp_path / "trajectory.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        for index, action in enumerate(({"x": 1}, {"y": 2}, {"x": 1.0}), start=1):
            writer.writerow([index, action, index, []])
    before = source.read_bytes()
    loaded = Trajectory.load(source)
    for _ in range(2):
        found = loaded.find(action=query)
        assert found is not None and found["step"] == step
    floating = loaded.find(action={"x": 1.0})
    assert floating is not None and floating["step"] == 3
    assert loaded.find(action={"x": True}) is None
    assert loaded.find(action={"unknown": 1}) is None
    with pytest.raises(RuntimeError, match="read-only"):
        loaded.append(step=4, action=query, reward=1, observation=[])
    assert source.read_bytes() == before


def test_review_mapping_observation_is_snapshotted_without_changing_csv(tmp_path: Path) -> None:
    values = {"rate": 10}
    trajectory = Trajectory(iteration_dir=tmp_path)
    returned = trajectory.append(step=1, action={"x": 1}, reward=1, observation=MappingProxyType(values))
    values["rate"] = 20
    assert returned["observation.rate"] == 10
    assert trajectory.dataframe.loc[0, "observation.rate"] == 10
    assert trajectory.records()[0]["observation"] == {"rate": 10}
    with trajectory.output_path.open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {"step": "1", "action": "{'x': 1}", "reward": "1", "observation": "[10]"}
        ]
    assert Trajectory.load(tmp_path).records()[0]["observation"] == [10]
    with trajectory.metadata_path.open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [{"step": "1"}]
    assert trajectory.find(action={"unknown": 1}) is None
    trajectory.append(step=2, action={"x": 2}, reward=2, observation={"rate": 20})
    assert len(trajectory) == 2
    found = trajectory.find(action={"x": 2})
    assert found is not None and found["step"] == 2


@pytest.mark.parametrize("observation_kind", ["namedtuple", "cycle"])
def test_review_successful_snapshot_copying_keeps_supported_container_shapes(
    tmp_path: Path, observation_kind: str
) -> None:
    from typing import NamedTuple

    class Observation(NamedTuple):
        rate: int

    observation: Any = Observation(10) if observation_kind == "namedtuple" else []
    if observation_kind == "cycle":
        observation.append(observation)
    trajectory = Trajectory(iteration_dir=tmp_path)
    trajectory.append(step=1, action={}, reward=1, observation=observation)
    copied = trajectory.records()[0]["observation"]
    assert type(copied) is type(observation)
    assert copied is not observation
    if observation_kind == "cycle":
        assert copied[0] is copied
    else:
        assert copied.rate == 10


def test_review_snapshot_refusal_precedes_publication_and_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recording_faults
) -> None:
    trajectory = Trajectory(iteration_dir=tmp_path)
    recording_faults("core-write", tmp_path, 1)
    with pytest.raises(OSError, match="write failed"):
        trajectory.append(step=1, action={"x": 1}, reward=1, observation=[], env_params={"label": "001"})
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    record_type = trajectory_module.TrajectoryRecord

    def refuse_snapshot(*args, **kwargs):
        row = kwargs.get("row", args[3] if len(args) > 3 else None)
        if row is None:
            raise TypeError("snapshot refused")
        return record_type(*args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(trajectory_module, "TrajectoryRecord", refuse_snapshot)
        with pytest.raises(TypeError, match="snapshot refused"):
            trajectory.append(step=1, action={"x": 1}, reward=1, observation=[], env_params={"label": "001"})
    assert len(trajectory) == 0
    assert trajectory.records() == ()
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
    trajectory.append(step=1, action={"x": 1}, reward=1, observation=[], env_params={"label": "001"})
    assert len(trajectory) == 1
    assert dict(Trajectory.load(tmp_path).records()[0]) == {
        "step": 1,
        "action": {"x": 1},
        "reward": 1,
        "observation": [],
        "env_params": {"label": "001"},
    }


@pytest.mark.parametrize("bom_artifact", [None, "trajectory.csv", "metadata.csv"])
def test_review_utf8_artifacts_join_without_rewriting_bytes(tmp_path: Path, bom_artifact: str | None) -> None:
    for name, text in (
        ("trajectory.csv", "step,action,reward,observation\n1,{},1,[]\n"),
        ("metadata.csv", "step,execution.label\n1,café\n"),
    ):
        (tmp_path / name).write_text(text, encoding="utf-8-sig" if name == bom_artifact else "utf-8")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    record = Trajectory.load(tmp_path).records()[0]
    assert record.step == 1
    assert record["execution"] == {"label": "café"}
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize(
    ("cell", "expected"),
    [(" \t{'rate': 10}", {"rate": 10}), (" \t[unknown]", ValueError), (" \tstatus", " \tstatus")],
)
def test_review_indented_cells_share_literal_and_refusal_rules(tmp_path: Path, cell: str, expected: Any) -> None:
    source = tmp_path / "trajectory.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "action", "reward", "observation"])
        writer.writerow([1, {}, 1, cell])
    before = source.read_bytes()
    if expected is ValueError:
        with pytest.raises(trajectory_module.TrajectoryLoadError) as failure:
            Trajectory.load(source)
        assert str(source) in str(failure.value) and "row 2" in str(failure.value)
    else:
        assert Trajectory.load(source).records()[0]["observation"] == expected
    assert source.read_bytes() == before


class InterruptedWrite:
    def __init__(self, handle, state):
        self.handle = handle
        self.state = state

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def __enter__(self):
        self.handle.__enter__()
        return self

    def __exit__(self, *args):
        return self.handle.__exit__(*args)

    def write(self, payload):
        self.state["armed"] = False
        self.handle.write(payload[: max(1, len(payload) // 2)])
        self.handle.flush()
        raise OSError("write failed")


class RecordingFaults:
    def __init__(self):
        self.original_open = io.open
        self.original_replace = os.replace
        self.original_sync = os.fsync
        self.state: dict[str, Any] = {"armed": False}
        self.original_lock = fcntl.flock
        self.original_lstat = Path.lstat
        self.original_stat = Path.stat
        self.original_fstat = os.fstat
        self.original_descriptor_open = os.open
        self.original_mkdir = os.mkdir

    def open_descriptor(self, *args, **kwargs):
        if self.state["armed"] and self.state["fault"] == "memory-query":
            raise AssertionError("memory query accessed filesystem")
        descriptor = self.original_descriptor_open(*args, **kwargs)
        if len(args) > 1 and args[1] & os.O_EXCL:
            observed = self.original_fstat(descriptor)
            self.state.setdefault("created_modes", []).append(
                (Path(os.fsdecode(args[0])), stat.S_IMODE(observed.st_mode))
            )
        return descriptor

    def make_directory(self, *args, **kwargs):
        if self.state["armed"] and self.state["fault"] == "memory-query":
            raise AssertionError("memory query accessed filesystem")
        return self.original_mkdir(*args, **kwargs)

    def open_file(self, file, mode="r", *args, **kwargs):
        if self.state["armed"] and self.state["fault"] == "memory-query":
            raise AssertionError("memory query accessed filesystem")
        condition = self.state.get("evidence_condition", "")
        if file == self.state.get("evidence_core") or (
            condition.startswith("publish-after-") and file == self.state.get("evidence_selected")
        ):
            if condition == "read-error":
                raise PermissionError("read unavailable")
            saved = self.state["evidence_saved_marker"]
            if condition.startswith("publish-after-") and saved.exists():
                saved.rename(self.state["evidence_marker"])
                if condition == "publish-after-read-error":
                    raise PermissionError("first read unavailable")
        handle = self.original_open(file, mode, *args, **kwargs)
        if self.state["armed"] and any(flag in mode for flag in "wa+"):
            name = Path(os.fsdecode(file)).name if not isinstance(file, int) else None
            if (
                (self.state["fault"] == "core-write" and name == "trajectory.csv")
                or (self.state["fault"] == "metadata-write" and name == "metadata.csv")
                or (self.state["fault"] == "marker-write" and isinstance(file, int))
            ):
                return InterruptedWrite(handle, self.state)
        return handle

    def replace_file(self, source, destination, *args, **kwargs):
        if (
            self.state["armed"]
            and self.state["fault"] == "marker-replace"
            and Path(destination).name == ".trajectory.commit.json"
        ):
            self.state["armed"] = False
            raise OSError("write failed")
        result = self.original_replace(source, destination, *args, **kwargs)
        if (
            self.state["armed"]
            and self.state["fault"] == "marker-replace-after"
            and Path(destination).name == ".trajectory.commit.json"
        ):
            self.state["armed"] = False
            raise OSError("write failed")
        return result

    def sync_file(self, descriptor):
        info = os.fstat(descriptor)
        if stat.S_ISDIR(info.st_mode):
            self.state.setdefault("directory_syncs", []).append(info.st_ino)
        if self.state["armed"]:
            data_inodes = {
                path.stat().st_ino
                for path in (self.state["directory"] / "trajectory.csv", self.state["directory"] / "metadata.csv")
                if path.exists()
            }
            fail = (
                (self.state["fault"] == "csv-sync" and info.st_ino in data_inodes)
                or (
                    self.state["fault"] == "metadata-sync"
                    and (self.state["directory"] / "metadata.csv").exists()
                    and info.st_ino == (self.state["directory"] / "metadata.csv").stat().st_ino
                )
                or (
                    self.state["fault"] == "marker-sync"
                    and stat.S_ISREG(info.st_mode)
                    and info.st_size > 0
                    and info.st_ino not in data_inodes
                )
            )
            marker = self.state["directory"] / ".trajectory.commit.json"
            if self.state["fault"] in ("data-directory-sync", "published-directory-sync") and stat.S_ISDIR(
                info.st_mode
            ):
                last_step = json.loads(marker.read_text())["last_step"] if marker.exists() else None
                expected = (
                    self.state["step"] if self.state["fault"] == "published-directory-sync" else self.state["step"] - 1
                )
                fail = marker.exists() and last_step == (expected or None)
            if self.state["fault"] == "initial-directory-sync" and stat.S_ISDIR(info.st_mode) and not marker.exists():
                fail = True
            if fail:
                self.state["armed"] = False
                raise OSError("write failed")
        return self.original_sync(descriptor)

    def lock_file(self, *args, **kwargs):
        self.state.setdefault("lock_descriptors", []).append(args[0])
        if self.state["armed"] and self.state["fault"] == "lock-io":
            self.state["armed"] = False
            raise OSError(errno.EIO, "write failed")
        return self.original_lock(*args, **kwargs)

    def arm(self, fault, directory, step):
        self.state.update(armed=True, fault=fault, directory=directory, step=step, directory_syncs=[])
        return self.state

    def inspect_entry(self, path, *args, **kwargs):
        if self.state["armed"] and self.state["fault"] == "memory-query":
            raise AssertionError("memory query accessed filesystem")
        condition = self.state.get("evidence_condition")
        if (path == self.state.get("evidence_marker") and condition == "marker-error") or (
            path == self.state.get("evidence_core")
            and condition in {"independent-entry-error", "canonical-entry-error"}
        ):
            raise OSError(errno.EIO, "identity unavailable")
        return self.original_lstat(path, *args, **kwargs)

    def inspect_target(self, path, *args, **kwargs):
        if self.state["armed"] and self.state["fault"] == "memory-query":
            raise AssertionError("memory query accessed filesystem")
        condition = self.state.get("evidence_condition")
        if kwargs.get("follow_symlinks", True) and (
            (path == self.state.get("evidence_core") and condition == "canonical-target-error")
            or (path == self.state.get("evidence_selected") and condition == "selected-identity-error")
        ):
            raise OSError(errno.EIO, "identity unavailable")
        return self.original_stat(path, *args, **kwargs)

    def inspect_open_file(self, descriptor):
        if self.state["armed"] and self.state["fault"] == "memory-query":
            raise AssertionError("memory query accessed filesystem")
        observed = self.original_fstat(descriptor)
        if (
            self.state.get("evidence_condition") == "short-read"
            and not self.state.get("shortened")
            and (os.path.samestat(observed, self.state["evidence_core"].stat()))
        ):
            self.state["shortened"] = True
            self.state["evidence_core"].write_bytes(self.state["evidence_bytes"][:-1])
        return observed


@pytest.fixture
def recording_faults(monkeypatch: pytest.MonkeyPatch):
    faults = RecordingFaults()
    monkeypatch.setattr(builtins, "open", faults.open_file)
    monkeypatch.setattr(io, "open", faults.open_file)
    monkeypatch.setattr(os, "replace", faults.replace_file)
    monkeypatch.setattr(os, "fsync", faults.sync_file)
    monkeypatch.setattr(fcntl, "flock", faults.lock_file)
    monkeypatch.setattr(Path, "lstat", lambda path, *args, **kwargs: faults.inspect_entry(path, *args, **kwargs))
    monkeypatch.setattr(Path, "stat", lambda path, *args, **kwargs: faults.inspect_target(path, *args, **kwargs))
    monkeypatch.setattr(os, "fstat", faults.inspect_open_file)
    monkeypatch.setattr(os, "open", faults.open_descriptor)
    monkeypatch.setattr(os, "mkdir", faults.make_directory)
    return faults.arm


@pytest.mark.parametrize(
    "fault",
    [
        "core-write",
        "metadata-write",
        "csv-sync",
        "marker-write",
        "marker-sync",
        "marker-replace",
        "data-directory-sync",
        "published-directory-sync",
        "metadata-sync",
    ],
)
def test_durable_prefix_and_retry_keep_one_payload(
    tmp_path: Path, recording_faults, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    writer = Trajectory(iteration_dir=tmp_path)
    if fault == "data-directory-sync":
        recording_faults("core-write", tmp_path, 1)
        with pytest.raises(OSError, match="write failed"):
            writer.append(step=1, action={"x": 1}, reward=0.2, observation=[20.0], env_params={"context": "B"})
    step = 1 if fault == "data-directory-sync" else 2
    if step == 2:
        writer.append(step=1, action={"x": 1}, reward=0.1, observation=[10.0], env_params={"context": "A"})
    recording_faults(fault, tmp_path, step)

    with pytest.raises(OSError, match="write failed"):
        writer.append(step=step, action={"x": step}, reward=0.2, observation=[20.0], env_params={"context": "B"})

    visible = [dict(record) for record in Trajectory.load(tmp_path).records()]
    alias = tmp_path / "alias.csv"
    alias.symlink_to(writer.output_path.name)
    assert [dict(record) for record in Trajectory.load(alias).records()] == visible
    if fault == "marker-replace":
        hardlink = tmp_path / "hardlink.csv"
        hardlink.hardlink_to(writer.output_path)
        original_stat = Path.stat
        original_lstat = Path.lstat

        def fail_canonical_identity(path, *args, **kwargs):
            if path == writer.output_path and kwargs.get("follow_symlinks", True):
                raise OSError(errno.EIO, "identity unavailable")
            return original_stat(path, *args, **kwargs)

        def fail_canonical_entry(path, *args, **kwargs):
            if path == writer.output_path:
                raise OSError(errno.EIO, "identity unavailable")
            return original_lstat(path, *args, **kwargs)

        try:
            with monkeypatch.context() as patch:
                patch.setattr(Path, "stat", fail_canonical_identity)
                assert [dict(record) for record in Trajectory.load(alias).records()] == visible
                patch.setattr(Path, "lstat", fail_canonical_entry)
                with pytest.raises(trajectory_module.TrajectoryLoadError):
                    Trajectory.load(hardlink)
        finally:
            hardlink.unlink()
    expected_steps = list(range(1, step))
    if fault == "published-directory-sync":
        expected_steps.append(step)
    assert [record["step"] for record in visible] == expected_steps
    assert len(writer) == step - 1
    with pytest.raises(ValueError, match="retry"):
        writer.append(step=step, action={"x": 3}, reward=0.2, observation=[20.0], env_params={"context": "B"})
    assert [dict(record) for record in Trajectory.load(tmp_path).records()] == visible

    row = writer.append(step=step, action={"x": step}, reward=0.2, observation=[20.0], env_params={"context": "B"})
    assert row["step"] == step
    writer.append(step=step, action={"x": step}, reward=0.2, observation=[20.0], env_params={"context": "B"})
    assert len(writer) == step
    matched = writer.find(action={"x": step})
    assert matched is not None and matched["step"] == step
    assert [record["action"] for record in Trajectory.load(tmp_path).records()] == [
        {"x": value} for value in range(1, step + 1)
    ]
    if step == 2:
        artifacts = (writer.output_path, writer.metadata_path, tmp_path / ".trajectory.commit.json")
        committed = [path.read_bytes() for path in artifacts]
        with pytest.raises(ValueError, match="increase"):
            writer.append(step=1, action={"x": 1}, reward=0.1, observation=[10.0], env_params={"context": "A"})
        assert [path.read_bytes() for path in artifacts] == committed


@pytest.mark.parametrize(
    "fault",
    [
        "lock-io",
        "initial-directory-sync",
        "marker-write",
        "marker-sync",
        "marker-replace",
        "marker-replace-after",
        "published-directory-sync",
    ],
)
def test_first_publication_failure_exposes_no_trial(tmp_path: Path, recording_faults, fault: str) -> None:
    directory = tmp_path / "new" / "history"
    writer = Trajectory(iteration_dir=directory)
    state = recording_faults(fault, directory, 0)

    with pytest.raises(OSError, match="write failed") as error:
        writer.append(step=1, action={}, reward=1.0, observation=[1.0])

    if fault == "lock-io":
        assert error.value.errno == errno.EIO
    if state.get("lock_descriptors"):
        with pytest.raises(OSError) as closed:
            os.fstat(state["lock_descriptors"][-1])
        assert closed.value.errno == errno.EBADF
    failed_syncs = list(state["directory_syncs"])
    if fault == "initial-directory-sync":
        assert not directory.exists() and not directory.parent.exists()
    assert not (directory / "trajectory.csv").exists()
    assert not (directory / "metadata.csv").exists()
    assert not Trajectory.load(directory, missing_ok=True).records()
    marker = directory / ".trajectory.commit.json"
    empty_marker = json.loads(marker.read_text()) if marker.exists() else None
    writer.append(step=1, action={}, reward=1.0, observation=[1.0])
    if fault == "initial-directory-sync":
        retry_syncs = state["directory_syncs"][len(failed_syncs) :]
        assert directory.stat().st_ino in retry_syncs
        assert directory.parent.stat().st_ino in retry_syncs
    if empty_marker is not None:
        assert json.loads(marker.read_text())["history_id"] == empty_marker["history_id"]
    assert [record.step for record in Trajectory.load(directory).records()] == [1]


@pytest.mark.parametrize("managed", [False, True], ids=["adopt-legacy", "resume-old310"])
def test_explicit_history_modes_preserve_bytes_and_single_owner(tmp_path: Path, managed: bool) -> None:
    reference = Path(__file__).parent / "ref_data" / "trajectory" / "old310-adopt-quoted-cr"
    reference_before = {path.name: path.read_bytes() for path in reference.iterdir()}
    for path in reference.iterdir():
        if managed or path.suffix == ".csv":
            shutil.copy2(path, tmp_path / path.name)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    with pytest.raises(ValueError, match="history already exists"):
        Trajectory(iteration_dir=tmp_path).append(step=1, action={}, reward=1.0, observation=[])
    writer = Trajectory(iteration_dir=tmp_path, mode="resume" if managed else "adopt")
    for mode in ("create", "resume", "adopt"):
        with pytest.raises(RuntimeError, match="writer"):
            competitor = Trajectory(iteration_dir=tmp_path, mode=mode)
            if mode == "create":
                competitor.append(step=1, action={}, reward=1.0, observation=[])
    assert {name: (tmp_path / name).read_bytes() for name in before} == before
    loaded = Trajectory.load(tmp_path)
    assert len(loaded) == 1 and loaded.records()[0]["note"] == "left\rright"
    writer.append(step=1, action={}, reward=1, observation=[1.0], note="left\rright")
    assert {name: (tmp_path / name).read_bytes() for name in before} == before
    writer.append(step=2, action={}, reward=2, observation=[2.0], note="after")
    del writer
    gc.collect()
    resumed = Trajectory(iteration_dir=tmp_path, mode="resume")
    assert len(resumed) == 2
    resumed.append(step=3, action={}, reward=3, observation=[3.0], note="last")
    assert [record.step for record in Trajectory.load(tmp_path).records()] == [1, 2, 3]
    assert {path.name: path.read_bytes() for path in reference.iterdir()} == reference_before


@pytest.mark.parametrize("corruption", ["marker-generation", "committed-bytes", "missing-committed-byte"])
def test_managed_history_refuses_corrupt_committed_data(tmp_path: Path, corruption: str) -> None:
    reference = Path(__file__).parent / "ref_data" / "trajectory" / "old310-adopt-quoted-cr"
    shutil.copytree(reference, tmp_path, dirs_exist_ok=True)
    if corruption == "marker-generation":
        marker_path = tmp_path / ".trajectory.commit.json"
        marker = json.loads(marker_path.read_text())
        marker["generation"] = -1
        marker_path.write_text(json.dumps(marker))
    elif corruption == "committed-bytes":
        metadata = tmp_path / "metadata.csv"
        metadata.write_bytes(metadata.read_bytes().replace(b"left", b"LEFT", 1))
    else:
        core = tmp_path / "trajectory.csv"
        core.write_bytes(core.read_bytes()[:-1])

    with pytest.raises(trajectory_module.TrajectoryLoadError):
        Trajectory.load(tmp_path)


def test_existing_history_needs_no_read_access_to_its_ancestor(tmp_path: Path) -> None:
    ancestor = tmp_path / "traversable"
    directory = ancestor / "history"
    directory.mkdir(parents=True)
    original_mode = stat.S_IMODE(ancestor.stat().st_mode)
    ancestor.chmod(0o311)
    try:
        writer = Trajectory(iteration_dir=directory)
        writer.append(step=1, action={}, reward=1.0, observation=[1.0])
        assert [record.step for record in Trajectory.load(directory).records()] == [1]
    finally:
        ancestor.chmod(original_mode)


@pytest.mark.parametrize(
    "corruption",
    [
        "schema",
        "version",
        "identity",
        "prefix-schema",
        "byte-bound",
        "digest",
        "duplicate-json",
        "empty-final",
        "empty-pair",
        "nonempty-final",
        "generation",
        "final-step",
        "final-record",
    ],
)
def test_publication_metadata_refusals_preserve_the_pair(tmp_path: Path, corruption: str) -> None:
    directory = tmp_path / "history"
    directory.mkdir()
    if corruption.startswith("empty-"):
        (directory / "trajectory.csv").write_text("step,action,reward,observation\n")
        (directory / "metadata.csv").write_text("step\n")
        writer = Trajectory(iteration_dir=directory, mode="adopt")
        assert not Trajectory.load(directory).records()
    else:
        writer = Trajectory(iteration_dir=directory)
        writer.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
        assert [record.step for record in Trajectory.load(directory).records()] == [1]
    marker_path = directory / ".trajectory.commit.json"
    marker = json.loads(marker_path.read_text())
    changes = {
        "version": (("format_version",), 2),
        "identity": (("history_id",), False),
        "prefix-schema": (("trajectory",), []),
        "byte-bound": (("trajectory", "bytes"), -1),
        "digest": (("metadata", "sha256"), "invalid"),
        "empty-final": (("last_step",), 1),
        "empty-pair": (("metadata", "bytes"), 0),
        "nonempty-final": (("last_step",), None),
        "generation": (("generation",), 2),
        "final-step": (("last_step",), 2),
        "final-record": (("last_record_sha256",), "0" * 64),
    }
    if corruption == "schema":
        del marker["format_version"]
    elif corruption != "duplicate-json":
        keys, value = changes[corruption]
        target = marker
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    text = json.dumps(marker)
    if corruption == "duplicate-json":
        text = '{"format_version":1,' + text[1:]
    marker_path.write_text(text)
    artifacts = {path: path.read_bytes() for path in (writer.output_path, writer.metadata_path, marker_path)}
    with pytest.raises(trajectory_module.TrajectoryLoadError):
        Trajectory.load(directory)
    assert {path: path.read_bytes() for path in artifacts} == artifacts


@pytest.mark.parametrize(
    "refusal",
    [
        "mode",
        "warm-mode",
        "resume",
        "adopt",
        "symlink",
        "hardlink",
        "nonregular",
        "inline",
        "metadata-domain",
        "metadata-schema",
        "nul",
        "directory-file",
    ],
)
def test_lifecycle_and_schema_refusals_preserve_history(tmp_path: Path, refusal: str) -> None:
    directory = tmp_path / "history"
    directory.mkdir()
    if refusal == "directory-file":
        destination = directory / "ordinary-file"
        destination.write_text("preserve")
        with pytest.raises(FileExistsError):
            Trajectory(iteration_dir=destination).append(step=1, action={}, reward=1.0, observation=[])
        assert destination.read_text() == "preserve"
        return
    if refusal in {"symlink", "hardlink", "nonregular"}:
        destination = directory / "trajectory.csv"
        target = tmp_path / "target.csv"
        target.write_text("preserve")
        if refusal == "nonregular":
            destination.mkdir()
        else:
            operation = {"symlink": destination.symlink_to, "hardlink": destination.hardlink_to}[refusal]
            operation(target)
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            Trajectory(iteration_dir=directory).append(step=1, action={}, reward=1.0, observation=[])
        assert target.read_text() == "preserve"
        assert not (directory / ".trajectory.commit.json").exists()
        return
    if refusal == "inline":
        core = directory / "trajectory.csv"
        core.write_text("step,action,reward,observation,env_params.context\n1,{},1.0,[],A\n")
        artifacts = {core: core.read_bytes()}
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            Trajectory(iteration_dir=directory, mode="adopt")
        assert {path: path.read_bytes() for path in artifacts} == artifacts
        assert not (directory / ".trajectory.commit.json").exists()
        return
    if refusal == "resume":
        with pytest.raises(ValueError):
            Trajectory(iteration_dir=directory, mode="resume")
        assert not (directory / ".trajectory.commit.json").exists()
        return
    if refusal in {"mode", "warm-mode"}:
        options: dict[str, Any] = (
            {"mode": "unknown"}
            if refusal == "mode"
            else {"mode": "resume", "dataframe": lazy_imports.lazy.pd.DataFrame()}
        )
        with pytest.raises(ValueError):
            Trajectory(iteration_dir=directory, **options).append(step=1, action={}, reward=1.0, observation=[])
        assert not (directory / ".trajectory.commit.json").exists()
        return
    writer = Trajectory(iteration_dir=directory)
    writer.append(step=1, action={}, reward=1.0, observation=[], env_params={"context": "A"})
    artifacts = {
        path: path.read_bytes()
        for path in (writer.output_path, writer.metadata_path, directory / ".trajectory.commit.json")
    }
    if refusal == "adopt":
        del writer
        gc.collect()
        with pytest.raises(ValueError):
            Trajectory(iteration_dir=directory, mode="adopt")
    else:
        values: dict[str, Any] = {"env_params": {"context": "A"}}
        if refusal == "metadata-domain":
            values["action.extra"] = 1
        elif refusal == "metadata-schema":
            values["extra"] = 1
        else:
            values["env_params"] = {"context": "A\x00B"}
        with pytest.raises(ValueError):
            writer.append(step=2, action={}, reward=1.0, observation=[], **values)
    assert {path: path.read_bytes() for path in artifacts} == artifacts


@pytest.mark.parametrize(
    "condition",
    [
        "missing-data",
        "read-error",
        "short-read",
        "marker-error",
        "canonical-link",
        "canonical-target-missing",
        "canonical-target-error",
        "independent-entry-error",
        "selected-identity-error",
        "publish-after-read",
        "publish-after-read-error",
        "invalid-utf8",
        "canonical-entry-error",
    ],
)
def test_paired_evidence_and_alias_identity_remain_authoritative(
    tmp_path: Path, recording_faults, condition: str
) -> None:
    if condition == "invalid-utf8":
        reference = Path(__file__).parent / "ref_data" / "trajectory" / "invalid-utf8-committed"
        shutil.copytree(reference, tmp_path, dirs_exist_ok=True)
        artifacts = {path: path.read_bytes() for path in tmp_path.iterdir()}
        with pytest.raises(trajectory_module.TrajectoryLoadError) as error:
            Trajectory.load(tmp_path)
        assert isinstance(error.value.__cause__, UnicodeDecodeError)
        assert {path: path.read_bytes() for path in artifacts} == artifacts
        return
    writer = Trajectory(iteration_dir=tmp_path)
    writer.append(step=1, action={}, reward=1.0, observation=[], env_params={"context": "A"})
    core, metadata = writer.output_path, writer.metadata_path
    marker = tmp_path / ".trajectory.commit.json"
    if condition == "canonical-entry-error":
        recording_faults("marker-replace", tmp_path, 2)
        with pytest.raises(OSError):
            writer.append(step=2, action={}, reward=2.0, observation=[], env_params={"context": "B"})
        assert [record.step for record in Trajectory.load(tmp_path).records()] == [1]
    core_bytes, metadata_bytes, marker_bytes = core.read_bytes(), metadata.read_bytes(), marker.read_bytes()
    selected = core
    if condition.startswith("canonical-"):
        selected = tmp_path / "measurements.csv"
        core.rename(selected)
        core.symlink_to(selected.name if condition != "canonical-target-missing" else "missing.csv")
    elif condition in {"independent-entry-error", "selected-identity-error"}:
        selected = tmp_path / "measurements.csv"
        shutil.copyfile(core, selected)
    elif condition == "missing-data":
        core.unlink()
    saved_marker = tmp_path / "saved-marker.json"
    if condition.startswith("publish-after-"):
        marker.rename(saved_marker)
        linked_directory = tmp_path / "late-link"
        linked_directory.mkdir()
        selected = linked_directory / ("trajectory.csv" if condition == "publish-after-read" else "history.csv")
        selected.symlink_to(core)
    if condition == "canonical-entry-error":
        assert [record.step for record in Trajectory.load(selected).records()] == [1]
    state = recording_faults("evidence", tmp_path, 1)
    state.update(
        evidence_condition=condition,
        evidence_core=core,
        evidence_selected=selected,
        evidence_marker=marker,
        evidence_saved_marker=saved_marker,
        evidence_bytes=core_bytes,
    )
    if condition in ["canonical-link", "canonical-target-missing", "publish-after-read", "publish-after-read-error"]:
        assert [record.step for record in Trajectory.load(selected).records()] == [1]
        assert Trajectory.load(selected).records()[0]["env_params"] == {"context": "A"}
    else:
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            Trajectory.load(selected)
    state.pop("evidence_condition")
    assert metadata.read_bytes() == metadata_bytes
    assert marker.read_bytes() == marker_bytes
    if condition == "missing-data":
        assert not core.exists()
    else:
        assert selected.read_bytes() == (core_bytes[:-1] if condition == "short-read" else core_bytes)


@pytest.mark.parametrize("location", ["missing", "ordinary-file", "active-writer"])
def test_memory_snapshots_ignore_writer_locations(tmp_path: Path, recording_faults, location: str) -> None:
    directory = tmp_path / "history"
    owner = None
    if location == "ordinary-file":
        directory.write_text("preserve")
    elif location == "active-writer":
        owner = Trajectory(iteration_dir=directory)
        owner.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
    artifacts = (
        {path: path.read_bytes() for path in directory.iterdir()}
        if location == "active-writer"
        else {directory: directory.read_bytes()}
        if location == "ordinary-file"
        else {}
    )
    frame = lazy_imports.lazy.pd.DataFrame(
        [{"step": 4, "action.x": 2, "reward": 0.5, "observation.metric": 3, "env_params.label": "warm"}], dtype=object
    )
    before = frame.copy(deep=True)
    state = recording_faults("memory-query", directory, 0)
    try:
        empty = Trajectory(iteration_dir=directory)
        warm = Trajectory(iteration_dir=directory, dataframe=frame)
        assert empty.records() == () and empty.dataframe.empty
        assert empty.find(action={"x": 2}) is None
        assert [record.step for record in warm.records()] == [4]
        found = warm.find(action={"x": 2}, env_params={"label": "warm"})
        assert found is not None and found["observation.metric"] == 3
        copied = warm.dataframe
        copied.loc[0, "action.x"] = 99
        assert warm.dataframe.loc[0, "action.x"] == 2
        assert warm.records()[0]["env_params"] == {"label": "warm"}
        assert frame.equals(before)
    finally:
        state["armed"] = False
    assert {path: path.read_bytes() for path in artifacts} == artifacts
    if location == "missing":
        assert not directory.exists()
    if owner is not None:
        assert [record.step for record in Trajectory.load(directory).records()] == [1]
        with pytest.raises(RuntimeError, match="writer"):
            warm.append(step=5, action={"x": 3}, reward=2.0, observation={"metric": 4}, env_params={"label": "warm"})
        assert [record.step for record in warm.records()] == [4]
        assert warm.dataframe.equals(before)
        assert {path: path.read_bytes() for path in artifacts} == artifacts


@pytest.mark.parametrize("interference", ["foreign-empty", "advanced", "nonempty-data"])
def test_failed_activation_never_adopts_another_boundary(tmp_path: Path, recording_faults, interference: str) -> None:
    directory = tmp_path / "history"
    writer = Trajectory(iteration_dir=directory)
    state = recording_faults("published-directory-sync", directory, 0)
    with pytest.raises(OSError, match="write failed"):
        writer.append(step=1, action={}, reward=1.0, observation=[1.0])
    with pytest.raises(OSError) as closed:
        os.fstat(state["lock_descriptors"][-1])
    assert closed.value.errno == errno.EBADF
    marker = directory / ".trajectory.commit.json"
    empty_marker = json.loads(marker.read_text())
    assert empty_marker["generation"] == 0 and empty_marker["last_step"] is None
    assert Trajectory.load(directory).records() == ()
    if interference == "foreign-empty":
        other_directory = tmp_path / "other"
        other = Trajectory(iteration_dir=other_directory)
        recording_faults("published-directory-sync", other_directory, 0)
        with pytest.raises(OSError, match="write failed"):
            other.append(step=1, action={}, reward=1.0, observation=[1.0])
        foreign = other_directory / marker.name
        assert json.loads(foreign.read_text())["history_id"] != empty_marker["history_id"]
        marker.write_bytes(foreign.read_bytes())
    elif interference == "advanced":
        resumed = Trajectory(iteration_dir=directory, mode="resume")
        resumed.append(step=1, action={}, reward=2.0, observation=[2.0])
        del resumed
        gc.collect()
    else:
        (directory / "trajectory.csv").write_text("step,action,reward,observation\n")
    artifacts = {path: path.read_bytes() for path in directory.iterdir()}
    with pytest.raises(ValueError, match="history already exists"):
        writer.append(step=1, action={}, reward=1.0, observation=[1.0])
    assert writer.records() == () and writer.dataframe.empty
    assert {path: path.read_bytes() for path in artifacts} == artifacts
    assert [record.step for record in Trajectory.load(directory).records()] == (
        [1] if interference == "advanced" else []
    )


@pytest.mark.parametrize(
    "refusal", ["core-overlap", "payload", "nul", "snapshot", "nul-header", "serialized-collision"]
)
def test_first_append_refusals_leave_the_location_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    directory = tmp_path / "history"
    writer = Trajectory(iteration_dir=directory)
    action: object = {"x": object() if refusal == "payload" else 1}
    if refusal == "serialized-collision":
        action = "{'x': {'y': 1}, 'x.y': 2}"
    values: dict[str, Any] = (
        {"action.extra": 1} if refusal == "core-overlap" else {"label": "A\x00B" if refusal == "nul" else "A"}
    )
    if refusal == "nul-header":
        values = {"note\x00": "ok"}

    record_type = trajectory_module.TrajectoryRecord

    def refuse_snapshot(*args, **kwargs):
        row = kwargs.get("row", args[3] if len(args) > 3 else None)
        if row is None:
            raise TypeError("snapshot refused")
        return record_type(*args, **kwargs)

    with monkeypatch.context() as boundary:
        if refusal == "snapshot":
            boundary.setattr(trajectory_module, "TrajectoryRecord", refuse_snapshot)
        with pytest.raises((ValueError, TypeError, trajectory_module.TrajectoryLoadError)):
            writer.append(step=1, action=action, reward=1.0, observation=[1.0], **values)
    assert not directory.exists()
    assert writer.records() == () and writer.dataframe.empty
    fresh = Trajectory(iteration_dir=directory)
    fresh.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
    assert [record.step for record in Trajectory.load(directory).records()] == [1]


@pytest.mark.parametrize("kind", ["finite", "nested-nonfinite", "metadata-null", "ndarray"])
def test_same_step_retries_preserve_the_original_observation_identity(
    tmp_path: Path, recording_faults, kind: str
) -> None:
    writer = Trajectory(iteration_dir=tmp_path)
    value = [float("nan"), {"high": float("inf"), "low": float("-inf")}] if kind == "nested-nonfinite" else 1.0
    fresh_value = [float("nan"), {"high": float("inf"), "low": float("-inf")}] if kind == "nested-nonfinite" else 1.0
    payload: dict[str, Any] = {"step": 1, "action": {"x": 1}, "reward": 1.0, "observation": {"loss": value}}
    changed = {**payload, "observation": {"accuracy": value}}
    matching = {**payload, "observation": {"loss": fresh_value}}
    if kind == "metadata-null":
        payload["env_params"] = {"label": None}
        matching["env_params"] = {"label": None}
        changed = {**payload, "env_params": {"label": ""}}
    elif kind == "ndarray":
        payload["observation"] = lazy_imports.lazy.np.array([1], dtype="int32")
        matching["observation"] = lazy_imports.lazy.np.array([1], dtype="int32")
        changed = {**payload, "observation": lazy_imports.lazy.np.array([1], dtype="int64")}
    recording_faults("metadata-write", tmp_path, 1)
    with pytest.raises(OSError, match="write failed"):
        writer.append(**payload)
    paths = (writer.output_path, writer.metadata_path, tmp_path / ".trajectory.commit.json")
    pending = {path: path.read_bytes() if path.exists() else None for path in paths}
    with pytest.raises(ValueError):
        writer.append(**changed)
    assert {path: path.read_bytes() if path.exists() else None for path in paths} == pending
    assert writer.records() == ()
    row = writer.append(**matching)
    committed = {path: path.read_bytes() for path in paths}
    with pytest.raises(ValueError):
        writer.append(**changed)
    assert {path: path.read_bytes() for path in paths} == committed
    returned = writer.append(**payload)
    lazy_imports.lazy.pd.testing.assert_series_equal(row, returned, check_names=False)
    lazy_imports.lazy.np.testing.assert_equal(writer.records()[0]["observation"], payload["observation"])
    assert set(row.index) == set(returned.index) == set(writer.dataframe.columns)
    if kind == "ndarray":
        assert returned["observation"].dtype == payload["observation"].dtype
    stored_before = Trajectory.load(writer.output_path).dataframe.iloc[0]
    del writer
    gc.collect()
    resumed = Trajectory(iteration_dir=tmp_path, mode="resume")
    resumed_payload = dict(matching)
    if kind != "ndarray":
        resumed_payload["observation"] = {"unrecorded": matching["observation"]["loss"]}
    stored = resumed.append(**resumed_payload)
    lazy_imports.lazy.pd.testing.assert_series_equal(stored_before, stored, check_names=False)
    assert "observation.unrecorded" not in stored and "observation.loss" not in stored
    assert isinstance(stored["observation"], list)
    assert {path: path.read_bytes() for path in paths} == committed
    assert len(resumed) == 1


def test_resume_synchronizes_the_visible_boundary_before_acknowledgment(tmp_path: Path, recording_faults) -> None:
    writer = Trajectory(iteration_dir=tmp_path)
    writer.append(step=1, action={}, reward=1.0, observation=[1.0])
    recording_faults("published-directory-sync", tmp_path, 2)
    with pytest.raises(OSError, match="write failed"):
        writer.append(step=2, action={}, reward=2.0, observation=[2.0])
    assert [record.step for record in Trajectory.load(tmp_path).records()] == [1, 2]
    paths = (writer.output_path, writer.metadata_path, tmp_path / ".trajectory.commit.json")
    visible = {path: path.read_bytes() for path in paths}
    del writer
    gc.collect()
    state = recording_faults("published-directory-sync", tmp_path, 2)
    with pytest.raises(OSError, match="write failed"):
        Trajectory(iteration_dir=tmp_path, mode="resume")
    with pytest.raises(OSError) as closed:
        os.fstat(state["lock_descriptors"][-1])
    assert closed.value.errno == errno.EBADF
    assert {path: path.read_bytes() for path in paths} == visible
    failed_syncs = len(state["directory_syncs"])
    resumed = Trajectory(iteration_dir=tmp_path, mode="resume")
    assert tmp_path.stat().st_ino in state["directory_syncs"][failed_syncs:]
    returned = resumed.append(step=2, action={}, reward=2.0, observation=[2.0])
    assert returned["step"] == 2 and len(resumed) == 2
    assert {path: path.read_bytes() for path in paths} == visible


def test_active_writer_fork_keeps_parent_ownership_and_releases_child_descriptors(tmp_path: Path) -> None:
    worker = Path(__file__).parent / "ref_data" / "trajectory" / "fork_owner.py"
    result = subprocess.run([sys.executable, str(worker), str(tmp_path)], capture_output=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout) == {
        "child_write_rejected": True,
        "child_memory_rows": 1,
        "parent_lock_held": True,
        "parent_release_allows_resume": True,
        "parent_rows_after_resume": [1],
        "child_alive_until_release": True,
        "parent_memory_rows": 0,
        "child_exit": 0,
    }
    assert [record.step for record in Trajectory.load(tmp_path / "history").records()] == [1]

    for mode in ["activating", "before-fork-gc", "cross-gate", "first-hook"]:
        location = tmp_path / mode
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).parent / "ref_data/trajectory/fork_owner.py"), str(location), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            output, error = process.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.communicate(timeout=5)
            raise
        assert process.returncode == 0, error
        result = json.loads(output)
        if mode == "cross-gate":
            assert result == {"cross_gate_completed": True, "A_rows": [1], "B_rows": [1], "child_exit": 0}
            continue
        assert result["child_without_append"]
        assert result["parent_release_allows_resume"]
        assert result["parent_rows_after_resume"] == [1]
        assert result["child_alive_until_release"]
        assert result["child_exit"] == 0
        if mode == "activating":
            assert result["parent_lock_held"]
            assert result["inherited_activation_rejected"]
        assert [record.step for record in Trajectory.load(location / "history").records()] == [1]
        if mode == "first-hook":
            assert result["parent_lock_held"]
            assert result["inherited_descriptor_closed"]


@pytest.mark.parametrize("alias_name", ["trajectory.csv", "history.csv"])
def test_linked_histories_keep_the_owning_publication(
    tmp_path: Path, recording_faults, alias_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "origin"
    writer = Trajectory(iteration_dir=directory)
    writer.append(step=1, action={"x": 1}, reward=1.0, observation=[], env_params={"context": "origin"})
    recording_faults("marker-replace", directory, 2)
    with pytest.raises(OSError, match="write failed"):
        writer.append(step=2, action={"x": 2}, reward=2.0, observation=[], env_params={"context": "origin"})
    visible = [dict(record) for record in Trajectory.load(directory).records()]
    linked_directory = tmp_path / "links"
    linked_directory.mkdir()
    (linked_directory / "metadata.csv").write_text("step,env_params.context\n1,wrong\n2,wrong\n")
    alias = linked_directory / alias_name
    alias.symlink_to(writer.output_path)
    assert [dict(record) for record in Trajectory.load(alias).records()] == visible
    local_directory = tmp_path / "local"
    local = Trajectory(iteration_dir=local_directory)
    local.append(step=1, action={"x": 999}, reward=9.0, observation=[], env_params={"context": "local"})
    local.output_path.unlink()
    local.output_path.symlink_to(writer.output_path)
    for source in [local_directory, local.output_path]:
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            Trajectory.load(source)
    assert [dict(record) for record in Trajectory.load(directory).records()] == visible
    markerless = tmp_path / "markerless"
    markerless.mkdir()
    shutil.copyfile(writer.output_path, markerless / "trajectory.csv")
    shutil.copyfile(writer.metadata_path, markerless / "metadata.csv")
    relative = Path("markerless") / "alias.csv"
    (tmp_path / relative).symlink_to("trajectory.csv")
    with monkeypatch.context() as location:
        location.chdir(tmp_path)
        imported = Trajectory.load(relative).records()
        assert all(record.source == relative for record in imported)
        assert [record.step for record in imported] == [1, 2]
    actual = {}
    expected = {}
    for phase in ["target-sidecar", "missing-target-sidecar"]:
        target_directory = tmp_path / phase / "target"
        selected_directory = tmp_path / phase / "selected"
        target_directory.mkdir(parents=True)
        selected_directory.mkdir()
        shutil.copyfile(writer.output_path, target_directory / "trajectory.csv")
        if phase == "target-sidecar":
            shutil.copyfile(writer.metadata_path, target_directory / "metadata.csv")
        selected = selected_directory / alias_name
        selected.symlink_to(target_directory / "trajectory.csv")
        (selected_directory / "metadata.csv").write_text("step,env_params.context\n1,selected\n2,selected\n")
        records = Trajectory.load(selected).records()
        actual[phase] = {
            "sources": [record.source for record in records],
            "contexts": [record.get("env_params", {}) for record in records],
            "steps": [record.step for record in records],
        }
        expected[phase] = {
            "sources": [selected, selected],
            "contexts": [{"context": "selected"}, {"context": "selected"}],
            "steps": [1, 2],
        }
    assert actual == expected
    for mode in ["publish-after-read", "publish-after-read-error"]:
        late_directory = tmp_path / f"relative-{mode}"
        late_directory.mkdir()
        late_core = late_directory / "trajectory.csv"
        shutil.copyfile(writer.output_path, late_core)
        shutil.copyfile(writer.metadata_path, late_directory / "metadata.csv")
        late_marker = late_directory / ".trajectory.commit.json"
        committed_marker = (directory / late_marker.name).read_bytes()
        late_marker.write_bytes(committed_marker)
        saved_marker = late_marker.rename(late_directory / "saved-marker.json")
        relative_alias = Path(late_directory.name) / "alias.csv"
        (tmp_path / relative_alias).symlink_to("trajectory.csv")
        state = recording_faults("evidence", late_directory, 1)
        state.update(
            evidence_condition=mode,
            evidence_core=late_core,
            evidence_selected=relative_alias,
            evidence_marker=late_marker,
            evidence_saved_marker=saved_marker,
            evidence_bytes=late_core.read_bytes(),
        )
        try:
            with monkeypatch.context() as location:
                location.chdir(tmp_path)
                published = Trajectory.load(relative_alias).records()
                assert [record.step for record in published] == [1]
                assert all(record.source == relative_alias for record in published)
        finally:
            state.pop("evidence_condition")
        assert late_marker.read_bytes() == committed_marker

    chain_directory = tmp_path / "chain"
    middle = chain_directory / "middle"
    final = chain_directory / "final"
    selected_directory = chain_directory / "selected"
    for location in [middle, final, selected_directory]:
        location.mkdir(parents=True)
    shutil.copyfile(writer.output_path, final / "renamed.csv")
    shutil.copyfile(writer.metadata_path, middle / "metadata.csv")
    middle_marker = middle / ".trajectory.commit.json"
    middle_marker.write_bytes((directory / middle_marker.name).read_bytes())
    (middle / "trajectory.csv").symlink_to("../final/renamed.csv")
    selected = selected_directory / alias_name
    selected.symlink_to("../middle/trajectory.csv")
    (selected_directory / "metadata.csv").write_text("step,env_params.context\n1,selected\n2,selected\n")
    chain_records = Trajectory.load(selected).records()
    assert [dict(record) for record in chain_records] == visible
    saved = middle_marker.read_bytes()
    middle_marker.write_bytes(b"invalid")
    with pytest.raises(trajectory_module.TrajectoryLoadError):
        Trajectory.load(selected)
    middle_marker.write_bytes(saved)
    middle_marker.unlink()
    unmarked = Trajectory.load(selected).records()
    assert [record.step for record in unmarked] == [1, 2]
    assert all(record["env_params"] == {"context": "selected"} for record in unmarked)
    assert all(record.source == selected for record in unmarked)

    first_link = tmp_path / "cycle-a.csv"
    second_link = tmp_path / "cycle-b.csv"
    first_link.symlink_to(second_link.name)
    second_link.symlink_to(first_link.name)
    with pytest.raises(trajectory_module.TrajectoryLoadError):
        Trajectory.load(first_link)

    renamed_directory = tmp_path / "renamed-owner"
    renamed_directory.mkdir()
    shutil.copyfile(writer.output_path, renamed_directory / "renamed.csv")
    shutil.copyfile(writer.metadata_path, renamed_directory / "metadata.csv")
    renamed_marker = renamed_directory / ".trajectory.commit.json"
    renamed_marker.write_bytes((directory / renamed_marker.name).read_bytes())
    (renamed_directory / "trajectory.csv").symlink_to("renamed.csv")
    renamed_links = tmp_path / "renamed-links"
    renamed_links.mkdir()
    direct = renamed_links / alias_name
    direct.symlink_to("../renamed-owner/renamed.csv")
    (renamed_links / "metadata.csv").write_text("step,env_params.context\n1,selected\n2,selected\n")
    assert [dict(record) for record in Trajectory.load(direct).records()] == visible
    renamed_marker.write_bytes(b"invalid")
    with pytest.raises(trajectory_module.TrajectoryLoadError):
        Trajectory.load(direct)
    renamed_marker.unlink()
    unmanaged = Trajectory.load(direct).records()
    assert [record.step for record in unmanaged] == [1, 2]
    assert all(record.source == direct for record in unmanaged)
    assert all(record["env_params"] == {"context": "selected"} for record in unmanaged)

    independent_directory = tmp_path / "independent-target"
    independent_directory.mkdir()
    independent = independent_directory / "independent.csv"
    shutil.copyfile(writer.output_path, independent)
    (independent_directory / "trajectory.csv").symlink_to("trajectory.csv")
    selected_directory = tmp_path / "independent-selection"
    selected_directory.mkdir()
    independent_alias = selected_directory / alias_name
    independent_alias.symlink_to(independent)
    (selected_directory / "metadata.csv").write_text("step,env_params.context\n1,independent\n2,independent\n")
    records = Trajectory.load(independent_alias).records()
    assert [record.step for record in records] == [1, 2]
    assert all(record.source == independent_alias for record in records)
    assert all(record["env_params"] == {"context": "independent"} for record in records)

    external_directory = tmp_path / "external-hardlink"
    external_directory.mkdir()
    external = external_directory / alias_name
    external.hardlink_to(writer.output_path)
    external_alias = external_directory / "symlink-to-hardlink.csv"
    external_alias.symlink_to(external.name)
    for source in [external, external_alias]:
        with pytest.raises(trajectory_module.TrajectoryLoadError):
            Trajectory.load(source)
    known = directory / "known-hardlink.csv"
    known.hardlink_to(writer.output_path)
    assert [dict(record) for record in Trajectory.load(known).records()] == visible


@pytest.fixture
def posix_acl_supported(tmp_path: Path) -> bool:
    if not all(hasattr(os, name) for name in ("getxattr", "setxattr", "removexattr")):
        return False
    capability = tmp_path / "acl-capability"
    capability.mkdir()
    recorded = (Path(__file__).parent / "ref_data/trajectory/recorded-posix-access-acl.bin").read_bytes()
    try:
        for attribute in ("system.posix_acl_access", "system.posix_acl_default"):
            os.setxattr(capability, attribute, recorded)
            assert os.getxattr(capability, attribute) == recorded
            os.removexattr(capability, attribute)
    except OSError as error:
        if error.errno in (errno.ENOTSUP, errno.EOPNOTSUPP):
            return False
        raise
    return True


@pytest.mark.parametrize("mask", [0o027, 0o077])
def test_publication_access_follows_data_and_preserves_shared_markers(
    tmp_path: Path,
    mask: int,
    recording_faults,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    posix_acl_supported: bool,
) -> None:
    creation = recording_faults("creation-mode", tmp_path, 1)
    previous = os.umask(mask)
    try:
        directory = tmp_path / "new"
        writer = Trajectory(iteration_dir=directory)
        writer.append(step=1, action={}, reward=1.0, observation=[])
        marker = directory / ".trajectory.commit.json"
        expected = stat.S_IMODE(writer.output_path.stat().st_mode)
        assert stat.S_IMODE(marker.stat().st_mode) == expected
        marker.chmod(0o640)
        writer.append(step=2, action={}, reward=2.0, observation=[])
        assert stat.S_IMODE(marker.stat().st_mode) == 0o640
        assert stat.S_IMODE((directory / ".trajectory.lock").stat().st_mode) == 0o600
        for access in [0o640, 0o600]:
            legacy = tmp_path / f"adopt-{access}"
            legacy.mkdir()
            core = legacy / "trajectory.csv"
            core.write_text("step,action,reward,observation\n1,{},1,[]\n")
            core.chmod(access)
            adopted = Trajectory(iteration_dir=legacy, mode="adopt")
            assert stat.S_IMODE(adopted.metadata_path.stat().st_mode) == access
            assert stat.S_IMODE((legacy / marker.name).stat().st_mode) == access
            assert stat.S_IMODE(core.stat().st_mode) == access
            assert [record.step for record in adopted.records()] == [1]
            observed = [mode for path, mode in creation.get("created_modes", []) if path.parent == legacy]
            assert observed
            assert all(mode & ~access == 0 for mode in observed)

        supports_acl = posix_acl_supported
        request.node.user_properties.append(("real_acl_subsection_executed", supports_acl))
        if supports_acl:
            access_name = "system.posix_acl_access"
            default_name = "system.posix_acl_default"
            acl = (Path(__file__).parent / "ref_data/trajectory/recorded-posix-access-acl.bin").read_bytes()
            shared_directory = tmp_path / "shared-acl"
            shared = Trajectory(iteration_dir=shared_directory)
            shared.append(step=1, action={}, reward=1.0, observation=[])
            shared_marker = shared_directory / marker.name
            os.setxattr(shared_marker, access_name, acl)
            expected_acl = os.getxattr(shared_marker, access_name)
            expected_mode = stat.S_IMODE(shared_marker.stat().st_mode)
            shared.append(step=2, action={}, reward=2.0, observation=[])
            assert os.getxattr(shared_marker, access_name) == expected_acl
            assert stat.S_IMODE(shared_marker.stat().st_mode) == expected_mode
            ordinary_directory = tmp_path / "default-acl"
            ordinary_directory.mkdir()
            ordinary = ordinary_directory / "ordinary-file"
            ordinary.write_bytes(b"")
            without_acl = Trajectory(iteration_dir=ordinary_directory)
            without_acl.append(step=1, action={}, reward=1.0, observation=[])
            plain_marker = ordinary_directory / marker.name
            with pytest.raises(OSError) as absent:
                os.getxattr(plain_marker, access_name)
            assert absent.value.errno == errno.ENODATA
            os.setxattr(ordinary_directory, default_name, acl)
            without_acl.append(step=2, action={}, reward=2.0, observation=[])
            with pytest.raises(OSError) as absent:
                os.getxattr(plain_marker, access_name)
            assert absent.value.errno == errno.ENODATA
            new_directory = tmp_path / "new-default-acl"
            new_directory.mkdir()
            os.setxattr(new_directory, default_name, acl)
            reference = new_directory / "ordinary-file"
            reference.write_bytes(b"")
            inherited = os.getxattr(reference, access_name)
            fresh = Trajectory(iteration_dir=new_directory)
            fresh.append(step=1, action={}, reward=1.0, observation=[])
            assert os.getxattr(new_directory / marker.name, access_name) == inherited
            original_acl = os.getxattr
            failed = []

            def unavailable_acl(target, attribute, *args, **kwargs):
                same = (
                    os.path.samestat(os.fstat(target), shared_marker.stat())
                    if isinstance(target, int)
                    else Path(target) == shared_marker
                )
                if attribute == access_name and same and not failed:
                    failed.append(True)
                    raise OSError(errno.EIO, "ACL unavailable")
                return original_acl(target, attribute, *args, **kwargs)

            committed_marker = shared_marker.read_bytes()
            with monkeypatch.context() as boundary:
                boundary.setattr(os, "getxattr", unavailable_acl)
                with pytest.raises(OSError, match="ACL unavailable"):
                    shared.append(step=3, action={}, reward=3.0, observation=[])
            assert failed
            assert shared_marker.read_bytes() == committed_marker
            assert [record.step for record in Trajectory.load(shared_directory).records()] == [1, 2]
            shared.append(step=3, action={}, reward=3.0, observation=[])
            assert [record.step for record in shared.records()] == [1, 2, 3]
            assert os.getxattr(shared_marker, access_name) == expected_acl

            for selected, selected_marker, operation_name, next_step in [
                (shared, shared_marker, "setxattr", 4),
                (without_acl, plain_marker, "removexattr", 3),
            ]:
                operation = getattr(os, operation_name)
                failed_changes = []
                descriptor_arguments = []

                def unavailable_change(
                    target,
                    attribute,
                    *args,
                    original=operation,
                    failures=failed_changes,
                    descriptors=descriptor_arguments,
                    **kwargs,
                ):
                    descriptors.append(isinstance(target, int))
                    if isinstance(target, int):
                        assert stat.S_ISREG(os.fstat(target).st_mode)
                    if attribute == access_name and not failures:
                        failures.append(True)
                        raise OSError(errno.EIO, "ACL update unavailable")
                    return original(target, attribute, *args, **kwargs)

                previous_marker = selected_marker.read_bytes()
                with monkeypatch.context() as boundary:
                    boundary.setattr(os, operation_name, unavailable_change)
                    with pytest.raises(OSError, match="ACL update unavailable"):
                        selected.append(step=next_step, action={}, reward=float(next_step), observation=[])
                assert failed_changes and descriptor_arguments and all(descriptor_arguments)
                assert selected_marker.read_bytes() == previous_marker
                assert [record.step for record in Trajectory.load(selected_marker.parent).records()] == list(
                    range(1, next_step)
                )
                selected.append(step=next_step, action={}, reward=float(next_step), observation=[])
                assert [record.step for record in selected.records()] == list(range(1, next_step + 1))
        with monkeypatch.context() as boundary:
            for operation_name in ("getxattr", "setxattr", "removexattr"):
                boundary.delattr(os, operation_name, raising=False)
            portable_directory = tmp_path / "without-acl-apis"
            portable = Trajectory(iteration_dir=portable_directory)
            portable.append(step=1, action={}, reward=1.0, observation=[])
            portable_marker = portable_directory / marker.name
            portable_marker.chmod(0o640)
            portable.append(step=2, action={}, reward=2.0, observation=[])
            assert stat.S_IMODE(portable_marker.stat().st_mode) == 0o640
            assert [record.step for record in Trajectory.load(portable_directory).records()] == [1, 2]
    finally:
        os.umask(previous)


def test_overlapping_append_refuses_without_blocking_other_serial_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = Trajectory(iteration_dir=tmp_path / "history")
    writer.append(step=1, action={"x": 1}, reward=1.0, observation=[])
    entered = threading.Event()
    release = threading.Event()
    original = io.open

    def pause_core(file, mode="r", *args, **kwargs):
        if file == writer.output_path and "a" in mode and not entered.is_set():
            entered.set()
            if not release.wait(10):
                raise TimeoutError("owner append was not released")
        return original(file, mode, *args, **kwargs)

    monkeypatch.setattr(io, "open", pause_core)
    with ThreadPoolExecutor(max_workers=1) as pool:
        owner = pool.submit(writer.append, step=2, action={"x": 2}, reward=2.0, observation=[])
        try:
            assert entered.wait(10)
            with pytest.raises(RuntimeError):
                writer.append(step=2, action={"x": 2}, reward=2.0, observation=[])
            other = Trajectory(iteration_dir=tmp_path / "independent")
            other.append(step=1, action={}, reward=1.0, observation=[])
            assert [record.step for record in other.records()] == [1]
            for frame in [None, writer.dataframe]:
                memory = Trajectory(iteration_dir=tmp_path / "memory", dataframe=frame)
                for copied in [copy.deepcopy(memory), pickle.loads(pickle.dumps(memory))]:
                    assert len(copied) == len(memory)
                    assert copied.dataframe.equals(memory.dataframe)
            assert not (tmp_path / "memory").exists()
        finally:
            release.set()
        owner.result(timeout=10)
    assert [record.step for record in Trajectory.load(tmp_path / "history").records()] == [1, 2]
    retried_row = writer.append(step=2, action={"x": 2}, reward=2.0, observation=[])
    assert retried_row["step"] == 2
    writer.append(step=3, action={"x": 3}, reward=3.0, observation=[])
    assert [record.step for record in Trajectory.load(tmp_path / "history").records()] == [1, 2, 3]


@pytest.mark.parametrize("form", ["serialized-resume", "zero-padded-adopt", "zero-step-adopt"])
def test_serialized_rows_keep_action_identity_and_legacy_step_payload(tmp_path: Path, form: str) -> None:
    directory = tmp_path / "history"
    payload = {"logging": {"note": "quoted\rreturn"}}
    if form == "serialized-resume":
        action: object = "{'x': 1}"
        writer = Trajectory(iteration_dir=directory)
        writer.append(step=1, action=action, reward=1.0, observation=[1.0], **payload)
        assert Trajectory.load(directory).records()[0]["action"] == {"x": 1}
        del writer
        gc.collect()
        reopened = Trajectory(iteration_dir=directory, mode="resume")
    else:
        action = {"x": 1}
        directory.mkdir()
        with (directory / "trajectory.csv").open("w", newline="") as handle:
            rows = csv.writer(handle)
            rows.writerow(["reward", "step", "observation", "action"])
            rows.writerow(["1.0", "0" if form == "zero-step-adopt" else "01", "[1.0]", "{'x': 1}"])
        with (directory / "metadata.csv").open("w", newline="") as handle:
            rows = csv.writer(handle)
            rows.writerow(["logging.note", "step"])
            rows.writerow(["quoted\rreturn", "0" if form == "zero-step-adopt" else "01"])
        reopened = Trajectory(iteration_dir=directory, mode="adopt")
    paths = [reopened.output_path, reopened.metadata_path, directory / ".trajectory.commit.json"]
    before = {path: path.read_bytes() for path in paths}
    if form == "zero-step-adopt":
        repeated = reopened.append(step=0, action=action, reward=1.0, observation=[1.0], **payload)
        assert repeated["step"] == 0
        assert [record.step for record in reopened.records()] == [0]
        assert {path: path.read_bytes() for path in paths} == before
        for invalid_step, invalid_reward in [(False, 1.0), (0, 2.0)]:
            with pytest.raises(ValueError):
                reopened.append(step=invalid_step, action=action, reward=invalid_reward, observation=[1.0], **payload)
            assert {path: path.read_bytes() for path in paths} == before
        fresh = tmp_path / "fresh-zero"
        with pytest.raises(ValueError):
            Trajectory(iteration_dir=fresh).append(step=0, action=action, reward=1.0, observation=[1.0], **payload)
        assert not fresh.exists()
        reopened.append(step=1, action=action, reward=2.0, observation=[2.0], **payload)
        assert [record.step for record in Trajectory.load(directory).records()] == [0, 1]
        assert reopened.output_path.read_bytes().startswith(before[reopened.output_path])
        assert reopened.metadata_path.read_bytes().startswith(before[reopened.metadata_path])
        return
    retried = reopened.append(step=1, action=action, reward=1.0, observation=[1.0], **payload)
    assert retried["step"] == 1
    assert [record["action"] for record in reopened.records()] == [{"x": 1}]
    assert {path: path.read_bytes() for path in paths} == before
    with pytest.raises(ValueError):
        reopened.append(step=1, action=action, reward=2.0, observation=[1.0], **payload)
    assert {path: path.read_bytes() for path in paths} == before
    reopened.append(step=2, action=action, reward=2.0, observation=[2.0], **payload)
    assert [record.step for record in Trajectory.load(directory).records()] == [1, 2]
    if form == "zero-padded-adopt":
        assert reopened.output_path.read_bytes().startswith(before[reopened.output_path])
        assert reopened.metadata_path.read_bytes().startswith(before[reopened.metadata_path])


@pytest.mark.parametrize("seed_rows", [0, 1])
def test_interrupted_acceptance_retries_restore_all_public_views(
    tmp_path: Path, seed_rows: int, request: pytest.FixtureRequest
) -> None:
    source_lines, source_start = inspect.getsourcelines(Trajectory)
    parsed = ast.parse("".join(source_lines))
    parsed_class = next(node for node in parsed.body if isinstance(node, ast.ClassDef))
    definition = next(
        node for node in parsed_class.body if isinstance(node, ast.FunctionDef) and node.name == "_accept_pending"
    )
    boundaries = []
    statements = next((node.body for node in definition.body if isinstance(node, ast.Try)), definition.body)
    for statement in statements:
        mutates = any(
            (isinstance(n, ast.Assign) and any(isinstance(target, ast.Attribute) for target in n.targets))
            or (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in {"append", "setdefault"}
            )
            for n in ast.walk(statement)
        )
        if mutates:
            boundaries.append(("line", source_start + statement.lineno - 1))
    boundaries.append(("return", None))
    assert boundaries
    previous_trace = sys.gettrace()
    for position, (event_kind, boundary_line) in enumerate(boundaries):
        directory = tmp_path / str(position)
        writer = Trajectory(iteration_dir=directory)
        if seed_rows:
            writer.append(step=1, action={"x": 1}, reward=1.0, observation={"metric": 1.0})
        writer.find(action={"x": 1})
        writer.find(action={"x": seed_rows + 1})
        writer.find(step=seed_rows + 1)
        initial_frame = writer.dataframe
        assert len(initial_frame) == seed_rows
        step = seed_rows + 1
        observed = []

        def interrupt(frame, event, arg, expected_event=event_kind, expected_line=boundary_line, seen=observed):
            if (
                frame.f_code.co_filename == trajectory_module.__file__
                and frame.f_code.co_name == definition.name
                and event == expected_event
                and (expected_line is None or frame.f_lineno == expected_line)
            ):
                seen.append((event, frame.f_lineno))
                sys.settrace(previous_trace)
                raise InterruptedError("acceptance interrupted")
            return interrupt

        try:
            sys.settrace(interrupt)
            with pytest.raises(InterruptedError, match="acceptance interrupted"):
                writer.append(step=step, action={"x": step}, reward=float(step), observation={"metric": float(step)})
        finally:
            sys.settrace(previous_trace)
        assert observed
        query_errors = []
        for query in [
            writer.records,
            lambda writer=writer, step=step: writer.find(action={"x": step}),
            lambda writer=writer: writer.dataframe,
        ]:
            try:
                query()
            except Exception as error:
                query_errors.append(type(error).__name__)
        pre_retry_steps = None
        pre_retry_cached = None
        pre_retry_frame = None
        try:
            pre_retry_steps = [record.step for record in writer.records()]
            cached = writer.find(step=step)
            pre_retry_cached = None if cached is None else cached["step"]
            pre_retry_frame = [row["step"] for row in writer.dataframe.to_dict(orient="records")]
        except Exception as error:
            query_errors.append(type(error).__name__)
        request.node.user_properties.append((f"queries-{position}", json.dumps(query_errors)))
        assert query_errors == []
        assert pre_retry_steps in [list(range(1, step)), list(range(1, step + 1))]
        assert pre_retry_frame == pre_retry_steps
        assert pre_retry_cached == (step if step in pre_retry_steps else None)
        retried = writer.append(step=step, action={"x": step}, reward=float(step), observation={"metric": float(step)})
        assert retried["step"] == step, query_errors
        expected = list(range(1, step + 1))
        assert [record.step for record in writer.records()] == expected
        assert list(writer.dataframe["step"]) == expected
        assert len(writer) == step
        matched = writer.find(action={"x": step})
        assert matched is not None and matched["step"] == step
        assert writer.find(action={"x": 999}) is None
        assert [record.step for record in Trajectory.load(directory).records()] == expected
        writer.append(
            step=step + 1, action={"x": step + 1}, reward=float(step + 1), observation={"metric": float(step + 1)}
        )
        assert [record.step for record in writer.records()] == [*expected, step + 1]
        assert list(writer.dataframe["step"]) == [*expected, step + 1]
        matched_next = writer.find(action={"x": step + 1})
        assert matched_next is not None and matched_next["step"] == step + 1
        assert pre_retry_steps is None or pre_retry_cached == (step if step in pre_retry_steps else None)
