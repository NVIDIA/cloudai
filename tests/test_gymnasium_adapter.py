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

import copy
import gc
import pickle
import subprocess
import sys
import weakref
from pathlib import Path

import pytest

from cloudai.configurator import Trajectory
from cloudai.core import CloudAIGymEnv, GymnasiumAdapter, RewardOverrides, TestRun, TestScenario
from cloudai.systems.standalone import StandaloneRunner, StandaloneSystem
from cloudai.workloads.sleep import SleepCmdArgs, SleepTestDefinition


@pytest.fixture
def serial_adapter(tmp_path: Path):
    def create():
        test = SleepTestDefinition(
            name="serial", description="serial owner", test_template_name="SleepTest", cmd_args=SleepCmdArgs()
        )
        run = TestRun(name="serial", test=test, num_nodes=1, nodes=[])
        system = StandaloneSystem(name="serial", install_path=tmp_path / "install", output_path=tmp_path / "results")
        runner = StandaloneRunner(
            "dry-run", system, TestScenario(name="serial", test_runs=[run]), tmp_path / "scenario"
        )
        env = CloudAIGymEnv(run, runner, RewardOverrides())
        return GymnasiumAdapter(env), env

    return create


def test_serial_copies_keep_the_live_adapter_and_writer(serial_adapter) -> None:
    adapter, env = serial_adapter()
    copied = (pickle.loads(pickle.dumps(adapter)), copy.deepcopy(adapter))
    assert all(value is adapter for value in copied)
    env.trajectory.append(step=1, action={}, reward=1.0, observation=[1.0])
    with pytest.raises(RuntimeError):
        Trajectory(iteration_dir=env.iteration_dir).append(step=2, action={}, reward=2.0, observation=[2.0])
    assert [record.step for record in Trajectory.load(env.iteration_dir).records()] == [1]


def test_serial_adapter_reference_refuses_a_foreign_process(serial_adapter, tmp_path: Path) -> None:
    adapter, _env = serial_adapter()
    payload = pickle.dumps(adapter)
    result = subprocess.run(
        [sys.executable, "-c", "import pickle, sys; pickle.loads(sys.stdin.buffer.read())"],
        input=payload,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert b"RuntimeError" in result.stderr and b"original process" in result.stderr

    program = """import pickle
import sys
from pathlib import Path
from cloudai.core import CloudAIGymEnv, GymnasiumAdapter, RewardOverrides, TestRun, TestScenario
from cloudai.systems.standalone import StandaloneRunner, StandaloneSystem
from cloudai.workloads.sleep import SleepCmdArgs, SleepTestDefinition


def main():
    root = Path(sys.argv[1])
    test = SleepTestDefinition(
        name="foreign", description="foreign owner", test_template_name="SleepTest", cmd_args=SleepCmdArgs()
    )
    run = TestRun(name="foreign", test=test, num_nodes=1, nodes=[])
    system = StandaloneSystem(name="foreign", install_path=root / "install", output_path=root / "results")
    runner = StandaloneRunner("dry-run", system, TestScenario(name="foreign", test_runs=[run]), root / "scenario")
    env = CloudAIGymEnv(run, runner, RewardOverrides())
    adapter = GymnasiumAdapter(env)
    sys.stdout.buffer.write(pickle.dumps(adapter))


if __name__ == "__main__":
    main()
"""
    created = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path / "foreign")], capture_output=True, timeout=30, check=False
    )
    assert created.returncode == 0, created.stderr.decode()
    with pytest.raises(RuntimeError, match="original process"):
        pickle.loads(created.stdout)


def test_serial_adapter_reference_refuses_an_expired_owner(serial_adapter) -> None:
    adapter, env = serial_adapter()
    payload = pickle.dumps(adapter)
    reference = weakref.ref(adapter)
    del adapter, env
    gc.collect()
    assert reference() is None
    with pytest.raises(RuntimeError):
        pickle.loads(payload)
