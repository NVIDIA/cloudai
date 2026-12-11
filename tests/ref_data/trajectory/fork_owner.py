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


import errno
import fcntl
import gc
import json
import os
import select
import sys
import threading
from pathlib import Path

from cloudai.configurator import Trajectory


def child_report(owner, memory, channels, mode, activation_rejected=None, inherited_descriptor=-1):
    reading, writing, stop_reading, stopping = channels
    os.close(reading)
    os.close(stopping)
    result: dict[str, object]
    try:
        if mode == "active":
            try:
                owner[0].append(step=2, action={"x": 2}, reward=2.0, observation=[2.0])
            except RuntimeError:
                rejected = True
            else:
                rejected = False
            memory.append(step=1, action={}, reward=1.0, observation=[])
            result = {"child_write_rejected": rejected, "child_memory_rows": len(memory)}
        elif mode == "first-hook":
            try:
                os.fstat(inherited_descriptor)
            except OSError as error:
                if error.errno != errno.EBADF:
                    raise
                closed = True
            else:
                closed = False
            result = {"child_without_append": True, "inherited_descriptor_closed": closed}
        else:
            result = {"child_without_append": True}
            if mode == "activating":
                result["inherited_activation_rejected"] = activation_rejected
    except Exception as error:
        result = {"worker_error": repr(error)}
    os.write(writing, json.dumps(result).encode())
    os.close(writing)
    os.read(stop_reading, 1)
    os.close(stop_reading)


def parent_report(owner, memory, channels, child, directory, mode):
    reading, writing, stop_reading, stopping = channels
    os.close(writing)
    os.close(stop_reading)
    try:
        ready, _, _ = select.select([reading], [], [], 10)
        if not ready:
            raise RuntimeError("fork child did not report its public operation")
        result = json.loads(os.read(reading, 65536))
        if mode != "before-fork-gc":
            try:
                competing = Trajectory(iteration_dir=directory, mode="resume")
            except RuntimeError:
                result["parent_lock_held"] = True
            else:
                result["parent_lock_held"] = False
                del competing
                gc.collect()
            owner.clear()
            gc.collect()
        try:
            resumed = Trajectory(iteration_dir=directory, mode="resume")
        except RuntimeError:
            result["parent_release_allows_resume"] = False
        else:
            result["parent_release_allows_resume"] = True
            result["parent_rows_after_resume"] = [record.step for record in resumed.records()]
            del resumed
            gc.collect()
        result["child_alive_until_release"] = os.waitpid(child, os.WNOHANG) == (0, 0)
        result["parent_memory_rows"] = len(memory)
    finally:
        os.close(reading)
        try:
            os.write(stopping, b"x")
        finally:
            os.close(stopping)
            _, status = os.waitpid(child, 0)
    result["child_exit"] = os.waitstatus_to_exitcode(status)
    print(json.dumps(result))


def cross_gate_report(root):
    first_entered = threading.Event()
    fork_phase = threading.Event()
    second_completed = threading.Event()
    keepers = []
    errors = []
    opened = os.open

    def pause_first(path, flags, mode=0o777, *args, **kwargs):
        descriptor = opened(path, flags, mode, *args, **kwargs)
        if Path(path) == root / "A" / ".trajectory.lock":
            first_entered.set()
            if second_completed.wait(1):
                if not fork_phase.wait(5):
                    raise RuntimeError("fork callback did not reach the observed phase")
                print("parallel activation and fork callback observed", file=sys.stderr, flush=True)
            keepers.clear()
            gc.collect()
        return descriptor

    def activate_first():
        try:
            first = Trajectory(iteration_dir=root / "A")
            first.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
        except Exception as error:
            errors.append(repr(error))

    os.open = pause_first
    try:
        thread = threading.Thread(target=activate_first)
        thread.start()
        if not first_entered.wait(5):
            raise RuntimeError("first activation did not reach descriptor acquisition")
        os.register_at_fork(before=fork_phase.set)
        second = Trajectory(iteration_dir=root / "B")
        second.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
        keepers.append(second)
        del second
        second_completed.set()
        child = os.fork()
        if child == 0:
            return
        _, status = os.waitpid(child, 0)
        thread.join(5)
        if thread.is_alive() or errors:
            raise RuntimeError(f"independent activation did not finish: {errors}")
        print(
            json.dumps(
                {
                    "cross_gate_completed": True,
                    "A_rows": [record.step for record in Trajectory.load(root / "A").records()],
                    "B_rows": [record.step for record in Trajectory.load(root / "B").records()],
                    "child_exit": os.waitstatus_to_exitcode(status),
                }
            )
        )
    finally:
        os.open = opened


def activate_owner(owner, memory, channels, mode):
    child = None
    if mode == "activating":
        original_lock = fcntl.flock

        def fork_after_lock(descriptor, operation):
            nonlocal child
            original_lock(descriptor, operation)
            if operation & fcntl.LOCK_EX and child is None:
                child = os.fork()

        fcntl.flock = fork_after_lock
    activation_rejected = None
    try:
        owner[0].append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
    except Exception as error:
        if mode != "activating" or child != 0:
            raise
        activation_rejected = isinstance(error, RuntimeError)
    if mode == "activating" and child == 0:
        child_report(owner, memory, channels, mode, activation_rejected)
        return 0
    return child


def first_activation_fork_report(root):
    directory = root / "history"
    reading, writing = os.pipe()
    stop_reading, stopping = os.pipe()
    channels = (reading, writing, stop_reading, stopping)
    entered = threading.Event()
    release = threading.Event()
    forked = threading.Event()
    owner = []
    memory = Trajectory(iteration_dir=root / "child-memory")
    failures = []
    observed = []
    opened = os.open

    def pause(path, flags, mode=0o777, *args, **kwargs):
        descriptor = opened(path, flags, mode, *args, **kwargs)
        if Path(path) == directory / ".trajectory.lock":
            observed.append(descriptor)
            entered.set()
            if not release.wait(6):
                raise TimeoutError("first descriptor was not released")
        return descriptor

    def activate():
        try:
            writer = Trajectory(iteration_dir=directory)
            writer.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
            owner.append(writer)
        except Exception as error:
            failures.append(repr(error))

    thread = threading.Thread(target=activate)

    def before():
        thread.start()
        if not entered.wait(5):
            raise TimeoutError("first activation did not acquire its descriptor")

    def unblock():
        forked.wait(2)
        release.set()

    os.register_at_fork(before=before, after_in_parent=forked.set)
    releaser = threading.Thread(target=unblock)
    releaser.start()
    os.open = pause
    try:
        child = os.fork()
        if child == 0:
            os.open = opened
            child_report(owner, memory, channels, "first-hook", inherited_descriptor=observed[0])
            return
        release.set()
        releaser.join(6)
        thread.join(6)
        assert not thread.is_alive() and not failures, failures
        parent_report(owner, memory, channels, child, directory, "first-hook")
    finally:
        os.open = opened
        release.set()


def main():
    directory = Path(sys.argv[1]) / "history"
    mode = sys.argv[2] if len(sys.argv) > 2 else "active"
    if mode == "cross-gate":
        cross_gate_report(directory.parent)
        return
    if mode == "first-hook":
        first_activation_fork_report(directory.parent)
        return
    reading, writing = os.pipe()
    stop_reading, stopping = os.pipe()
    channels = (reading, writing, stop_reading, stopping)
    owner = [Trajectory(iteration_dir=directory)]
    memory = Trajectory(iteration_dir=directory / "child-memory")
    if mode == "before-fork-gc":

        def release_owner():
            owner.clear()
            gc.collect()

        os.register_at_fork(before=release_owner)
    child = activate_owner(owner, memory, channels, mode)
    if child == 0:
        return
    if child is None:
        child = os.fork()
        if child == 0:
            child_report(owner, memory, channels, mode)
            return
    parent_report(owner, memory, channels, child, directory, mode)


if __name__ == "__main__":
    main()
