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


import gc
import json
import os
import select
import sys
from pathlib import Path

from cloudai.configurator import Trajectory


def main():
    directory = Path(sys.argv[1]) / "history"
    writer = Trajectory(iteration_dir=directory)
    writer.append(step=1, action={"x": 1}, reward=1.0, observation=[1.0])
    memory = Trajectory(iteration_dir=directory / "child-memory")
    reading, writing = os.pipe()
    stop_reading, stopping = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(reading)
        os.close(stopping)
        try:
            try:
                writer.append(step=2, action={"x": 2}, reward=2.0, observation=[2.0])
            except RuntimeError:
                rejected = True
            else:
                rejected = False
            memory.append(step=1, action={}, reward=1.0, observation=[])
            result = {"child_write_rejected": rejected, "child_memory_rows": len(memory)}
        except BaseException as error:
            result = {"worker_error": repr(error)}
        os.write(writing, json.dumps(result).encode())
        os.close(writing)
        os.read(stop_reading, 1)
        os.close(stop_reading)
        return
    os.close(writing)
    os.close(stop_reading)
    try:
        ready, _, _ = select.select([reading], [], [], 10)
        if not ready:
            raise RuntimeError("fork child did not report its public operation")
        result = json.loads(os.read(reading, 65536))
        try:
            competing = Trajectory(iteration_dir=directory, mode="resume")
        except RuntimeError:
            result["parent_lock_held"] = True
        else:
            result["parent_lock_held"] = False
            del competing
            gc.collect()
        del writer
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
        os.write(stopping, b"x")
        os.close(stopping)
        _, status = os.waitpid(child, 0)
    result["child_exit"] = os.waitstatus_to_exitcode(status)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
