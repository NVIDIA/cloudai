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

import toml

from cloudai.core import CommandGenStrategy, Reporter


def test_grid_loads_later_iterations_after_resolving_action(recorded_reader_report):
    reporter: Reporter
    reporter, directory = recorded_reader_report
    steps = reporter.test_scenario.test_runs[0].test.agent_steps
    path = directory / str(steps - 1) / CommandGenStrategy.TEST_RUN_DUMP_FILE_NAME
    dump = toml.load(path)
    dump["test_definition"]["extra_env_vars"] = {"VAR1": "value2"}
    path.write_text(toml.dumps(dump))
    reporter.trs.clear()

    reporter.load_test_runs()

    assert [tr.step for tr in reporter.trs if tr.current_iteration == 1] == list(range(steps))
