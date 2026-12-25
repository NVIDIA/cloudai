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
import shlex
import sys
from pathlib import Path
from typing import cast

from cloudai.systems.slurm import SlurmCommandGenStrategy
from cloudai.util import parse_time_limit
from cloudai.workloads.nixl_ep_v2.nixl_ep_v2 import (
    EXIT_CODE_FILE,
    PLAN_FILE,
    RESULTS_FILE,
    NixlEPV2TestDefinition,
    parse_plan,
)


class NixlEPV2SlurmCommandGenStrategy(SlurmCommandGenStrategy):
    """Schedule supervisor batches on physical GPU slots as ranks leave and rejoin."""

    @property
    def tdef(self) -> NixlEPV2TestDefinition:
        return cast(NixlEPV2TestDefinition, self.test_run.test)

    def image_path(self) -> str | None:
        return str(self.tdef.docker_image.installed_path)

    def _container_mounts(self) -> list[str]:
        return []

    def gen_srun_success_check(self) -> str:
        script = (
            "import sys; from pathlib import Path; from cloudai.core import TestRun; "
            "from cloudai.workloads.nixl_ep_v2 import NixlEPV2TestDefinition; "
            "test = NixlEPV2TestDefinition.model_validate_json(sys.argv[1]); "
            "run = TestRun(name='epv2-hook', test=test, nodes=[], num_nodes=int(sys.argv[2]), "
            "output_path=Path(sys.argv[3])); "
            "print(int(test.was_run_successful(run).is_successful))"
        )
        return shlex.join(
            [
                sys.executable,
                "-c",
                script,
                self.tdef.model_dump_json(),
                str(self.test_run.nnodes),
                str(self.test_run.output_path),
            ]
        )

    def generate_test_command(self) -> list[str]:
        args = self.tdef.cmd_args
        parts = [args.python_executable, "-u", args.elastic_script, "--num-processes", str(args.num_processes_per_node)]
        parts.extend(["--plan", str((self.test_run.output_path / PLAN_FILE).absolute())])
        excluded = {
            "docker_image_url",
            "elastic_script",
            "python_executable",
            "num_processes_per_node",
            "plan",
            "store_port",
            "max_scaleup_ranks",
        }
        for name, value in args.model_dump(exclude=excluded).items():
            option = "--" + name.replace("_", "-")
            if value is True:
                parts.append(option)
            elif value is not False and value is not None and value != "":
                parts.extend([option, str(value)])
        for option, value in self.tdef.extra_cmd_args.items():
            parts.append(option)
            if value:
                parts.append(value)
        plan = parse_plan(str(args.plan))
        if not isinstance(args.max_scaleout_ranks, int) or not isinstance(args.max_scaleup_ranks, int):
            raise ValueError("EPv2 command generation requires resolved topology maxima")
        if args.max_scaleout_ranks < 1:
            raise ValueError("EPv2 max_scaleout_ranks must be positive")
        positions = args.max_scaleup_ranks or (
            max(rank for phase in plan for rank in phase) // args.max_scaleout_ranks + 1
        )
        parts.extend(["--max-scaleup-ranks", str(positions)])
        # CloudAI owns the result location, including when users supply extra driver options.
        parts.extend(["--save-output", str((self.test_run.output_path / RESULTS_FILE).absolute())])
        return [shlex.join(parts)]

    def _gen_srun_command(self) -> str:
        output = self.test_run.output_path.absolute()
        plan = parse_plan(str(self.tdef.cmd_args.plan))
        (output / PLAN_FILE).write_text(json.dumps(plan) + "\n")
        env_path = self._write_env_vars_script()
        num_nodes, nodes = self.get_cached_nodes_spec()
        count = self.tdef.cmd_args.num_processes_per_node
        if not isinstance(count, int):
            raise ValueError("EPv2 command generation requires a resolved worker count")
        if len(set().union(*plan)) > num_nodes * count:
            raise ValueError("EPv2 plan exceeds the allocated physical GPU capacity")
        seconds = int(parse_time_limit(self.test_run.time_limit).total_seconds()) if self.test_run.time_limit else 600
        node_script = output / "nixl-ep-v2-node.sh"
        node_script.write_text(
            "#!/bin/bash\n"
            f"source {shlex.quote(str(env_path))}\n"
            "unset PYTHONOPTIMIZE\n"
            'export CUDA_VISIBLE_DEVICES="$1"\n'
            "shift\n"
            'exec "$@"\n'
        )
        runtime = output / "nixl-ep-v2-launch.py"
        runtime.write_text((Path(__file__).parent / "runtime" / "launch.py").read_text())
        gpu_ids = str(self.final_env_vars.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(count))))).split(",")
        if len(gpu_ids) < count:
            raise ValueError("CUDA_VISIBLE_DEVICES contains fewer GPUs than num_processes_per_node")
        spec = {
            "output": str(output),
            "plan": plan,
            "nnodes": num_nodes,
            "nodes": nodes,
            "gpu_ids": gpu_ids[:count],
            "port": self.tdef.cmd_args.store_port,
            "timeout": max(seconds, 1),
            "command": shlex.split(" ".join([*self.gen_nsys_command(), *self.generate_test_command()])),
            "srun": shlex.split(" ".join(self.gen_srun_prefix(use_pretest_extras=True, with_num_nodes=False))),
            "node_script": str(node_script),
        }
        spec_path = output / "nixl-ep-v2-launch.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n")
        return (
            f"rm -f {shlex.quote(str(output / RESULTS_FILE))} {shlex.quote(str(output / EXIT_CODE_FILE))}\n"
            f"{shlex.quote(sys.executable)} {shlex.quote(str(runtime))} {shlex.quote(str(spec_path))} "
            f">> {shlex.quote(str(output / 'stdout.txt'))} 2>> {shlex.quote(str(output / 'stderr.txt'))}"
        )
