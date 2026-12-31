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
import os
import re
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path

STARTED = re.compile(r"Started rank (\d+) \(PID (\d+)\) for phase (\d+)")
EXITED = re.compile(r"Phase (\d+) finished: rank (\d+) exited \(PID (\d+)\)")
READY = re.compile(r"Phase (\d+): ready for joining ranks")


class Launcher:
    """Follow the driver's Store admission protocol without importing its GPU runtime."""

    def __init__(self, spec):
        self.spec = spec
        self.output = Path(spec["output"])
        nodes = (
            spec["nodes"]
            or subprocess.check_output(
                ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True
            ).split()
        )
        self.nodes = nodes[: spec["nnodes"]]
        if len(self.nodes) != spec["nnodes"]:
            raise ValueError("Allocation does not contain the requested nodes")
        world = sorted(set().union(*spec["plan"]))
        slots = [(node, gpu) for node in self.nodes for gpu in spec["gpu_ids"]]
        if len(world) > len(slots):
            raise ValueError("EPv2 plan exceeds physical GPU capacity")
        self.slots = dict(zip(world, slots, strict=False))
        self.free = set(world)
        self.pending = []
        previous = {}
        for phase, ranks in enumerate(spec["plan"]):
            for rank in ranks:
                last = previous.get(rank, -1)
                if last + 1 != phase or last == -1:
                    self.pending.append((last + 1, rank, phase))
                previous[rank] = phase
        self.phase = 0
        self.launches = []
        self.selector = selectors.DefaultSelector()
        self.inflight = None

    def launch_available(self):
        if self.inflight is not None:
            return
        eligible = sorted((rank, first, free) for free, rank, first in self.pending if free <= self.phase)
        if not eligible or eligible[0][0] not in self.free:
            return
        # Keep Store claims stable while srun starts: the current phase must need an unadmitted worker.
        if not any(first <= self.phase for _, first, _ in eligible):
            return
        node = self.slots[eligible[0][0]][0]
        batch = []
        for rank, first, free in eligible:
            if self.slots[rank][0] != node or rank not in self.free:
                break
            batch.append((rank, first, free))
        gpus = [self.slots[rank][1] for rank, _, _ in batch]
        command = [*self.spec["command"], "--num-processes", str(len(batch)), "--master-port", str(self.spec["port"])]
        if self.launches:
            command += ["--master-ip", self.nodes[0]]
        prefix = [
            *self.spec["srun"],
            "--nodes=1",
            "--ntasks=1",
            "--ntasks-per-node=1",
            "--overlap",
            f"--nodelist={node}",
            "bash",
            self.spec["node_script"],
            ",".join(gpus),
            *command,
        ]
        idx = len(self.launches)
        log_path = self.output / f"nixl-ep-v2-launch-{idx}.log"
        launch = {
            "index": idx,
            "node": node,
            "gpus": gpus,
            "expected": [(r, p) for r, p, _ in batch],
            "workers": [],
            "log": log_path.open("wb"),
            "buffer": b"",
            "exit_code": None,
        }
        process = self.start_supervisor(prefix, launch)
        if process.stdout is None:
            raise RuntimeError("EPv2 supervisor output pipe was not created")
        os.set_blocking(process.stdout.fileno(), False)
        self.selector.register(process.stdout, selectors.EVENT_READ, launch)
        self.inflight = launch
        for rank, first, free in batch:
            self.pending.remove((free, rank, first))
            self.free.remove(rank)
        print(f"Starting EPv2 supervisor {idx} on {node}, GPUs {gpus}, ranks {launch['expected']}", flush=True)

    def start_supervisor(self, command, launch):
        process = None
        try:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
            )
            launch["process"] = process
            self.launches.append(launch)
            return process
        except BaseException:
            if process is not None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            launch["log"].close()
            raise

    def handle_line(self, launch, line):
        text = line.decode(errors="replace")
        if match := STARTED.search(text):
            rank, pid, first = map(int, match.groups())
            idx = len(launch["workers"])
            if idx >= len(launch["expected"]) or (rank, first) != tuple(launch["expected"][idx]):
                raise ValueError(f"Unexpected worker admission: {text.strip()}")
            launch["workers"].append({"rank": rank, "pid": pid, "first_phase": first, "gpu": launch["gpus"][idx]})
            if len(launch["workers"]) == len(launch["expected"]):
                self.inflight = None
        if match := EXITED.search(text):
            _, rank, pid = map(int, match.groups())
            if not any(worker["rank"] == rank and worker["pid"] == pid for worker in launch["workers"]):
                raise ValueError("Unexpected worker exit")
            self.free.add(rank)
        if launch["index"] == 0 and (match := READY.search(text)):
            self.phase = max(self.phase, int(match.group(1)))

    def read_output(self, key):
        launch = key.data
        chunk = os.read(key.fileobj.fileno(), 65536)
        if not chunk:
            self.selector.unregister(key.fileobj)
            key.fileobj.close()
            if launch["buffer"]:
                self.handle_line(launch, launch["buffer"])
                launch["buffer"] = b""
            return
        launch["log"].write(chunk)
        launch["log"].flush()
        lines = (launch["buffer"] + chunk).split(b"\n")
        launch["buffer"] = lines.pop()
        for line in lines:
            self.handle_line(launch, line)

    def run(self):
        deadline = time.monotonic() + self.spec["timeout"]
        try:
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("EPv2 launch exceeded its wall-clock timeout")
                self.launch_available()
                for key, _ in self.selector.select(timeout=0.2):
                    self.read_output(key)
                for launch in self.launches:
                    code = launch["process"].poll()
                    launch["exit_code"] = code
                    if code not in (None, 0):
                        raise RuntimeError(f"EPv2 supervisor {launch['index']} exited with {code}; see its log")
                if (
                    self.launches
                    and all(item["exit_code"] == 0 for item in self.launches)
                    and not self.selector.get_map()
                ):
                    if self.pending or any(len(item["workers"]) != len(item["expected"]) for item in self.launches):
                        raise RuntimeError("EPv2 supervisors exited before all requested workers were admitted")
                    return
        finally:
            self.cleanup()

    def cleanup(self):
        for launch in self.launches:
            if launch["process"].poll() is None:
                os.killpg(launch["process"].pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        for launch in self.launches:
            try:
                launch["process"].wait(timeout=max(deadline - time.monotonic(), 0))
            except subprocess.TimeoutExpired:
                os.killpg(launch["process"].pid, signal.SIGKILL)
                launch["process"].wait()
            launch["exit_code"] = launch["process"].returncode
            launch["log"].close()
        manifest = [
            {k: v for k, v in launch.items() if k not in {"process", "log", "buffer"}} for launch in self.launches
        ]
        (self.output / "nixl-ep-v2-launches.json").write_text(json.dumps(manifest, indent=2) + "\n")
        self.selector.close()


def on_signal(signum, frame):
    del frame
    raise RuntimeError(f"EPv2 launcher received signal {signum}")


if __name__ == "__main__":
    output = Path(sys.argv[1]).parent
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, on_signal)
    code = 1
    try:
        Launcher(json.loads(Path(sys.argv[1]).read_text())).run()
        code = 0
    except Exception as error:
        print(f"NIXL EPv2 launch failed: {error}", file=sys.stderr, flush=True)
    finally:
        (output / "nixl-ep-v2-exit-code.txt").write_text(f"{code}\n")
    sys.exit(code)
