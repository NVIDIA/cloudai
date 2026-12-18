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

import datetime
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..results import checked_results, digest, read_json


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _active_steps(job: str) -> list[str]:
    output = subprocess.check_output(
        ["squeue", "--steps", f"--jobs={job}", "--noheader", "--format=%i"], text=True, timeout=10
    )
    return [step for step in output.split() if step not in {f"{job}.batch", f"{job}.extern"}]


class Comparison:
    """Run on the batch host with the standard library, independent of the login virtualenv."""

    def __init__(self) -> None:
        self.job = os.environ["SLURM_JOB_ID"]
        if not self.job.isdecimal():
            raise ValueError("Expected a numeric Slurm allocation ID")
        self.cancelled = ""
        self.cancel_file = Path.cwd() / f"cancel-{self.job}"

    def cancel(self, signum: int, frame: Any) -> None:
        self.cancelled = signal.Signals(signum).name

    def run(self, roots: list[Path]) -> int:
        signal.signal(signal.SIGTERM, self.cancel)
        signal.signal(signal.SIGINT, self.cancel)
        blocked = ""
        for root in roots:
            path = root / "srt_render" / "inputs.json"
            inputs = read_json(path)
            receipt = {
                "identity": inputs["identity"],
                "inputs_sha256": digest(path),
                "job_id": self.job,
                "nodes": os.environ["SLURM_JOB_NODELIST"],
                "state": "not_started",
                "error": blocked or self.cancelled,
            }
            if not receipt["error"]:
                try:
                    self._run_arm(root, inputs, receipt)
                except Exception as exc:
                    receipt["error"] = self.cancelled or receipt["error"] or str(exc) or type(exc).__name__
                    print(f"{root}: {receipt['error']}", file=sys.stderr, flush=True)
                if "start" in receipt:
                    receipt["finish"] = _now()
                    receipt["state"] = "failed" if receipt["error"] else "completed"
            temp = root / "srt_execution.tmp"
            temp.write_text(json.dumps(receipt, indent=2))
            temp.replace(root / "srt_execution.json")
            if receipt["state"] == "completed":
                # Legacy readers only check the lookup ID. Never expose partial rows through it.
                (root / "srt_job_id.txt").write_text(self.job + "\n")
            if receipt["error"]:
                blocked = "Not started because an earlier execution failed"
        return int(bool(blocked or self.cancelled))

    @staticmethod
    def _verify_inputs(root: Path, inputs: dict[str, Any]) -> None:
        for name, sha in inputs["files"].items():
            if digest(root / name) != sha:
                raise ValueError(f"Prepared input changed: {name}")
        repo = inputs["repo"]
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True, timeout=10)
        if revision.strip() != inputs["revision"]:
            raise ValueError("SRT checkout changed after render")
        subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", "src", "pyproject.toml"], cwd=repo, check=True, timeout=15
        )

    @staticmethod
    def _terminate(child: subprocess.Popen, timeout: int) -> None:
        # Bash forwards TERM once the orchestrator has started.
        child.terminate()
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        else:
            # Startup tools (flock/uv) can outlive the shell before its trap is set.
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)

    def _run_arm(self, root: Path, inputs: dict[str, Any], receipt: dict[str, Any]) -> None:
        self._verify_inputs(root, inputs)
        budget = inputs["seconds"]
        if int(os.environ["SLURM_JOB_END_TIME"]) - time.time() < budget + inputs["cleanup_seconds"]:
            raise RuntimeError("Insufficient allocation time for this execution")
        if self.cancelled or self.cancel_file.exists():
            raise RuntimeError(self.cancelled or "Allocation cancellation requested")
        job_dir = root / "srt_slurm_outputs" / self.job
        if job_dir.exists():
            raise ValueError("Refusing to reuse an existing SRT job directory")
        deadline = time.monotonic() + budget
        with (root / "stdout.txt").open("w") as out, (root / "stderr.txt").open("w") as err:
            receipt["start"] = _now()
            with subprocess.Popen(
                ["bash", str(root / "run_srtctl.sh")], stdout=out, stderr=err, start_new_session=True
            ) as child:
                while child.poll() is None:
                    if self.cancelled or time.monotonic() >= deadline:
                        receipt["error"] = self.cancelled or "SRT execution deadline exceeded"
                        self._terminate(child, inputs["cleanup_seconds"])
                        break
                    time.sleep(0.25)
                receipt["exit_code"] = child.returncode
        cleanup = read_json(job_dir / "cleanup.json")
        receipt["reaped"] = cleanup.get("job_id") == self.job and cleanup.get("reaped") is True
        receipt["steps"] = _active_steps(self.job)
        if receipt["error"] or self.cancelled:
            raise RuntimeError(self.cancelled or receipt["error"])
        if child.returncode:
            raise RuntimeError(f"SRT exited with status {child.returncode}")
        if not receipt["reaped"] or receipt["steps"]:
            raise RuntimeError("SRT cleanup not confirmed")
        checked_results(root, self.job)


if __name__ == "__main__":
    sys.exit(Comparison().run([Path(arg) for arg in sys.argv[1:]]))
