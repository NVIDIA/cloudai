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

from __future__ import annotations

import logging
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from cloudai.core import METRIC_ERROR, MetricValue, ReportGenerationStrategy
from cloudai.util.lazy_imports import lazy

if TYPE_CHECKING:
    import pandas as pd


COLUMNS = {
    "Size": "size",
    "Bandwidth (MB/s)": "mb_sec",
    "MB/s": "mb_sec",
    "Messages/s": "messages_sec",
    "Avg Latency(us)": "avg_lat",
    "Latency (us)": "avg_lat",
    "Pure Comm.(us)": "avg_lat",
}


def _parse_header(line: str) -> dict[str, int]:
    """Return the position of each known column, or an empty dict if the line has no metric column."""
    names = re.split(r"\s{2,}", line.strip().removeprefix("#").strip())
    positions = {COLUMNS[name]: index for index, name in enumerate(names) if name in COLUMNS}
    return positions if positions.keys() - {"size"} else {}


def _parse_data_row(line: str, positions: dict[str, int]) -> dict[str, float] | None:
    """
    Return the values of the known columns, or None if the line is not a data row.

    Barrier benchmarks send no data and print no size, so their size is 0.
    """
    parts = line.split()
    try:
        size = int(parts[positions["size"]]) if "size" in positions else 0
        return {"size": size} | {name: float(parts[index]) for name, index in positions.items() if name != "size"}
    except (IndexError, ValueError):
        return None


@cache
def extract_osu_bench_data(stdout_file: Path) -> pd.DataFrame:
    if not stdout_file.exists():
        logging.debug(f"{stdout_file} not found")
        return lazy.pd.DataFrame()

    data: list[dict[str, float]] = []
    positions: dict[str, int] = {}

    for line in stdout_file.read_text().splitlines():
        if not positions:
            positions = _parse_header(line)
        elif row := _parse_data_row(line, positions):
            data.append(row)
            if "size" not in positions:
                break

    if not positions:
        return lazy.pd.DataFrame()

    metrics = [name for name in positions if name != "size"]
    df = lazy.pd.DataFrame(data, columns=lazy.pd.Index(["size", *metrics]))
    return df.astype({"size": int, **dict.fromkeys(metrics, float)})


class OSUBenchReportGenerationStrategy(ReportGenerationStrategy):
    """Report generation strategy for OSU Bench."""

    metrics: ClassVar[list[str]] = ["default", "avg_lat"]

    @property
    def results_file(self) -> Path:
        return self.test_run.output_path / "stdout.txt"

    def can_handle_directory(self) -> bool:
        df = extract_osu_bench_data(self.results_file)
        return not df.empty

    def get_metric(self, metric: str) -> MetricValue:
        if metric not in self.metrics:
            return METRIC_ERROR

        df = extract_osu_bench_data(self.results_file)
        if df.empty or "avg_lat" not in df.columns:
            return METRIC_ERROR

        return float(lazy.np.mean(df["avg_lat"]))

    def generate_report(self) -> None:
        df = extract_osu_bench_data(self.results_file)
        if df.empty:
            return

        df.to_csv(self.test_run.output_path / "osu_bench.csv", index=False)
