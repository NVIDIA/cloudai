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

import re
from functools import cache
from io import TextIOWrapper
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, List, Optional, Tuple

from cloudai.core import METRIC_ERROR, MetricValue, System, TestRun
from cloudai.report_generator.tool.bokeh_report_tool import BokehReportTool
from cloudai.report_generator.tool.csv_report_tool import CSVReportTool
from cloudai.report_generator.util import add_human_readable_sizes
from cloudai.util.lazy_imports import lazy

from .report_generation_strategy import NcclTestReportGenerationStrategy

if TYPE_CHECKING:
    import pandas as pd


NUMERIC_DATA_COLUMNS = [
    "Size (B)",
    "Time (us) Out-of-place",
    "Algbw (GB/s) Out-of-place",
    "Busbw (GB/s) Out-of-place",
    "Time (us) In-place",
    "Algbw (GB/s) In-place",
    "Busbw (GB/s) In-place",
]
TIME_DATA_COLUMNS = [
    "Time (us) Out-of-place",
    "Time (us) In-place",
]


def _table_columns(header: str) -> Optional[List[int]]:
    """
    Map one nccl-tests table header to the columns the report consumes.

    nccl-tests prints the standard measurements twice (out-of-place, then in-place) and appends
    more columns with -I, -S and -U, so the indices have to come from the header instead of a
    fixed column count. Only columns before the second ``#wrong`` are used, so the two-token
    ``timestamp`` column and the trailing tuning columns never shift them.
    """
    tokens = re.split(r"\s+", header.strip().lstrip("#").strip())

    def first(*names: str) -> Optional[int]:
        return next((index for index, token in enumerate(tokens) if token in names), None)

    size = first("size")
    count = first("count")
    type_ = first("type")
    redop = first("redop")
    root = first("root")
    if size is None or count is None or type_ is None or redop is None or root is None:
        return None

    times = [index for index, token in enumerate(tokens) if token in ("time", "cputime")]
    algbw = [index for index, token in enumerate(tokens) if token == "algbw"]
    busbw = [index for index, token in enumerate(tokens) if token == "busbw"]
    wrong = [index for index, token in enumerate(tokens) if token == "#wrong"]
    if min(len(times), len(algbw), len(busbw), len(wrong)) < 2:
        return None

    return [
        size,
        count,
        type_,
        redop,
        root,
        times[0],
        algbw[0],
        busbw[0],
        wrong[0],
        times[1],
        algbw[1],
        busbw[1],
        wrong[1],
    ]


def _parse_data_rows(file: TextIOWrapper) -> List[List[str]]:
    parsed_data_rows: List[List[str]] = []
    columns: Optional[List[int]] = None
    for line in file:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            table_columns = _table_columns(line)
            if table_columns is not None:
                columns = table_columns
            continue
        if columns is None or not re.match(r"^\d", line):
            continue
        parts = re.split(r"\s+", line)
        if len(parts) <= max(columns):
            continue
        parsed_data_rows.append([parts[index] for index in columns])
    return parsed_data_rows


def _parse_device_info(file: TextIOWrapper) -> Tuple[int, str, int]:
    device_indices: dict = {}
    gpu_type: str = "Unknown"
    num_ranks: int = 0

    for line in file:
        if "Rank" in line and "device" in line and "NVIDIA" in line:
            num_ranks += 1

            if match := re.search(r"on\s+([\w\d\-.]+)\s+device\s+(\d+)", line):
                host, device_index = match.groups()
                device_indices[host] = max(device_indices.get(host, -1), int(device_index))

            if match := re.search(r"NVIDIA\s+(.+?)(?=\s*$|\s+\[|\s+device)", line):
                gpu_type = match.group(1).strip()

    num_devices_per_node: int = max(device_indices.values(), default=-1) + 1 if device_indices else 0
    return num_devices_per_node, gpu_type, num_ranks


@cache
def extract_nccl_data(stdout_path: Path) -> Tuple[List[List[str]], str, int, int]:
    parsed_data_rows: List[List[str]] = []
    gpu_type: str = "Unknown"
    num_ranks: int = 0
    num_devices_per_node: int = 0

    if not stdout_path.is_file():
        return parsed_data_rows, gpu_type, num_devices_per_node, num_ranks

    with stdout_path.open("r", encoding="utf-8") as file:
        parsed_data_rows = _parse_data_rows(file)
        file.seek(0)
        num_devices_per_node, gpu_type, num_ranks = _parse_device_info(file)

    return parsed_data_rows, gpu_type, num_devices_per_node, num_ranks


class NcclTestPerformanceReportGenerationStrategy(NcclTestReportGenerationStrategy):
    """Strategy for generating performance reports from NCCL test outputs."""

    metrics: ClassVar[list[str]] = [
        "default",
        "latency-in-place",
        "latency-out-of-place",
        "max-busbw-in-place",
        "max-busbw-out-of-place",
    ]

    def __init__(self, system: System, tr: TestRun) -> None:
        super().__init__(system, tr)

    def generate_report(self) -> None:
        df: pd.DataFrame = self._extract_data()
        if df.empty:
            return

        self._generate_csv_report(df)
        self._generate_bokeh_report(df)

    def _parse_stdout(self) -> Tuple[List[List[str]], str, int, int]:
        return extract_nccl_data(self.test_run.output_path / "stdout.txt")

    def _extract_data(self) -> pd.DataFrame:
        parsed_data_rows, gpu_type, num_devices_per_node, num_ranks = self._parse_stdout()
        if not parsed_data_rows:
            return lazy.pd.DataFrame()

        df: pd.DataFrame = lazy.pd.DataFrame(
            parsed_data_rows,
            columns=[
                "Size (B)",
                "Count",
                "Type",
                "Redop",
                "Root",
                "Time (us) Out-of-place",
                "Algbw (GB/s) Out-of-place",
                "Busbw (GB/s) Out-of-place",
                "#Wrong Out-of-place",
                "Time (us) In-place",
                "Algbw (GB/s) In-place",
                "Busbw (GB/s) In-place",
                "#Wrong In-place",
            ],
        )

        df["GPU Type"] = gpu_type
        df["Devices per Node"] = num_devices_per_node
        df["Ranks"] = num_ranks

        for col in NUMERIC_DATA_COLUMNS:
            df[col] = lazy.pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=NUMERIC_DATA_COLUMNS).copy()
        if df.empty:
            return df

        df["Size (B)"] = df["Size (B)"].astype(int)
        for col in TIME_DATA_COLUMNS:
            df[col] = df[col].round(2)

        df = add_human_readable_sizes(df, "Size (B)", "Size Human-readable")

        return df

    def _generate_csv_report(self, df: pd.DataFrame) -> None:
        csv_report_tool: CSVReportTool = CSVReportTool(self.test_run.output_path)
        csv_report_tool.set_dataframe(df)
        csv_report_tool.finalize_report(Path("cloudai_nccl_test_csv_report.csv"))

    def _generate_bokeh_report(self, df: pd.DataFrame) -> None:
        report_tool: BokehReportTool = BokehReportTool(self.test_run.output_path)

        line_plots: List[Tuple[str, str, str]] = [
            ("Busbw (GB/s) Out-of-place", "blue", "Out-of-place Bus Bandwidth"),
            ("Busbw (GB/s) In-place", "green", "In-place Bus Bandwidth"),
        ]
        for col_name, color, title in line_plots:
            report_tool.add_log_x_linear_y_multi_line_plot(
                title=f"{self.test_run.name} {title}",
                x_column="Size (B)",
                y_columns=[(col_name, color)],
                x_axis_label="Message Size",
                y_axis_label="Bandwidth (GB/s)",
                df=df,
                sol=self.test_run.sol,
            )

        combined_columns: List[Tuple[str, str]] = [
            ("Busbw (GB/s) Out-of-place", "blue"),
            ("Busbw (GB/s) In-place", "green"),
        ]
        report_tool.add_log_x_linear_y_multi_line_plot(
            title=f"{self.test_run.name} Combined Bus Bandwidth",
            x_column="Size (B)",
            y_columns=combined_columns,
            x_axis_label="Message Size",
            y_axis_label="Bandwidth (GB/s)",
            df=df,
            sol=self.test_run.sol,
        )

        report_tool.finalize_report(Path("cloudai_nccl_test_bokeh_report.html"))

    def get_metric(self, metric: str) -> MetricValue:
        if metric in {"max-busbw-in-place", "max-busbw-out-of-place"} and not (
            self.test_run.test.was_run_successful(self.test_run).is_successful
        ):
            return METRIC_ERROR
        df: pd.DataFrame = self._extract_data()
        if df.empty:
            return METRIC_ERROR

        metrics = {
            "default": ("Time (us) In-place", "mean"),
            "latency-in-place": ("Time (us) In-place", "mean"),
            "latency-out-of-place": ("Time (us) Out-of-place", "mean"),
            "max-busbw-in-place": ("Busbw (GB/s) In-place", "max"),
            "max-busbw-out-of-place": ("Busbw (GB/s) Out-of-place", "max"),
        }
        if metric not in metrics:
            return METRIC_ERROR

        column, reduction = metrics[metric]
        return float(df[column].astype(float).agg(reduction))
