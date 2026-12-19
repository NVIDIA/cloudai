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

import csv
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast

from rich.console import Console
from rich.table import Table

from cloudai.core import METRIC_ERROR, MetricValue, ReportGenerationStrategy, System, TestRun, TestScenario
from cloudai.report_generator.comparison_report import ComparisonReport, ComparisonReportConfig, ComparisonSection
from cloudai.report_generator.groups import GroupedTestRuns
from cloudai.util.lazy_imports import lazy
from cloudai.workloads.nixl_ep_v2.nixl_ep_v2 import NixlEPV2TestDefinition

if TYPE_CHECKING:
    import pandas as pd


def result_rows(tr: TestRun) -> list[dict]:
    tdef = cast(NixlEPV2TestDefinition, tr.test)
    try:
        results = tdef.read_results(tr)
    except (OSError, ValueError, TypeError, KeyError):
        return []
    return results.rows()


class NixlEPV2ReportGenerationStrategy(ReportGenerationStrategy):
    """Keep per-phase, per-rank measurements distinct in CSV and console reports."""

    metrics: ClassVar[list[str]] = [
        "default",
        "pair_payload_gbps",
        "remote_payload_gbps",
        "events.dispatch.avg_us",
        "events.combine.avg_us",
        "events.pair.avg_us",
        "kineto.dispatch.us",
        "kineto.combine.us",
    ]

    def can_handle_directory(self) -> bool:
        return bool(result_rows(self.test_run))

    def generate_report(self) -> None:
        rows = result_rows(self.test_run)
        if not rows:
            return
        path = self.test_run.output_path / "nixl-ep-v2.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        table = Table(title=f"NIXL EPv2 — {self.test_run.name}")
        for name in ("Phase", "Rank", "Mode", "Metric", "Value"):
            table.add_column(name)
        for row in rows:
            table.add_row(*(str(row[name]) for name in ("Phase", "Rank", "Mode", "Metric", "Value")))
        Console().print(table)

    def get_metric(self, metric: str) -> MetricValue:
        if metric not in self.metrics:
            return METRIC_ERROR
        metric = "pair_payload_gbps" if metric == "default" else metric
        values = [row["Value"] for row in result_rows(self.test_run) if row["Metric"] == metric]
        return sum(values) / len(values) if values else METRIC_ERROR


class NixlEPV2ComparisonReport(ComparisonReport):
    """Compare matching phase/rank/mode measurements using both HTML renderers."""

    def __init__(
        self, system: System, test_scenario: TestScenario, results_root: Path, config: ComparisonReportConfig
    ) -> None:
        super().__init__(system, test_scenario, results_root, config)
        self.report_file_name = "nixl_ep_v2_comparison.html"

    def load_test_runs(self) -> None:
        super().load_test_runs()
        self.trs = [tr for tr in self.trs if isinstance(tr.test, NixlEPV2TestDefinition)]

    def comparison_values(self, tr: TestRun) -> dict[str, object]:
        return {"case": tr.name, **super().comparison_values(tr)}

    def extract_data_as_df(self, tr: TestRun) -> pd.DataFrame:
        rows = result_rows(tr)
        for row in rows:
            row["Sample"] = f"phase {row['Phase']} / rank {row['Rank']} / {row['Mode']}"
        return lazy.pd.DataFrame(rows, columns=["Phase", "Rank", "Mode", "Kind", "Metric", "Value", "Sample"])

    def build_sections(self, cmp_groups: list[GroupedTestRuns]) -> list[ComparisonSection]:
        sections = []
        for group in cmp_groups:
            dfs = [self.extract_data_as_df(item.tr) for item in group.items]
            metrics = sorted({str(metric) for df in dfs for metric in df["Metric"]})
            for metric in metrics:
                selected = [df[df["Metric"] == metric][["Sample", "Value"]] for df in dfs]
                samples = sorted({str(sample) for df in selected for sample in df["Sample"]})
                aligned = [df.set_index("Sample").reindex(samples).reset_index() for df in selected]
                for df in aligned:
                    df["Value"] = df["Value"].astype(object)
                    df.loc[df["Value"].isna(), "Value"] = None
                unit = "GB/s" if metric.endswith("gbps") else "ms" if metric.endswith("_ms") else "us"
                sections.append(
                    ComparisonSection(
                        group=group,
                        title=metric,
                        dfs=aligned,
                        info_columns=["Sample"],
                        data_columns=["Value"],
                        chart_type="bar",
                        x_axis_type="indexed_category",
                        y_axis_label="Passed" if metric == "Correctness" else f"{metric} ({unit})",
                    )
                )
        return sections
