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

import contextlib
import logging
import math
import tarfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import jinja2
import toml
from rich import box
from rich.console import Console
from rich.table import Table

import cloudai.models.output
from cloudai.report_generator.dse_report import DSECaseIterationSummary, build_dse_summaries
from cloudai.report_generator.util import load_system_metadata

from .core import Reporter, TestRun, case_name


@dataclass
class ReportItem:
    """Enhanced report item for Slurm systems with node information."""

    name: str
    description: str
    logs_path: Optional[str] = None
    nodes: Optional[str] = None
    is_successful: Optional[bool] = None
    error_message: str = ""
    status: cloudai.models.output.Status = "unknown"

    @classmethod
    def from_test_runs(cls, test_runs: list[TestRun], results_root: Path) -> list["ReportItem"]:
        report_items: list[ReportItem] = []
        saved_runs: dict[Path, cloudai.models.output.Run] | None = None
        experiment_file = results_root / "experiment.json"
        if experiment_file.exists():
            try:
                experiment = cloudai.models.output.Experiment.model_validate_json(experiment_file.read_text())
                saved_runs = {
                    (results_root / Path(run.path).relative_to(experiment.path)).absolute(): run
                    for test in experiment.tests
                    for run in test.runs
                }
            except (OSError, ValueError) as exc:
                logging.warning("Cannot read experiment status for scenario report: %s", exc)
        for tr in test_runs:
            ri = ReportItem(case_name(tr), tr.test.description)
            if tr.output_path.exists():
                ri.logs_path = f"./{tr.output_path.relative_to(results_root)}"
            if metadata := load_system_metadata(tr.output_path, results_root):
                ri.nodes = metadata.slurm.node_list
            if saved_runs is not None:
                if saved_run := saved_runs.get(tr.output_path.absolute()):
                    ri.status = saved_run.status
                    ri.error_message = saved_run.error_message
                if ri.status in ("completed", "failed"):
                    ri.is_successful = ri.status == "completed"
            else:
                result = tr.test.was_run_successful(tr)
                ri.is_successful = result.is_successful
                ri.error_message = result.error_message
                ri.status = "completed" if result.is_successful else "failed"
            report_items.append(ri)

        return report_items


class PerTestReporter(Reporter):
    """Generates reports per test using test-specific reporting strategies."""

    def generate(self) -> None:
        self.load_test_runs()

        for tr in self.trs:
            logging.debug(f"Available reports: {[r.__name__ for r in tr.reports]} for directory: {tr.output_path}")
            for reporter in tr.reports:
                rgs = reporter(self.system, tr)

                if not rgs.can_handle_directory():
                    logging.warning(f"Skipping '{tr.output_path}', can't handle with strategy={reporter.__name__}.")
                    continue
                try:
                    rgs.generate_report()
                except Exception as e:
                    logging.warning(
                        f"Error generating report for '{tr.output_path}' with strategy={reporter.__name__}: {e}"
                    )


class StatusReporter(Reporter):
    """Generates HTML status reports with system-specific templates."""

    @property
    def template_file_path(self) -> Path:
        return Path(__file__).parent / "util"

    @property
    def template_file(self) -> str:
        return "general-report.jinja2"

    def generate(self) -> None:
        self.load_test_runs()
        self.generate_scenario_report()
        self.print_summary()

    def generate_scenario_report(self) -> None:
        template = jinja2.Environment(
            loader=jinja2.FileSystemLoader(self.template_file_path), autoescape=True
        ).get_template(self.template_file)

        report_items = ReportItem.from_test_runs(self.trs, self.results_root)
        report = template.render(name=self.test_scenario.name, report_items=report_items)
        report_path = self.results_root / f"{self.test_scenario.name}.html"
        with report_path.open("w") as f:
            f.write(report)

        logging.info("Generated scenario report at %s", report_path)

    def print_summary(self) -> None:
        if not self.trs:
            logging.debug("No test runs found, skipping summary.")
            return

        table = Table(title="Scenario results", title_justify="left", show_lines=True, box=box.DOUBLE_EDGE)
        for col in ["Case", "Status", "Details"]:
            table.add_column(col, overflow="fold")

        for tr, item in zip(self.trs, ReportItem.from_test_runs(self.trs, self.results_root), strict=True):
            if item.status == "completed":
                sts_text = "[bold][green]PASSED[/green][/bold]"
            elif item.status == "failed":
                sts_text = "[bold][red]FAILED[/red][/bold]"
            else:
                sts_text = f"[bold][yellow]{item.status.upper()}[/yellow][/bold]"
            display_path = str(tr.output_path.absolute())
            with contextlib.suppress(ValueError):
                display_path = str(tr.output_path.absolute().relative_to(Path.cwd()))
            details_text = f"\n{item.error_message}" if item.error_message else ""
            columns = [tr.name, sts_text, f"{display_path}{details_text}"]
            table.add_row(*columns)

        console = Console()
        with console.capture() as capture:
            console.print(table)  # doesn't print to stdout, captures only

        logging.info(capture.get())


class JUnitReporter(Reporter):
    """Generate a JUnit XML report for all scenario test executions."""

    REPORT_FILE_NAME = "junit.xml"

    def generate(self) -> None:
        self.load_test_runs()

        results = [(tr, tr.test.was_run_successful(tr), self._duration(tr.output_path)) for tr in self.trs]
        failures = sum(not status.is_successful for _, status, _ in results)
        durations = [duration for _, _, duration in results if duration is not None]

        suite_attributes = {
            "name": self.test_scenario.name,
            "tests": str(len(results)),
            "failures": str(failures),
            "errors": "0",
            "skipped": "0",
        }
        if durations:
            suite_attributes["time"] = self._format_duration(sum(durations))

        root = ET.Element("testsuites", suite_attributes)
        suite = ET.SubElement(root, "testsuite", suite_attributes)
        for tr, status, duration in results:
            attributes = {"name": case_name(tr), "classname": self.test_scenario.name}
            if duration is not None:
                attributes["time"] = self._format_duration(duration)

            testcase = ET.SubElement(suite, "testcase", attributes)
            if not status.is_successful:
                message = status.error_message or "Test run failed"
                failure = ET.SubElement(testcase, "failure", {"message": self._xml_text(message)})
                failure.text = self._xml_text(message)

            self._add_log(testcase, "system-out", tr.output_path / "stdout.txt")
            self._add_log(testcase, "system-err", tr.output_path / "stderr.txt")

        ET.indent(root)
        report_path = self.results_root / self.REPORT_FILE_NAME
        ET.ElementTree(root).write(report_path, encoding="utf-8", xml_declaration=True)
        logging.info("Generated JUnit report at %s", report_path)

    @staticmethod
    def _duration(output_path: Path) -> float | None:
        # Duration is currently available only for Slurm workloads, which persist slurm-job.toml.
        metadata_path = output_path / "slurm-job.toml"
        if not metadata_path.is_file():
            return None
        try:
            duration = toml.load(metadata_path).get("elapsed_time_sec")
            return float(duration) if duration is not None else None
        except (OSError, TypeError, ValueError, toml.TomlDecodeError) as exc:
            logging.debug("Could not read execution duration from %s: %s", metadata_path, exc)
            return None

    @staticmethod
    def _format_duration(duration: float) -> str:
        return f"{duration:.3f}"

    @classmethod
    def _add_log(cls, testcase: ET.Element, tag: str, path: Path) -> None:
        if not path.is_file():
            return
        try:
            content = path.read_text(errors="replace")
        except OSError as exc:
            logging.debug("Could not read test log %s: %s", path, exc)
            return
        ET.SubElement(testcase, tag).text = cls._xml_text(content)

    @staticmethod
    def _xml_text(value: str) -> str:
        """Remove control characters that XML 1.0 cannot represent."""
        return "".join(
            char
            for char in value
            if char in "\t\n\r"
            or "\u0020" <= char <= "\ud7ff"
            or "\ue000" <= char <= "\ufffd"
            or "\U00010000" <= char <= "\U0010ffff"
        )


class DSEReporter(Reporter):
    """
    Generate DSE-specific scenario artifacts.

    For scenarios containing DSE test cases, this reporter produces:

    - a dedicated HTML report at `<results>/<scenario>-dse-report.html`
    - one best-config TOML per DSE test case iteration at
      `<results>/<dse-case>/<iteration>/<dse-case>.toml`
    """

    @property
    def templates_dir(self) -> Path:
        return Path(__file__).parent / "util"

    def _summaries(self) -> list[DSECaseIterationSummary]:
        self.trs.clear()
        self.load_test_runs()
        return build_dse_summaries(
            system=self.system,
            results_root=self.results_root,
            loaded_test_runs=self.trs,
            test_cases=self.test_scenario.test_runs,
            include_untimed=True,
        )

    def _safe_report_path(self, path: Path) -> bool:
        if path.is_symlink() or not path.parent.resolve().is_relative_to(self.results_root.resolve()):
            logging.warning("Skipping unsafe DSE report path %s", path)
            return False
        return True

    def generate(self) -> None:
        summaries = self._summaries()
        self._write_best_configs(summaries)
        dse_cases = [case for case in summaries if case.show_in_report]
        if not dse_cases:
            return

        report_path = self.results_root / f"{self.test_scenario.name}-dse-report.html"
        if not self._safe_report_path(report_path):
            logging.warning("HTML was not written. Best-config TOMLs may already have been updated.")
            return

        jinja_env = jinja2.Environment(loader=jinja2.FileSystemLoader(self.templates_dir), autoescape=True)
        template = jinja_env.get_template("dse-report.jinja2")

        for case in dse_cases:
            chart = case.reward_chart_data
            chart["rewards"] = [r if math.isfinite(r) else None for r in chart["rewards"]]
        report = template.render(name=self.test_scenario.name, dse_cases=dse_cases)
        with report_path.open("w") as f:
            f.write(report)

        logging.info(f"Generated scenario report at {report_path}")

    def report_best_dse_config(self):
        """Persist the highest-reward configuration for each DSE test case iteration."""
        self._write_best_configs(self._summaries())

    def _write_best_configs(self, cases: list[DSECaseIterationSummary]) -> None:
        for case in cases:
            if case.best_config_path and case.best_config_toml and self._safe_report_path(case.best_config_path):
                case.best_config_path.write_text(case.best_config_toml)


class TarballReporter(Reporter):
    """Creates tarballs of results for failed test runs."""

    def generate(self) -> None:
        self.load_test_runs()

        if any(not self.is_successful(tr) for tr in self.trs):
            self.create_tarball(self.results_root)

    def is_successful(self, tr: TestRun) -> bool:
        return tr.test.was_run_successful(tr).is_successful

    def create_tarball(self, directory: Path) -> None:
        tarball_path = Path(str(directory) + ".tgz")
        opened = False
        try:
            with tarball_path.open("wb") as archive:
                opened = True
                with tarfile.open(fileobj=archive, mode="w:gz") as tar:
                    tar.add(directory, arcname=directory.name)
        except BaseException:
            if opened:  # an archive that could not be opened is left as it is
                tarball_path.unlink(missing_ok=True)
            raise
        logging.info(f"Created tarball at {tarball_path}")
