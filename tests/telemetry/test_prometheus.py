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

import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import requests
import toml
from pydantic import ValidationError

from cloudai.core import METRIC_ERROR, Registry, System, TelemetrySample, TestDefinition, TestRun
from cloudai.models.workload import CmdArgs
from cloudai.telemetry import PrometheusTelemetryConfig, PrometheusTelemetrySource

TZ = timezone(timedelta(hours=2))
START = datetime(2026, 12, 8, 20, 0, 0, tzinfo=TZ)
END = START + timedelta(seconds=10)
NODES = ["node01", "node02"]
# Two ports on each of three nodes; node03 is not part of the job.
SCALAR = {"resultType": "scalar", "result": [0, "1"]}
SERIES = [{"host": node, "port": port, "__name__": "tx"} for node in [*NODES, "node03"] for port in ("p0", "p1")]


def config(**kwargs: Any) -> PrometheusTelemetryConfig:
    values = {
        "type": "prometheus",
        "enable": True,
        "url": "http://prom:9090/",
        "node_label": "host",
        "counters": ["tx"],
        **kwargs,
    }
    return PrometheusTelemetryConfig.model_validate(values)


def raw_lines(source: PrometheusTelemetrySource, counter: str) -> list[str]:
    return gzip.decompress((source.output_dir / f"{counter}.jsonl.gz").read_bytes()).decode().splitlines()


class Store:
    """A stand-in for the query_range endpoint: every series has the value 100 at each step."""

    def __init__(self, series: list[dict[str, str]] | None = None, drop_every: int = 0) -> None:
        self.series = SERIES if series is None else series
        self.drop_every = drop_every
        self.requests: list[dict[str, str]] = []

    def post(self, url: str, data: dict[str, str], timeout: float) -> Mock:
        assert url == "http://prom:9090/api/v1/query_range"
        self.requests.append(data)
        start, end, step = float(data["start"]), float(data["end"]), float(data["step"])
        times = [start + i * step for i in range(round((end - start) / step) + 1)]
        if self.drop_every:
            times = [ts for i, ts in enumerate(times) if i % self.drop_every]
        result = [{"metric": labels, "values": [[ts, "100"] for ts in times]} for labels in self.series]
        payload = {"status": "success", "data": {"resultType": "matrix", "result": result}}
        return Mock(ok=True, status_code=200, json=Mock(return_value=payload))


def collect(source: PrometheusTelemetrySource, store: Store) -> None:
    with patch("cloudai.telemetry.prometheus.requests.post", side_effect=store.post):
        source.collect_after_job(NODES, START, END)


def test_is_registered() -> None:
    assert Registry().telemetry_sources["prometheus"] is PrometheusTelemetrySource
    assert Registry().telemetry_configs["prometheus"] is PrometheusTelemetryConfig


def test_is_not_a_live_source(tmp_path: Path) -> None:
    assert PrometheusTelemetrySource("prom", config(), tmp_path).node_command() is None


@pytest.mark.parametrize(
    "values",
    [
        {"counters": ["rate(tx[1s])"]},
        {"counters": ["tx/s"]},
        {"queries": {"other": "rate(tx[1s])"}},
        {"queries": {"tx": {"expr": "rate(tx[1s])"}}},
        {"settle_s": -1},
        {"max_samples_per_query": 0},
        {"node_label": 'h"} or vector(1) #'},
        {"queries": {"tx": {"query": "sum(tx)", "node_label": "a-b"}}},
        {"url": "prom:9090"},
    ],
)
def test_invalid_config(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        config(**values)


def test_counter_without_query_is_a_metric_name() -> None:
    cfg = config(
        counters=["tx", "job:tx:rate5m", "tx_bps", "nvlink_tx"],
        queries={"tx_bps": "rate(tx[1s]) * 8", "nvlink_tx": {"query": "sum by (source) (nvl)", "node_label": "source"}},
    )

    assert cfg.query_of("tx") == ("tx", "host")
    assert cfg.query_of("job:tx:rate5m") == ("job:tx:rate5m", "host")
    assert cfg.query_of("tx_bps") == ("rate(tx[1s]) * 8", "host")
    assert cfg.query_of("nvlink_tx") == ("sum by (source) (nvl)", "source")


@pytest.mark.parametrize(
    "counter,nodes,query",
    [
        ("tx", ["node01", "node02"], 'tx{host=~"node01|node02"}'),
        ("tx", ["n1.cluster"], 'tx{host=~"n1[.]cluster"}'),
        ("tx_bps", ["node01", "node02"], 'rate(tx{host=~"node01|node02"}[1s]) * 8'),
        ("nvlink_tx", ["node01"], "sum by (source) (nvl)"),  # no placeholder: the store returns all nodes
    ],
)
def test_query_asks_for_the_nodes_of_the_job(counter: str, nodes: list[str], query: str) -> None:
    cfg = config(
        counters=["tx", "tx_bps", "nvlink_tx"],
        queries={
            "tx_bps": 'rate(tx{host=~"$nodes"}[1s]) * 8',
            "nvlink_tx": {"query": "sum by (source) (nvl)", "node_label": "source"},
        },
    )

    assert cfg.query_for_nodes(counter, nodes) == query


def test_collect_saves_responses_as_returned(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(queries={"tx": "rate(tx[1s])"}), tmp_path)
    store = Store()

    collect(source, store)

    assert store.requests == [
        {"query": "rate(tx[1s])", "start": f"{START.timestamp():.3f}", "end": f"{END.timestamp():.3f}", "step": "1.000"}
    ]
    lines = raw_lines(source, "tx")
    assert len(lines) == 1
    assert len(json.loads(lines[0])["data"]["result"]) == len(SERIES)  # nodes outside the job are kept in the raw file
    collection = toml.load(source.output_dir / "collection.toml")
    assert (collection["start"], collection["end"], collection["nodes"]) == (START, END, NODES)
    assert not (source.output_dir / "errors.txt").exists()


def test_collect_splits_long_windows(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(interval_ms=500, max_samples_per_query=8), tmp_path)
    store = Store()

    collect(source, store)

    # 21 steps of 0.5 s, at most 8 per request, and no step asked for twice
    spans = [(float(r["start"]) - START.timestamp(), float(r["end"]) - START.timestamp()) for r in store.requests]
    assert spans == [(0.0, 3.5), (4.0, 7.5), (8.0, 10.0)]
    assert {r["step"] for r in store.requests} == {"0.500"}
    assert len(raw_lines(source, "tx")) == 3
    assert len(source.samples("tx")) == 21 * 4


def test_collect_waits_for_the_store_to_settle(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(settle_s=10), tmp_path)

    with (
        patch("cloudai.telemetry.prometheus.requests.post", side_effect=Store().post),
        patch("cloudai.telemetry.prometheus.time.sleep") as sleep,
        patch("cloudai.telemetry.prometheus.datetime") as now,
    ):
        now.now.return_value = END + timedelta(seconds=4)
        source.collect_after_job(NODES, START, END)

    sleep.assert_called_once_with(6.0)


@pytest.mark.parametrize(
    "response,error",
    [
        (requests.ConnectionError("refused"), "tx: refused"),
        (
            Mock(ok=False, status_code=400, json=Mock(return_value={"status": "error", "error": "parse error"})),
            "tx: HTTP 400: parse error",
        ),
        (
            Mock(ok=False, status_code=502, reason="Bad Gateway", json=Mock(side_effect=ValueError("not JSON"))),
            "tx: HTTP 502: Bad Gateway",
        ),
        (
            Mock(ok=True, status_code=200, json=Mock(return_value={"status": "success", "data": SCALAR})),
            "tx: the query returned a scalar, not time series",
        ),
        (Mock(ok=True, status_code=200, json=Mock(side_effect=MemoryError())), "tx: MemoryError"),
    ],
)
def test_failed_query_leaves_no_counter_file(tmp_path: Path, response: Any, error: str) -> None:
    source = PrometheusTelemetrySource("prom", config(counters=["tx", "rx"]), tmp_path)
    store = Store()

    def post(url: str, data: dict[str, str], timeout: float) -> Mock:
        if data["query"].startswith("tx{"):
            if isinstance(response, Exception):
                raise response
            return response
        return store.post(url, data, timeout)

    with patch("cloudai.telemetry.prometheus.requests.post", side_effect=post), pytest.raises(RuntimeError):
        source.collect_after_job(NODES, START, END)

    assert not (source.output_dir / "tx.jsonl.gz").exists()
    assert (source.output_dir / "rx.jsonl.gz").is_file()  # the other counters are still collected
    assert (source.output_dir / "errors.txt").read_text() == f"{error}\n"
    assert source.samples("tx") == []


@pytest.mark.parametrize(
    "nodes,error", [([], "the nodes of the job are not known"), (['n1"} or up{'], "is not a node")]
)
def test_nothing_is_queried_without_the_nodes_of_the_job(tmp_path: Path, nodes: list[str], error: str) -> None:
    source = PrometheusTelemetrySource("prom", config(settle_s=3600), tmp_path)
    store = Store()

    with (
        patch("cloudai.telemetry.prometheus.requests.post", side_effect=store.post),
        patch("cloudai.telemetry.prometheus.time.sleep") as sleep,
        pytest.raises(RuntimeError, match=error),
    ):
        source.collect_after_job(nodes, START, END)

    assert store.requests == []
    sleep.assert_not_called()
    assert error in (source.output_dir / "errors.txt").read_text()


@pytest.mark.parametrize(
    "series,error",
    [
        ([], "tx: the store returned no series"),
        (
            [{"host": "node01.cluster"}, {"host": "node02.cluster"}],
            "tx: no returned series has a node of the job in 'host' (values seen: node01.cluster, node02.cluster)",
        ),
        ([{"port": "p0"}], "tx: no returned series has a node of the job in 'host' (values seen: (no such label))"),
        (
            [{"host": f"other{i}"} for i in range(7)],
            "tx: no returned series has a node of the job in 'host' "
            "(values seen: other0, other1, other2, other3, other4, ...)",
        ),
    ],
)
def test_query_without_series_of_the_job_is_an_error(tmp_path: Path, series: list[dict[str, str]], error: str) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)

    with pytest.raises(RuntimeError):
        collect(source, Store(series=series))

    assert (source.output_dir / "errors.txt").read_text() == f"{error}\n"
    assert not (source.output_dir / "tx.jsonl.gz").exists()


def test_queries_of_a_job_share_one_time_limit(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(counters=["tx", "rx", "up"], timeout_s=30), tmp_path)
    store, clock, timeouts = Store(), [1000.0], []

    def slow_post(url: str, data: dict[str, str], timeout: float) -> Mock:
        timeouts.append(timeout)
        clock[0] += 20  # every request takes 20 s
        return store.post(url, data, timeout)

    with (
        patch("cloudai.telemetry.prometheus.requests.post", side_effect=slow_post),
        patch("cloudai.telemetry.prometheus.time.monotonic", side_effect=lambda: clock[0]),
        pytest.raises(RuntimeError),
    ):
        source.collect_after_job(NODES, START, END)

    assert timeouts == [30, 10]  # a request may only take what is left, and none is sent once the time is up
    assert (source.output_dir / "errors.txt").read_text() == "up: the queries took longer than timeout_s = 30 s\n"


def test_errors_of_an_earlier_collection_are_removed(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    with pytest.raises(RuntimeError):
        collect(source, Store(series=[]))

    collect(source, Store())

    assert not (source.output_dir / "errors.txt").exists()


def test_responses_are_kept_as_plain_text_without_compress(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(compress=False), tmp_path)

    collect(source, Store())

    assert sorted(path.name for path in source.output_dir.glob("tx.*")) == ["tx.jsonl"]
    assert json.loads((source.output_dir / "tx.jsonl").read_text())["status"] == "success"
    assert len(source.samples("tx")) == 11 * 4


def test_samples_are_read_from_the_file_that_was_collected(tmp_path: Path) -> None:
    collect(PrometheusTelemetrySource("prom", config(compress=False), tmp_path), Store())

    # The setting may differ when the results are read again, and a rerun replaces the earlier file.
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    assert len(source.samples("tx")) == 11 * 4
    collect(source, Store())
    assert sorted(path.name for path in source.output_dir.glob("tx.*")) == ["tx.jsonl.gz"]


def test_samples_are_of_job_nodes_in_cluster_time(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    collect(source, Store())

    samples = source.samples("tx")

    assert len(samples) == 11 * 4
    assert {(s.node, s.device) for s in samples} == {(node, f"port={port}") for node in NODES for port in ("p0", "p1")}
    assert samples[0] == TelemetrySample(datetime(2026, 12, 8, 20, 0, 0), "node01", "port=p0", 100.0)
    assert samples[10].timestamp == datetime(2026, 12, 8, 20, 0, 10)


def test_samples_use_the_node_label_of_the_query(tmp_path: Path) -> None:
    cfg = config(queries={"tx": {"query": "sum by (source) (tx)", "node_label": "source"}})
    source = PrometheusTelemetrySource("prom", cfg, tmp_path)
    collect(source, Store(series=[{"source": "node01"}, {"source": "node02"}, {"host": "node01"}]))

    assert {(s.node, s.device) for s in source.samples("tx")} == {("node01", ""), ("node02", "")}


def test_samples_without_collection(tmp_path: Path) -> None:
    assert PrometheusTelemetrySource("prom", config(), tmp_path).samples("tx") == []


def test_series_may_lack_one_point_of_a_short_window(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    collect(source, Store(drop_every=11))  # the first of 11 steps is missing, as stores do at the start of a window

    assert len(source.samples("tx")) == 10 * 4


def test_series_with_missing_points_is_an_error(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    collect(source, Store(drop_every=3))

    with pytest.raises(ValueError, match="has 7 of 11 points"):
        source.samples("tx")


@pytest.fixture
def tr(tmp_path: Path) -> TestRun:
    tdef = TestDefinition(name="test", description="", test_template_name="Test", cmd_args=CmdArgs())
    tr = TestRun(name="test", test=tdef, num_nodes=2, nodes=[], output_path=tmp_path, telemetry={"prom": config()})
    (tmp_path / "telemetry").mkdir()
    (tmp_path / "telemetry" / "window.toml").write_text(
        f"num_nodes = 2\nstart = {START.isoformat()}\nend = {END.isoformat()}\n"
    )
    return tr


def test_dse_metric_from_prometheus(tr: TestRun, slurm_system: System) -> None:
    collect(PrometheusTelemetrySource("prom", tr.telemetry["prom"], tr.output_path), Store())

    assert tr.get_metric_value(slurm_system, "telemetry:prom:tx:sum:mean") == 400.0  # 100 on 2 ports of 2 nodes
    assert tr.get_metric_value(slurm_system, "telemetry:prom:tx:max") == 100.0


@pytest.mark.parametrize("case", ["missing_points", "node_missing", "not_collected"])
def test_incomplete_prometheus_data_is_a_metric_error(tr: TestRun, slurm_system: System, case: str) -> None:
    source = PrometheusTelemetrySource("prom", tr.telemetry["prom"], tr.output_path)
    if case == "missing_points":
        collect(source, Store(drop_every=3))
    elif case == "node_missing":
        collect(source, Store(series=[{"host": "node01", "port": "p0"}]))

    assert tr.get_metric_value(slurm_system, "telemetry:prom:tx:sum:mean") is METRIC_ERROR
