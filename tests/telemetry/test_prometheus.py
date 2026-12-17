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
from pydantic import ValidationError

from cloudai.core import Registry, TelemetrySample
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
        {"counters": ["tx", "tx"]},
        {"queries": {"other": "rate(tx[1s])"}},
        {"queries": {"tx": {"expr": "rate(tx[1s])"}}},
        {"settle_s": -1},
        {"timeout_s": 0},
        {"url": ""},
        {"compress": False},
        {"max_samples_per_query": 100},
        {"node_label": 'h"} or vector(1) #'},
        {"queries": {"tx": {"query": "sum(tx)", "node_label": "a-b"}}},
        {"url": "prom:9090"},
    ],
)
def test_invalid_config(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        config(**values)


def test_can_disable_prometheus_without_connection_settings() -> None:
    assert not PrometheusTelemetryConfig(enable=False).enable


@pytest.mark.parametrize(
    "counter,query,label",
    [
        ("tx", 'tx{host=~"n1[.]cluster|n2"}', "host"),
        ("job:tx:rate5m", 'job:tx:rate5m{host=~"n1[.]cluster|n2"}', "host"),
        ("tx_bps", 'rate(tx{host=~"n1[.]cluster|n2"}[1s]) * 8', "host"),
        ("nvlink_tx", "sum by (source) (nvl)", "source"),
    ],
)
def test_query_for_counter(counter: str, query: str, label: str) -> None:
    cfg = config(
        counters=["tx", "job:tx:rate5m", "tx_bps", "nvlink_tx"],
        queries={
            "tx_bps": 'rate(tx{host=~"$nodes"}[1s]) * 8',
            "nvlink_tx": {"query": "sum by (source) (nvl)", "node_label": "source"},
        },
    )
    assert cfg.query_for(counter, "n1[.]cluster|n2") == (query, label)


def test_collect_requests_one_window_and_keeps_only_job_nodes(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(interval_ms=500), tmp_path)
    store = Store()

    with patch("cloudai.telemetry.prometheus.requests.post", side_effect=store.post):
        source.collect_after_job(["n1.cluster", "node02"], START, END)

    assert store.requests == [
        {
            "query": 'tx{host=~"n1[.]cluster|node02"}',
            "start": f"{START.timestamp():.3f}",
            "end": f"{END.timestamp():.3f}",
            "step": "0.500",
        }
    ]
    with gzip.open(source.output_dir / "tx.json.gz", "rt") as file:
        data = json.load(file)
    assert {s["metric"]["host"] for s in data["series"]} == {"node02"}
    assert len(source.samples("tx")) == 21 * 2
    assert not (source.output_dir / "errors.txt").exists()


@pytest.mark.parametrize("elapsed,wait", [(4, 6), (-3600, 10), (12, 0)])
def test_collect_waits_for_the_store_to_settle(tmp_path: Path, elapsed: int, wait: int) -> None:
    source = PrometheusTelemetrySource("prom", config(settle_s=10), tmp_path)

    with (
        patch("cloudai.telemetry.prometheus.requests.post", side_effect=Store().post),
        patch("cloudai.telemetry.prometheus.time.sleep") as sleep,
        patch("cloudai.telemetry.prometheus.datetime") as now,
    ):
        now.now.return_value = END + timedelta(seconds=elapsed)
        source.collect_after_job(NODES, START, END)

    if wait:
        sleep.assert_called_once_with(wait)
    else:
        sleep.assert_not_called()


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

    assert not (source.output_dir / "tx.json.gz").exists()
    assert (source.output_dir / "rx.json.gz").is_file()  # the other counters are still collected
    assert (source.output_dir / "errors.txt").read_text() == f"{error}\n"
    assert source.samples("tx") == []


@pytest.mark.parametrize(
    "nodes,error", [([], "the nodes of the job are not known"), (['n1"} or up{'], "invalid job node name")]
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
            "tx: no job nodes in 'host' (values seen: node01.cluster, node02.cluster)",
        ),
        ([{"port": "p0"}], "tx: no job nodes in 'host' (values seen: (no such label))"),
        (
            [{"host": f"other{i}"} for i in range(7)],
            "tx: no job nodes in 'host' (values seen: other0, other1, other2, other3, other4)",
        ),
    ],
)
def test_query_without_series_of_the_job_is_an_error(tmp_path: Path, series: list[dict[str, str]], error: str) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)

    with pytest.raises(RuntimeError):
        collect(source, Store(series=series))

    assert (source.output_dir / "errors.txt").read_text() == f"{error}\n"
    assert not (source.output_dir / "tx.json.gz").exists()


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


def test_reread_uses_the_original_node_label_and_interval(tmp_path: Path) -> None:
    collect(PrometheusTelemetrySource("prom", config(), tmp_path), Store())
    changed = config(node_label="source", interval_ms=100)
    assert len(PrometheusTelemetrySource("prom", changed, tmp_path).samples("tx")) == 11 * 4


def test_failed_retry_removes_old_samples(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    collect(source, Store())
    with pytest.raises(RuntimeError):
        source.collect_after_job([], START, END)
    assert source.samples("tx") == []


def test_samples_are_of_job_nodes_in_cluster_time(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    collect(source, Store())

    samples = source.samples("tx")

    assert len(samples) == 11 * 4
    assert {(s.node, s.device) for s in samples} == {
        (node, f"__name__=tx&port={port}") for node in NODES for port in ("p0", "p1")
    }
    assert samples[0] == TelemetrySample(datetime(2026, 12, 8, 20, 0, 0), "node01", "__name__=tx&port=p0", 100.0)
    assert samples[10].timestamp == datetime(2026, 12, 8, 20, 0, 10)


def test_samples_use_the_node_label_of_the_query(tmp_path: Path) -> None:
    cfg = config(queries={"tx": {"query": "sum by (source) (tx)", "node_label": "source"}})
    source = PrometheusTelemetrySource("prom", cfg, tmp_path)
    collect(source, Store(series=[{"source": "node01"}, {"source": "node02"}, {"host": "node01"}]))

    assert {(s.node, s.device) for s in source.samples("tx")} == {("node01", ""), ("node02", "")}


def test_samples_without_collection(tmp_path: Path) -> None:
    assert PrometheusTelemetrySource("prom", config(), tmp_path).samples("tx") == []


def test_sparse_series_still_return_the_observed_samples(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    collect(source, Store(series=[{"host": "node01"}], drop_every=3))

    assert "tx: no series for node02" in caplog.text
    assert len(source.samples("tx")) == 7


def test_device_identity_includes_metric_name_and_escapes_labels(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(queries={"tx": "tx or rx"}), tmp_path)
    series = [
        {"host": "node01", "__name__": "tx", "a": "1", "b": "2"},
        {"host": "node01", "__name__": "rx", "a": "1", "b": "2"},
        {"host": "node01", "__name__": "tx", "a": "1,b=2"},
        {"host": "node01", "__name__": "tx", "a": "1&b=2"},
    ]
    collect(source, Store(series=series))

    assert len({s.device for s in source.samples("tx")}) == 4


def test_nonfinite_samples_are_skipped(tmp_path: Path) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    points = [[START.timestamp() + i, value] for i, value in enumerate(["NaN", "+Inf", "-Inf", "42"])]
    matrix = {"resultType": "matrix", "result": [{"metric": {"host": "node01"}, "values": points}]}
    with patch("cloudai.telemetry.prometheus.requests.post") as post:
        post.return_value.json.return_value = {"status": "success", "data": matrix}
        source.collect_after_job(NODES, START, END)

    assert [s.value for s in source.samples("tx")] == [42]


@pytest.mark.parametrize(
    "points,error",
    [
        ({"histograms": [[0, {}]]}, "histograms"),
        ({"values": [[START.timestamp(), "1"], [START.timestamp(), "2"]]}, "increasing timestamps"),
        ({"values": [[END.timestamp() + 1, "3"]]}, "requested window"),
    ],
)
def test_invalid_series_fail_during_collection(tmp_path: Path, points: dict[str, Any], error: str) -> None:
    source = PrometheusTelemetrySource("prom", config(), tmp_path)
    matrix = {"resultType": "matrix", "result": [{"metric": {"host": "node01"}, **points}]}
    with patch("cloudai.telemetry.prometheus.requests.post") as post, pytest.raises(RuntimeError, match=error):
        post.return_value.json.return_value = {"status": "success", "data": matrix}
        source.collect_after_job(NODES, START, END)
    assert source.samples("tx") == []
