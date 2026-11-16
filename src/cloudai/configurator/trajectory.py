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

"""Pandas-native trajectory storage with flat, namespaced columns."""

from __future__ import annotations

import ast
import csv
import io
import logging
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from cloudai.util.lazy_imports import lazy

if TYPE_CHECKING:
    import pandas as pd


class TrajectoryLoadError(RuntimeError):  # noqa: D101
    def __init__(
        self,
        path: Path,
        reason: str,
        *,
        row: int | None = None,
        step: int | None = None,
    ) -> None:
        location = f"row {row}, " if row is not None else ""
        location += f"step {step}, " if step is not None else ""
        super().__init__(f"Cannot load trajectory {path}: {location}{reason}")


class _NonfiniteLiteralNames(ast.NodeTransformer):
    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in ("nan", "inf"):
            return ast.copy_location(ast.Constant(float(node.id)), node)
        return node


@dataclass(frozen=True, eq=False)
class TrajectoryRecord(Mapping[str, Any]):  # noqa: D101
    step: int
    source: Path
    _domains: Mapping[str, Any]
    row: int | None = None
    _typed_values: Mapping[str, Any] | None = dataclass_field(default=None, init=False, repr=False, compare=False)
    _typed_errors: Mapping[str, str] | None = dataclass_field(default=None, init=False, repr=False, compare=False)
    _column_values: Mapping[str, Any] | None = dataclass_field(default=None, init=False, repr=False, compare=False)
    _column_literals: Mapping[str, Any] | None = dataclass_field(default=None, init=False, repr=False, compare=False)
    _numeric_values: dict[tuple[str, str | None], Any] = dataclass_field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:  # noqa: D105
        object.__setattr__(self, "_domains", _snapshot_value(self._domains))

    def __getitem__(self, key: str) -> Any:  # noqa: D105
        return self.step if key == "step" else deepcopy(self._domains[key])

    def __iter__(self) -> Iterator[str]:  # noqa: D105
        yield "step"
        yield from (name for name in self._domains if name != "step")

    def __len__(self) -> int:  # noqa: D105
        return len(self._domains) + ("step" not in self._domains)

    def get(
        self,
        key: str,
        default: Any = None,
        *,
        decode_numbers: bool = False,
        interpretation: Literal["typed", "column", "column_literal"] | None = None,
    ) -> Any:
        try:
            value = self[key]
        except KeyError:
            return default

        if interpretation is not None:
            supported = (
                (interpretation == "typed" and key in ("action", "reward", "observation"))
                or (interpretation == "column" and key == "reward")
                or (interpretation == "column_literal" and key in ("action", "observation"))
            )
            if not supported:
                raise ValueError(f"Unsupported trajectory interpretation {interpretation!r} for {key!r}")
            if self._typed_values is None:
                raise ValueError("Trajectory interpretations require a loaded CSV record")
            if interpretation == "typed":
                if self._typed_errors is not None and key in self._typed_errors:
                    raise ValueError(self._typed_errors[key])
                value = deepcopy(self._typed_values[key])
            else:
                projection = cast(
                    Mapping[str, Any],
                    self._column_values if interpretation == "column" else self._column_literals,
                )
                if key not in projection:
                    return default
                value = deepcopy(projection[key])

        if not decode_numbers:
            return value

        cache_key = (key, interpretation)
        if cache_key not in self._numeric_values:
            self._numeric_values[cache_key] = _decode_numbers(value)

        return deepcopy(self._numeric_values[cache_key])


class Trajectory:
    """A DataFrame of DSE steps, in the order they were recorded, persisted as core and metadata CSVs."""

    file_name = "trajectory.csv"
    metadata_file_name = "metadata.csv"
    _core_fields = ("step", "action", "reward", "observation")
    _core_domains = frozenset(_core_fields)
    _csv_read_lock = threading.Lock()

    def __init__(
        self,
        *,
        iteration_dir: Path,
        dataframe: pd.DataFrame | None = None,
    ) -> None:
        self._iteration_dir = iteration_dir
        self._dataframe = lazy.pd.DataFrame() if dataframe is None else _copy_dataframe(dataframe)
        self._validate_dataframe()
        self._dataframe = self._dataframe.astype(object)
        # Rows are authoritative; the DataFrame is rebuilt on demand. Appending by
        # concatenating a one-row frame copies every accumulated row (O(N^2) over a run),
        # and ``find`` scanning with ``iterrows`` is O(N) per call, so a cached lookup index
        # is kept alongside. Both are invisible when a trial costs seconds and dominate
        # once trials are cheap.
        self._rows: list[dict[str, Any]] = (
            [dict(record) for _, record in self._dataframe.iterrows()] if len(self._dataframe) else []
        )
        self._steps = {record["step"] for record in self._rows}
        self._find_index: dict[tuple[str, ...], dict[tuple, list[int]]] = {}
        self._frame_dirty = False
        self._records: list[TrajectoryRecord | None] = [None] * len(self._rows)
        self._source_path: Path | None = None
        logging.debug(
            "Initializing Trajectory: entries=%s, columns=%s.",
            len(self),
            list(self._dataframe.columns),
        )

    @classmethod
    def load(
        cls,
        source: str | Path,
        *,
        missing_ok: bool = False,
        include_inline_metadata: bool = True,
    ) -> Trajectory:
        source = Path(source)
        path, sidecar, artifact_present = cls._locate_artifacts(source)
        loaded = cls(iteration_dir=path.parent)
        loaded._source_path = path
        if missing_ok and not any(artifact_present.values()):
            return loaded
        columns, rows, original_text = _read_csv(path, required=cls._core_fields)
        metadata_rows = cls._read_metadata(sidecar) if artifact_present[sidecar] else None
        records, flattened_rows = cls._load_records(path, rows, sidecar, metadata_rows)
        inferred_columns = lazy.pd.read_csv(io.StringIO(original_text), usecols=["action", "reward", "observation"])
        for position, record in enumerate(records):
            if not include_inline_metadata:
                domains = {name: record[name] for name in cls._core_fields if name != "step"}
                sidecar_values = {
                    name: value
                    for name, value in (metadata_rows[record.step][1] if metadata_rows is not None else {}).items()
                    if name != "step"
                }
                for name, value in sidecar_values.items():
                    _set_domain(domains, name, value, sidecar, record.step)
                record = TrajectoryRecord(record.step, record.source, domains, record.row)
                records[position] = record
                flattened_rows[position] = _flatten_record(record)

            original_row = rows[position][1]
            typed_values = {}
            typed_errors = {}
            for name in ("action", "reward", "observation"):
                try:
                    typed_values[name] = (
                        float(original_row[name]) if name == "reward" else ast.literal_eval(original_row[name])
                    )
                except (ValueError, SyntaxError, TypeError, RecursionError) as error:
                    typed_errors[name] = f"Cannot interpret {name} at {path}, row {record.row}: {error}"
            column_values = {
                name: inferred_columns[name].iloc[position] for name in ("action", "reward", "observation")
            }
            column_literals = {}
            for name in ("action", "observation"):
                value = column_values[name]
                if isinstance(value, str):
                    with suppress(ValueError, SyntaxError, TypeError, RecursionError):
                        column_literals[name] = ast.literal_eval(value)
            object.__setattr__(record, "_typed_values", typed_values)
            object.__setattr__(record, "_typed_errors", typed_errors)
            object.__setattr__(record, "_column_values", column_values)
            object.__setattr__(record, "_column_literals", column_literals)
        loaded._rows = deepcopy(flattened_rows)
        loaded._records = list(records)
        loaded._dataframe = lazy.pd.DataFrame(flattened_rows, dtype=object)
        if not flattened_rows:
            loaded._dataframe = lazy.pd.DataFrame(
                columns=columns if include_inline_metadata else [name for name in columns if name in cls._core_fields]
            )
        return loaded

    @classmethod
    def _locate_artifacts(cls, source: Path) -> tuple[Path, Path, dict[Path, bool]]:
        try:
            path = source / cls.file_name if source.is_dir() else source
        except OSError as error:
            raise TrajectoryLoadError(source, f"cannot inspect artifact: {error}") from error
        sidecar = path.parent / cls.metadata_file_name
        artifact_present: dict[Path, bool] = {}
        for candidate in (path, sidecar):
            try:
                candidate.lstat()
            except FileNotFoundError:
                artifact_present[candidate] = False
            except OSError as error:
                raise TrajectoryLoadError(candidate, f"cannot inspect artifact: {error}") from error
            else:
                artifact_present[candidate] = True
        return path, sidecar, artifact_present

    @classmethod
    def _read_metadata(cls, path: Path) -> dict[int, tuple[int, dict[str, str]]]:
        columns, rows, _ = _read_csv(path, required=("step",))
        for column in columns:
            if column != "step" and column.split(".", maxsplit=1)[0] in cls._core_domains:
                raise TrajectoryLoadError(path, f"metadata overlaps core domain: {column}", row=1)

        entries = {}
        for row_number, row in rows:
            step = _read_step(row["step"], path, row_number)
            if step in entries:
                raise TrajectoryLoadError(path, "duplicate metadata step", row=row_number, step=step)
            entries[step] = row_number, row

        return entries

    @classmethod
    def _load_records(
        cls,
        path: Path,
        rows: list[tuple[int, dict[str, str]]],
        sidecar: Path,
        metadata_rows: dict[int, tuple[int, dict[str, str]]] | None,
    ) -> tuple[list[TrajectoryRecord], list[dict[str, Any]]]:
        records = []
        flattened_rows = []
        previous_step = -1
        steps = set()

        for row_number, row in rows:
            step = _read_step(row["step"], path, row_number)
            if step <= previous_step:
                raise TrajectoryLoadError(
                    path,
                    "steps must be unique and strictly increasing",
                    row=row_number,
                    step=step,
                )
            previous_step = step
            steps.add(step)

            record = cls._build_record(
                path,
                row_number,
                row,
                step=step,
                sidecar=sidecar,
                metadata_rows=metadata_rows,
            )
            try:
                flattened_row = _flatten_record(record)
            except (TypeError, ValueError) as error:
                raise TrajectoryLoadError(path, str(error), row=row_number, step=step) from error
            flattened_rows.append(flattened_row)
            records.append(record)

        unmatched = set(metadata_rows or {}) - steps
        if unmatched:
            step = min(unmatched)
            raise TrajectoryLoadError(
                sidecar,
                "metadata step has no trajectory row",
                row=(metadata_rows or {})[step][0],
                step=step,
            )

        return records, flattened_rows

    @classmethod
    def _build_record(
        cls,
        path: Path,
        row_number: int,
        row: dict[str, str],
        *,
        step: int,
        sidecar: Path,
        metadata_rows: dict[int, tuple[int, dict[str, str]]] | None,
    ) -> TrajectoryRecord:
        domains = {
            name: _decode_core_value(row[name], path, row_number, name) for name in cls._core_fields if name != "step"
        }
        extra = {name: value for name, value in row.items() if name not in cls._core_fields}

        for name in extra:
            domain = name.split(".", maxsplit=1)[0]
            if domain in cls._core_domains:
                raise TrajectoryLoadError(
                    path,
                    f"metadata overlaps core domain: {name}",
                    row=row_number,
                    step=step,
                )

        source_paths = {name: path for name in extra}

        if metadata_rows is not None:
            if step not in metadata_rows:
                raise TrajectoryLoadError(sidecar, "missing metadata row for trajectory step", step=step)
            metadata_row_number, metadata_row = metadata_rows[step]
            for name, value in metadata_row.items():
                if name != "step":
                    if name in extra:
                        raise TrajectoryLoadError(
                            sidecar,
                            f"duplicate metadata field: {name}",
                            row=metadata_row_number,
                            step=step,
                        )
                    extra[name] = value
                    source_paths[name] = sidecar

        for name, value in extra.items():
            _set_domain(domains, name, value, source_paths[name], step)

        return TrajectoryRecord(step, path, domains, row_number)

    def _record_at(self, index: int) -> TrajectoryRecord:
        row = self._rows[index]
        record = self._records[index]
        existing = {} if record is None else record._domains
        missing = {
            name: value
            for name, value in row.items()
            if name != "step" and name.split(".", maxsplit=1)[0] not in existing
        }
        if record is None or missing:
            domains = dict(existing)
            for name, value in missing.items():
                _set_domain(domains, name, value, self.output_path, row["step"])
            source = self.output_path if record is None else record.source
            source_row = None if record is None else record.row
            record = TrajectoryRecord(row["step"], source, domains, source_row)
            self._records[index] = record
        return record

    def records(self) -> tuple[TrajectoryRecord, ...]:
        return deepcopy(tuple(self._record_at(index) for index in range(len(self._rows))))

    def __len__(self) -> int:
        """Return the number of trajectory rows."""
        return len(self._rows)

    @property
    def dataframe(self) -> pd.DataFrame:
        """Return a copy of the trajectory DataFrame for analysis."""
        self._materialize()
        return _copy_dataframe(self._dataframe)

    @property
    def output_path(self) -> Path:
        """Return the trajectory CSV path."""
        return self._source_path if self._source_path is not None else self._iteration_dir / self.file_name

    @property
    def metadata_path(self) -> Path:
        """Return the trajectory metadata CSV path."""
        return self._iteration_dir / self.metadata_file_name

    def append(
        self,
        *,
        step: int,
        action: object,
        reward: object,
        observation: object,
        **values: object,
    ) -> pd.Series:
        """Flatten, persist, and store one trajectory row."""
        if self._source_path is not None:
            raise RuntimeError("loaded trajectory is read-only")
        self._validate_step(step)
        if step in self._steps:
            raise ValueError(f"trajectory steps must be unique: step {step} is already recorded")

        record: dict[str, object] = {"step": step}
        domains = {"action": action, "reward": reward, "observation": observation, **values}
        for domain, value in domains.items():
            for field, field_value in _flatten_value(domain, value).items():
                if field in record:
                    raise ValueError(f"trajectory values produce duplicate column: {field}")
                record[field] = _snapshot_value(field_value)

        fields = tuple(record)
        expected_fields = tuple(self._rows[0]) if self._rows else tuple(self._dataframe.columns)
        if expected_fields and fields != expected_fields:
            raise ValueError(f"trajectory record fields changed: expected {expected_fields}, got {fields}")

        row = lazy.pd.Series(record, dtype=object)
        row_trajectory = lazy.pd.Series(
            {
                "step": row["step"],
                "action": action,
                "reward": reward,
                "observation": list(observation.values()) if isinstance(observation, Mapping) else observation,
            },
            dtype=object,
        )
        metadata_fields = tuple(
            field for field in row.index if field == "step" or field.split(".", maxsplit=1)[0] not in self._core_domains
        )
        row_metadata = row[list(metadata_fields)] if len(metadata_fields) > 1 else None
        snapshot = TrajectoryRecord(
            step, self.output_path, {"action": action, "reward": reward, "observation": observation}
        )

        if row_metadata is not None:
            _validate_csv_header(self.metadata_path, tuple(row_metadata.index))
        _append_csv_row(row_trajectory, self.output_path)
        if row_metadata is not None:
            _append_csv_row(row_metadata, self.metadata_path)

        self._rows.append(record)
        self._records.append(snapshot)
        self._steps.add(step)
        position = len(self._rows) - 1
        for fields, index in self._find_index.items():
            index.setdefault(tuple(_hashable_key(record[field]) for field in fields), []).append(position)
        self._frame_dirty = True
        logging.debug("Appended trajectory row for step %s (total rows: %s).", step, len(self))
        return _copy_series(row)

    def find(self, **values: object) -> pd.Series | None:
        """Return a copy of the first row matching all supplied domain values."""
        criteria: dict[str, object] = {}
        for domain, value in values.items():
            for field, field_value in _flatten_value(domain, value).items():
                if field in criteria:
                    raise ValueError(f"trajectory values produce duplicate column: {field}")
                criteria[field] = field_value

        if not self._rows:
            return None

        # One index per distinct criteria field-set, built on first use. Callers query with a
        # stable set of domains, so this is built once and maintained by ``append``.
        fields = tuple(sorted(criteria))
        index = self._find_index.get(fields)
        if index is None:
            index = {}
            for position, record in enumerate(self._rows):
                if any(field not in record for field in fields):
                    continue
                index.setdefault(tuple(_hashable_key(record[field]) for field in fields), []).append(position)
            if not index:
                return None
            self._find_index[fields] = index

        # A bucket narrows the scan; it does not prove equality. Distinct values can share a
        # key, so the exact predicate still decides, keeping the pre-index result.
        bucket = index.get(tuple(_hashable_key(criteria[field]) for field in fields), ())
        record = next(
            (
                candidate
                for candidate in (self._rows[position] for position in bucket)
                if all(_values_match_exact(candidate[field], criteria[field]) for field in fields)
            ),
            None,
        )
        if record is None:
            logging.debug("No matching trajectory row found for %s.", values)
            return None
        logging.debug("Found matching trajectory row at step %s for %s.", record["step"], values)
        return _copy_series(lazy.pd.Series(record, dtype=object))

    @staticmethod
    def values_match(left: object, right: object) -> bool:
        """Whether ``find`` treats two domain values as the same: equal values of equal types."""
        return _values_match_exact(left, right)

    def _materialize(self) -> None:
        """Rebuild the DataFrame from the row buffer, once, when a caller asks for it."""
        if not self._frame_dirty:
            return
        # dtype=object at construction, not astype afterwards: pandas infers a column dtype
        # first, so a column holding both 1 and 2.5 would widen the int to 1.0 before the
        # cast froze it.
        self._dataframe = lazy.pd.DataFrame(self._rows, dtype=object)
        self._frame_dirty = False

    def _validate_dataframe(self) -> None:
        if not self._dataframe.columns.is_unique:
            raise ValueError("trajectory dataframe columns must be unique")
        non_string_columns = [column for column in self._dataframe.columns if not isinstance(column, str)]
        if non_string_columns:
            raise TypeError(f"trajectory dataframe columns must be strings: {non_string_columns}")
        if self._dataframe.empty and len(self._dataframe.columns) == 0:
            return
        if "step" not in self._dataframe.columns:
            raise ValueError("trajectory dataframe must contain a step column")

        steps: set[int] = set()
        for dataframe_step in self._dataframe["step"]:
            step = dataframe_step.item() if hasattr(dataframe_step, "item") else dataframe_step
            self._validate_step(step)
            if step in steps:
                raise ValueError(f"trajectory steps must be unique: step {step} is already recorded")
            steps.add(step)

    @staticmethod
    def _validate_step(step: object) -> None:
        if type(step) is not int or step < 1:
            raise ValueError(f"trajectory step must be a positive integer; got {step}")


def _append_csv_row(row: pd.Series, path: Path) -> None:
    """Validate and append one Series to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = _validate_csv_header(path, tuple(row.index))
    row.to_frame().T.to_csv(path, mode="a", header=header, index=False)
    logging.debug("Wrote trajectory row to %s.", path)


def _validate_csv_header(path: Path, fields: tuple[str, ...]) -> bool:
    """Validate an existing CSV header and return whether a header must be written."""
    write_header = not path.exists() or path.stat().st_size == 0
    if write_header:
        return True
    with path.open(newline="") as file:
        existing_fields = tuple(next(csv.reader(file), ()))
    if existing_fields != fields:
        raise ValueError(f"trajectory file fields do not match: expected {fields}, got {existing_fields}")
    return False


def _flatten_value(key: str, value: object) -> dict[str, object]:
    """Flatten a value into dot-separated columns."""
    if isinstance(value, Mapping):
        record: dict[str, object] = {}
        for child_key, child_value in value.items():
            if not isinstance(child_key, str):
                raise TypeError(f"trajectory mapping keys must be strings: {child_key}")
            for field, field_value in _flatten_value(f"{key}.{child_key}", child_value).items():
                if field in record:
                    raise ValueError(f"trajectory values produce duplicate column: {field}")
                record[field] = field_value
        return record
    return {key: value}


def _copy_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Copy a DataFrame and recursively snapshot object cells."""
    copied = dataframe.copy(deep=True).astype(object)
    for row_index in range(dataframe.shape[0]):
        for column_index in range(dataframe.shape[1]):
            copied.iat[row_index, column_index] = deepcopy(dataframe.iat[row_index, column_index])
    return copied


def _copy_series(series: pd.Series) -> pd.Series:
    """Copy a Series and recursively snapshot object cells."""
    copied = series.copy(deep=True).astype(object)
    for index in range(len(series)):
        copied.iat[index] = deepcopy(series.iat[index])
    return copied


def _snapshot_value(value: Any) -> Any:
    try:
        return deepcopy(value)
    except TypeError:
        if isinstance(value, Mapping):
            return {deepcopy(name): _snapshot_value(child) for name, child in value.items()}
        if isinstance(value, list):
            return [_snapshot_value(child) for child in value]
        if isinstance(value, tuple):
            return tuple(_snapshot_value(child) for child in value)
        raise


def _hashable_key(value: Any) -> Any:
    """
    Return a hashable proxy that groups values :func:`_values_match_exact` would accept.

    The one invariant: values the predicate accepts must never get different keys. A key
    coarser than equality only widens a bucket, which the exact check then filters, but a
    key finer than equality hides a matching row and nothing downstream can recover it.

    So a shared key is not proof of a match, and callers must confirm a candidate with the
    predicate rather than trust the key. The type name is part of the key, keeping ``1``,
    ``1.0`` and ``True`` distinct, which the predicate also requires.
    """
    type_name = type(value).__name__
    if isinstance(value, Mapping):
        # Keys stay themselves, in a frozenset: the predicate compares mappings by key set
        # and order-insensitively, and a frozenset matches both. Stringifying keys would put
        # {1: "a"} and {True: "a"} in different buckets, though the predicate accepts them.
        return (type_name, frozenset((k, _hashable_key(v)) for k, v in value.items()))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return (type_name, tuple(_hashable_key(item) for item in value))
    try:
        hash(value)
    except TypeError:
        # One bucket per type, not repr: repr splits values the predicate accepts, such as
        # the sets {1} and {1.0}, and a split is unrecoverable where a shared bucket is not.
        return (type_name,)
    return (type_name, value)


def _values_match_exact(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        if set(left) != set(right):
            return False
        return all(_values_match_exact(left[key], right[key]) for key in left)
    if isinstance(left, Sequence) and not isinstance(left, (str, bytes)):
        return len(left) == len(right) and all(
            _values_match_exact(left_item, right_item) for left_item, right_item in zip(left, right, strict=True)
        )
    return bool(left == right)


def _decode_numbers(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {name: _decode_numbers(child) for name, child in value.items()}
    if isinstance(value, list):
        return [_decode_numbers(child) for child in value]
    if isinstance(value, str):
        for converter in (int, float):
            try:
                return converter(value)
            except ValueError:
                continue

    return value


def _read_csv(path: Path, *, required: Sequence[str]) -> tuple[list[str], list[tuple[int, dict[str, str]]], str]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            text = handle.read()
    except (OSError, UnicodeError) as error:
        raise TrajectoryLoadError(path, f"cannot read artifact: {error}") from error

    if "\x00" in text:
        raise TrajectoryLoadError(path, "artifact contains a NUL character")

    with Trajectory._csv_read_lock:
        previous_limit = csv.field_size_limit()
        csv.field_size_limit(max(previous_limit, len(text)))
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        try:
            header = next(reader, None)
            if not header:
                raise TrajectoryLoadError(path, "missing CSV header", row=1)
            if any(not name for name in header) or len(header) != len(set(header)):
                raise TrajectoryLoadError(path, "CSV header must contain unique nonempty names", row=1)
            missing = set(required) - set(header)
            if missing:
                raise TrajectoryLoadError(path, f"missing required columns: {sorted(missing)}", row=1)

            rows = []
            for row_number, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise TrajectoryLoadError(
                        path,
                        f"expected {len(header)} fields, got {len(values)}",
                        row=row_number,
                    )
                rows.append((row_number, dict(zip(header, values, strict=True))))
        except csv.Error as error:
            raise TrajectoryLoadError(path, f"malformed CSV: {error}", row=reader.line_num) from error
        finally:
            csv.field_size_limit(previous_limit)

    return header, rows, text


def _read_step(value: str, path: Path, row: int) -> int:
    try:
        step = int(value)
    except ValueError as error:
        raise TrajectoryLoadError(path, f"step must be a nonnegative integer, got {value!r}", row=row) from error
    if step < 0:
        raise TrajectoryLoadError(
            path,
            f"step must be a nonnegative integer, got {value!r}",
            row=row,
            step=step,
        )
    return step


def _decode_core_value(
    value: str,
    path: Path,
    row: int,
    name: str,
) -> Any:
    if name == "observation" and value.startswith("[truncated"):
        return value

    literal = value.lstrip(" 	")
    try:
        expression = _NonfiniteLiteralNames().visit(ast.parse(literal, mode="eval"))
        return ast.literal_eval(expression)
    except (ValueError, SyntaxError, TypeError, RecursionError) as error:
        if not literal or literal[0] not in "[({\"'":
            return value
        raise TrajectoryLoadError(path, f"invalid {name} literal: {error}", row=row) from error


def _set_domain(domains: dict[str, Any], name: str, value: Any, path: Path, step: int) -> None:
    parts = name.split(".")
    if any(not part for part in parts):
        raise TrajectoryLoadError(path, f"empty metadata path component: {name}", step=step)
    current = domains
    for part in parts[:-1]:
        if part not in current:
            current[part] = {}
        child = current[part]
        if not isinstance(child, dict):
            raise TrajectoryLoadError(path, f"conflicting domain path: {name}", step=step)
        current = child

    if parts[-1] in current:
        raise TrajectoryLoadError(path, f"duplicate domain path: {name}", step=step)
    current[parts[-1]] = deepcopy(value)


def _flatten_record(record: TrajectoryRecord) -> dict[str, Any]:
    flattened: dict[str, Any] = {"step": record.step}
    for name, value in record._domains.items():
        flattened.update(_flatten_value(name, value))
    return flattened
