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

import fnmatch
import logging
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .lazy_imports import lazy


def join_key(*parts: str) -> str:
    """Join object key parts with '/', dropping empties and collapsing separators."""
    cleaned = [p.strip("/") for p in parts if p and p.strip("/")]
    return "/".join(cleaned)


@dataclass
class UploadStats:
    """Summary of an upload operation."""

    files_uploaded: int = 0
    bytes_uploaded: int = 0
    failures: list[tuple[Path, str]] = field(default_factory=list)
    duration_seconds: float = 0.0

    @property
    def is_successful(self) -> bool:
        return not self.failures


class ObjectStore(ABC):
    """Minimal object storage interface used to publish CloudAI artifacts."""

    @abstractmethod
    def uri(self, key: str) -> str:
        """Return a human-readable URI for the given key, for logging."""
        ...

    @abstractmethod
    def upload_file(self, local_path: Path, key: str) -> None:
        """Upload a single file to the given key."""
        ...

    def upload_directory(
        self,
        local_dir: Path,
        key_prefix: str = "",
        exclude: Optional[list[str]] = None,
        max_workers: int = 8,
    ) -> UploadStats:
        """
        Upload every file under ``local_dir``, preserving relative paths.

        Args:
            local_dir: Directory to walk.
            key_prefix: Key prefix to place the tree under.
            exclude: Glob patterns matched against paths relative to ``local_dir``.
                Matching files are skipped.
            max_workers: Number of files to upload concurrently. Bounded by the actual
                number of files, so small trees don't spin up idle threads.

        Returns:
            Stats describing what was uploaded, including wall-clock time spent
            uploading (excluding the directory walk). Individual file failures are
            collected rather than raised, so a single bad file does not abort the
            whole upload.
        """
        stats = UploadStats()
        exclude = exclude or []

        to_upload: list[tuple[Path, str]] = []
        for path in sorted(local_dir.rglob("*")):
            if not path.is_file():
                continue

            relative = path.relative_to(local_dir)
            if any(fnmatch.fnmatch(str(relative), pattern) for pattern in exclude):
                logging.debug(f"Skipping excluded file {relative}")
                continue

            to_upload.append((path, join_key(key_prefix, relative.as_posix())))

        if not to_upload:
            return stats

        start = time.perf_counter()
        workers = min(max_workers, len(to_upload))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(self._upload_one, path, key): (path, key) for path, key in to_upload}
            for future in as_completed(futures):
                path, key = futures[future]
                try:
                    size = future.result()
                except Exception as e:
                    logging.debug(f"Failed to upload {path} to {self.uri(key)}: {e}", exc_info=True)
                    stats.failures.append((path, str(e)))
                    continue

                stats.files_uploaded += 1
                stats.bytes_uploaded += size
        stats.duration_seconds = time.perf_counter() - start

        return stats

    def _upload_one(self, path: Path, key: str) -> int:
        size = path.stat().st_size
        self.upload_file(path, key)
        return size


class S3ObjectStore(ObjectStore):
    """
    S3-backed object store.

    An optional preconfigured client supports temporary credentials without
    changing process-wide AWS settings. It carries its own endpoint and region,
    so ``endpoint_url`` and ``region`` are then unused. Without one (``client=None``),
    a client is created lazily and credentials are resolved by boto3's standard
    chain. Secrets are never read from CloudAI configuration.
    """

    def __init__(
        self,
        bucket: str,
        endpoint_url: Optional[str] = None,
        region: Optional[str] = None,
        *,
        client: Any = None,
    ) -> None:
        self.bucket = bucket
        self.endpoint_url = endpoint_url
        self.region = region
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = lazy.boto3.client("s3", endpoint_url=self.endpoint_url, region_name=self.region)
        return self._client

    def uri(self, key: str) -> str:
        return f"s3://{join_key(self.bucket, key)}"

    def upload_file(self, local_path: Path, key: str) -> None:
        self.client.upload_file(str(local_path), self.bucket, key)

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
        except self.client.exceptions.ClientError as e:
            if e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                return False
            raise
        return True

    def bucket_exists(self) -> bool:
        """
        Return False only when the configured bucket definitively does not exist (404).

        A 403 is not treated as missing: HeadBucket needs ``s3:ListBucket``, which
        write-only credentials (``s3:PutObject`` only) commonly lack, even though
        uploads would succeed. If access really is denied, the per-file uploads fail
        and are reported.
        """
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except self.client.exceptions.ClientError as e:
            status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status == 404:
                logging.debug(f"Bucket '{self.bucket}' does not exist: {e}")
                return False
            if status == 403:
                logging.debug(f"Cannot verify bucket '{self.bucket}' (access denied on HeadBucket), proceeding: {e}")
                return True
            raise
        return True
