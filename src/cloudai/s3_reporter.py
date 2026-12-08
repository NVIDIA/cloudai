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

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pydantic import Field, model_validator
from typing_extensions import Self

from .core import Reporter
from .models.output import Experiment
from .models.scenario import ReportConfig
from .reporter import TarballReporter
from .util.object_store import S3ObjectStore, join_key
from .util.utils import get_current_username


@dataclass(frozen=True)
class S3UploadRequest:
    """
    Resolved destination for one S3 upload.

    The prefix includes the system, experiment owner, and results directory.
    These labels do not establish caller identity.
    """

    bucket: str
    key_prefix: str
    region: Optional[str]
    endpoint_url: Optional[str]


@dataclass(frozen=True)
class PreparedS3Upload:
    """A prepared store and approved prefix for one upload."""

    store: S3ObjectStore = field(repr=False)
    key_prefix: str


class S3UploadConfig(ReportConfig):
    """
    Configuration for uploading a scenario results directory to object storage.

    Destination fields fall back to environment variables when not set in TOML, so a
    cluster-wide destination can be supplied by the environment while a scenario can
    still override it. Credentials are never read from here; by default, boto3 resolves
    them from its standard chain.
    """

    bucket: str = Field(default_factory=lambda: os.getenv("CLOUDAI_S3_BUCKET", ""))
    prefix: str = Field(default_factory=lambda: os.getenv("CLOUDAI_S3_PREFIX", ""))
    endpoint_url: Optional[str] = Field(default_factory=lambda: os.getenv("CLOUDAI_S3_ENDPOINT_URL") or None)
    region: Optional[str] = None
    upload_tree: bool = True
    upload_tarball: bool = False
    upload_concurrency: int = Field(default=8, ge=1)

    @model_validator(mode="after")
    def at_least_one_upload_mode(self) -> Self:
        if not (self.upload_tree or self.upload_tarball):
            raise ValueError("At least one of 'upload_tree' or 'upload_tarball' must be enabled.")
        return self


class S3UploadReporter(Reporter):
    """Uploads the scenario results directory to object storage."""

    def prepare_upload(self, request: S3UploadRequest) -> Optional[PreparedS3Upload]:
        """
        Prepare a store and destination before the first S3 request.

        Override to authorize the destination or supply a preconfigured client.
        Return ``None`` to skip; exceptions reach the report error handler without
        falling back to default credentials. Extensions own credential renewal.
        The returned store is used as is, with no further requests before the upload.

        The default uses boto3's standard credential chain and skips an unset or
        missing bucket.
        """
        if not request.bucket:
            logging.warning(
                "S3 upload is enabled but no bucket is configured. "
                "Set 'bucket' in the report config or the CLOUDAI_S3_BUCKET environment variable."
            )
            return None
        store = S3ObjectStore(bucket=request.bucket, endpoint_url=request.endpoint_url, region=request.region)
        if not store.bucket_exists():
            logging.warning(f"Bucket '{store.bucket}' does not exist, skipping results upload.")
            return None
        return PreparedS3Upload(store=store, key_prefix=request.key_prefix)

    def generate(self) -> None:
        config = self.config
        if not isinstance(config, S3UploadConfig):
            logging.warning(f"Expected S3UploadConfig, got {type(config).__name__}, skipping results upload.")
            return

        if not self.results_root.exists():
            logging.warning(f"Results directory {self.results_root} does not exist, skipping results upload.")
            return

        owner = self._experiment_owner()
        user = owner or get_current_username() or "unknown"
        prepared = self.prepare_upload(
            S3UploadRequest(
                bucket=config.bucket,
                key_prefix=join_key(config.prefix, self.system.name, user, self.results_root.name),
                region=config.region,
                endpoint_url=config.endpoint_url,
            )
        )
        if prepared is None:
            logging.debug("S3 upload skipped by prepare_upload.")
            return
        if not owner:
            logging.warning("Experiment owner unavailable; using '%s' in the S3 path.", user)
        store, key_prefix = prepared.store, prepared.key_prefix

        if config.upload_tree:
            stats = store.upload_directory(self.results_root, key_prefix, max_workers=config.upload_concurrency)
            logging.info(
                f"Uploaded {stats.files_uploaded} file(s), {stats.bytes_uploaded} byte(s) to {store.uri(key_prefix)} "
                f"in {stats.duration_seconds:.2f}s"
            )
            if stats.failures:
                logging.warning(
                    f"Failed to upload {len(stats.failures)} file(s) to {store.uri(key_prefix)}, "
                    "see debug log for details"
                )

        if config.upload_tarball:
            self.upload_tarball(store, key_prefix)

    def _experiment_owner(self) -> str:
        # generate-report has no in-memory experiment; read its saved owner.
        try:
            return Experiment.model_validate_json(
                (self.results_root / "experiment.json").read_text(encoding="utf-8")
            ).user
        except (OSError, ValueError):
            return ""

    def upload_tarball(self, store: S3ObjectStore, key_prefix: str) -> bool:
        """
        Upload a tarball of the results directory, (re)creating it if it is missing or stale.

        TarballReporter only produces a tarball when a test run failed, so we cannot
        assume one is already present. A leftover tarball from an earlier run may predate
        regenerated reports, so it is reused only if nothing in the directory is newer.

        Returns:
            Whether the tarball was uploaded.
        """
        tarball_path = Path(str(self.results_root) + ".tgz")
        try:
            if not tarball_path.exists() or self._tarball_is_stale(tarball_path):
                TarballReporter(self.system, self.test_scenario, self.results_root, self.config).create_tarball(
                    self.results_root
                )
        except Exception as e:
            logging.warning(f"Failed to prepare tarball {tarball_path}, see debug log for details")
            logging.debug(e, exc_info=True)
            return False

        key = join_key(key_prefix, tarball_path.name)
        try:
            store.upload_file(tarball_path, key)
        except Exception as e:
            logging.warning(f"Failed to upload tarball to {store.uri(key)}, see debug log for details")
            logging.debug(e, exc_info=True)
            return False
        logging.info(f"Uploaded tarball to {store.uri(key)}")
        return True

    def _tarball_is_stale(self, tarball_path: Path) -> bool:
        """Whether anything in the results directory was modified after the tarball was written."""
        tarball_mtime = tarball_path.stat().st_mtime
        entries = [self.results_root, *self.results_root.rglob("*")]
        return any(entry.stat().st_mtime > tarball_mtime for entry in entries)
