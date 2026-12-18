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

from abc import ABC, abstractmethod

from cloudai._core.datahub.models import Record


class RecordFetch(ABC):
    """Fetch stored records by ID without semantic ranking."""

    @abstractmethod
    def fetch(self, ids: list[str]) -> list[Record]:  # noqa: F841, RUF100 - Vulture: abstract parameter
        """
        Return accessible records for the requested IDs, at most once per ID.

        Missing or inaccessible records are omitted. Result order is unspecified;
        associate results with requests using Record.id. An empty input returns an
        empty list. Request-level access failures must not become empty results.

        Raises:
            ValueError: An ID is empty or the request exceeds provider limits.
            RetrievalError: The provider could not complete the fetch.
        """
        raise NotImplementedError
