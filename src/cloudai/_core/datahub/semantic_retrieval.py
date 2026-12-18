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

from cloudai._core.datahub.models import SemanticRecord


class SemanticRetrieval(ABC):
    """Semantic search over a provider's Data Hub records."""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        min_match_score: float | None = None,  # noqa: F841, RUF100 - Vulture: abstract parameter
    ) -> list[SemanticRecord]:
        """
        Return up to limit matches in descending match_score order.

        Implementations define the score scale and return only scores at or above
        min_match_score when supplied. None applies no caller-specified threshold.
        Scores are comparable within a query and provider, not across providers.
        Return an empty list when no records match.

        Raises:
            ValueError: The query is blank, limit is not positive, or the threshold
                is invalid for the provider's score scale.
            RetrievalError: The provider could not complete the search.
        """
        raise NotImplementedError
