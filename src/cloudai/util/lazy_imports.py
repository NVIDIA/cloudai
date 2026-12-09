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

from importlib import import_module
from keyword import iskeyword
from types import ModuleType
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import bokeh
    import bokeh.embed as bokeh_embed
    import bokeh.layouts as bokeh_layouts
    import bokeh.models as bokeh_models
    import bokeh.palettes as bokeh_pallettes
    import bokeh.plotting as bokeh_plotting
    import bokeh.transform as bokeh_transform
    import boto3
    import gymnasium
    import kubernetes as k8s
    import numpy as np
    import pandas as pd


class LazyImports:
    """Class to handle lazy imports of heavy dependencies."""

    def __init__(self):
        self._extension_imports: dict[str, str] = {}
        self._extension_modules: dict[str, ModuleType] = {}
        self._np: ModuleType | None = None
        self._pd: ModuleType | None = None
        self._k8s: ModuleType | None = None
        self._gymnasium: ModuleType | None = None
        self._bokeh: ModuleType | None = None
        self._bokeh_plotting: ModuleType | None = None
        self._bokeh_models: ModuleType | None = None
        self._bokeh_layouts: ModuleType | None = None
        self._bokeh_transform: ModuleType | None = None
        self._bokeh_pallettes: ModuleType | None = None
        self._bokeh_embed: ModuleType | None = None
        self._boto3: ModuleType | None = None

    def register(self, name: str, module_path: str) -> None:
        """Register a lazily imported module under an extension-owned alias."""
        if not name.isidentifier() or iskeyword(name):
            raise ValueError(f"Lazy import alias must be a valid identifier, got {name!r}.")
        if hasattr(type(self), name) or name in self._extension_imports:
            raise ValueError(f"Lazy import alias '{name}' is already registered or reserved.")
        if not module_path:
            raise ValueError("Lazy import module path must not be empty.")
        self._extension_imports[name] = module_path

    def __getattr__(self, name: str) -> ModuleType:
        """Resolve extension-registered aliases on first access."""
        module_path = self._extension_imports.get(name)
        if module_path is None:
            raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")
        if name not in self._extension_modules:
            self._extension_modules[name] = import_module(module_path)
        return self._extension_modules[name]

    @property
    def boto3(self) -> boto3:  # type: ignore[no-any-return]
        """Lazy import of boto3 (optional ``cloudai[s3]`` extra)."""
        if self._boto3 is None:
            try:
                import boto3
            except ImportError as exc:
                raise ImportError(
                    "boto3 is required for S3 object storage. Install it with: pip install 'cloudai[s3]'"
                ) from exc
            self._boto3 = boto3
        return cast("boto3", self._boto3)

    @property
    def np(self) -> np:  # type: ignore[no-any-return]
        """Lazy import of numpy."""
        if self._np is None:
            import numpy as np

            self._np = np
        return cast("np", self._np)

    @property
    def pd(self) -> pd:  # type: ignore[no-any-return]
        """Lazy import of pandas."""
        if self._pd is None:
            import pandas as pd

            self._pd = pd
        return cast("pd", self._pd)

    @property
    def k8s(self) -> k8s:  # type: ignore[no-any-return]
        """Lazy import of kubernetes."""
        if self._k8s is None:
            import kubernetes as k8s

            self._k8s = k8s

        return cast("k8s", self._k8s)

    @property
    def gymnasium(self) -> gymnasium:  # type: ignore[no-any-return]
        """Lazy import of gymnasium (optional ``cloudai[rl]`` extra)."""
        if self._gymnasium is None:
            try:
                import gymnasium
            except ImportError as exc:
                raise ImportError(
                    "gymnasium is required for GymnasiumAdapter. Install it with: pip install 'cloudai[rl]'"
                ) from exc
            self._gymnasium = gymnasium
        return cast("gymnasium", self._gymnasium)

    @property
    def bokeh(self) -> bokeh:  # type: ignore[no-any-return]
        """Lazy import of bokeh."""
        if self._bokeh is None:
            import bokeh as bokeh

            self._bokeh = bokeh

        return cast("bokeh", self._bokeh)

    @property
    def bokeh_plotting(self) -> bokeh_plotting:  # type: ignore[no-any-return]
        """Lazy import of bokeh.plotting."""
        if self._bokeh_plotting is None:
            import bokeh.plotting as bokeh_plotting

            self._bokeh_plotting = bokeh_plotting

        return cast("bokeh_plotting", self._bokeh_plotting)

    @property
    def bokeh_models(self) -> bokeh_models:  # type: ignore[no-any-return]
        """Lazy import of bokeh.models."""
        if self._bokeh_models is None:
            import bokeh.models as bokeh_models

            self._bokeh_models = bokeh_models

        return cast("bokeh_models", self._bokeh_models)

    @property
    def bokeh_layouts(self) -> bokeh_layouts:  # type: ignore[no-any-return]
        """Lazy import of bokeh.layouts."""
        if self._bokeh_layouts is None:
            import bokeh.layouts as bokeh_layouts

            self._bokeh_layouts = bokeh_layouts

        return cast("bokeh_layouts", self._bokeh_layouts)

    @property
    def bokeh_transform(self) -> bokeh_transform:  # type: ignore[no-any-return]
        """Lazy import of bokeh.transform."""
        if self._bokeh_transform is None:
            import bokeh.transform as bokeh_transform

            self._bokeh_transform = bokeh_transform

        return cast("bokeh_transform", self._bokeh_transform)

    @property
    def bokeh_pallettes(self) -> bokeh_pallettes:  # type: ignore[no-any-return]
        """Lazy import of bokeh.palettes."""
        if self._bokeh_pallettes is None:
            import bokeh.palettes as bokeh_pallettes

            self._bokeh_pallettes = bokeh_pallettes

        return cast("bokeh_pallettes", self._bokeh_pallettes)

    @property
    def bokeh_embed(self) -> bokeh_embed:  # type: ignore[no-any-return]
        """Lazy import of bokeh.embed."""
        if self._bokeh_embed is None:
            import bokeh.embed as bokeh_embed

            self._bokeh_embed = bokeh_embed

        return cast("bokeh_embed", self._bokeh_embed)


lazy = LazyImports()
