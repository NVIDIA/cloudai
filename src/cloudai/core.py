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

"""Core CloudAI base classes and interfaces."""

from ._core.base_installer import BaseInstaller
from ._core.base_job import BaseJob
from ._core.base_reporter import Reporter, case_name
from ._core.base_runner import BaseRunner
from ._core.base_system_parser import BaseSystemParser
from ._core.command_gen_strategy import CommandGenStrategy
from ._core.datahub.exceptions import RetrievalError
from ._core.datahub.models import Record, SemanticRecord
from ._core.datahub.record_fetch import RecordFetch
from ._core.datahub.semantic_retrieval import SemanticRetrieval
from ._core.exceptions import (
    JobFailureError,
    JobIdRetrievalError,
    JobSubmissionError,
    MissingTestError,
    SystemConfigParsingError,
    TestConfigParsingError,
    TestScenarioParsingError,
    format_validation_error,
)
from ._core.grader import Grader
from ._core.grading_strategy import GradingStrategy
from ._core.installables import (
    DockerImage,
    File,
    GitRepo,
    HFModel,
    Installable,
    InstallStatusResult,
    PythonEnvironment,
    PythonExecutable,
)
from ._core.job_status_result import JobStatusResult
from ._core.json_gen_strategy import JsonGenStrategy
from ._core.registry import Registry
from ._core.report_generation_strategy import ReportGenerationStrategy
from ._core.runner import Runner
from ._core.system import System
from ._core.telemetry_collection import collect_telemetry_after_job
from ._core.telemetry_source import TELEMETRY_WINDOW_FILE, TelemetrySample, TelemetrySource
from ._core.test_scenario import (
    METRIC_ERROR,
    ConfigPaths,
    MetricErrorSentinel,
    MetricValue,
    TestDependency,
    TestRun,
    TestScenario,
)
from .configurator.base_agent import BaseAgent, BaseAgentConfig, RewardOverrides
from .configurator.base_gym import Proposal, Trial
from .configurator.cloudai_gym import CloudAIGymEnv
from .configurator.env_params import (
    CategoricalEncoding,
    Encoding,
    ObsLeafDescriptor,
    StructuredObservationProducer,
)
from .configurator.grid_search import GridSearchAgent
from .configurator.gymnasium_adapter import GymnasiumAdapter
from .models.telemetry import TelemetryConfig
from .models.workload import CmdArgs, NsysConfiguration, PredictorConfig, TestDefinition
from .parser import Parser
from .reporter import JUnitReporter, PerTestReporter, StatusReporter, TarballReporter
from .s3_reporter import PreparedS3Upload, S3UploadConfig, S3UploadReporter, S3UploadRequest
from .test_parser import TestParser
from .test_scenario_parser import TestScenarioParser
from .util.object_store import ObjectStore, S3ObjectStore, UploadStats

__all__ = [
    "METRIC_ERROR",
    "TELEMETRY_WINDOW_FILE",
    "BaseAgent",
    "BaseAgentConfig",
    "BaseInstaller",
    "BaseJob",
    "BaseRunner",
    "BaseSystemParser",
    "CategoricalEncoding",
    "CloudAIGymEnv",
    "CmdArgs",
    "CommandGenStrategy",
    "ConfigPaths",
    "DockerImage",
    "Encoding",
    "File",
    "GitRepo",
    "Grader",
    "GradingStrategy",
    "GridSearchAgent",
    "GymnasiumAdapter",
    "HFModel",
    "InstallStatusResult",
    "Installable",
    "JUnitReporter",
    "JobFailureError",
    "JobIdRetrievalError",
    "JobStatusResult",
    "JobSubmissionError",
    "JsonGenStrategy",
    "MetricErrorSentinel",
    "MetricValue",
    "MissingTestError",
    "NsysConfiguration",
    "ObjectStore",
    "ObsLeafDescriptor",
    "Parser",
    "PerTestReporter",
    "PredictorConfig",
    "PreparedS3Upload",
    "Proposal",
    "PythonEnvironment",
    "PythonExecutable",
    "Record",
    "RecordFetch",
    "Registry",
    "ReportGenerationStrategy",
    "Reporter",
    "RetrievalError",
    "RewardOverrides",
    "Runner",
    "S3ObjectStore",
    "S3UploadConfig",
    "S3UploadReporter",
    "S3UploadRequest",
    "SemanticRecord",
    "SemanticRetrieval",
    "StatusReporter",
    "StructuredObservationProducer",
    "System",
    "SystemConfigParsingError",
    "TarballReporter",
    "TelemetryConfig",
    "TelemetrySample",
    "TelemetrySource",
    "TestConfigParsingError",
    "TestDefinition",
    "TestDependency",
    "TestParser",
    "TestRun",
    "TestScenario",
    "TestScenarioParser",
    "TestScenarioParsingError",
    "Trial",
    "UploadStats",
    "case_name",
    "collect_telemetry_after_job",
    "format_validation_error",
]
