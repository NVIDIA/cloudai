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

from importlib.metadata import entry_points

import cloudai.util.lazy_imports
from cloudai.core import Registry

_registration_state = "new"


def register_entrypoint_agents():
    from cloudai.core import Registry

    eps = entry_points(group="cloudai.agents")
    for ep in eps:
        Registry().add_agent(ep.name, ep)


def register_entrypoint_reward_functions():
    from cloudai.core import Registry

    eps = entry_points(group="cloudai.reward_functions")
    for ep in eps:
        Registry().add_reward_function(ep.name, ep)


def register_extensions(registry: Registry) -> None:
    """
    Load installed CloudAI extensions after built-in registration completes.

    Extension entry points must reference a setup function accepting the real
    CloudAI Registry and the shared lazy-import registry.
    """
    for ep in entry_points(group="cloudai.extensions"):
        try:
            setup = ep.load()
            if not callable(setup):
                raise TypeError(f"CloudAI extension '{ep.name}' must resolve to a callable setup function.")
            setup(registry, lazy_imports=cloudai.util.lazy_imports.lazy)
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize CloudAI extension '{ep.name}'.") from exc


def register_all():
    """Initialize built-ins and installed extensions once, at application startup."""
    global _registration_state
    if _registration_state == "done":
        return
    if _registration_state != "new":
        raise RuntimeError(f"CloudAI registration is already {_registration_state}.")

    _registration_state = "running"
    try:
        _register_builtins()
        register_entrypoint_agents()
        register_entrypoint_reward_functions()
        register_extensions(Registry())
    except Exception:
        _registration_state = "failed"
        raise
    _registration_state = "done"


def _register_builtins():
    """Register all workloads, systems, runners, installers, and strategies."""
    from cloudai.configurator.grid_search import GridSearchAgent
    from cloudai.configurator.reward_functions import (
        ai_dynamo_log_scale_reward,
        ai_dynamo_ratio_normalized_reward,
        ai_dynamo_weighted_normalized_reward,
        identity_reward,
        inverse_reward,
        negative_reward,
    )
    from cloudai.core import Registry
    from cloudai.models.scenario import ReportConfig
    from cloudai.report_generator.pareto_report import ParetoReportConfig, ParetoReporter
    from cloudai.report_generator.training import TrainingReporter
    from cloudai.reporter import DSEReporter, JUnitReporter, PerTestReporter, StatusReporter, TarballReporter
    from cloudai.s3_reporter import S3UploadConfig, S3UploadReporter

    # Import systems
    from cloudai.systems.kubernetes import KubernetesInstaller, KubernetesRunner, KubernetesSystem
    from cloudai.systems.lsf import LSFInstaller, LSFRunner, LSFSystem
    from cloudai.systems.runai import RunAIRunner, RunAISystem
    from cloudai.systems.slurm import SlurmInstaller, SlurmRunner, SlurmSystem
    from cloudai.systems.standalone import StandaloneInstaller, StandaloneRunner, StandaloneSystem
    from cloudai.workloads.ai_dynamo import (
        AIDynamoComparisonReport,
        AIDynamoKubernetesJsonGenStrategy,
        AIDynamoReportGenerationStrategy,
        AIDynamoSlurmCommandGenStrategy,
        AIDynamoTestDefinition,
    )
    from cloudai.workloads.aiconfig import (
        AiconfiguratorReportGenerationStrategy,
        AiconfiguratorStandaloneCommandGenStrategy,
        AiconfiguratorTestDefinition,
    )

    # Import all workloads and their strategies
    from cloudai.workloads.bash_cmd.bash_cmd import BashCmdCommandGenStrategy, BashCmdTestDefinition
    from cloudai.workloads.chakra_replay import (
        ChakraReplayGradingStrategy,
        ChakraReplayReportGenerationStrategy,
        ChakraReplaySlurmCommandGenStrategy,
        ChakraReplayTestDefinition,
    )
    from cloudai.workloads.ddlb import (
        DDLBTestDefinition,
        DDLBTestSlurmCommandGenStrategy,
    )
    from cloudai.workloads.deepep import (
        DeepEPSlurmCommandGenStrategy,
        DeepEPTestDefinition,
    )
    from cloudai.workloads.dynamo_mocker import (
        DynamoMockerReportGenerationStrategy,
        DynamoMockerStandaloneCommandGenStrategy,
        DynamoMockerTestDefinition,
    )
    from cloudai.workloads.fio import (
        FioReportGenerationStrategy,
        FioSlurmCommandGenStrategy,
        FioStandaloneCommandGenStrategy,
        FioTestDefinition,
    )
    from cloudai.workloads.jax_toolbox import (
        GPTTestDefinition,
        GrokTestDefinition,
        JaxToolboxGradingStrategy,
        JaxToolboxReportGenerationStrategy,
        JaxToolboxSlurmCommandGenStrategy,
        NemotronTestDefinition,
    )
    from cloudai.workloads.megatron_bridge import (
        MegatronBridgeReportGenerationStrategy,
        MegatronBridgeSlurmCommandGenStrategy,
        MegatronBridgeTestDefinition,
    )
    from cloudai.workloads.megatron_run import (
        CheckpointTimingReportGenerationStrategy,
        MegatronRunReportGenerationStrategy,
        MegatronRunSlurmCommandGenStrategy,
        MegatronRunTestDefinition,
    )
    from cloudai.workloads.moe_benchmark import (
        MoEBenchmarkReportGenerationStrategy,
        MoEBenchmarkSlurmCommandGenStrategy,
        MoEBenchmarkTestDefinition,
        MoEBenchmarkThroughputReporter,
    )
    from cloudai.workloads.nccl_test import (
        ComparisonReportConfig,
        NcclComparisonReport,
        NCCLTestDefinition,
        NcclTestGradingStrategy,
        NcclTestKubernetesJsonGenStrategy,
        NcclTestPerformanceReportGenerationStrategy,
        NcclTestRunAIJsonGenStrategy,
        NcclTestSlurmCommandGenStrategy,
    )
    from cloudai.workloads.nemo_launcher import (
        NeMoLauncherGradingStrategy,
        NeMoLauncherReportGenerationStrategy,
        NeMoLauncherSlurmCommandGenStrategy,
        NeMoLauncherTestDefinition,
    )
    from cloudai.workloads.nemo_run import (
        NeMoRunDataStoreReportGenerationStrategy,
        NeMoRunReportGenerationStrategy,
        NeMoRunSlurmCommandGenStrategy,
        NeMoRunTestDefinition,
    )
    from cloudai.workloads.nixl_bench import (
        NIXLBenchComparisonReport,
        NIXLBenchReportGenerationStrategy,
        NIXLBenchSlurmCommandGenStrategy,
        NIXLBenchTestDefinition,
    )
    from cloudai.workloads.nixl_ep import (
        NixlEPComparisonReport,
        NixlEPReportGenerationStrategy,
        NixlEPSlurmCommandGenStrategy,
        NixlEPTestDefinition,
    )
    from cloudai.workloads.nixl_kvbench import NIXLKVBenchSlurmCommandGenStrategy, NIXLKVBenchTestDefinition
    from cloudai.workloads.nixl_perftest import (
        NIXLKVBenchDummyReport,
        NixlPerftestSlurmCommandGenStrategy,
        NixlPerftestTestDefinition,
    )
    from cloudai.workloads.osu_bench import (
        OSUBenchComparisonReport,
        OSUBenchReportGenerationStrategy,
        OSUBenchSlurmCommandGenStrategy,
        OSUBenchTestDefinition,
    )
    from cloudai.workloads.sglang import (
        SGLangBenchReportGenerationStrategy,
        SGLangComparisonReport,
        SglangSlurmCommandGenStrategy,
        SglangTestDefinition,
    )
    from cloudai.workloads.sleep import (
        SleepGradingStrategy,
        SleepKubernetesJsonGenStrategy,
        SleepLSFCommandGenStrategy,
        SleepSlurmCommandGenStrategy,
        SleepStandaloneCommandGenStrategy,
        SleepTestDefinition,
    )
    from cloudai.workloads.slurm_container import SlurmContainerCommandGenStrategy, SlurmContainerTestDefinition
    from cloudai.workloads.srt_slurm import (
        SRTSlurmCommandGenStrategy,
        SRTSlurmReportGenerationStrategy,
        SRTSlurmTestDefinition,
    )
    from cloudai.workloads.triton_inference import (
        TritonInferenceReportGenerationStrategy,
        TritonInferenceSlurmCommandGenStrategy,
        TritonInferenceTestDefinition,
    )
    from cloudai.workloads.ucc_test import (
        UCCTestDefinition,
        UCCTestGradingStrategy,
        UCCTestReportGenerationStrategy,
        UCCTestSlurmCommandGenStrategy,
    )
    from cloudai.workloads.vllm import (
        VLLMBenchReportGenerationStrategy,
        VLLMComparisonReport,
        VllmSlurmCommandGenStrategy,
        VllmTestDefinition,
    )

    Registry().add_runner("slurm", SlurmRunner)
    Registry().add_runner("kubernetes", KubernetesRunner)
    Registry().add_runner("standalone", StandaloneRunner)
    Registry().add_runner("lsf", LSFRunner)
    Registry().add_runner("runai", RunAIRunner)

    Registry().add_json_gen_strategy(KubernetesSystem, SleepTestDefinition, SleepKubernetesJsonGenStrategy)
    Registry().add_json_gen_strategy(KubernetesSystem, NCCLTestDefinition, NcclTestKubernetesJsonGenStrategy)
    Registry().add_json_gen_strategy(KubernetesSystem, AIDynamoTestDefinition, AIDynamoKubernetesJsonGenStrategy)
    Registry().add_json_gen_strategy(RunAISystem, NCCLTestDefinition, NcclTestRunAIJsonGenStrategy)

    Registry().add_grading_strategy(SlurmSystem, NCCLTestDefinition, NcclTestGradingStrategy)
    Registry().add_grading_strategy(SlurmSystem, UCCTestDefinition, UCCTestGradingStrategy)
    Registry().add_grading_strategy(SlurmSystem, SleepTestDefinition, SleepGradingStrategy)
    Registry().add_grading_strategy(SlurmSystem, NeMoLauncherTestDefinition, NeMoLauncherGradingStrategy)
    Registry().add_grading_strategy(SlurmSystem, GPTTestDefinition, JaxToolboxGradingStrategy)
    Registry().add_grading_strategy(SlurmSystem, GrokTestDefinition, JaxToolboxGradingStrategy)
    Registry().add_grading_strategy(SlurmSystem, NemotronTestDefinition, JaxToolboxGradingStrategy)
    Registry().add_grading_strategy(SlurmSystem, ChakraReplayTestDefinition, ChakraReplayGradingStrategy)

    Registry().add_command_gen_strategy(StandaloneSystem, SleepTestDefinition, SleepStandaloneCommandGenStrategy)
    Registry().add_command_gen_strategy(LSFSystem, SleepTestDefinition, SleepLSFCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, SleepTestDefinition, SleepSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(
        StandaloneSystem, AiconfiguratorTestDefinition, AiconfiguratorStandaloneCommandGenStrategy
    )
    Registry().add_command_gen_strategy(
        StandaloneSystem, DynamoMockerTestDefinition, DynamoMockerStandaloneCommandGenStrategy
    )
    Registry().add_command_gen_strategy(StandaloneSystem, FioTestDefinition, FioStandaloneCommandGenStrategy)

    Registry().add_command_gen_strategy(SlurmSystem, MegatronRunTestDefinition, MegatronRunSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, NCCLTestDefinition, NcclTestSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, DDLBTestDefinition, DDLBTestSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(
        SlurmSystem, MegatronBridgeTestDefinition, MegatronBridgeSlurmCommandGenStrategy
    )

    Registry().add_command_gen_strategy(SlurmSystem, NeMoLauncherTestDefinition, NeMoLauncherSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, NeMoRunTestDefinition, NeMoRunSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, NIXLBenchTestDefinition, NIXLBenchSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, NixlEPTestDefinition, NixlEPSlurmCommandGenStrategy)

    Registry().add_command_gen_strategy(SlurmSystem, GPTTestDefinition, JaxToolboxSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, GrokTestDefinition, JaxToolboxSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, NemotronTestDefinition, JaxToolboxSlurmCommandGenStrategy)

    Registry().add_command_gen_strategy(SlurmSystem, UCCTestDefinition, UCCTestSlurmCommandGenStrategy)

    Registry().add_command_gen_strategy(SlurmSystem, ChakraReplayTestDefinition, ChakraReplaySlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, DeepEPTestDefinition, DeepEPSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, MoEBenchmarkTestDefinition, MoEBenchmarkSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, SlurmContainerTestDefinition, SlurmContainerCommandGenStrategy)
    Registry().add_command_gen_strategy(
        SlurmSystem, TritonInferenceTestDefinition, TritonInferenceSlurmCommandGenStrategy
    )
    Registry().add_command_gen_strategy(SlurmSystem, NixlPerftestTestDefinition, NixlPerftestSlurmCommandGenStrategy)

    Registry().add_command_gen_strategy(SlurmSystem, AIDynamoTestDefinition, AIDynamoSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, BashCmdTestDefinition, BashCmdCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, NIXLKVBenchTestDefinition, NIXLKVBenchSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, OSUBenchTestDefinition, OSUBenchSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, FioTestDefinition, FioSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, SglangTestDefinition, SglangSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, VllmTestDefinition, VllmSlurmCommandGenStrategy)
    Registry().add_command_gen_strategy(SlurmSystem, SRTSlurmTestDefinition, SRTSlurmCommandGenStrategy)

    Registry().add_installer("slurm", SlurmInstaller)
    Registry().add_installer("standalone", StandaloneInstaller)
    Registry().add_installer("kubernetes", KubernetesInstaller)
    Registry().add_installer("lsf", LSFInstaller)

    Registry().add_system("slurm", SlurmSystem)
    Registry().add_system("standalone", StandaloneSystem)
    Registry().add_system("kubernetes", KubernetesSystem)
    Registry().add_system("lsf", LSFSystem)
    Registry().add_system("runai", RunAISystem)

    Registry().add_test_definition("UCCTest", UCCTestDefinition)
    Registry().add_test_definition("NcclTest", NCCLTestDefinition)
    Registry().add_test_definition("DDLBTest", DDLBTestDefinition)
    Registry().add_test_definition("ChakraReplay", ChakraReplayTestDefinition)
    Registry().add_test_definition("DeepEP", DeepEPTestDefinition)
    Registry().add_test_definition("MoEBenchmark", MoEBenchmarkTestDefinition)
    Registry().add_test_definition("Sleep", SleepTestDefinition)
    Registry().add_test_definition("NeMoLauncher", NeMoLauncherTestDefinition)
    Registry().add_test_definition("NeMoRun", NeMoRunTestDefinition)
    Registry().add_test_definition("JaxToolboxGPT", GPTTestDefinition)
    Registry().add_test_definition("JaxToolboxGrok", GrokTestDefinition)
    Registry().add_test_definition("JaxToolboxNemotron", NemotronTestDefinition)
    Registry().add_test_definition("SlurmContainer", SlurmContainerTestDefinition)
    Registry().add_test_definition("MegatronRun", MegatronRunTestDefinition)
    Registry().add_test_definition("MegatronBridge", MegatronBridgeTestDefinition)
    Registry().add_test_definition("TritonInference", TritonInferenceTestDefinition)
    Registry().add_test_definition("NIXLBench", NIXLBenchTestDefinition)
    Registry().add_test_definition("NixlEP", NixlEPTestDefinition)
    Registry().add_test_definition("AIDynamo", AIDynamoTestDefinition)
    Registry().add_test_definition("BashCmd", BashCmdTestDefinition)
    Registry().add_test_definition("SRTSlurm", SRTSlurmTestDefinition)
    Registry().add_test_definition("NixlPerftest", NixlPerftestTestDefinition)
    Registry().add_test_definition("NIXLKVBench", NIXLKVBenchTestDefinition)
    Registry().add_test_definition("Aiconfigurator", AiconfiguratorTestDefinition)
    Registry().add_test_definition("DynamoMocker", DynamoMockerTestDefinition)
    Registry().add_test_definition("OSUBench", OSUBenchTestDefinition)
    Registry().add_test_definition("Fio", FioTestDefinition)
    Registry().add_test_definition("sglang", SglangTestDefinition)
    Registry().add_test_definition("vllm", VllmTestDefinition)

    Registry().add_agent("grid_search", GridSearchAgent)

    Registry().add_report(ChakraReplayTestDefinition, ChakraReplayReportGenerationStrategy)
    Registry().add_report(MoEBenchmarkTestDefinition, MoEBenchmarkReportGenerationStrategy)
    Registry().add_report(GPTTestDefinition, JaxToolboxReportGenerationStrategy)
    Registry().add_report(GrokTestDefinition, JaxToolboxReportGenerationStrategy)
    Registry().add_report(MegatronRunTestDefinition, CheckpointTimingReportGenerationStrategy)
    Registry().add_report(MegatronRunTestDefinition, MegatronRunReportGenerationStrategy)
    Registry().add_report(MegatronBridgeTestDefinition, MegatronBridgeReportGenerationStrategy)
    Registry().add_report(NCCLTestDefinition, NcclTestPerformanceReportGenerationStrategy)
    Registry().add_report(NeMoLauncherTestDefinition, NeMoLauncherReportGenerationStrategy)
    Registry().add_report(NeMoRunTestDefinition, NeMoRunReportGenerationStrategy)
    Registry().add_report(NeMoRunTestDefinition, NeMoRunDataStoreReportGenerationStrategy)
    Registry().add_report(NemotronTestDefinition, JaxToolboxReportGenerationStrategy)
    Registry().add_report(UCCTestDefinition, UCCTestReportGenerationStrategy)
    Registry().add_report(TritonInferenceTestDefinition, TritonInferenceReportGenerationStrategy)
    Registry().add_report(NIXLBenchTestDefinition, NIXLBenchReportGenerationStrategy)
    Registry().add_report(NixlEPTestDefinition, NixlEPReportGenerationStrategy)
    Registry().add_report(AIDynamoTestDefinition, AIDynamoReportGenerationStrategy)
    Registry().add_report(AiconfiguratorTestDefinition, AiconfiguratorReportGenerationStrategy)
    Registry().add_report(DynamoMockerTestDefinition, DynamoMockerReportGenerationStrategy)
    Registry().add_report(FioTestDefinition, FioReportGenerationStrategy)
    Registry().add_report(NixlPerftestTestDefinition, NIXLKVBenchDummyReport)
    Registry().add_report(OSUBenchTestDefinition, OSUBenchReportGenerationStrategy)
    Registry().add_report(SglangTestDefinition, SGLangBenchReportGenerationStrategy)
    Registry().add_report(VllmTestDefinition, VLLMBenchReportGenerationStrategy)
    Registry().add_report(SRTSlurmTestDefinition, SRTSlurmReportGenerationStrategy)

    Registry().add_scenario_report("per_test", PerTestReporter, ReportConfig(enable=True))
    Registry().add_scenario_report("training", TrainingReporter, ReportConfig(enable=True))
    Registry().add_scenario_report(
        "moe_benchmark_throughput",
        MoEBenchmarkThroughputReporter,
        ReportConfig(enable=True),
    )
    Registry().add_scenario_report("status", StatusReporter, ReportConfig(enable=True))
    Registry().add_scenario_report("junit", JUnitReporter, ReportConfig(enable=False))
    Registry().add_scenario_report("dse", DSEReporter, ReportConfig(enable=True))
    Registry().add_scenario_report("pareto", ParetoReporter, ParetoReportConfig())
    Registry().add_scenario_report("tarball", TarballReporter, ReportConfig(enable=True))
    Registry().add_scenario_report("s3", S3UploadReporter, S3UploadConfig(enable=False))
    Registry().add_scenario_report(
        "nixl_bench_summary",
        NIXLBenchComparisonReport,
        ComparisonReportConfig(enable=True, group_by=["backend", "op_type"]),
    )
    Registry().add_scenario_report(
        "nixl_ep_comparison",
        NixlEPComparisonReport,
        ComparisonReportConfig(enable=True),
    )
    Registry().add_scenario_report(
        "nccl_comparison", NcclComparisonReport, ComparisonReportConfig(enable=True, group_by=["subtest_name"])
    )
    Registry().add_scenario_report(
        "osu_bench_comparison",
        OSUBenchComparisonReport,
        ComparisonReportConfig(enable=True, group_by=["benchmark"]),
    )
    Registry().add_scenario_report(
        "ai_dynamo_comparison",
        AIDynamoComparisonReport,
        ComparisonReportConfig(enable=True),
    )
    Registry().add_scenario_report(
        "vllm_comparison",
        VLLMComparisonReport,
        ComparisonReportConfig(enable=True),
    )
    Registry().add_scenario_report(
        "sglang_comparison",
        SGLangComparisonReport,
        ComparisonReportConfig(enable=True),
    )

    Registry().add_reward_function("inverse", inverse_reward)
    Registry().add_reward_function("negative", negative_reward)
    Registry().add_reward_function("identity", identity_reward)
    Registry().add_reward_function("ai_dynamo_weighted_normalized", ai_dynamo_weighted_normalized_reward)
    Registry().add_reward_function("ai_dynamo_ratio_normalized", ai_dynamo_ratio_normalized_reward)
    Registry().add_reward_function("ai_dynamo_log_scale", ai_dynamo_log_scale_reward)
