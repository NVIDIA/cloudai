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

import importlib.metadata

import cloudai.core
import cloudai.util.lazy_imports


def register_entrypoint_agents():

    eps = importlib.metadata.entry_points(group="cloudai.agents")
    for ep in eps:
        cloudai.core.Registry().add_entrypoint_agent(ep.name, ep)


def register_entrypoint_reward_functions():

    eps = importlib.metadata.entry_points(group="cloudai.reward_functions")
    for ep in eps:
        cloudai.core.Registry().add_entrypoint_reward_function(ep.name, ep)


def register_extensions(registry: cloudai.core.Registry) -> None:
    """
    Load installed CloudAI extensions after built-in registration completes.

    Extension entry points must reference a setup function accepting the real
    CloudAI Registry and the shared lazy-import registry.
    """
    for ep in importlib.metadata.entry_points(group="cloudai.extensions"):
        try:
            setup = ep.load()
            if not callable(setup):
                raise TypeError(f"CloudAI extension '{ep.name}' must resolve to a callable setup function.")
            setup(registry, lazy_imports=cloudai.util.lazy_imports.lazy)
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize CloudAI extension '{ep.name}'.") from exc


def register_all():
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

    cloudai.core.Registry().add_runner("slurm", SlurmRunner)
    cloudai.core.Registry().add_runner("kubernetes", KubernetesRunner)
    cloudai.core.Registry().add_runner("standalone", StandaloneRunner)
    cloudai.core.Registry().add_runner("lsf", LSFRunner)
    cloudai.core.Registry().add_runner("runai", RunAIRunner)

    cloudai.core.Registry().add_json_gen_strategy(KubernetesSystem, SleepTestDefinition, SleepKubernetesJsonGenStrategy)
    cloudai.core.Registry().add_json_gen_strategy(
        KubernetesSystem, NCCLTestDefinition, NcclTestKubernetesJsonGenStrategy
    )
    cloudai.core.Registry().add_json_gen_strategy(
        KubernetesSystem, AIDynamoTestDefinition, AIDynamoKubernetesJsonGenStrategy
    )
    cloudai.core.Registry().add_json_gen_strategy(RunAISystem, NCCLTestDefinition, NcclTestRunAIJsonGenStrategy)

    cloudai.core.Registry().add_grading_strategy(SlurmSystem, NCCLTestDefinition, NcclTestGradingStrategy)
    cloudai.core.Registry().add_grading_strategy(SlurmSystem, UCCTestDefinition, UCCTestGradingStrategy)
    cloudai.core.Registry().add_grading_strategy(SlurmSystem, SleepTestDefinition, SleepGradingStrategy)
    cloudai.core.Registry().add_grading_strategy(SlurmSystem, NeMoLauncherTestDefinition, NeMoLauncherGradingStrategy)
    cloudai.core.Registry().add_grading_strategy(SlurmSystem, GPTTestDefinition, JaxToolboxGradingStrategy)
    cloudai.core.Registry().add_grading_strategy(SlurmSystem, GrokTestDefinition, JaxToolboxGradingStrategy)
    cloudai.core.Registry().add_grading_strategy(SlurmSystem, NemotronTestDefinition, JaxToolboxGradingStrategy)
    cloudai.core.Registry().add_grading_strategy(SlurmSystem, ChakraReplayTestDefinition, ChakraReplayGradingStrategy)

    cloudai.core.Registry().add_command_gen_strategy(
        StandaloneSystem, SleepTestDefinition, SleepStandaloneCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(LSFSystem, SleepTestDefinition, SleepLSFCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, SleepTestDefinition, SleepSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(
        StandaloneSystem, AiconfiguratorTestDefinition, AiconfiguratorStandaloneCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(
        StandaloneSystem, DynamoMockerTestDefinition, DynamoMockerStandaloneCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(
        StandaloneSystem, FioTestDefinition, FioStandaloneCommandGenStrategy
    )

    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, MegatronRunTestDefinition, MegatronRunSlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, NCCLTestDefinition, NcclTestSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, DDLBTestDefinition, DDLBTestSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, MegatronBridgeTestDefinition, MegatronBridgeSlurmCommandGenStrategy
    )

    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, NeMoLauncherTestDefinition, NeMoLauncherSlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, NeMoRunTestDefinition, NeMoRunSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, NIXLBenchTestDefinition, NIXLBenchSlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, NixlEPTestDefinition, NixlEPSlurmCommandGenStrategy)

    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, GPTTestDefinition, JaxToolboxSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, GrokTestDefinition, JaxToolboxSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, NemotronTestDefinition, JaxToolboxSlurmCommandGenStrategy
    )

    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, UCCTestDefinition, UCCTestSlurmCommandGenStrategy)

    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, ChakraReplayTestDefinition, ChakraReplaySlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, DeepEPTestDefinition, DeepEPSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, MoEBenchmarkTestDefinition, MoEBenchmarkSlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, SlurmContainerTestDefinition, SlurmContainerCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, TritonInferenceTestDefinition, TritonInferenceSlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, NixlPerftestTestDefinition, NixlPerftestSlurmCommandGenStrategy
    )

    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, AIDynamoTestDefinition, AIDynamoSlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, BashCmdTestDefinition, BashCmdCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, NIXLKVBenchTestDefinition, NIXLKVBenchSlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(
        SlurmSystem, OSUBenchTestDefinition, OSUBenchSlurmCommandGenStrategy
    )
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, FioTestDefinition, FioSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, SglangTestDefinition, SglangSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, VllmTestDefinition, VllmSlurmCommandGenStrategy)
    cloudai.core.Registry().add_command_gen_strategy(SlurmSystem, SRTSlurmTestDefinition, SRTSlurmCommandGenStrategy)

    cloudai.core.Registry().add_installer("slurm", SlurmInstaller)
    cloudai.core.Registry().add_installer("standalone", StandaloneInstaller)
    cloudai.core.Registry().add_installer("kubernetes", KubernetesInstaller)
    cloudai.core.Registry().add_installer("lsf", LSFInstaller)

    cloudai.core.Registry().add_system("slurm", SlurmSystem)
    cloudai.core.Registry().add_system("standalone", StandaloneSystem)
    cloudai.core.Registry().add_system("kubernetes", KubernetesSystem)
    cloudai.core.Registry().add_system("lsf", LSFSystem)
    cloudai.core.Registry().add_system("runai", RunAISystem)

    cloudai.core.Registry().add_test_definition("UCCTest", UCCTestDefinition)
    cloudai.core.Registry().add_test_definition("NcclTest", NCCLTestDefinition)
    cloudai.core.Registry().add_test_definition("DDLBTest", DDLBTestDefinition)
    cloudai.core.Registry().add_test_definition("ChakraReplay", ChakraReplayTestDefinition)
    cloudai.core.Registry().add_test_definition("DeepEP", DeepEPTestDefinition)
    cloudai.core.Registry().add_test_definition("MoEBenchmark", MoEBenchmarkTestDefinition)
    cloudai.core.Registry().add_test_definition("Sleep", SleepTestDefinition)
    cloudai.core.Registry().add_test_definition("NeMoLauncher", NeMoLauncherTestDefinition)
    cloudai.core.Registry().add_test_definition("NeMoRun", NeMoRunTestDefinition)
    cloudai.core.Registry().add_test_definition("JaxToolboxGPT", GPTTestDefinition)
    cloudai.core.Registry().add_test_definition("JaxToolboxGrok", GrokTestDefinition)
    cloudai.core.Registry().add_test_definition("JaxToolboxNemotron", NemotronTestDefinition)
    cloudai.core.Registry().add_test_definition("SlurmContainer", SlurmContainerTestDefinition)
    cloudai.core.Registry().add_test_definition("MegatronRun", MegatronRunTestDefinition)
    cloudai.core.Registry().add_test_definition("MegatronBridge", MegatronBridgeTestDefinition)
    cloudai.core.Registry().add_test_definition("TritonInference", TritonInferenceTestDefinition)
    cloudai.core.Registry().add_test_definition("NIXLBench", NIXLBenchTestDefinition)
    cloudai.core.Registry().add_test_definition("NixlEP", NixlEPTestDefinition)
    cloudai.core.Registry().add_test_definition("AIDynamo", AIDynamoTestDefinition)
    cloudai.core.Registry().add_test_definition("BashCmd", BashCmdTestDefinition)
    cloudai.core.Registry().add_test_definition("SRTSlurm", SRTSlurmTestDefinition)
    cloudai.core.Registry().add_test_definition("NixlPerftest", NixlPerftestTestDefinition)
    cloudai.core.Registry().add_test_definition("NIXLKVBench", NIXLKVBenchTestDefinition)
    cloudai.core.Registry().add_test_definition("Aiconfigurator", AiconfiguratorTestDefinition)
    cloudai.core.Registry().add_test_definition("DynamoMocker", DynamoMockerTestDefinition)
    cloudai.core.Registry().add_test_definition("OSUBench", OSUBenchTestDefinition)
    cloudai.core.Registry().add_test_definition("Fio", FioTestDefinition)
    cloudai.core.Registry().add_test_definition("sglang", SglangTestDefinition)
    cloudai.core.Registry().add_test_definition("vllm", VllmTestDefinition)

    cloudai.core.Registry().add_agent("grid_search", GridSearchAgent)

    cloudai.core.Registry().add_report(ChakraReplayTestDefinition, ChakraReplayReportGenerationStrategy)
    cloudai.core.Registry().add_report(MoEBenchmarkTestDefinition, MoEBenchmarkReportGenerationStrategy)
    cloudai.core.Registry().add_report(GPTTestDefinition, JaxToolboxReportGenerationStrategy)
    cloudai.core.Registry().add_report(GrokTestDefinition, JaxToolboxReportGenerationStrategy)
    cloudai.core.Registry().add_report(MegatronRunTestDefinition, CheckpointTimingReportGenerationStrategy)
    cloudai.core.Registry().add_report(MegatronRunTestDefinition, MegatronRunReportGenerationStrategy)
    cloudai.core.Registry().add_report(MegatronBridgeTestDefinition, MegatronBridgeReportGenerationStrategy)
    cloudai.core.Registry().add_report(NCCLTestDefinition, NcclTestPerformanceReportGenerationStrategy)
    cloudai.core.Registry().add_report(NeMoLauncherTestDefinition, NeMoLauncherReportGenerationStrategy)
    cloudai.core.Registry().add_report(NeMoRunTestDefinition, NeMoRunReportGenerationStrategy)
    cloudai.core.Registry().add_report(NeMoRunTestDefinition, NeMoRunDataStoreReportGenerationStrategy)
    cloudai.core.Registry().add_report(NemotronTestDefinition, JaxToolboxReportGenerationStrategy)
    cloudai.core.Registry().add_report(UCCTestDefinition, UCCTestReportGenerationStrategy)
    cloudai.core.Registry().add_report(TritonInferenceTestDefinition, TritonInferenceReportGenerationStrategy)
    cloudai.core.Registry().add_report(NIXLBenchTestDefinition, NIXLBenchReportGenerationStrategy)
    cloudai.core.Registry().add_report(NixlEPTestDefinition, NixlEPReportGenerationStrategy)
    cloudai.core.Registry().add_report(AIDynamoTestDefinition, AIDynamoReportGenerationStrategy)
    cloudai.core.Registry().add_report(AiconfiguratorTestDefinition, AiconfiguratorReportGenerationStrategy)
    cloudai.core.Registry().add_report(DynamoMockerTestDefinition, DynamoMockerReportGenerationStrategy)
    cloudai.core.Registry().add_report(FioTestDefinition, FioReportGenerationStrategy)
    cloudai.core.Registry().add_report(NixlPerftestTestDefinition, NIXLKVBenchDummyReport)
    cloudai.core.Registry().add_report(OSUBenchTestDefinition, OSUBenchReportGenerationStrategy)
    cloudai.core.Registry().add_report(SglangTestDefinition, SGLangBenchReportGenerationStrategy)
    cloudai.core.Registry().add_report(VllmTestDefinition, VLLMBenchReportGenerationStrategy)
    cloudai.core.Registry().add_report(SRTSlurmTestDefinition, SRTSlurmReportGenerationStrategy)

    cloudai.core.Registry().add_scenario_report("per_test", PerTestReporter, ReportConfig(enable=True))
    cloudai.core.Registry().add_scenario_report("training", TrainingReporter, ReportConfig(enable=True))
    cloudai.core.Registry().add_scenario_report(
        "moe_benchmark_throughput",
        MoEBenchmarkThroughputReporter,
        ReportConfig(enable=True),
    )
    cloudai.core.Registry().add_scenario_report("status", StatusReporter, ReportConfig(enable=True))
    cloudai.core.Registry().add_scenario_report("junit", JUnitReporter, ReportConfig(enable=False))
    cloudai.core.Registry().add_scenario_report("dse", DSEReporter, ReportConfig(enable=True))
    cloudai.core.Registry().add_scenario_report("pareto", ParetoReporter, ParetoReportConfig())
    cloudai.core.Registry().add_scenario_report("tarball", TarballReporter, ReportConfig(enable=True))
    cloudai.core.Registry().add_scenario_report("s3", S3UploadReporter, S3UploadConfig(enable=False))
    cloudai.core.Registry().add_scenario_report(
        "nixl_bench_summary",
        NIXLBenchComparisonReport,
        ComparisonReportConfig(enable=True, group_by=["backend", "op_type"]),
    )
    cloudai.core.Registry().add_scenario_report(
        "nixl_ep_comparison",
        NixlEPComparisonReport,
        ComparisonReportConfig(enable=True),
    )
    cloudai.core.Registry().add_scenario_report(
        "nccl_comparison", NcclComparisonReport, ComparisonReportConfig(enable=True, group_by=["subtest_name"])
    )
    cloudai.core.Registry().add_scenario_report(
        "osu_bench_comparison",
        OSUBenchComparisonReport,
        ComparisonReportConfig(enable=True, group_by=["benchmark"]),
    )
    cloudai.core.Registry().add_scenario_report(
        "ai_dynamo_comparison",
        AIDynamoComparisonReport,
        ComparisonReportConfig(enable=True),
    )
    cloudai.core.Registry().add_scenario_report(
        "vllm_comparison",
        VLLMComparisonReport,
        ComparisonReportConfig(enable=True),
    )
    cloudai.core.Registry().add_scenario_report(
        "sglang_comparison",
        SGLangComparisonReport,
        ComparisonReportConfig(enable=True),
    )

    cloudai.core.Registry().add_reward_function("inverse", inverse_reward)
    cloudai.core.Registry().add_reward_function("negative", negative_reward)
    cloudai.core.Registry().add_reward_function("identity", identity_reward)
    cloudai.core.Registry().add_reward_function("ai_dynamo_weighted_normalized", ai_dynamo_weighted_normalized_reward)
    cloudai.core.Registry().add_reward_function("ai_dynamo_ratio_normalized", ai_dynamo_ratio_normalized_reward)
    cloudai.core.Registry().add_reward_function("ai_dynamo_log_scale", ai_dynamo_log_scale_reward)

    register_entrypoint_agents()
    register_entrypoint_reward_functions()
    register_extensions(cloudai.core.Registry())
