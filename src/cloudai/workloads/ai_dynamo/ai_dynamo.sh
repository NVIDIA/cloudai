#!/bin/bash

# CloudAI params
RESULTS_DIR="/cloudai_run_results"
INSTALL_DIR="/cloudai_install"
STORAGE_CACHE_DIR_BASE="/cloudai_install/storage_cache"
HUGGINGFACE_HOME="/root/.cache/huggingface"
DONE_MARKER="./success-marker.txt"
FATAL_ERROR_MARKER="./failure-marker.txt"
NODE_ROLES_FILE="node_roles.log"
TEST_USER="$USER"

export DYN_SDK_DISABLE_ANSI_LOGGING=1
export VLLM_DISABLE_COLORED_OUTPUT=1
export VLLM_NO_COLOR=1
export VLLM_LOGGING_COLOR=0
#export VLLM_LOGGING_CONFIG_PATH="/cloudai_install/vllm_logging_config.json"

export ABSL_LOGGING_USE_COLOR=0
export DYN_LOGGING_DISABLE_ANSI_COLORS=1

export TERM=dumb
export NO_COLOR=1
export TQDM_DISABLE=1  # Disables tqdm progress bars globally
export TQDM_MININTERVAL=999999  # Makes tqdm update very rarely

export DEBIAN_FRONTEND=noninteractive
export APT_KEY_DONT_WARN_ON_DANGEROUS_USAGE=1

declare -A prefill_config
declare -A prefill_args
declare -A decode_config
declare -A decode_args
declare -A genai_perf_args
declare -A genai_perf_config
declare -A aiperf_args
declare -A aiperf_config
declare -A aiperf_accuracy_args
declare -A aiperf_accuracy_config

lmcache_controller_cmd=""
mp_port=""
SHARED_NODE_DISAGG="false"

declare -A dynamo_args
dynamo_args["backend"]="vllm"
dynamo_args["node-setup-cmd"]=""
dynamo_args["ingress-cmd"]="python -m dynamo.frontend --router-mode kv"
dynamo_args["port"]=$((8080 + SLURM_JOBID % 100))
dynamo_args["endpoint"]="v1/chat/completions"
dynamo_args["model"]="Qwen/Qwen3-0.6B"
dynamo_args["etcd-port"]=2379
dynamo_args["nats-port"]=4222
dynamo_args["workspace-path"]="/workspace"
dynamo_args["frontend-node"]=""

dynamo_args["etcd-cmd"]="etcd --log-level debug"
dynamo_args["nats-cmd"]="nats-server -js"
dynamo_args["worker-error-pattern"]="zmq.error.ZMQError:.Address.already.in.use|ERROR.core.run_engine_core:.EngineCore.failed.to.start|ERROR.multiproc_executor.worker_busy_loop:.WorkerProc.hit.an.exception|ValueError:.a.python.*async.generator:.EngineDeadError:.EngineCore.encountered.an.issue|ZeroDivisionError:.integer.division.or.modulo.by.zero|ERROR.core.run_engine_core:.EngineCore.encountered.a.fatal.error|Exception:.Failed.to.fetch.model|ERROR.*Engine.core.proc.EngineCore_.*died.unexpectedly|RuntimeError:.Engine.core.initialization.failed.|pydantic_core._pydantic_core.ValidationError|Unsupported.connector.type|error: unrecognized arguments:|tomllib.TOMLDecodeError"

# Backend rendezvous ports. Prefill and decode use distinct ports so their
# distributed groups can share physical nodes safely.
dynamo_args["sgl-http-port"]=9001
dynamo_args["prefill-port"]=30011
dynamo_args["decode-port"]=30021
dynamo_args["dcgm-exporter-enabled"]="False"
dynamo_args["dcgm-exporter-port"]=9401

function log()
{
  echo -e "[$(date +%F\ %T) $(hostname)]: $*"
}

_is_vllm() { [[ "${dynamo_args["backend"]}" == "vllm" ]]; }
_is_sglang() { [[ "${dynamo_args["backend"]}" == "sglang" ]]; }
_is_sglang_dsr1() { [[ "${dynamo_args["backend"]}" == "sglang_dsr1" ]]; }

_csv_len() { grep -oE '[^,]+' <<< "$1" | wc -l; }

_first_in_csv() { echo "$1" | cut -d',' -f1; }

_csv_index_of() {
  local list="$1" name="$2"
  local IFS=',' arr i
  read -ra arr <<< "$list"
  for i in "${!arr[@]}"; do
    if [[ ",${arr[$i]}," == *",$name,"* ]]; then
      echo "$i"; return 0
    fi
  done
  echo "-1"
}

_csv_lists_overlap() {
  local left="$1"
  local right="$2"
  local item
  for item in $(echo "$left" | tr ',' ' '); do
    if [[ ",${right}," == *",${item},"* ]]; then
      return 0
    fi
  done
  return 1
}

_gpus_per_node() {
  local n=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c . || true)
  [[ "$n" -gt 0 ]] && echo "$n" || echo "1"
}

_resolve_host_ip() {
  local host="$1"
  local ip
  ip="$(getent ahosts "$host" | awk '$2 == "STREAM" { print $1; exit }')"
  if [[ -z "$ip" ]]; then
    log "ERROR: Could not resolve IP for host $host" >&2
    return 1
  fi
  echo "$ip"
}

_normalize_worker_topology() {
  local role
  for role in prefill decode; do
    local -n role_config="${role}_config"
    if [[ -z "${role_config["nodes-per-worker"]:-}" ]]; then
      if _is_sglang_dsr1 && [[ "${role_config["num-nodes"]}" -gt 0 ]]; then
        role_config["nodes-per-worker"]="${role_config["num-nodes"]}"
      else
        role_config["nodes-per-worker"]=1
      fi
    fi
  done
}

_role_node_index() {
  local role="$1"
  local -n role_config="${role}_config"
  _csv_index_of "${role_config["node-list"]}" "$(_current_node_name)"
}

_role_group_rank() {
  local role="$1"
  local -n role_config="${role}_config"
  local node_index
  node_index="$(_role_node_index "$role")"
  if [[ "$node_index" -lt 0 ]]; then
    echo "-1"
    return
  fi
  echo $(( node_index % role_config["nodes-per-worker"] ))
}

_role_group_leader() {
  local role="$1"
  local -n role_config="${role}_config"
  local node_index leader_index
  local -a role_nodes
  node_index="$(_role_node_index "$role")"
  if [[ "$node_index" -lt 0 ]]; then
    echo ""
    return
  fi
  leader_index=$(( (node_index / role_config["nodes-per-worker"]) * role_config["nodes-per-worker"] ))
  IFS=',' read -ra role_nodes <<< "${role_config["node-list"]}"
  echo "${role_nodes[$leader_index]}"
}

_role_is_multinode() {
  local role="$1"
  local -n role_config="${role}_config"
  [[ "${role_config["nodes-per-worker"]}" -gt 1 ]]
}

_role_data_parallel_size() {
  local role="$1"
  local -n role_args="${role}_args"
  echo "${role_args["--data-parallel-size"]:-${role_args["--dp-size"]:-1}}"
}

_normalize_sglang_data_parallel_size() {
  local role="$1"
  local -n role_args="${role}_args"
  if [[ -n "${role_args["--data-parallel-size"]:-}" ]]; then
    role_args["--dp-size"]="${role_args["--data-parallel-size"]}"
    unset 'role_args["--data-parallel-size"]'
  fi
}

_role_has_extra_arg() {
  local role="$1"
  local option="$2"
  local -n role_config="${role}_config"
  local arg
  local -a extra_args
  read -ra extra_args <<< "${role_config["extra-args"]:-}"
  for arg in "${extra_args[@]}"; do
    if [[ "$arg" == "$option" || "$arg" == "$option="* ]]; then
      return 0
    fi
  done
  return 1
}

_role_uses_vllm_multinode_dp() {
  local role="$1"
  _is_vllm && _role_is_multinode "$role" && [[ "$(_role_data_parallel_size "$role")" -gt 1 ]]
}

_role_is_group_leader() {
  [[ "$(_role_group_rank "$1")" -eq 0 ]]
}

_role_is_vllm_headless() {
  local role="$1"
  _is_vllm && _role_is_multinode "$role" && ! _role_uses_vllm_multinode_dp "$role" \
    && ! _role_is_group_leader "$role"
}

_validate_worker_topology() {
  local role
  for role in prefill decode; do
    local -n role_config="${role}_config"
    local -n role_args="${role}_args"
    local num_nodes="${role_config["num-nodes"]}"
    local nodes_per_worker="${role_config["nodes-per-worker"]}"
    local tp="${role_args["--tensor-parallel-size"]}"
    local pp="${role_args["--pipeline-parallel-size"]}"
    local dp="$(_role_data_parallel_size "$role")"
    local world_size=$(( tp * pp ))

    if [[ "$num_nodes" -eq 0 ]]; then
      continue
    fi
    if [[ "$nodes_per_worker" -lt 1 || "$num_nodes" -lt 1 || $((num_nodes % nodes_per_worker)) -ne 0 ]]; then
      log "ERROR: ${role} num-nodes (${num_nodes}) must be positive and divisible by nodes-per-worker (${nodes_per_worker})"
      exit 1
    fi
    # The specialized DSR1 path derives TP/DP from the allocated node count
    # after this structural validation.
    if _is_sglang_dsr1; then
      continue
    fi
    if _is_sglang && _role_is_multinode "$role" && [[ "$dp" -gt 1 ]] \
      && ! _role_has_extra_arg "$role" "--enable-dp-attention"; then
      log "ERROR: ${role} multinode SGLang data parallelism requires --enable-dp-attention"
      exit 1
    fi
    if _is_vllm && [[ "$dp" -gt 1 && $((dp % nodes_per_worker)) -ne 0 ]]; then
      log "ERROR: ${role} data-parallel-size (${dp}) must be divisible by nodes-per-worker (${nodes_per_worker})"
      exit 1
    fi
    if ! { _is_vllm && [[ "$dp" -gt 1 ]]; } && [[ $((world_size % nodes_per_worker)) -ne 0 ]]; then
      log "ERROR: ${role} TP*PP (${world_size}) must be divisible by nodes-per-worker (${nodes_per_worker})"
      exit 1
    fi
    if [[ "$nodes_per_worker" -gt 1 && "${role_config["multiple-workers-per-node"],,}" == "true" ]]; then
      log "ERROR: ${role} multiple-workers-per-node is incompatible with nodes-per-worker > 1"
      exit 1
    fi
  done
}

_apply_multinode_role_args() {
  local role="$1"
  local -n role_config="${role}_config"
  local -n role_args="${role}_args"

  if ! _role_is_multinode "$role"; then
    return
  fi

  local node_rank leader_host rendezvous_port
  node_rank="$(_role_group_rank "$role")"
  if [[ "$node_rank" -lt 0 ]]; then
    return
  fi
  leader_host="$(_role_group_leader "$role")"
  rendezvous_port="${dynamo_args["${role}-port"]}"

  role_config["group-rank"]="$node_rank"
  role_config["group-leader"]="$leader_host"

  if _is_vllm; then
    if [[ -n "${role_args["--distributed-executor-backend"]:-}" && "${role_args["--distributed-executor-backend"]}" != "mp" ]]; then
      log "ERROR: Multinode Dynamo vLLM supports only --distributed-executor-backend mp"
      exit 1
    fi
    role_args["--distributed-executor-backend"]="mp"
    if _role_uses_vllm_multinode_dp "$role"; then
      local dp local_dp_size
      dp="$(_role_data_parallel_size "$role")"
      local_dp_size=$(( dp / role_config["nodes-per-worker"] ))
      role_args["--data-parallel-size-local"]="$local_dp_size"
      role_args["--data-parallel-start-rank"]=$(( node_rank * local_dp_size ))
      role_args["--data-parallel-address"]="${role_args["--data-parallel-address"]:-$leader_host}"
      role_args["--data-parallel-rpc-port"]="${role_args["--data-parallel-rpc-port"]:-$rendezvous_port}"
      unset 'role_args["--nnodes"]'
      unset 'role_args["--node-rank"]'
      unset 'role_args["--master-addr"]'
      unset 'role_args["--master-port"]'
    else
      role_args["--nnodes"]="${role_config["nodes-per-worker"]}"
      role_args["--node-rank"]="$node_rank"
      role_args["--master-addr"]="${role_args["--master-addr"]:-$leader_host}"
      role_args["--master-port"]="${role_args["--master-port"]:-$rendezvous_port}"
    fi
  elif _is_sglang; then
    _normalize_sglang_data_parallel_size "$role"
    role_args["--dist-init-addr"]="${role_args["--dist-init-addr"]:-${leader_host}:${rendezvous_port}}"
    role_args["--nnodes"]="${role_config["nodes-per-worker"]}"
    role_args["--node-rank"]="$node_rank"
  fi
}

_apply_sglang_dsr1_section_args() {
  local self="$(_current_node_name)"
  local gpn="$(_gpus_per_node)"
  local default_deepep_path="${dynamo_args["repo"]}/components/backends/sglang/configs/deepseek_r1/wideep/deepep.json"
  _normalize_sglang_data_parallel_size prefill
  _normalize_sglang_data_parallel_size decode

  # prefill group
  local prefill_nodes="${prefill_config["num-nodes"]}"
  if [[ "$prefill_nodes" -gt 0 ]]; then
    local prefill_master_host="$(_first_in_csv "${prefill_config["node-list"]}")"
    local prefill_rank="$(_csv_index_of "${prefill_config["node-list"]}" "$self")"
    local prefill_total_gpus=$(( gpn * prefill_nodes ))
    if [[ -z "${prefill_args["--dist-init-addr"]:-}" ]]; then
      prefill_args["--dist-init-addr"]="${prefill_master_host}:${dynamo_args["prefill-port"]}"
    fi
    prefill_args["--nnodes"]="${prefill_nodes}"
    prefill_args["--node-rank"]="$([[ "$prefill_rank" -ge 0 ]] && echo "$prefill_rank" || echo 0)"
    prefill_args["--tp-size"]="${prefill_args["--tp-size"]:-${prefill_total_gpus}}"
    prefill_args["--dp-size"]="${prefill_args["--dp-size"]:-${prefill_total_gpus}}"
  fi

  # decode group
  local decode_nodes="${decode_config["num-nodes"]}"
  local decode_master_host="$(_first_in_csv "${decode_config["node-list"]}")"
  local decode_rank="$(_csv_index_of "${decode_config["node-list"]}" "$self")"
  local decode_total_gpus=$(( gpn * decode_nodes ))
  if [[ -z "${decode_args["--dist-init-addr"]:-}" ]]; then
    decode_args["--dist-init-addr"]="${decode_master_host}:${dynamo_args["decode-port"]}"
  fi
  decode_args["--nnodes"]="${decode_nodes}"
  decode_args["--node-rank"]="$([[ "$decode_rank" -ge 0 ]] && echo "$decode_rank" || echo 0)"
  decode_args["--tp-size"]="${decode_args["--tp-size"]:-${decode_total_gpus}}"
  decode_args["--dp-size"]="${decode_args["--dp-size"]:-${decode_total_gpus}}"

  prefill_args["--deepep-config"]="${prefill_args["--deepep-config"]:-$default_deepep_path}"
  decode_args["--deepep-config"]="${decode_args["--deepep-config"]:-$default_deepep_path}"
  [[ -f "${prefill_args["--deepep-config"]}" ]] \
    || log "WARN: prefill deepep-config not found: ${prefill_args["--deepep-config"]}"
  [[ -f "${decode_args["--deepep-config"]}" ]] \
    || log "WARN: decode deepep-config not found: ${decode_args["--deepep-config"]}"

  unset 'prefill_args["--model"]'
  unset 'decode_args["--model"]'
}

_parse_cli_pairs() {
  log "Parsing args:"
  while [[ $# -ge 2 ]]; do
    echo "  $1 $2"
    key="$1"
    case $key in
      --workloads)
        dynamo_args["workloads"]="$2" ;;
      --dynamo-*)
        dynamo_args["${key#--dynamo-}"]="$2" ;;
      --prefill-args-*)
        prefill_args["--${key#--prefill-args-}"]="$2" ;;
      --prefill-*)
        prefill_config["${key#--prefill-}"]="$2" ;;
      --decode-args-*)
        decode_args["--${key#--decode-args-}"]="$2" ;;
      --decode-*)
        decode_config["${key#--decode-}"]="$2" ;;
      --lmcache-controller-cmd)
        lmcache_controller_cmd="$2" ;;
      --mp-port) mp_port="$2" ;;
      --mp-http-port) mp_http_port="$2" ;;
      --mp-timeout) mp_timeout="$2" ;;
      --mp-coordinator-port) mp_coordinator_port="$2" ;;
      --mp-p2p-port) mp_p2p_port="$2" ;;
      --genai_perf-args-*)
        genai_perf_args["--${key#--genai_perf-args-}"]="$2" ;;
      --genai_perf-*)
        genai_perf_config["--${key#--genai_perf-}"]="$2" ;;
      --aiperf-args-*)
        aiperf_args["--${key#--aiperf-args-}"]="$2" ;;
      --aiperf-*)
        aiperf_config["--${key#--aiperf-}"]="$2" ;;
      --aiperf_accuracy-args-*)
        aiperf_accuracy_args["--${key#--aiperf_accuracy-args-}"]="$2" ;;
      --aiperf_accuracy-*)
        aiperf_accuracy_config["--${key#--aiperf_accuracy-}"]="$2" ;;
      --hf-home)
        HUGGINGFACE_HOME="$2" ;;
      --storage-cache-dir)
        STORAGE_CACHE_DIR_BASE="$2" ;;
      --results-dir)
        RESULTS_DIR="$2" ;;
      --install-dir)
        INSTALL_DIR="$2" ;;
      --user)
        TEST_USER="$2" ;;
      --failure-marker)
        FATAL_ERROR_MARKER="$2" ;;
      --success-marker)
        DONE_MARKER="$2" ;;
    esac
    shift; shift;
  done
}

_populate_nodelist() {
  local num_nodes="$1"
  local exclude_nodelist="$2"

  # Handle zero nodes case
  if [[ -z "$num_nodes" || "$num_nodes" -eq 0 ]]; then
    echo ""
    return
  fi

  local count=0
  local nodelist=""
  for node in $(echo "$DYNAMO_NODELIST" | tr ',' ' '); do
    if [[ -z "$node" ]]; then continue; fi
    if ! echo ",${exclude_nodelist}," | grep -q ",$node,"; then
      nodelist+="$node,"
      count=$(( count + 1 ))
      if [[ "$count" -eq "${num_nodes}" ]]; then
        break
      fi
    fi
  done

  # Terminate trailing comma
  nodelist=${nodelist%,}
  echo "$nodelist"
}

_set_nodelists()
{
  if [[ -z "${DYNAMO_NODELIST:-}" ]]; then
    log "ERROR: DYNAMO_NODELIST is not set"
    exit 1
  fi

  if [[ -z "${decode_config["node-list"]}" ]]; then
    decode_config["node-list"]=$(_populate_nodelist "${decode_config["num-nodes"]}" "")
  fi

  if [[ -z "${prefill_config["node-list"]}" ]]; then
    local allocated_nodes
    local requested_role_nodes
    allocated_nodes=$(_csv_len "$DYNAMO_NODELIST")
    requested_role_nodes=$(( ${decode_config["num-nodes"]:-0} + ${prefill_config["num-nodes"]:-0} ))
    if [[ "$allocated_nodes" -lt "$requested_role_nodes" ]]; then
      prefill_config["node-list"]=$(_populate_nodelist "${prefill_config["num-nodes"]}" "")
    else
      prefill_config["node-list"]=$(_populate_nodelist "${prefill_config["num-nodes"]}" "${decode_config["node-list"]}")
    fi
  fi

  # Prefill nodelist should match prefill node count (skip validation if num-nodes is 0)
  local prefill_num_nodes="${prefill_config["num-nodes"]:-0}"
  if [[ "$prefill_num_nodes" -gt 0 ]]; then
    local prefill_nodelist_count=$(_csv_len "${prefill_config["node-list"]}")
    if [[ "${prefill_nodelist_count}" -ne "${prefill_num_nodes}" ]]; then
      log "ERROR: number of nodes in prefill nodelist (${prefill_nodelist_count}) does not match prefill node count (${prefill_num_nodes})"
      exit 1
    fi
  fi

  local decode_nodelist_count=$(_csv_len "${decode_config["node-list"]}")
  if [[ "${decode_nodelist_count}" -ne "${decode_config["num-nodes"]}" ]]; then
    log "ERROR: number of nodes in decode nodelist (${decode_nodelist_count}) does not match decode node count (${decode_config["num-nodes"]})"
    exit 1
  fi

  SHARED_NODE_DISAGG="false"
  if _csv_lists_overlap "${prefill_config["node-list"]}" "${decode_config["node-list"]}"; then
    SHARED_NODE_DISAGG="true"
    log "Shared-node disaggregated mode: prefill and decode workers share node(s)"
  fi
}

_has_connector() {
  # Check if a specific connector is in the comma-separated connector list.
  local needle="$1"
  local prefill_connectors="${prefill_args["--connector"]:-}"
  local decode_connectors="${decode_args["--connector"]:-}"
  [[ ",$prefill_connectors," == *",$needle,"* ]] || [[ ",$decode_connectors," == *",$needle,"* ]]
}

_apply_connector_settings() {
  if _has_connector "lmcache" || [[ -n "${LMCACHE_CONFIG_FILE:-}" ]]; then
    export ENABLE_LMCACHE=1
  fi
  if _has_connector "kvbm"; then
    export ENABLE_KVBM=1
  fi
  if _has_connector "nixl"; then
    log "INFO: NIXL specified in the connector list"
  fi
}

_patch_dynamo_args() {
  if [[ -z "${dynamo_args["frontend-node"]}" ]]; then
    dynamo_args["frontend-node"]=$(echo "${decode_config["node-list"]}" | cut -d',' -f1)
  fi

  dynamo_args["url"]="http://${dynamo_args["frontend-node"]}:${dynamo_args["port"]}"
}

_patch_section_args() {
  if _is_sglang_dsr1; then
    _apply_sglang_dsr1_section_args
  else
    _apply_multinode_role_args prefill
    _apply_multinode_role_args decode
  fi
}

_compute_worker_allocation_sglang_dsr1() {
  local num_gpus="$(_gpus_per_node)"
  if [[ $num_gpus -eq 0 ]]; then
    log "ERROR: No GPUs found in CUDA_VISIBLE_DEVICES"
    exit 1
  fi

  # sglang_dsr1: one worker per node using all GPUs
  prefill_config["gpus-per-worker"]=$num_gpus
  decode_config["gpus-per-worker"]=$num_gpus
  prefill_config["workers-per-node"]=1
  decode_config["workers-per-node"]=1
}

_role_gpu_footprint() {
  local role="$1"
  local -n role_config="${role}_config"
  local -n role_args="${role}_args"
  local data_parallel_size
  local world_size=$(( role_args["--tensor-parallel-size"] * role_args["--pipeline-parallel-size"] ))
  data_parallel_size="$(_role_data_parallel_size "$role")"

  if _role_uses_vllm_multinode_dp "$role"; then
    echo $(( world_size * data_parallel_size / role_config["nodes-per-worker"] ))
  else
    echo $(( world_size / role_config["nodes-per-worker"] ))
  fi
}

_compute_worker_allocation_vllm() {
  local num_gpus="$(_gpus_per_node)"

  if [[ $num_gpus -eq 0 ]]; then
    log "ERROR: No GPUs found in CUDA_VISIBLE_DEVICES"
    exit 1
  fi

  local prefill_nodes_per_worker=${prefill_config["nodes-per-worker"]}
  local decode_nodes_per_worker=${decode_config["nodes-per-worker"]}
  prefill_config["gpus-per-worker"]="$(_role_gpu_footprint prefill)"
  decode_config["gpus-per-worker"]="$(_role_gpu_footprint decode)"

  if [[ ${prefill_config["gpus-per-worker"]} -eq 0 ]] || [[ ${decode_config["gpus-per-worker"]} -eq 0 ]]; then
    log "ERROR: Invalid TP/PP configuration"
    exit 1
  fi

  decode_config["gpu-offset"]=0
  prefill_config["gpu-offset"]=0

  if [[ "${SHARED_NODE_DISAGG}" == "true" ]]; then
    local shared_gpus_needed=$(( prefill_config["gpus-per-worker"] + decode_config["gpus-per-worker"] ))
    if [[ "$shared_gpus_needed" -gt "$num_gpus" ]]; then
      log "ERROR: Not enough GPUs for shared-node disaggregated mode: need ${decode_config["gpus-per-worker"]} decode + ${prefill_config["gpus-per-worker"]} prefill, but only have ${num_gpus}"
      exit 1
    fi
    decode_config["workers-per-node"]=1
    prefill_config["workers-per-node"]=1
    prefill_config["gpu-offset"]=${decode_config["gpus-per-worker"]}
  else
    if [[ "$prefill_nodes_per_worker" -eq 1 && "${prefill_config["multiple-workers-per-node"],,}" != "true" ]]; then
      prefill_config["gpus-per-worker"]=$num_gpus
    fi

    if [[ "$decode_nodes_per_worker" -eq 1 && "${decode_config["multiple-workers-per-node"],,}" != "true" ]]; then
      decode_config["gpus-per-worker"]=$num_gpus
    fi

    if [[ "$prefill_nodes_per_worker" -gt 1 ]]; then
      prefill_config["workers-per-node"]=1
    else
      prefill_config["workers-per-node"]=$(( num_gpus / prefill_config["gpus-per-worker"] ))
    fi
    if [[ "$decode_nodes_per_worker" -gt 1 ]]; then
      decode_config["workers-per-node"]=1
    else
      decode_config["workers-per-node"]=$(( num_gpus / decode_config["gpus-per-worker"] ))
    fi
  fi

  log "DECODE: num GPUs: $num_gpus, GPUs per worker: ${decode_config["gpus-per-worker"]}"
  log "PREFILL: num GPUs: $num_gpus, GPUs per worker: ${prefill_config["gpus-per-worker"]}, GPU offset: ${prefill_config["gpu-offset"]}"
  log "DECODE: workers per node: ${decode_config["workers-per-node"]}"
  log "PREFILL: workers per node: ${prefill_config["workers-per-node"]}"

  log "NUM PREFILL NODES: ${prefill_config["num-nodes"]}"
  log "NUM DECODE NODES: ${decode_config["num-nodes"]}"
}

_compute_worker_allocation() {
  if _is_sglang_dsr1; then
    _compute_worker_allocation_sglang_dsr1
  else
    _compute_worker_allocation_vllm
  fi
}

arg_array_to_string()
{
  local -n arr=$1
  local result=""
  for key in "${!arr[@]}"; do
    result+="    ${key} ${arr[$key]}\n"
  done
  echo -e "$result"
}

_dump_args() {
  log "Dynamo args:\n$(arg_array_to_string dynamo_args)"
  log "Prefill config params:\n$(arg_array_to_string prefill_config)"
  log "Prefill args:\n$(arg_array_to_string prefill_args)"
  log "Decode config params:\n$(arg_array_to_string decode_config)"
  log "Decode args:\n$(arg_array_to_string decode_args)"
  log "LMCache config file: ${LMCACHE_CONFIG_FILE:-}"
  log "LMCache controller cmd: ${lmcache_controller_cmd}"
  log "GenAI config params:\n$(arg_array_to_string genai_perf_config)"
  log "GenAI-Perf args:\n$(arg_array_to_string genai_perf_args)"
  log "AIPerf config params:\n$(arg_array_to_string aiperf_config)"
  log "AIPerf args:\n$(arg_array_to_string aiperf_args)"
  log "AIPerf accuracy config params:\n$(arg_array_to_string aiperf_accuracy_config)"
  log "AIPerf accuracy args:\n$(arg_array_to_string aiperf_accuracy_args)"
  log "--------------------------------"
}

function parse_args()
{
  _parse_cli_pairs "$@"
  _normalize_worker_topology
  _set_nodelists
  _validate_worker_topology
  _patch_dynamo_args

  _patch_section_args
  _apply_connector_settings
  _compute_worker_allocation
  _dump_args
}

function array_to_args()
{
  local -n arr=$1
  local result=""
  for key in "${!arr[@]}"; do
    shopt -s nocasematch
    val="${arr[$key]}"
    # Quote values that contain spaces
    if [[ "$val" == *" "* ]]; then
      val="${val//\"/\\\"}"  # Escape existing quotes
      result+="${key} \"${val}\" "
    else
      result+="${key} ${val} "
    fi
  done
  echo "$result"
}

_detect_fatal_once() {
  # Only treat as fatal on vllm and sglang
  if _is_sglang_dsr1; then
    return 0
  fi

  local n=0
  # Worker logs and UCX logs
  n=$(( n + $(grep -E "${dynamo_args["worker-error-pattern"]}" "${RESULTS_DIR}"/dynamo_*.log 2>/dev/null | wc -l || true) ))
  n=$(( n + $(grep -E "UCX.*ERROR" "${RESULTS_DIR}"/ucx_log_*.log 2>/dev/null | wc -l || true) ))
  echo "${n}"
}

function perform_exit()
{
  local exit_code=$1
  local sleep_before_exit="${dynamo_args["sleep-before-exit"]}"
  if [[ -n "${sleep_before_exit}" ]]; then
    log "Sleeping for ${sleep_before_exit} seconds before exit"
    sleep "${sleep_before_exit}"
  fi
  if _is_frontend_node && [[ -x "${RESULTS_DIR}/routerctl.sh" ]]; then
    "${RESULTS_DIR}/routerctl.sh" stop || true
  fi
  exit "${exit_code}"
}

exit_on_error() {
  local fatal=$(_detect_fatal_once)
  if [ -f "${FATAL_ERROR_MARKER}" ]; then
    log "FATAL_ERROR_MARKER found. Terminating."
    perform_exit 1
  fi
  if [ -f "${DONE_MARKER}" ]; then
    log "DONE_MARKER found. Skipping error check."
    return
  fi
  if [[ "${fatal}" -gt 0 ]]; then
    log "FATAL: detected ${fatal} fatal error line(s). Writing ${FATAL_ERROR_MARKER} and terminating."
    sleep 1

    touch "${FATAL_ERROR_MARKER}"
    grep -E "${dynamo_args["worker-error-pattern"]}|UCX.*ERROR" "${RESULTS_DIR}"/*.log 2>/dev/null > "${FATAL_ERROR_MARKER}"
    # Try to stop background jobs for a cleaner exit, but do not loop
    kill $(jobs -p) 2>/dev/null || true
    # Exit non-zero so srun can retry
    perform_exit 1
  fi
}

_count_initialized_prefill() {
  grep -i -l -E "${prefill_config["worker-initialized-regex"]}" "${RESULTS_DIR}"/dynamo_*prefill* 2>/dev/null | wc -l
}

_count_initialized_decode() {
  grep -i -l -E "${decode_config["worker-initialized-regex"]}" "${RESULTS_DIR}"/dynamo_*decode* 2>/dev/null | wc -l
}

_expected_ready_workers() {
  local role="$1"
  local -n role_config="${role}_config"

  if _role_uses_vllm_multinode_dp "$role"; then
    echo $(( role_config["num-nodes"] * role_config["workers-per-node"] ))
  else
    echo $(( (role_config["num-nodes"] / role_config["nodes-per-worker"]) * role_config["workers-per-node"] ))
  fi
}

_gpu_list_for_worker() {
  local per_worker=$1
  local idx=$2
  local start=$(( 1 + (idx * per_worker) ))
  local end=$(( start + per_worker - 1 ))
  echo "$(echo $CUDA_VISIBLE_DEVICES | cut -d',' -f${start}-${end})"
}

_gpu_list_for_worker_offset() {
  local per_worker=$1
  local idx=$2
  local offset=${3:-0}
  local start=$(( 1 + offset + (idx * per_worker) ))
  local end=$(( start + per_worker - 1 ))
  echo "$CUDA_VISIBLE_DEVICES" | cut -d',' -f"${start}-${end}"
}

_log_file_for_worker() {
  local role="$1"
  local idx="$2"
  echo "${RESULTS_DIR}/dynamo_${role}_${SLURM_NODEID}_${idx}.log"
}

function log_node_role()
{
  local node_name=$1
  local role=$2
  local roles_file="${RESULTS_DIR}/${NODE_ROLES_FILE}"
  echo "${node_name},${role}" >> "$roles_file"
}

_current_node_name() {
  echo "${SLURMD_NODENAME:-$(hostname)}"
}

_is_frontend_node() {
  local name="$(_current_node_name)"
  [[ ",${dynamo_args["frontend-node"]}," == *",$name,"* ]]
}

_is_decode_node() {
  local name="$(_current_node_name)"
  [[ ",${decode_config["node-list"]}," == *",$name,"* ]]
}

_is_prefill_node() {
  local name="$(_current_node_name)"
  [[ ",${prefill_config["node-list"]}," == *",$name,"* ]]
}

_is_genai_perf_workload() {
  [[ "${dynamo_args["workloads"]}" == *"genai_perf.sh"* ]]
}

_is_aiperf_workload() {
  [[ "${dynamo_args["workloads"]}" == *"aiperf.sh"* ]]
}

_is_aiperf_accuracy_enabled() {
  [[ -n "${aiperf_accuracy_config["--script"]:-}" ]]
}

_init_runtime_env() {
  if _is_vllm || _is_sglang; then
    export HF_HOME="${HUGGINGFACE_HOME}"
    hf cache scan || echo "HF cache scan failed"
  fi
  local frontend_host="${dynamo_args["frontend-node"]}"
  export NATS_SERVER="${NATS_SERVER:-nats://${frontend_host}:${dynamo_args["nats-port"]}}"
  export ETCD_ENDPOINTS="${ETCD_ENDPOINTS:-http://${frontend_host}:${dynamo_args["etcd-port"]}}"
  export DYN_DISCOVERY_BACKEND="${DYN_DISCOVERY_BACKEND:-etcd}"
  # Dynamo 1.3.1 defaults to ZMQ. Keep CloudAI's existing NATS service
  # contract explicit while allowing users to opt into another event plane.
  export DYN_EVENT_PLANE="${DYN_EVENT_PLANE:-nats}"
  export UCX_LOG_FILE="${RESULTS_DIR}/ucx_log_%h.log"

  # If KVBM is enabled and leader ports are not explicitly provided, derive a
  # deterministic per-job base pair to avoid cross-job port collisions.
  if _has_connector "kvbm"; then
    local job_entropy=$(( (${SLURM_JOBID:-0} + ${SLURM_STEP_ID:-0}) % 10000 ))
    export DYN_KVBM_LEADER_ZMQ_PUB_PORT="${DYN_KVBM_LEADER_ZMQ_PUB_PORT:-$((30000 + (job_entropy * 2)))}"
    export DYN_KVBM_LEADER_ZMQ_ACK_PORT="${DYN_KVBM_LEADER_ZMQ_ACK_PORT:-$((DYN_KVBM_LEADER_ZMQ_PUB_PORT + 1))}"
    log "KVBM leader base ports: pub=${DYN_KVBM_LEADER_ZMQ_PUB_PORT}, ack=${DYN_KVBM_LEADER_ZMQ_ACK_PORT}"
  fi
}

function launch_node_setup_cmd()
{
  logfile="${RESULTS_DIR}/node_setup_$(_current_node_name).log"
  if [[ -n "${dynamo_args["node-setup-cmd"]}" ]]; then
    log "Launching node setup command: ${dynamo_args["node-setup-cmd"]}"
    bash -c "${dynamo_args["node-setup-cmd"]}" >> "$logfile" 2>&1
    log "Node setup complete"
  fi

  log "Node environment:\n$(env)" >> "$logfile" 2>&1
}

function localize_runtime_config_files()
{
  local node_name="${SLURMD_NODENAME:-$(hostname)}"
  local runtime_dir="${RESULTS_DIR}/runtime"
  local manifest="${runtime_dir}/${node_name}.json"
  local environment_file="${runtime_dir}/${node_name}.env.sh"
  if [[ ! -f "$manifest" ]]; then
    return
  fi

  python3 - "$manifest" "$runtime_dir" "$node_name" > "$environment_file" <<'PY' || return $?
import json
import os
import shlex
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
runtime_dir = Path(sys.argv[2])
node_name = sys.argv[3]

if os.environ.get("LMCACHE_MP_CONFIG_FILE") and "LMCACHE_CONFIG_FILE" in manifest:
    manifest["LMCACHE_MP_CONFIG_FILE"] = {
        **manifest.pop("LMCACHE_CONFIG_FILE"),
        **manifest.get("LMCACHE_MP_CONFIG_FILE", {}),
    }

for config_var, replacements in manifest.items():
    source = Path(os.environ[config_var])
    target = runtime_dir / f"{source.stem}.{node_name}{source.suffix}"

    content = source.read_text()
    for old, new in replacements.items():
        if config_var == "LMCACHE_MP_CONFIG_FILE":
            old, new = (json.dumps(value)[1:-1] for value in (old, new))
        content = content.replace(old, new)
    target.write_text(content)
    print(f"export {config_var}={shlex.quote(str(target))}")
PY
  source "$environment_file"
}

function setup_hicache()
{
  if [[ -z "${HICACHE_CONFIG_FILE:-}" ]]; then
    return
  fi

  if [[ ! -f "${HICACHE_CONFIG_FILE}" ]]; then
    log "ERROR: HICACHE_CONFIG_FILE does not exist: ${HICACHE_CONFIG_FILE}"
    exit 1
  fi

  prefill_args["--hicache-storage-backend-extra-config"]="@${HICACHE_CONFIG_FILE}"
  decode_args["--hicache-storage-backend-extra-config"]="@${HICACHE_CONFIG_FILE}"
  log "Using HiCache config file: ${HICACHE_CONFIG_FILE}"
}

_require_cmd() {
  local cmd="$1"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    log "ERROR: Required command '$cmd' not found in PATH"
    exit 1
  fi
}

_ensure_dir_writable() {
  local dir="$1"
  if [[ ! -d "$dir" ]]; then
    log "Creating directory: $dir"
    mkdir -p "$dir" || { log "ERROR: Failed to create $dir"; exit 1; }
  fi
  if [[ ! -w "$dir" ]]; then
    log "ERROR: Directory not writable: $dir"
    exit 1
  fi
}

_port_in_use() {
  local port="$1"
  # Prefer ss. Fallback to netstat or lsof. Final fallback is nc.
  if command -v ss >/dev/null 2>&1; then
    ss -lnt "( sport = :$port )" | awk 'NR>1{exit 0} END{exit 1}'
    return $?
  elif command -v netstat >/dev/null 2>&1; then
    netstat -lnt 2>/dev/null | awk -v p=":$port" '$4 ~ p {found=1} END{exit !found}'
    return $?
  elif command -v lsof >/dev/null 2>&1; then
    lsof -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1
    return $?
  elif command -v nc >/dev/null 2>&1; then
    nc -z 127.0.0.1 "$port" >/dev/null 2>&1
    return $?
  fi
  # If we cannot check, assume free
  return 1
}

_check_free_port_or_die() {
  local name="$1" port="$2"
  log "Checking if port $port for $name is free on $(hostname)"
  if _port_in_use "$port"; then
    log "ERROR: Port $port for $name is already in use on $(hostname)"
    exit 1
  fi
}

validate_environment() {
  log "Validating environment..."

  # Core commands needed by this script
  _require_cmd bash
  _require_cmd awk
  _require_cmd grep
  _require_cmd cut
  _require_cmd curl

  # Runtime commands invoked later
  _require_cmd python3
  _require_cmd ${dynamo_args["etcd-cmd"]%% *}     # first token if args included
  _require_cmd ${dynamo_args["nats-cmd"]%% *}

  # Basic env presence
  if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    log "ERROR: CUDA_VISIBLE_DEVICES is not set"
    exit 1
  fi

  # Directories
  _ensure_dir_writable "$RESULTS_DIR"
  if _is_vllm || _is_sglang; then
    _ensure_dir_writable "$HUGGINGFACE_HOME"
  fi

  # Disk space check for RESULTS_DIR. Require at least ~1 GB free.
  local avail_kb
  avail_kb=$(df -Pk "$RESULTS_DIR" | awk 'NR==2{print $4}')
  if [[ -n "$avail_kb" && "$avail_kb" -lt 1048576 ]]; then
    log "ERROR: Less than 1 GB free in $RESULTS_DIR"
    exit 1
  fi

  # SLURM hints
  if [[ -z "${SLURM_NODEID:-}" ]]; then
    log "WARN: SLURM_NODEID is not set"
  fi
  if [[ -z "${SLURMD_NODENAME:-}" ]]; then
    log "WARN: SLURMD_NODENAME is not set. Falling back to hostname where applicable"
  fi

  # Frontend node only checks
  if _is_frontend_node; then
    # Ports must be free before we launch services
    _check_free_port_or_die "etcd"  "${dynamo_args["etcd-port"]}"
    _check_free_port_or_die "nats"  "${dynamo_args["nats-port"]}"
    _check_free_port_or_die "ingress http" "${dynamo_args["port"]}"
  fi

  if _is_decode_node && _role_is_multinode decode && _role_is_group_leader decode; then
    _check_free_port_or_die "decode multinode rendezvous" "${dynamo_args["decode-port"]}"
  fi
  if _is_prefill_node && _role_is_multinode prefill && _role_is_group_leader prefill; then
    _check_free_port_or_die "prefill multinode rendezvous" "${dynamo_args["prefill-port"]}"
  fi

  # Decode-node checks for KVBM leader ports (one pub/ack pair per worker).
  if _is_decode_node && _has_connector "kvbm"; then
    local workers_per_node=${decode_config["workers-per-node"]}
    local base_kvbm_pub_port=${DYN_KVBM_LEADER_ZMQ_PUB_PORT:-56001}
    local base_kvbm_ack_port=${DYN_KVBM_LEADER_ZMQ_ACK_PORT:-56002}
    local kvbm_port_stride=2
    local i
    for i in $(seq 0 $(( workers_per_node - 1 ))); do
      local kvbm_pub_port=$((base_kvbm_pub_port + (i * kvbm_port_stride)))
      local kvbm_ack_port=$((base_kvbm_ack_port + (i * kvbm_port_stride)))
      _check_free_port_or_die "kvbm leader pub (worker $i)" "$kvbm_pub_port"
      _check_free_port_or_die "kvbm leader ack (worker $i)" "$kvbm_ack_port"
    done
  fi

  # GPU count sanity
  local num_gpus="$(_gpus_per_node)"
  if [[ "$num_gpus" -le 0 ]]; then
    log "ERROR: Parsed zero GPUs from CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'"
    exit 1
  fi

  log "Environment validation complete"
}

function wait_for_frontend_marker()
{
  while [ ! -f "$DONE_MARKER" ]; do
    exit_on_error
    log "Waiting for frontend completion marker by polling $DONE_MARKER"
    sleep 30
  done

  log "Done marker found."
}

function mark_done()
{
  touch "$DONE_MARKER"
}

function mark_failed()
{
  local message="$1"
  log "ERROR: ${message}"
  printf '%s\n' "${message}" > "${FATAL_ERROR_MARKER}"
}

function launch_etcd()
{
  local advertise_url="http://${dynamo_args["frontend-node"]}:${dynamo_args["etcd-port"]}"
  log "Launching etcd with cmd: ${dynamo_args["etcd-cmd"]} --listen-client-urls http://0.0.0.0:${dynamo_args["etcd-port"]} --advertise-client-urls ${advertise_url}"
  ${dynamo_args["etcd-cmd"]} \
    --listen-client-urls http://0.0.0.0:${dynamo_args["etcd-port"]} \
    --advertise-client-urls "${advertise_url}" \
    > ${RESULTS_DIR}/etcd.log 2>&1
}

function launch_nats()
{
  log "Launching nats with cmd: ${dynamo_args["nats-cmd"]} -p ${dynamo_args["nats-port"]}"
  ${dynamo_args["nats-cmd"]} -p ${dynamo_args["nats-port"]} > ${RESULTS_DIR}/nats.log 2>&1
}

function launch_ingress()
{
  write_routerctl
  start_router
}

function write_routerctl()
{
  export ROUTER_CMD="${dynamo_args["ingress-cmd"]} --http-port ${dynamo_args["port"]}"
  export ROUTER_URL="${dynamo_args["url"]}"
  export ROUTER_HEALTH_ENDPOINT="${dynamo_args["endpoint"]}"
  export ROUTER_HEALTH_MODEL="${dynamo_args["model"]}"
  export ROUTER_PID_FILE="${RESULTS_DIR}/router.pid"
  export ROUTER_LOG_FILE="${RESULTS_DIR}/dynamo_ingress.log"
  export ROUTER_START_TIMEOUT="${ROUTER_START_TIMEOUT:-120}"
  export ROUTER_STOP_TIMEOUT="${ROUTER_STOP_TIMEOUT:-30}"

  cat > "${RESULTS_DIR}/routerctl.sh" <<'EOF'
#!/usr/bin/env bash
set -Eeuo pipefail

log() { echo "[$(date +%F\ %T) $(hostname)]: $*"; }

: "${ROUTER_CMD:?ROUTER_CMD is not set}"
: "${ROUTER_URL:?ROUTER_URL is not set}"
: "${ROUTER_HEALTH_ENDPOINT:?ROUTER_HEALTH_ENDPOINT is not set}"
: "${ROUTER_HEALTH_MODEL:?ROUTER_HEALTH_MODEL is not set}"
: "${ROUTER_PID_FILE:?ROUTER_PID_FILE is not set}"
: "${ROUTER_LOG_FILE:?ROUTER_LOG_FILE is not set}"
: "${ROUTER_START_TIMEOUT:=120}"
: "${ROUTER_STOP_TIMEOUT:=30}"

router_pid() {
  if [[ -s "${ROUTER_PID_FILE}" ]]; then
    cat "${ROUTER_PID_FILE}"
  fi
}

router_is_running() {
  local pid
  pid="$(router_pid)"
  [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}

wait_for_router() {
  local deadline=$((SECONDS + ROUTER_START_TIMEOUT))
  until curl -fsS -X POST "${ROUTER_URL}/${ROUTER_HEALTH_ENDPOINT}" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${ROUTER_HEALTH_MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"stream\":false,\"max_tokens\":1}" \
    >/dev/null; do
    if ! router_is_running; then
      log "ERROR: Router process exited before ${ROUTER_URL}/${ROUTER_HEALTH_ENDPOINT} became ready"
      return 1
    fi
    if (( SECONDS >= deadline )); then
      log "ERROR: Router did not become ready at ${ROUTER_URL}/${ROUTER_HEALTH_ENDPOINT} within ${ROUTER_START_TIMEOUT}s"
      return 1
    fi
    sleep 1
  done
  log "Router is ready at ${ROUTER_URL}/${ROUTER_HEALTH_ENDPOINT}"
}

start_router() {
  local cmd="${ROUTER_CMD}"
  if [[ "${1:-}" == "--reset-states" && "${cmd}" != *"--router-reset-states"* ]]; then
    cmd="${cmd} --router-reset-states"
  fi

  if router_is_running; then
    log "Router is already running with PID $(router_pid)"
    return 0
  fi

  mkdir -p "$(dirname "${ROUTER_LOG_FILE}")"
  log "Starting router with cmd: ${cmd}"
  nohup bash -lc "${cmd}" >> "${ROUTER_LOG_FILE}" 2>&1 &
  local pid=$!
  echo "${pid}" > "${ROUTER_PID_FILE}"
  log "Router PID: ${pid}"
  wait_for_router
}

stop_router() {
  if ! router_is_running; then
    rm -f "${ROUTER_PID_FILE}"
    log "Router is not running"
    return 0
  fi

  local pid
  pid="$(router_pid)"
  log "Stopping router PID ${pid}"
  kill -TERM "${pid}" 2>/dev/null || true

  local deadline=$((SECONDS + ROUTER_STOP_TIMEOUT))
  while kill -0 "${pid}" 2>/dev/null; do
    if (( SECONDS >= deadline )); then
      log "ERROR: Router PID ${pid} did not stop within ${ROUTER_STOP_TIMEOUT}s"
      return 1
    fi
    sleep 1
  done

  rm -f "${ROUTER_PID_FILE}"
  log "Router stopped"
}

case "${1:-}" in
  start)
    shift
    start_router "$@"
    ;;
  stop)
    stop_router
    ;;
  restart)
    shift
    stop_router
    start_router "$@"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart} [--reset-states]" >&2
    exit 2
    ;;
esac
EOF
  chmod +x "${RESULTS_DIR}/routerctl.sh"
}

function start_router()
{
  "${RESULTS_DIR}/routerctl.sh" start
}

launch_sgl_http_server() {
  local script_path="${dynamo_args["repo"]}/components/backends/sglang/src/dynamo/sglang/utils/sgl_http_server.py"
  local port="${dynamo_args["sgl-http-port"]}"
  if [[ -n "${script_path}" && -f "${script_path}" ]]; then
    log "Starting SGL HTTP server: ${script_path} --ns dynamo --port ${port}"
    nohup python3 "${script_path}" --ns dynamo --port "${port}" \
      > "${RESULTS_DIR}/sgl_http_server.${SLURM_NODEID:-0}.log" 2>&1 &
  else
    log "SGL HTTP server script not set or missing. Skipping. Value='${script_path}'"
  fi
}

_wait_for_tcp() {
  local host="$1"
  local port="$2"
  local timeout="${3:-1800}"
  log "Waiting up to ${timeout}s for ${host}:${port}"
  python3 - "$host" "$port" "$timeout" <<'PY'
import socket
import sys
import time

host, port, timeout = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deadline = time.monotonic() + timeout
while time.monotonic() < deadline:
    try:
        with socket.create_connection((host, port), timeout=2):
            sys.exit(0)
    except OSError:
        time.sleep(2)
print(f"Timed out waiting for {host}:{port}", file=sys.stderr)
sys.exit(1)
PY
}

_wait_for_role_leader() {
  local role="$1"
  if ! _is_vllm || ! _role_is_multinode "$role" || _role_uses_vllm_multinode_dp "$role" \
    || _role_is_group_leader "$role"; then
    return
  fi

  local -n role_args="${role}_args"
  local leader_host leader_address leader_port
  leader_host="$(_role_group_leader "$role")"
  leader_address="${role_args["--master-addr"]:-$leader_host}"
  leader_port="${role_args["--master-port"]:-${dynamo_args["${role}-port"]}}"
  _wait_for_tcp "$leader_address" "$leader_port" "${DYNAMO_MULTINODE_START_TIMEOUT:-1800}" || {
    mark_failed "${role} worker timed out waiting for multinode leader ${leader_host}"
    return 1
  }
}

_monitor_worker_processes() {
  local role="$1"
  shift
  local -a pids=("$@")
  local pid status

  while [[ ! -f "$DONE_MARKER" && ! -f "$FATAL_ERROR_MARKER" ]]; do
    for pid in "${pids[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid"
        status=$?
        mark_failed "${role} worker process ${pid} exited unexpectedly with status ${status}"
        return 1
      fi
    done
    sleep 5
  done
}

function launch_decode()
{
  wait_for_etcd
  _wait_for_role_leader decode || return $?

  local workers_per_node=${decode_config["workers-per-node"]}
  local tp_size=${decode_args["--tensor-parallel-size"]}
  local base_nixl_port=${VLLM_NIXL_SIDE_CHANNEL_PORT:-5557}
  local base_kv_event_port=${DYN_VLLM_KV_EVENT_PORT:-20080}
  local base_kvbm_pub_port=${DYN_KVBM_LEADER_ZMQ_PUB_PORT:-56001}
  local base_kvbm_ack_port=${DYN_KVBM_LEADER_ZMQ_ACK_PORT:-56002}
  local base_system_port=${DYN_SYSTEM_PORT:-9090}
  local kvbm_port_stride=2
  local side_channel_host
  local -a worker_pids=()
  local -a launch_only_args=()
  local -a extra_args=()
  read -ra extra_args <<< "${decode_config["extra-args"]:-}"
  side_channel_host="${VLLM_NIXL_SIDE_CHANNEL_HOST:-$(_current_node_name)}"
  if _role_uses_vllm_multinode_dp decode; then
    launch_only_args+=("--data-parallel-hybrid-lb")
  elif _role_is_vllm_headless decode; then
    launch_only_args+=("--headless")
  fi
  log "Launching $workers_per_node decode worker(s) with unique port ranges"

  for i in $(seq 0 $(( $workers_per_node - 1 ))); do
    local gpu_list
    gpu_list=$(_gpu_list_for_worker "${decode_config["gpus-per-worker"]}" "$i")
    local log_file=$(_log_file_for_worker "decode" "$i")
    # Each worker needs unique port ranges to avoid ZMQ conflicts:
    # - NIXL side channel: base_port + (worker_index * tp_size) for TP ranks
    # - KV event port: one per worker
    # - KVBM leader pub/ack: one pair per worker
    local nixl_port=$((base_nixl_port + (i * tp_size)))
    local kv_event_port=$((base_kv_event_port + i))
    local kvbm_pub_port=$((base_kvbm_pub_port + (i * kvbm_port_stride)))
    local kvbm_ack_port=$((base_kvbm_ack_port + (i * kvbm_port_stride)))
    local system_port=$((base_system_port + i))

    # Build decode args as proper bash arrays to preserve
    # multi-word values (e.g. --cmd "genai-perf profile") through word splitting.
    local -a args_arr=()
    for key in "${!decode_args[@]}"; do
      args_arr+=("$key" "${decode_args[$key]}")
    done

    log "Launching decode worker $i on GPUs $gpu_list (NIXL host: $side_channel_host, NIXL port: $nixl_port, KV event port: $kv_event_port, KVBM pub/ack: $kvbm_pub_port/$kvbm_ack_port)"
    log "Decode cmd: ${decode_config["cmd"]} ${args_arr[*]} ${extra_args[*]}"
    CUDA_VISIBLE_DEVICES=$gpu_list \
      DYN_SYSTEM_PORT=$system_port \
      VLLM_NIXL_SIDE_CHANNEL_HOST="$side_channel_host" \
      VLLM_NIXL_SIDE_CHANNEL_PORT=$nixl_port \
      DYN_VLLM_KV_EVENT_PORT=$kv_event_port \
      DYN_KVBM_LEADER_ZMQ_PUB_PORT=$kvbm_pub_port \
      DYN_KVBM_LEADER_ZMQ_ACK_PORT=$kvbm_ack_port \
      ${decode_config["cmd"]} \
      "${args_arr[@]}" \
      "${launch_only_args[@]}" \
      "${extra_args[@]}" > $log_file 2>&1 &
    worker_pids+=("$!")
  done
  _monitor_worker_processes decode "${worker_pids[@]}"
}

function wait_for_etcd()
{
  while [ "$(curl -ks ${ETCD_ENDPOINTS}/readyz)" != "ok" ]; do
    log "Waiting for etcd to be ready by polling ${ETCD_ENDPOINTS}/readyz";
    sleep 10;
  done
  log "etcd is ready"
}

function launch_prefill()
{
  wait_for_etcd
  _wait_for_role_leader prefill || return $?

  local workers_per_node=${prefill_config["workers-per-node"]}
  local tp_size=${prefill_args["--tensor-parallel-size"]}
  local base_nixl_port=${VLLM_NIXL_SIDE_CHANNEL_PORT:-5557}
  local base_kv_event_port=${DYN_VLLM_KV_EVENT_PORT:-20080}
  local base_kvbm_pub_port=${DYN_KVBM_LEADER_ZMQ_PUB_PORT:-56001}
  local base_kvbm_ack_port=${DYN_KVBM_LEADER_ZMQ_ACK_PORT:-56002}
  local base_system_port=${DYN_SYSTEM_PORT:-9090}
  local kvbm_port_stride=2
  local gpu_offset=${prefill_config["gpu-offset"]:-0}
  local side_channel_host
  local -a worker_pids=()
  local -a launch_only_args=()
  local -a extra_args=()
  read -ra extra_args <<< "${prefill_config["extra-args"]:-}"
  side_channel_host="${VLLM_NIXL_SIDE_CHANNEL_HOST:-$(_current_node_name)}"
  if _role_uses_vllm_multinode_dp prefill; then
    launch_only_args+=("--data-parallel-hybrid-lb")
  elif _role_is_vllm_headless prefill; then
    launch_only_args+=("--headless")
  fi

  if [[ "${SHARED_NODE_DISAGG}" == "true" ]]; then
    local decode_workers=${decode_config["workers-per-node"]}
    local decode_tp=${decode_args["--tensor-parallel-size"]}
    base_nixl_port=$((base_nixl_port + (decode_workers * decode_tp)))
    base_kv_event_port=$((base_kv_event_port + decode_workers))
    base_kvbm_pub_port=$((base_kvbm_pub_port + (decode_workers * kvbm_port_stride)))
    base_kvbm_ack_port=$((base_kvbm_ack_port + (decode_workers * kvbm_port_stride)))
    base_system_port=$((base_system_port + decode_workers))
    log "Shared-node prefill offsets: GPU offset=$gpu_offset, NIXL base=$base_nixl_port, KV event base=$base_kv_event_port, KVBM pub/ack base=$base_kvbm_pub_port/$base_kvbm_ack_port, system base=$base_system_port"
  fi

  log "Launching $workers_per_node prefill worker(s) with unique port ranges"

  for i in $(seq 0 $(( $workers_per_node - 1 ))); do
    local gpu_list
    gpu_list=$(_gpu_list_for_worker_offset "${prefill_config["gpus-per-worker"]}" "$i" "$gpu_offset")
    local log_file=$(_log_file_for_worker "prefill" "$i")
    # Each worker needs unique port ranges to avoid ZMQ conflicts:
    # - NIXL side channel: base_port + (worker_index * tp_size) for TP ranks
    # - KV event port: one per worker
    # - KVBM leader pub/ack: one pair per worker
    local nixl_port=$((base_nixl_port + (i * tp_size)))
    local kv_event_port=$((base_kv_event_port + i))
    local kvbm_pub_port=$((base_kvbm_pub_port + (i * kvbm_port_stride)))
    local kvbm_ack_port=$((base_kvbm_ack_port + (i * kvbm_port_stride)))
    local system_port=$((base_system_port + i))

    # Build prefill args as proper bash arrays to preserve
    # multi-word values (e.g. --cmd "genai-perf profile") through word splitting.
    local -a args_arr=()
    for key in "${!prefill_args[@]}"; do
      args_arr+=("$key" "${prefill_args[$key]}")
    done

    log "Launching prefill worker $i on GPUs $gpu_list (NIXL host: $side_channel_host, NIXL port: $nixl_port, KV event port: $kv_event_port, KVBM pub/ack: $kvbm_pub_port/$kvbm_ack_port)"
    log "Prefill cmd: ${prefill_config["cmd"]} ${args_arr[*]} ${extra_args[*]}"
    CUDA_VISIBLE_DEVICES=$gpu_list \
      DYN_SYSTEM_PORT=$system_port \
      VLLM_NIXL_SIDE_CHANNEL_HOST="$side_channel_host" \
      VLLM_NIXL_SIDE_CHANNEL_PORT=$nixl_port \
      DYN_VLLM_KV_EVENT_PORT=$kv_event_port \
      DYN_KVBM_LEADER_ZMQ_PUB_PORT=$kvbm_pub_port \
      DYN_KVBM_LEADER_ZMQ_ACK_PORT=$kvbm_ack_port \
      ${prefill_config["cmd"]} \
      "${args_arr[@]}" \
      "${launch_only_args[@]}" \
      "${extra_args[@]}" > $log_file 2>&1 &
    worker_pids+=("$!")
  done
  _monitor_worker_processes prefill "${worker_pids[@]}"
}

function wait_for_dynamo_frontend()
{
  local want_prefill=$(_expected_ready_workers prefill)
  local want_decode=$(_expected_ready_workers decode)

  while :; do
    local have_prefill=$(_count_initialized_prefill)
    local have_decode=$(_count_initialized_decode)

    log "Initialized: prefill ${have_prefill}/${want_prefill}; decode ${have_decode}/${want_decode}"

    if [[ $have_prefill -ge $want_prefill && $have_decode -ge $want_decode ]]; then
      break
    fi

    exit_on_error
    sleep 30
  done

  log "Dynamo frontend is ready"
}

_query_frontend() {
  local content="${1:-The color of sky is}"
  content=$(echo "$content" | sed 's/"/\\"/g' | sed 's/\n/\\n/g')
  local max_tokens="${2:-10}"

  local json='{
    "model": "'${dynamo_args["model"]}'",
    "messages": [{"role": "user", "content": "'"$content"'"}],
    "stream": false,
    "max_tokens": '$max_tokens',
    "temperature": 0,
    "top_p": 0.0001
  }'

  echo "$json" > "$RESULTS_DIR/curl_cmd.json"
  curl -s -X POST "${dynamo_args["url"]}/v1/chat/completions" -H "Content-Type: application/json" -d @$RESULTS_DIR/curl_cmd.json
}

_resolve_aiperf_server_metrics_urls() {
  local urls="http://${dynamo_args["frontend-node"]}:${dynamo_args["port"]}/metrics"
  local base_system_port=${DYN_SYSTEM_PORT:-9090}
  local decode_workers_per_node=${decode_config["workers-per-node"]:-1}
  local prefill_workers_per_node=${prefill_config["workers-per-node"]:-1}
  local decode_nodes_per_worker=${decode_config["nodes-per-worker"]:-1}
  local prefill_nodes_per_worker=${prefill_config["nodes-per-worker"]:-1}
  local prefill_system_port_offset=0
  local IFS_SAVE="$IFS"
  local node i node_index

  if [[ "${SHARED_NODE_DISAGG}" == "true" ]]; then
    prefill_system_port_offset=$decode_workers_per_node
  fi

  IFS=','
  node_index=0
  for node in ${decode_config["node-list"]:-}; do
    if _role_uses_vllm_multinode_dp decode || [[ $((node_index % decode_nodes_per_worker)) -eq 0 ]]; then
      for i in $(seq 0 $(( decode_workers_per_node - 1 ))); do
        urls="${urls},http://${node}:$((base_system_port + i))/metrics"
      done
    fi
    node_index=$((node_index + 1))
  done

  node_index=0
  for node in ${prefill_config["node-list"]:-}; do
    if _role_uses_vllm_multinode_dp prefill || [[ $((node_index % prefill_nodes_per_worker)) -eq 0 ]]; then
      for i in $(seq 0 $(( prefill_workers_per_node - 1 ))); do
        urls="${urls},http://${node}:$((base_system_port + prefill_system_port_offset + i))/metrics"
      done
    fi
    node_index=$((node_index + 1))
  done

  if [[ "${dynamo_args["dcgm-exporter-enabled"],,}" == "true" ]]; then
    local dcgm_nodes="${decode_config["node-list"]:-},${prefill_config["node-list"]:-}"
    for node in $dcgm_nodes; do
      [[ -z "$node" ]] && continue
      urls="${urls},http://${node}:${dynamo_args["dcgm-exporter-port"]}/metrics"
    done
  fi
  if [[ -n "${mp_port:-}" ]]; then
    local -A mp_metrics_nodes=()
    local worker_nodes="${decode_config["node-list"]:-},${prefill_config["node-list"]:-}"
    for node in $worker_nodes; do
      [[ -z "$node" || -n "${mp_metrics_nodes[$node]:-}" ]] && continue
      mp_metrics_nodes[$node]=1
      urls="${urls},http://${node}:${mp_http_port}/metrics"
    done
  fi
  IFS="$IFS_SAVE"

  echo "$urls"
}

function setup_cufile()
{
  export CUFILE_ENV_PATH_JSON="$RESULTS_DIR/cufile.json"
  cat <<EOF > $CUFILE_ENV_PATH_JSON
{
    // NOTE : Application can override custom configuration via export CUFILE_ENV_PATH_JSON=<filepath>
    // e.g : export CUFILE_ENV_PATH_JSON="/home/<xxx>/cufile.json"
            "properties": {
                            // allow compat mode, this will enable use of cuFile posix read/writes
                            "allow_compat_mode": true,
                            // max IO chunk size (parameter should be multiples of 64K) used by cuFileRead/Write internally per IO request
                            "max_direct_io_size_kb" : 16384,
                            // device memory size (parameter should be 4K aligned) for reserving bounce buffers for the entire GPU
                            "max_device_cache_size_kb" : 2097152,
                            // Note: ensure (max_device_cache_size_kb / per_buffer_cache_size_kb) >= io_batchsize
                            // per-io bounce-buffer size (parameter should be multiples of 64K) ranging from 1024kb to 16384kb
                            "per_buffer_cache_size_kb": 16384,
                            // limit on maximum device memory size (parameter should be 4K aligned) that can be pinned for a given process
                            "max_device_pinned_mem_size_kb" : 33554432,
                            // posix bounce buffer pool size allocations
                            "posix_pool_slab_size_kb" : [ 4, 1024, 16384],
                            // posix bounce buffer pool max counts
                            "posix_pool_slab_count": [512, 512, 512]
            },
  "logging": {
    "dir": "$RESULTS_DIR",
    "level": "${CUFILE_LOG_LEVEL:-INFO}"
  }
}
EOF
}

function setup_storage_cache_dir()
{
  local connector="$1"
  STORAGE_CACHE_DIR="${STORAGE_CACHE_DIR_BASE}/${TEST_USER}/${dynamo_args["frontend-node"]}/${connector}/cache"
  rm -rf "${STORAGE_CACHE_DIR}"
  mkdir -p "${STORAGE_CACHE_DIR}"
  chmod 755 "${STORAGE_CACHE_DIR}"
}

function lmcache_storage_cache_dir()
{
  echo "${STORAGE_CACHE_DIR_BASE}/${TEST_USER}/${dynamo_args["frontend-node"]}/lmcache/cache"
}

function setup_kvbm()
{
  if ! _has_connector "kvbm"; then
    log "Connector list does not include kvbm. Skipping setup_kvbm"
    return
  fi

  log "Setting up KVBM storage cache directory: ${STORAGE_CACHE_DIR}"
  setup_storage_cache_dir "kvbm"
  export DYN_KVBM_DISK_CACHE_DIR=${STORAGE_CACHE_DIR}
  setup_cufile
}

function render_lmcache_config()
{
  if [[ -z "${LMCACHE_CONFIG_FILE:-}" ]]; then
    return
  fi

  if [[ ! -f "${LMCACHE_CONFIG_FILE}" ]]; then
    log "ERROR: LMCACHE_CONFIG_FILE does not exist: ${LMCACHE_CONFIG_FILE}"
    exit 1
  fi

  _require_cmd python3

  local frontend_node="${dynamo_args["frontend-node"]}"
  local frontend_ip=""
  if grep -Fq "{frontend_ip}" "$LMCACHE_CONFIG_FILE"; then
    frontend_ip="$(_resolve_host_ip "$frontend_node")" || exit 1
  fi
  local storage_cache_dir="$(lmcache_storage_cache_dir)"
  mkdir -p "$storage_cache_dir"
  chmod 755 "$storage_cache_dir"

  local rendered_config="${LMCACHE_CONFIG_FILE}.tmp.${SLURM_NODEID:-0}"
  if ! FRONTEND_NODE="$frontend_node" \
    FRONTEND_IP="$frontend_ip" \
    RESULTS_DIR="$RESULTS_DIR" \
    STORAGE_CACHE_DIR="$storage_cache_dir" \
    python3 - "$LMCACHE_CONFIG_FILE" "$rendered_config" <<'PY'
import os
import re
import sys
from pathlib import Path

src, dst = sys.argv[1], sys.argv[2]
values = {
    "frontend_node": os.environ["FRONTEND_NODE"],
    "frontend_ip": os.environ["FRONTEND_IP"],
    "results_dir": os.environ["RESULTS_DIR"],
    "storage_cache_dir": os.environ["STORAGE_CACHE_DIR"],
}

content = Path(src).read_text()
unknown = sorted(set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", content)) - values.keys())
if unknown:
    raise SystemExit(f"Unknown LMCache config placeholders: {', '.join(unknown)}")

for key, value in values.items():
    content = content.replace("{" + key + "}", value)

Path(dst).write_text(content)
PY
  then
    log "ERROR: Failed to render LMCache config template: ${LMCACHE_CONFIG_FILE}"
    exit 1
  fi

  mv "$rendered_config" "$LMCACHE_CONFIG_FILE"
  log "Rendered LMCache config file: ${LMCACHE_CONFIG_FILE}"
}

function setup_lmcache()
{
  if [[ -z "${LMCACHE_CONFIG_FILE:-}" ]]; then
    log "LMCACHE_CONFIG_FILE is not set. Skipping setup_lmcache"
    return
  fi

  log "Using LMCache config file: ${LMCACHE_CONFIG_FILE}"
  setup_cufile
}

function launch_lmcache_controller()
{
  if [[ -z "${lmcache_controller_cmd}" ]]; then
    return
  fi

  log "Launching LMCache controller with cmd: ${lmcache_controller_cmd}"
  ${lmcache_controller_cmd} > "${RESULTS_DIR}/lmcache_controller.log" 2>&1
}

function log_gpu_utilization()
{
  # Check if nvidia-smi is available
  if ! command -v nvidia-smi &> /dev/null; then
    log "Error: nvidia-smi not found"
    return
  fi

  wait_for_dynamo_frontend
  log "Starting GPU utilization monitoring"

  nvidia-smi \
    --query-gpu=timestamp,name,pci.bus_id,pstate,pcie.link.gen.max,pcie.link.gen.current,temperature.gpu,utilization.gpu,utilization.memory,memory.total,memory.free,memory.used \
    --format=csv \
    -l 5 \
    -f ${RESULTS_DIR}/gpu_utilization-${SLURM_NODEID}.csv
}

function launch_workload()
{
  local workload_config_name="$1"
  local workload_args_name="$2"

  # Create nameref to the associative arrays
  local -n workload_config_ref="$workload_config_name"
  local -n workload_args_ref="$workload_args_name"

  local workload_name="${workload_config_ref["--name"]}"
  local script="${workload_config_ref["--script"]}"
  export FRONTEND_URL="${dynamo_args["url"]}"
  export AIPERF_MODEL="${dynamo_args["model"]}"
  export CLOUDAI_AIPERF_ENDPOINT="${dynamo_args["endpoint"]}"
  export AIPERF_FAILURE_MARKER="${FATAL_ERROR_MARKER}"
  export AIPERF_SERVER_METRICS_URLS="$(_resolve_aiperf_server_metrics_urls)"

  # Build config and workload args as proper bash arrays to preserve
  # multi-word values (e.g. --cmd "genai-perf profile") through word splitting.
  local -a config_arr=()
  for key in "${!workload_config_ref[@]}"; do
    config_arr+=("$key" "${workload_config_ref[$key]}")
  done

  local -a args_arr=()
  for key in "${!workload_args_ref[@]}"; do
    args_arr+=("$key" "${workload_args_ref[$key]}")
  done

  log "Launching $workload_name with cmd: ${script} ${config_arr[*]} -- ${args_arr[*]}"

  bash "${script}" \
    --install-dir "$INSTALL_DIR" \
    --result-dir "$RESULTS_DIR" \
    --model "${dynamo_args["model"]}" \
    --url "http://${dynamo_args["frontend-node"]}" \
    --port "${dynamo_args["port"]}" \
    --endpoint "${dynamo_args["endpoint"]}" \
    --gpus-per-node "$(_gpus_per_node)" \
    --decode-connector "${decode_args["--connector"]}" \
    --prefill-connector "${prefill_args["--connector"]}" \
    --kvbm-metrics-port "${DYN_KVBM_METRICS_PORT:-6880}" \
    --decode-nodes "${decode_config["node-list"]}" \
    "${config_arr[@]}" \
    -- "${args_arr[@]}" > "${RESULTS_DIR}/$workload_name.log" 2>&1
  local workload_status=$?
  if [[ "${workload_status}" -ne 0 ]]; then
    mark_failed "Workload ${workload_name} failed with exit code ${workload_status}. See ${RESULTS_DIR}/${workload_name}.log"
    return "${workload_status}"
  fi

  log "Done with $workload_name run"
}

function launch_workloads()
{
  wait_for_dynamo_frontend

  if _is_genai_perf_workload; then
    launch_workload genai_perf_config genai_perf_args || return $?
  fi

  if _is_aiperf_workload; then
    launch_workload aiperf_config aiperf_args || return $?
  fi

  if _is_aiperf_accuracy_enabled; then
    launch_workload aiperf_accuracy_config aiperf_accuracy_args || return $?
  fi

  mark_done
}

start_lmcache_mp() {
  local node="$(_current_node_name)" peer
  local prefix="${RESULTS_DIR}/lmcache-mp-${SLURM_JOB_ID}-${SLURM_STEP_ID:-batch}-${SLURM_RESTART_COUNT:-0}"
  local url="http://127.0.0.1:${mp_http_port}" deadline=$((SECONDS + mp_timeout))
  local -a peers
  IFS=, read -ra peers <<< "${prefill_config["node-list"]},${decode_config["node-list"]}"
  if _is_prefill_node || _is_decode_node; then
    unset LMCACHE_CONFIG_FILE
    mp_artifact="${prefix}-${node}"
    trap 'stop_lmcache_mp' EXIT
    trap 'exit 1' TERM INT
    local -a peer_args=()
    if [[ -n "${mp_coordinator_port:-}" ]]; then
      local leader=""
      for peer in "${peers[@]}"; do
        if [[ -n "$peer" ]]; then leader="$peer"; break; fi
      done
      local coordinator_url="http://${leader}:${mp_coordinator_port}" node_ip
      if [[ "$node" == "$leader" ]]; then
        lmcache coordinator --host 0.0.0.0 --port "$mp_coordinator_port" > "${prefix}-coordinator.log" 2>&1 &
        mp_coordinator_pid=$!
      fi
      while ! curl -fsS --max-time 1 "${coordinator_url}/healthz" >/dev/null 2>&1; do
        [[ ! -f "$FATAL_ERROR_MARKER" ]] || return 1
        if (( SECONDS >= deadline )) || { [[ -n "${mp_coordinator_pid:-}" ]] && ! kill -0 "$mp_coordinator_pid" 2>/dev/null; }; then
          mark_failed "LMCache MP coordinator not ready at ${coordinator_url}"
          return 1
        fi
        sleep 1
      done
      node_ip=$(python3 -c 'import socket,sys; print(socket.gethostbyname(sys.argv[1]))' "$node") || {
        mark_failed "Cannot resolve LMCache MP advertise address for ${node}"; return 1
      }
      peer_args=(--instance-id "$node" --coordinator-url "$coordinator_url" --coordinator-advertise-ip "$node_ip"
        --p2p-advertise-url "${node_ip}:${mp_p2p_port}" --p2p-listen-url "0.0.0.0:${mp_p2p_port}")
    fi
    python3 - "$LMCACHE_MP_CONFIG_FILE" "${mp_artifact}.argv.json" "${peer_args[@]}" > "${prefix}-${node}.log" 2>&1 <<'PY' &
import json
import os
import sys
from pathlib import Path

command = json.loads(Path(sys.argv[1]).read_text())
argv = [json.dumps(arg) if isinstance(arg, dict) else arg for arg in command] + sys.argv[3:]
Path(sys.argv[2]).write_text(json.dumps(argv, indent=2))
os.execvp(argv[0], argv)
PY
    mp_pid=$!
    while ! curl -fsS --max-time 1 "${url}/healthcheck" >/dev/null 2>&1; do
      if ! kill -0 "$mp_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        mark_failed "LMCache MP server not ready on ${node}"
        return 1
      fi
      sleep 1
    done
    curl -fsS --max-time 2 "${url}/metrics" > "${mp_artifact}.initial.metrics" || log "MP initial metrics unavailable"
    touch "${mp_artifact}.ready" || return 1
    (
      while [[ ! -f "$DONE_MARKER" && ! -f "$FATAL_ERROR_MARKER" ]]; do
        kill -0 "$mp_pid" 2>/dev/null || { mark_failed "LMCache MP server exited on ${node}"; exit 1; }
        if [[ -n "${mp_coordinator_pid:-}" ]] && ! kill -0 "$mp_coordinator_pid" 2>/dev/null; then
          mark_failed "LMCache MP coordinator exited on ${node}"; exit 1
        fi
        sleep 1
      done
    ) &
    mp_monitor=$!
  fi
  for peer in "${peers[@]}"; do
    [[ -n "$peer" ]] || continue
    while [[ ! -f "${prefix}-${peer}.ready" ]]; do
      [[ ! -f "$FATAL_ERROR_MARKER" ]] || return 1
      if (( SECONDS >= deadline )); then
        mark_failed "Timed out waiting for LMCache MP on ${peer}"
        return 1
      fi
      sleep 1
    done
  done
  [[ ! -f "$FATAL_ERROR_MARKER" ]]
}

stop_lmcache_mp() {
  if [[ -n "${mp_monitor:-}" ]]; then
    kill "$mp_monitor" 2>/dev/null
    wait "$mp_monitor" 2>/dev/null
  fi
  if [[ -n "${mp_pid:-}" ]]; then
    curl -fsS --max-time 2 "http://127.0.0.1:${mp_http_port}/metrics" > "${mp_artifact}.metrics" || log "MP metrics unavailable"
  fi
  local pid attempt
  for pid in "${mp_pid:-}" "${mp_coordinator_pid:-}"; do
    [[ -n "$pid" ]] || continue
    kill "$pid" 2>/dev/null || true
    for attempt in {1..20}; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.25
    done
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
}

function main()
{
  parse_args "$@"

  _init_runtime_env

  launch_node_setup_cmd

  validate_environment
  localize_runtime_config_files || { log "ERROR: Failed to localize runtime config files"; exit 1; }
  setup_hicache

  if _is_vllm || _is_sglang; then
    cd "${dynamo_args["workspace-path"]}" || { log "ERROR: Failed to cd to ${dynamo_args["workspace-path"]}"; exit 1; }
  fi

  cd "$RESULTS_DIR" || { log "ERROR: Failed to cd to $RESULTS_DIR"; exit 1; }

  render_lmcache_config

  if [[ -n "$mp_port" ]]; then
    start_lmcache_mp || exit 1
  fi

  log_gpu_utilization &

  if _is_frontend_node; then
    log "Node ID: $SLURM_NODEID, Role: frontend"
    log_node_role "$(_current_node_name)" "frontend"
    setup_lmcache
    setup_kvbm
    launch_lmcache_controller &
    launch_etcd &
    launch_nats &
    wait_for_etcd
  fi

  # Router readiness depends on worker registration, so launch workers before ingress.
  if _is_decode_node; then
    log "Node ID: $SLURM_NODEID, Role: decode"
    log_node_role "$(_current_node_name)" "decode"
    launch_decode &
  fi

  if _is_prefill_node; then
    log "Node ID: $SLURM_NODEID, Role: prefill"
    log_node_role "$(_current_node_name)" "prefill"
    launch_prefill &
  fi

  if _is_frontend_node; then
    launch_ingress
    if _is_sglang_dsr1; then
      launch_sgl_http_server
    fi
    sleep 10

    launch_workloads &
  fi

  wait_for_frontend_marker
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  log "Starting main"
  main "$@"
  log "Done with main"
  perform_exit 0
fi
