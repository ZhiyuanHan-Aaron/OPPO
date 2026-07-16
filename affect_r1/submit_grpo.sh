#!/usr/bin/env bash
set -euo pipefail

# OPPO: GRPO with Omni-Perception Reward and Omni-Perception Loss.
# RUN_MODE=local executes torchrun directly; RUN_MODE=cluster submits through sco.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OPEN_R1_ROOT="${PROJECT_ROOT}/src/open-r1-multimodal"

: "${SFT_MODEL_PATH:?Set SFT_MODEL_PATH to a local checkpoint or model identifier.}"
TRAIN_DATA="${TRAIN_DATA:-${SCRIPT_DIR}/data/rl_with_extracted_clues_fixed.jsonl}"

RUN_MODE="${RUN_MODE:-local}"
DRY_RUN="${DRY_RUN:-0}"
RUN_NAME="${RUN_NAME:-oppo_grpo}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}"
DATA_CONFIG="${DATA_CONFIG:-${SCRIPT_DIR}/data/rl_config.yaml}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${OPEN_R1_ROOT}/run_scripts/zero3_offload.json}"

NUM_NODES="${NUM_NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-16666}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"

OMNI_PERCEPTION_ENABLED="${OMNI_PERCEPTION_ENABLED:-true}"
OMNI_PERCEPTION_VERSION="${OMNI_PERCEPTION_VERSION:-v2}"
OMNI_PERCEPTION_MASK_RATIO="${OMNI_PERCEPTION_MASK_RATIO:-0.7}"
OMNI_PERCEPTION_KL_COEF="${OMNI_PERCEPTION_KL_COEF:-8e-3}"
OMNI_PERCEPTION_ENTROPY_COEF="${OMNI_PERCEPTION_ENTROPY_COEF:-0.0}"
OMNI_PERCEPTION_USE_NOISE="${OMNI_PERCEPTION_USE_NOISE:-false}"
OMNI_PERCEPTION_ROUTING_THRESHOLD="${OMNI_PERCEPTION_ROUTING_THRESHOLD:-0.5}"

RUBRIC_EMBEDDER_PATH="${RUBRIC_EMBEDDER_PATH:-Qwen/Qwen3-Embedding-0.6B}"
RUBRIC_EMB_PATH="${RUBRIC_EMB_PATH:-${SCRIPT_DIR}/data/rl_rubric_embeddings.pt}"
REPORT_TO="${REPORT_TO:-none}"
export WANDB_PROJECT="${WANDB_PROJECT:-OPPO}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export RUBRIC_EMBEDDER_PATH RUBRIC_EMB_PATH TRAIN_DATA
export NCCL_SOCKET_TIMEOUT="${NCCL_SOCKET_TIMEOUT:-5400}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-1000}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"

PYTHONPATH_PARTS=("${PROJECT_ROOT}" "${SCRIPT_DIR}" "${OPEN_R1_ROOT}/src")
if [[ -n "${QWEN_OMNI_UTILS_SRC:-}" ]]; then
    PYTHONPATH_PARTS+=("${QWEN_OMNI_UTILS_SRC}")
fi
PYTHONPATH_VALUE="$(IFS=:; echo "${PYTHONPATH_PARTS[*]}")"
export PYTHONPATH="${PYTHONPATH_VALUE}${PYTHONPATH:+:${PYTHONPATH}}"

LOG_FILE="${OUTPUT_DIR}/grpo_train_$(date +%Y%m%d_%H%M%S).log"
if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${OUTPUT_DIR}"
fi

TRAIN_ARGS=(
    "${OPEN_R1_ROOT}/src/open_r1/grpo_qwenomni.py"
    --deepspeed "${DEEPSPEED_CONFIG}"
    --output_dir "${OUTPUT_DIR}"
    --model_name_or_path "${SFT_MODEL_PATH}"
    --dataset_name "${DATA_CONFIG}"
    --learning_rate 2e-6
    --beta 0.04
    --epsilon 0.2
    --max_prompt_length 2048
    --max_completion_length 1024
    --num_generations 4
    --per_device_train_batch_size 1
    --gradient_accumulation_steps 2
    --freeze_vision_modules true
    --logging_steps 1
    --bf16
    --torch_dtype bfloat16
    --data_seed 42
    --report_to "${REPORT_TO}"
    --scale_rewards false
    --reward_funcs affect_reward.emotion_wheel_reward affect_reward.format_reward affect_reward.rubric_perc_reward_with_matrices affect_reward.rubric_coh_reward
    --reward_weights 1.0 0.1 0.5 0.5
    --use_audio_in_video true
    --gradient_checkpointing true
    --log_completions true
    --attn_implementation flash_attention_2
    --num_train_epochs 1
    --run_name "${RUN_NAME}"
    --save_steps 500
    --save_only_model false
    --max_grad_norm 1.0
    --dataloader_num_workers 16
    --omni_perception_enabled "${OMNI_PERCEPTION_ENABLED}"
    --omni_perception_version "${OMNI_PERCEPTION_VERSION}"
    --omni_perception_mask_ratio "${OMNI_PERCEPTION_MASK_RATIO}"
    --omni_perception_kl_coef "${OMNI_PERCEPTION_KL_COEF}"
    --omni_perception_entropy_coef "${OMNI_PERCEPTION_ENTROPY_COEF}"
    --omni_perception_use_noise "${OMNI_PERCEPTION_USE_NOISE}"
    --omni_perception_routing_threshold "${OMNI_PERCEPTION_ROUTING_THRESHOLD}"
)

print_command() {
    printf '%q ' "$@"
    printf '\n'
}

run_local() {
    local command=(
        torchrun
        --nproc_per_node "${GPUS_PER_NODE}"
        --nnodes "${NUM_NODES}"
        --node_rank "${NODE_RANK}"
        --master_addr "${MASTER_ADDR}"
        --master_port "${MASTER_PORT}"
        "${TRAIN_ARGS[@]}"
    )
    echo "OPPO training command:"
    print_command "${command[@]}"
    [[ "${DRY_RUN}" == "1" ]] && return 0
    cd "${OPEN_R1_ROOT}"
    "${command[@]}" 2>&1 | tee -a "${LOG_FILE}"
}

submit_cluster() {
    : "${WORKSPACE:?Set WORKSPACE for cluster submission.}"
    : "${PARTITION:?Set PARTITION for cluster submission.}"
    : "${CONTAINER_IMAGE:?Set CONTAINER_IMAGE for cluster submission.}"
    : "${STORAGE_MOUNT:?Set STORAGE_MOUNT for cluster submission.}"
    : "${WORKER_SPEC:?Set WORKER_SPEC for cluster submission.}"

    local quoted_train_args
    printf -v quoted_train_args ' %q' "${TRAIN_ARGS[@]}"
    local quoted_root quoted_pythonpath quoted_train_data quoted_embedder quoted_rubric_db quoted_output quoted_log
    local quoted_wandb_project quoted_wandb_mode quoted_nccl_timeout quoted_nccl_trace
    local quoted_nccl_debug quoted_nccl_ib quoted_nccl_iface
    printf -v quoted_root '%q' "${OPEN_R1_ROOT}"
    printf -v quoted_pythonpath '%q' "${PYTHONPATH_VALUE}"
    printf -v quoted_train_data '%q' "${TRAIN_DATA}"
    printf -v quoted_embedder '%q' "${RUBRIC_EMBEDDER_PATH}"
    printf -v quoted_rubric_db '%q' "${RUBRIC_EMB_PATH}"
    printf -v quoted_output '%q' "${OUTPUT_DIR}"
    printf -v quoted_log '%q' "${LOG_FILE}"
    printf -v quoted_wandb_project '%q' "${WANDB_PROJECT}"
    printf -v quoted_wandb_mode '%q' "${WANDB_MODE}"
    printf -v quoted_nccl_timeout '%q' "${NCCL_SOCKET_TIMEOUT}"
    printf -v quoted_nccl_trace '%q' "${TORCH_NCCL_TRACE_BUFFER_SIZE}"
    printf -v quoted_nccl_debug '%q' "${NCCL_DEBUG}"
    printf -v quoted_nccl_ib '%q' "${NCCL_IB_DISABLE}"
    printf -v quoted_nccl_iface '%q' "${NCCL_SOCKET_IFNAME}"

    local remote_command
    remote_command="set -euo pipefail; ${CLUSTER_ENV_SETUP:-true}; cd ${quoted_root}; mkdir -p ${quoted_output}; export PYTHONPATH=${quoted_pythonpath} TRAIN_DATA=${quoted_train_data} RUBRIC_EMBEDDER_PATH=${quoted_embedder} RUBRIC_EMB_PATH=${quoted_rubric_db} WANDB_PROJECT=${quoted_wandb_project} WANDB_MODE=${quoted_wandb_mode} NCCL_SOCKET_TIMEOUT=${quoted_nccl_timeout} TORCH_NCCL_TRACE_BUFFER_SIZE=${quoted_nccl_trace} NCCL_DEBUG=${quoted_nccl_debug} NCCL_IB_DISABLE=${quoted_nccl_ib} NCCL_SOCKET_IFNAME=${quoted_nccl_iface}; torchrun --nproc_per_node ${GPUS_PER_NODE} --nnodes ${NUM_NODES} --node_rank \${RANK:-0} --master_addr \${MASTER_ADDR:-127.0.0.1} --master_port \${MASTER_PORT:-16666}${quoted_train_args} >> ${quoted_log} 2>&1"

    echo "OPPO cluster command: ${remote_command}"
    [[ "${DRY_RUN}" == "1" ]] && return 0
    sco acp jobs create \
        --workspace-name "${WORKSPACE}" \
        -p "${PARTITION}" \
        --container-image-url "${CONTAINER_IMAGE}" \
        --storage-mount "${STORAGE_MOUNT}" \
        --training-framework pytorch \
        --worker-spec "${WORKER_SPEC}" \
        --worker-nodes "${NUM_NODES}" \
        --job-name "${JOB_NAME:-oppo-grpo}" \
        --command "${remote_command}"
}

case "${RUN_MODE}" in
    local) run_local ;;
    cluster) submit_cluster ;;
    *) echo "RUN_MODE must be 'local' or 'cluster'" >&2; exit 2 ;;
esac
