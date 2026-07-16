#!/usr/bin/env bash
set -euo pipefail

# Shared Qwen2.5-Omni supervised fine-tuning launcher.
# RUN_MODE=local executes torchrun; RUN_MODE=cluster submits with `sco acp`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OPEN_R1_ROOT="${PROJECT_ROOT}/src/open-r1-multimodal"
PROJECT_NAME="$(basename "${PROJECT_ROOT}")"

RUN_MODE="${RUN_MODE:-local}"
DRY_RUN="${DRY_RUN:-0}"
RUN_NAME="${RUN_NAME:-${PROJECT_NAME}_sft}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Omni-7B}"
SFT_DATA="${SFT_DATA:-${SCRIPT_DIR}/data/sft_5000.jsonl}"
DATA_CONFIG="${DATA_CONFIG:-${SCRIPT_DIR}/data/sft_config.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/${RUN_NAME}}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${OPEN_R1_ROOT}/run_scripts/zero2.json}"

NUM_NODES="${NUM_NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-16667}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
REPORT_TO="${REPORT_TO:-none}"

PYTHONPATH_PARTS=("${PROJECT_ROOT}" "${OPEN_R1_ROOT}" "${OPEN_R1_ROOT}/src")
if [[ -n "${QWEN_OMNI_UTILS_SRC:-}" ]]; then
    PYTHONPATH_PARTS+=("${QWEN_OMNI_UTILS_SRC}")
fi
PYTHONPATH_VALUE="$(IFS=:; echo "${PYTHONPATH_PARTS[*]}")"
export PYTHONPATH="${PYTHONPATH_VALUE}${PYTHONPATH:+:${PYTHONPATH}}"
export SFT_DATA

LOG_FILE="${OUTPUT_DIR}/sft_$(date +%Y%m%d_%H%M%S).log"
if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${OUTPUT_DIR}"
fi

TRAIN_ARGS=(
    "${OPEN_R1_ROOT}/src/open_r1/sft.py"
    --deepspeed "${DEEPSPEED_CONFIG}"
    --output_dir "${OUTPUT_DIR}"
    --model_name_or_path "${MODEL_PATH}"
    --dataset_name "${DATA_CONFIG}"
    --freeze_vision_modules true
    --use_audio_in_video false
    --per_device_train_batch_size 1
    --gradient_accumulation_steps 2
    --logging_steps 2
    --learning_rate 2e-5
    --bf16 true
    --attn_implementation flash_attention_2
    --torch_dtype bfloat16
    --data_seed 42
    --report_to "${REPORT_TO}"
    --gradient_checkpointing true
    --num_train_epochs 2
    --run_name "${RUN_NAME}"
    --save_steps 1000
    --save_strategy steps
    --log_level info
    --save_only_model true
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
    echo "${PROJECT_NAME} SFT command:"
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

    local quoted_args quoted_root quoted_pythonpath quoted_data quoted_output quoted_log
    printf -v quoted_args ' %q' "${TRAIN_ARGS[@]}"
    printf -v quoted_root '%q' "${OPEN_R1_ROOT}"
    printf -v quoted_pythonpath '%q' "${PYTHONPATH_VALUE}"
    printf -v quoted_data '%q' "${SFT_DATA}"
    printf -v quoted_output '%q' "${OUTPUT_DIR}"
    printf -v quoted_log '%q' "${LOG_FILE}"

    local remote_command
    remote_command="set -euo pipefail; ${CLUSTER_ENV_SETUP:-true}; cd ${quoted_root}; mkdir -p ${quoted_output}; export PYTHONPATH=${quoted_pythonpath} SFT_DATA=${quoted_data}; torchrun --nproc_per_node ${GPUS_PER_NODE} --nnodes ${NUM_NODES} --node_rank \${RANK:-0} --master_addr \${MASTER_ADDR:-127.0.0.1} --master_port \${MASTER_PORT:-16667}${quoted_args} >> ${quoted_log} 2>&1"

    echo "${PROJECT_NAME} cluster command: ${remote_command}"
    [[ "${DRY_RUN}" == "1" ]] && return 0
    sco acp jobs create \
        --workspace-name "${WORKSPACE}" \
        -p "${PARTITION}" \
        --container-image-url "${CONTAINER_IMAGE}" \
        --storage-mount "${STORAGE_MOUNT}" \
        --training-framework pytorch \
        --worker-spec "${WORKER_SPEC}" \
        --worker-nodes "${NUM_NODES}" \
        --job-name "${JOB_NAME:-${PROJECT_NAME}-sft}" \
        --command "${remote_command}"
}

case "${RUN_MODE}" in
    local) run_local ;;
    cluster) submit_cluster ;;
    *) echo "RUN_MODE must be 'local' or 'cluster'" >&2; exit 2 ;;
esac
