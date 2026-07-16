#!/usr/bin/env bash
set -euo pipefail

# The only MERBench inference entry point. RUN_MODE=local runs inference
# directly; RUN_MODE=cluster submits the same command through `sco acp`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${MODEL_PATH:?Set MODEL_PATH to a Qwen2.5-Omni checkpoint.}"
: "${DATASET_ROOT:?Set DATASET_ROOT to the MERBench dataset root.}"

RUN_MODE="${RUN_MODE:-local}"
DRY_RUN="${DRY_RUN:-0}"
PROCESSOR_PATH="${PROCESSOR_PATH:-${MODEL_PATH}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/merbench}"
RUN_NAME="${RUN_NAME:-merbench_baseline}"
CKPT_NAME="${CKPT_NAME:-checkpoint-final}"
DATASETS="${DATASETS:-OVMERDPlus,MER2023,MER2024,MELD,IEMOCAPFour,CMUMOSI,CMUMOSEI,SIMS,SIMSV2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TEMPERATURE="${TEMPERATURE:-0.9}"
TOP_P="${TOP_P:-0.9}"
DO_SAMPLE="${DO_SAMPLE:-1}"
USE_AUDIO_IN_VIDEO="${USE_AUDIO_IN_VIDEO:-1}"
USE_FACE_VIDEO="${USE_FACE_VIDEO:-0}"
PYTHON="${PYTHON:-python3}"

PYTHONPATH_VALUE="${PROJECT_ROOT}:${PROJECT_ROOT}/src/open-r1-multimodal/src"
export PYTHONPATH="${PYTHONPATH_VALUE}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

INFER_ARGS=(
    -m affect_r1.merbench.run_inference
    --model-path "${MODEL_PATH}"
    --processor-path "${PROCESSOR_PATH}"
    --dataset-root "${DATASET_ROOT}"
    --output-root "${OUTPUT_ROOT}"
    --run-name "${RUN_NAME}"
    --checkpoint-name "${CKPT_NAME}"
    --datasets "${DATASETS}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --temperature "${TEMPERATURE}"
    --top-p "${TOP_P}"
)
[[ "${DO_SAMPLE}" == "1" ]] && INFER_ARGS+=(--do-sample)
[[ "${USE_AUDIO_IN_VIDEO}" == "1" ]] && INFER_ARGS+=(--use-audio-in-video)
[[ "${USE_FACE_VIDEO}" == "1" ]] && INFER_ARGS+=(--use-face-video)

print_command() {
    printf '%q ' "$@"
    printf '\n'
}

run_local() {
    print_command "${PYTHON}" "${INFER_ARGS[@]}"
    [[ "${DRY_RUN}" == "1" ]] && return 0
    mkdir -p "${OUTPUT_ROOT}"
    cd "${PROJECT_ROOT}"
    exec "${PYTHON}" "${INFER_ARGS[@]}"
}

submit_cluster() {
    : "${WORKSPACE:?Set WORKSPACE for cluster submission.}"
    : "${PARTITION:?Set PARTITION for cluster submission.}"
    : "${CONTAINER_IMAGE:?Set CONTAINER_IMAGE for cluster submission.}"
    : "${STORAGE_MOUNT:?Set STORAGE_MOUNT for cluster submission.}"
    : "${WORKER_SPEC:?Set WORKER_SPEC for cluster submission.}"

    local log_dir="${LOG_DIR:-${PROJECT_ROOT}/outputs/logs}"
    local log_file="${log_dir}/merbench_infer_$(date +%Y%m%d_%H%M%S).log"
    local quoted_args quoted_root quoted_pythonpath quoted_output quoted_log quoted_cuda quoted_python
    printf -v quoted_args ' %q' "${INFER_ARGS[@]}"
    printf -v quoted_root '%q' "${PROJECT_ROOT}"
    printf -v quoted_pythonpath '%q' "${PYTHONPATH_VALUE}"
    printf -v quoted_output '%q' "${OUTPUT_ROOT}"
    printf -v quoted_log '%q' "${log_file}"
    printf -v quoted_cuda '%q' "${CUDA_VISIBLE_DEVICES}"
    printf -v quoted_python '%q' "${REMOTE_PYTHON:-python3}"

    local remote_command
    remote_command="set -euo pipefail; ${CLUSTER_ENV_SETUP:-true}; cd ${quoted_root}; mkdir -p ${quoted_output} $(printf '%q' "${log_dir}"); export PYTHONPATH=${quoted_pythonpath} CUDA_VISIBLE_DEVICES=${quoted_cuda}; ${quoted_python}${quoted_args} >> ${quoted_log} 2>&1"

    echo "MERBench cluster command: ${remote_command}"
    [[ "${DRY_RUN}" == "1" ]] && return 0
    sco acp jobs create \
        --workspace-name "${WORKSPACE}" \
        -p "${PARTITION}" \
        --container-image-url "${CONTAINER_IMAGE}" \
        --storage-mount "${STORAGE_MOUNT}" \
        --training-framework pytorch \
        --worker-spec "${WORKER_SPEC}" \
        --worker-nodes "${NUM_NODES:-1}" \
        --job-name "${JOB_NAME:-merbench-infer}" \
        --command "${remote_command}"
}

case "${RUN_MODE}" in
    local) run_local ;;
    cluster) submit_cluster ;;
    *) echo "RUN_MODE must be 'local' or 'cluster'" >&2; exit 2 ;;
esac
