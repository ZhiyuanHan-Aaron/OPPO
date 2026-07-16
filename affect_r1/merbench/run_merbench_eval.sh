#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

: "${DATASET_ROOT:?Set DATASET_ROOT to the MERBench dataset root.}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/merbench}"
RUN_NAME="${RUN_NAME:-merbench_baseline}"
CKPT_NAME="${CKPT_NAME:-checkpoint-final}"
DATASETS="${DATASETS:-OVMERDPlus,MER2023,MER2024,MELD,IEMOCAPFour,CMUMOSI,CMUMOSEI,SIMS,SIMSV2}"
ANSWER_SELECTION="${ANSWER_SELECTION:-full}"
LLM_NAME="${LLM_NAME:-Qwen25}"
SKIP_LLM="${SKIP_LLM:-0}"
USE_ANSWER_OPENSET="${USE_ANSWER_OPENSET:-1}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON="${PYTHON:-python3}"

export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src/open-r1-multimodal/src${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

case "${ANSWER_SELECTION}" in
    full|last) ;;
    *) echo "ANSWER_SELECTION must be full or last" >&2; exit 2 ;;
esac

IFS=',' read -r -a DATASET_LIST <<< "${DATASETS// /,}"
for dataset in "${DATASET_LIST[@]}"; do
    [[ -z "${dataset}" ]] && continue
    dataset_lower="${dataset,,}"
    result_dir="${OUTPUT_ROOT}/results-${dataset_lower}/${RUN_NAME}"
    source_jsonl="${result_dir}/${CKPT_NAME}.jsonl"
    eval_jsonl="${source_jsonl}"

    if [[ "${ANSWER_SELECTION}" == "last" ]]; then
        eval_jsonl="${result_dir}/${CKPT_NAME}-last-answer.jsonl"
        prepare_args=(
            -m affect_r1.merbench.prepare_last_answer_jsonl
            "${source_jsonl}"
            --output-file "${eval_jsonl}"
        )
        printf '%q ' "${PYTHON}" "${prepare_args[@]}"
        printf '\n'
        if [[ "${DRY_RUN}" != "1" ]]; then
            "${PYTHON}" "${prepare_args[@]}"
        fi
    fi

    eval_args=(
        -m affect_r1.merbench.evaluation
        --jsonl-path "${eval_jsonl}"
        --dataset "${dataset}"
        --dataset-root "${DATASET_ROOT}"
        --llm-name "${LLM_NAME}"
        --log-file "${result_dir}/${CKPT_NAME}_${ANSWER_SELECTION}_eval.txt"
    )
    [[ "${SKIP_LLM}" == "1" ]] && eval_args+=(--skip-llm)
    if [[ "${USE_ANSWER_OPENSET}" == "1" ]]; then
        eval_args+=(--use-answer-openset)
    else
        eval_args+=(--no-use-answer-openset)
    fi

    printf '%q ' "${PYTHON}" "${eval_args[@]}"
    printf '\n'
    if [[ "${DRY_RUN}" != "1" ]]; then
        mkdir -p "${result_dir}"
        "${PYTHON}" "${eval_args[@]}"
    fi
done
