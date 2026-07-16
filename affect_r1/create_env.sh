#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_PATH="${ENV_PATH:-${PROJECT_ROOT}/.conda-env}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

conda create --prefix "${ENV_PATH}" "python=${PYTHON_VERSION}" -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_PATH}"
python -m pip install --upgrade pip
python -m pip install -r "${PROJECT_ROOT}/requirements.txt"

python -c "import torch, transformers, trl; print('torch', torch.__version__, 'transformers', transformers.__version__, 'trl', trl.__version__)"
echo "Environment ready. Activate it with: conda activate ${ENV_PATH}"
