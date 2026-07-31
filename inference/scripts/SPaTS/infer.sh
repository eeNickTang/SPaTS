#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

MODEL_PATH="${1:?Usage: $0 MODEL_PATH [DATASETS] [MODEL_NAME]}"
DATASETS="${2:-all}"
MODEL_NAME="${3:-$(basename "$MODEL_PATH")}"
DATA_ROOT="${DATA_ROOT:-data/SPaTS/spot}"
OUTPUT_DIR="${OUTPUT_DIR:-output/inference}"
EXTRA_ARGS=()
if [[ -n "${MAX_SAMPLES:-}" ]]; then
  EXTRA_ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

# Eval scripts look for: ${OUTPUT_DIR}/{bbox,point,bezier}/${MODEL_NAME}-${DATASETS}/results_*.json
EXP_NAME="${MODEL_NAME}-${DATASETS}"

python -m torch.distributed.run --nproc_per_node="${NPROC:-1}" \
  inference/scripts/SPaTS/infer.py \
  --data_root "${DATA_ROOT}" \
  --datasets "${DATASETS}" \
  --model_path "${MODEL_PATH}" \
  --model_name "${EXP_NAME}" \
  --output "${OUTPUT_DIR}" \
  --batch_size "${BATCH_SIZE:-4}" \
  "${EXTRA_ARGS[@]}"
