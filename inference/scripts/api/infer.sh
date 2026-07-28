#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="data/SPaTS/spot"
DATASETS="all"
MODEL_NAME="doubao-seed-2-0-pro-260215"

: "${API_KEY:?Set API_KEY in the environment before running this script}"

python3 inference/scripts/api/infer.py \
    --model_name "$MODEL_NAME" \
    --data_root "$DATA_ROOT" \
    --datasets "$DATASETS" \
    --output "output/inference/bbox/$MODEL_NAME-$DATASETS/results_${DATASETS}" \
    --api_url "https://ark.cn-beijing.volces.com/api/v3/chat/completions" \
    --prompt_path "inference/prompts/text_spotting/bbox/text_spotting_bbox.txt" \
    --max_side 1024 \
    --workers 8 \
    --api_key "$API_KEY"