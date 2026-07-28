#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

MODE="${1:?Usage: $0 MODE MODEL_NAME [DATASETS]}"
MODEL_NAME="${2:?Usage: $0 MODE MODEL_NAME [DATASETS]}"
DATASETS="${3:-all}"
DATASET_ROOT="${DATA_ROOT:-data/SPaTS/spot}"
INFER_ROOT="${INFER_ROOT:-output/inference}"
EVAL_ROOT="${EVAL_ROOT:-output/eval/spot}"

INPUT_MODE="$MODE"
[[ "$MODE" == patch ]] && INPUT_MODE=point

ARGS=(
  --dataset_root "$DATASET_ROOT"
  --output_root "${EVAL_ROOT}/${MODE}"
  --datasets "$DATASETS"
  --eval_path "${INFER_ROOT}/${INPUT_MODE}/${MODEL_NAME}-${DATASETS}/results_${DATASETS}.json"
  --exp_name "${MODEL_NAME}-${DATASETS}"
  --task all
  --with_lexicon
  --lexicon_type 2
  --mode "$MODE"
)

case "$MODE" in
  bbox)
    ARGS+=(--coords_format relative --bbox_type cxcywh --match_dist_thres 0.4 --iou_thres 0.5)
    ;;
  bezier)
    ARGS+=(--coords_format relative --match_dist_thres 0.4 --iou_thres 0.1)
    ;;
  point)
    ARGS+=(--coords_format relative --match_method center --match_dist_thres 0.4)
    ;;
  patch)
    ARGS+=(--match_dist_thres 0.5)
    ;;
  *)
    echo "unknown mode: $MODE (expected bbox|bezier|point|patch)" >&2
    exit 1
    ;;
esac

python eval/eval_spot.py "${ARGS[@]}"
