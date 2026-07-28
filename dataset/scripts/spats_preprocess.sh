#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python3 dataset/spats_preprocess.py \
  --data_root "${1:-data/origin}" \
  --out_root "${2:-data/SPaTS}" \
  --num_workers "${NUM_WORKERS:-8}"
