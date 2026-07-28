#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

CONFIG="${1:-configs/sft/sft_2b.yaml}"

python -m torch.distributed.run \
  --nproc_per_node="${NPROC:-8}" \
  --nnodes="1" \
  --node_rank="0" \
  --master_addr="127.0.0.1" \
  --master_port="${MASTER_PORT:-12349}" \
  src/SPaTS/spats_sft_train.py "${CONFIG}"
