#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python -m accelerate.commands.launch \
  --config_file "${ACCELERATE_CONFIG:-src/SPaTS/local_scripts/zero1.yaml}" \
  --num_processes "${NPROC:-8}" \
  --num_cpu_threads_per_process 8 \
  --main_process_ip localhost \
  --main_process_port "${MASTER_PORT:-12350}" \
  src/SPaTS/spaso_train.py --config "${1:-configs/spaso/spaso_2b.yaml}"
