#!/usr/bin/env bash
# Stage 1 on 2 GPUs. Usage: bash train/run_sft.sh data/mix_v1 [extra args for sft.py]
set -euo pipefail
DATA=${1:?dataset dir}; shift || true
# GeForce cards usually have no NVLink and no peer-to-peer; NCCL can hang unless P2P is disabled.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."
accelerate launch --config_file train/accelerate_2gpu.yaml train/sft.py --data "$DATA" --out out/sft "$@"
