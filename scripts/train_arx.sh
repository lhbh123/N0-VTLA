#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
phase="${1:-}"
case "$phase" in
    stats|smoke|train) shift ;;
    *) printf 'Usage: bash scripts/train_arx.sh <stats|smoke|train> [options]\n'; exit 2 ;;
esac
export WANDB_MODE="${WANDB_MODE:-offline}"
export N0VTLA_DATA_HOME="${N0VTLA_DATA_HOME:-$PWD/../openpi-arx/model_assets}"
export HF_HOME="${HF_HOME:-$PWD/models/huggingface}"
if [[ -f "$PWD/models/dinov2-base/model.safetensors" ]]; then
    export VTLA_DINOV2_PATH="${VTLA_DINOV2_PATH:-$PWD/models/dinov2-base}"
fi
asset_id="${VTLA_ARX_ASSET_ID:-tweezer_wrist_d405_basic_right_20261207}"
if [[ ! "$asset_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    printf 'VTLA_ARX_ASSET_ID must contain letters, numbers, underscores or hyphens.\n' >&2
    exit 2
fi
export VTLA_ARX_ASSET_ID="$asset_id"
experiment_prefix="${asset_id}_heat"
if [[ "$phase" == stats ]]; then
    exec python -m scripts.compute_norm_stats --config-name vtla_arx_heat "$@"
fi
export VTLA_PRETRAINED_CHECKPOINT="${VTLA_PRETRAINED_CHECKPOINT:-$PWD/checkpoints/n0-vtla-base}"
if [[ "$phase" == smoke ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    export NPROC_PER_NODE="${NPROC_PER_NODE:-1}" EXP_NAME="${EXP_NAME:-${experiment_prefix}_smoke}"
    exec env CONFIG_NAME=vtla_arx_heat bash train.sh --batch-size=1 --num-train-steps=100 \
        --save-interval=50 --log-interval=1 "$@"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-2}" EXP_NAME="${EXP_NAME:-${experiment_prefix}_s42}"
exec env CONFIG_NAME=vtla_arx_heat bash train.sh "$@"
