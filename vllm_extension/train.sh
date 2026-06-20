#!/usr/bin/env bash
set -euo pipefail

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

BASE_MODEL="${BASE_MODEL:-$HOME/yuzimo/.hf_home/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1}"
DATASET_DIR="${DATASET_DIR:-$HOME/yuzimo/datasets/lolcats_eagle_qwen}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/yuzimo/checkpoints/lolcats_eagle_qwen_train}"

# Set exactly one of these before running:
#   INPUT_JSONL=/path/to/train.jsonl bash train.sh
#   HF_NAME=tatsu-lab/alpaca bash train.sh
INPUT_JSONL="${INPUT_JSONL:-}"
HF_NAME="${HF_NAME:-}"
HF_SUBSET="${HF_SUBSET:-}"
HF_SPLIT="${HF_SPLIT:-train}"
TEXT_FIELD="${TEXT_FIELD:-}"

if [[ -n "${INPUT_JSONL}" && -n "${HF_NAME}" ]]; then
  echo "Set only one of INPUT_JSONL or HF_NAME." >&2
  exit 1
fi

if [[ -z "${INPUT_JSONL}" && -z "${HF_NAME}" ]]; then
  echo "Set INPUT_JSONL or HF_NAME before running train.sh." >&2
  exit 1
fi

DATA_SOURCE_ARGS=()
if [[ -n "${INPUT_JSONL}" ]]; then
  DATA_SOURCE_ARGS+=(--input-jsonl "${INPUT_JSONL}")
else
  DATA_SOURCE_ARGS+=(--hf-name "${HF_NAME}" --hf-split "${HF_SPLIT}")
  if [[ -n "${HF_SUBSET}" ]]; then
    DATA_SOURCE_ARGS+=(--hf-subset "${HF_SUBSET}")
  fi
  if [[ -n "${TEXT_FIELD}" ]]; then
    DATA_SOURCE_ARGS+=(--text-field "${TEXT_FIELD}")
  fi
fi

bash scripts/train_lolcats_eagle.sh \
  --base-model "${BASE_MODEL}" \
  --dataset-dir "${DATASET_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --trust-remote-code \
  --force-export \
  --train-dtype float16 \
  --train-device cuda \
  --per-device-batch-size 1 \
  --grad-accum-steps 16 \
  --num-epochs 1 \
  --lr 2e-4 \
  --weight-decay 0.01 \
  --train-last-n-layers 4 \
  --window-size 64 \
  "${DATA_SOURCE_ARGS[@]}" \
  "$@"
