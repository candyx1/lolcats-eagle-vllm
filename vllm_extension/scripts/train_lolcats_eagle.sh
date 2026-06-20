#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
  cat <<'EOF'
Usage:
  train_lolcats_eagle.sh \
    --base-model BASE_MODEL \
    --dataset-dir DATASET_DIR \
    --output-dir TRAIN_OUTPUT_DIR \
    [--input-jsonl FILE | --hf-name NAME] \
    [options]

This script runs:
  1. examples/offline_inference/export_lolcats_eagle_dataset.py
  2. examples/offline_inference/train_lolcats_eagle.py

Required:
  --base-model PATH_OR_HF_NAME
  --dataset-dir DIR
  --output-dir DIR
  One of:
    --input-jsonl FILE
    --hf-name NAME

Dataset export options:
  --hf-subset NAME
  --hf-split NAME                    Default: train
  --text-field NAME
  --hf-text-format auto|text|alpaca Default: auto
  --max-texts N
  --export-batch-size N             Default: 2
  --export-max-length N             Default: 2048
  --export-layer-ids IDS            Default: -1
  --export-dtype NAME               Default: auto
  --num-shards N                    Default: 1
  --shard-index N                   Default: 0
  --force-export

Training options:
  --max-samples N
  --train-dtype NAME                Default: float16
  --train-device DEVICE             Default: cuda
  --per-device-batch-size N         Default: 1
  --grad-accum-steps N              Default: 16
  --num-epochs N                    Default: 1
  --lr FLOAT                        Default: 2e-4
  --weight-decay FLOAT              Default: 0.01
  --train-last-n-layers N           Default: 4
  --window-size N                   Default: 64
  --train-embeddings
  --train-lm-head
  --save-embed-tokens
  --gradient-checkpointing
  --trust-remote-code

Anything after `--` is forwarded to train_lolcats_eagle.py.

Example:
  bash scripts/train_lolcats_eagle.sh \
    --base-model /path/to/Qwen2 \
    --input-jsonl /path/to/train.jsonl \
    --dataset-dir /tmp/qwen_eagle_dataset \
    --output-dir /tmp/qwen_eagle_ckpt \
    --trust-remote-code \
    --force-export
EOF
}

BASE_MODEL=""
DATASET_DIR=""
OUTPUT_DIR=""
INPUT_JSONL=""
HF_NAME=""
HF_SUBSET=""
HF_SPLIT="train"
TEXT_FIELD=""
HF_TEXT_FORMAT="auto"
MAX_TEXTS=""
EXPORT_BATCH_SIZE=2
EXPORT_MAX_LENGTH=2048
EXPORT_LAYER_IDS="-1"
EXPORT_DTYPE="auto"
NUM_SHARDS=1
SHARD_INDEX=0
FORCE_EXPORT=0

MAX_SAMPLES=""
TRAIN_DTYPE="float16"
TRAIN_DEVICE="cuda"
PER_DEVICE_BATCH_SIZE=1
GRAD_ACCUM_STEPS=16
NUM_EPOCHS=1
LR="2e-4"
WEIGHT_DECAY="0.01"
TRAIN_LAST_N_LAYERS=4
WINDOW_SIZE=64
TRAIN_EMBEDDINGS=0
TRAIN_LM_HEAD=0
SAVE_EMBED_TOKENS=0
GRADIENT_CHECKPOINTING=0
TRUST_REMOTE_CODE=0

TRAIN_EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-model)
      BASE_MODEL="$2"
      shift 2
      ;;
    --dataset-dir)
      DATASET_DIR="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --input-jsonl)
      INPUT_JSONL="$2"
      shift 2
      ;;
    --hf-name)
      HF_NAME="$2"
      shift 2
      ;;
    --hf-subset)
      HF_SUBSET="$2"
      shift 2
      ;;
    --hf-split)
      HF_SPLIT="$2"
      shift 2
      ;;
    --text-field)
      TEXT_FIELD="$2"
      shift 2
      ;;
    --hf-text-format)
      HF_TEXT_FORMAT="$2"
      shift 2
      ;;
    --max-texts)
      MAX_TEXTS="$2"
      shift 2
      ;;
    --export-batch-size)
      EXPORT_BATCH_SIZE="$2"
      shift 2
      ;;
    --export-max-length)
      EXPORT_MAX_LENGTH="$2"
      shift 2
      ;;
    --export-layer-ids)
      EXPORT_LAYER_IDS="$2"
      shift 2
      ;;
    --export-dtype)
      EXPORT_DTYPE="$2"
      shift 2
      ;;
    --num-shards)
      NUM_SHARDS="$2"
      shift 2
      ;;
    --shard-index)
      SHARD_INDEX="$2"
      shift 2
      ;;
    --force-export)
      FORCE_EXPORT=1
      shift
      ;;
    --max-samples)
      MAX_SAMPLES="$2"
      shift 2
      ;;
    --train-dtype)
      TRAIN_DTYPE="$2"
      shift 2
      ;;
    --train-device)
      TRAIN_DEVICE="$2"
      shift 2
      ;;
    --per-device-batch-size)
      PER_DEVICE_BATCH_SIZE="$2"
      shift 2
      ;;
    --grad-accum-steps)
      GRAD_ACCUM_STEPS="$2"
      shift 2
      ;;
    --num-epochs)
      NUM_EPOCHS="$2"
      shift 2
      ;;
    --lr)
      LR="$2"
      shift 2
      ;;
    --weight-decay)
      WEIGHT_DECAY="$2"
      shift 2
      ;;
    --train-last-n-layers)
      TRAIN_LAST_N_LAYERS="$2"
      shift 2
      ;;
    --window-size)
      WINDOW_SIZE="$2"
      shift 2
      ;;
    --train-embeddings)
      TRAIN_EMBEDDINGS=1
      shift
      ;;
    --train-lm-head)
      TRAIN_LM_HEAD=1
      shift
      ;;
    --save-embed-tokens)
      SAVE_EMBED_TOKENS=1
      shift
      ;;
    --gradient-checkpointing)
      GRADIENT_CHECKPOINTING=1
      shift
      ;;
    --trust-remote-code)
      TRUST_REMOTE_CODE=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      TRAIN_EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${BASE_MODEL}" || -z "${DATASET_DIR}" || -z "${OUTPUT_DIR}" ]]; then
  echo "Missing required arguments." >&2
  usage
  exit 1
fi

if [[ -n "${INPUT_JSONL}" && -n "${HF_NAME}" ]]; then
  echo "Use either --input-jsonl or --hf-name, not both." >&2
  exit 1
fi

if [[ -z "${INPUT_JSONL}" && -z "${HF_NAME}" ]]; then
  echo "One of --input-jsonl or --hf-name is required." >&2
  exit 1
fi

mkdir -p "${DATASET_DIR}" "${OUTPUT_DIR}"

EXPORT_CMD=(
  "${PYTHON_BIN}"
  "${REPO_ROOT}/examples/offline_inference/export_lolcats_eagle_dataset.py"
  --model "${BASE_MODEL}"
  --output-dir "${DATASET_DIR}"
  --hf-split "${HF_SPLIT}"
  --hf-text-format "${HF_TEXT_FORMAT}"
  --batch-size "${EXPORT_BATCH_SIZE}"
  --max-length "${EXPORT_MAX_LENGTH}"
  --layer-ids "${EXPORT_LAYER_IDS}"
  --dtype "${EXPORT_DTYPE}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
)

if [[ "${TRUST_REMOTE_CODE}" -eq 1 ]]; then
  EXPORT_CMD+=(--trust-remote-code)
fi
if [[ -n "${INPUT_JSONL}" ]]; then
  EXPORT_CMD+=(--input-jsonl "${INPUT_JSONL}")
fi
if [[ -n "${HF_NAME}" ]]; then
  EXPORT_CMD+=(--hf-name "${HF_NAME}")
fi
if [[ -n "${HF_SUBSET}" ]]; then
  EXPORT_CMD+=(--hf-subset "${HF_SUBSET}")
fi
if [[ -n "${TEXT_FIELD}" ]]; then
  EXPORT_CMD+=(--text-field "${TEXT_FIELD}")
fi
if [[ -n "${MAX_TEXTS}" ]]; then
  EXPORT_CMD+=(--max-texts "${MAX_TEXTS}")
fi

if [[ "${FORCE_EXPORT}" -eq 1 || ! -f "${DATASET_DIR}/export_metadata.json" ]]; then
  echo "==> Exporting lolcats EAGLE dataset"
  printf ' %q' "${EXPORT_CMD[@]}"
  printf '\n'
  "${EXPORT_CMD[@]}"
else
  echo "==> Reusing existing dataset at ${DATASET_DIR}"
fi

TRAIN_CMD=(
  "${PYTHON_BIN}"
  "${REPO_ROOT}/examples/offline_inference/train_lolcats_eagle.py"
  --base-model "${BASE_MODEL}"
  --dataset-dir "${DATASET_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --dtype "${TRAIN_DTYPE}"
  --device "${TRAIN_DEVICE}"
  --per-device-batch-size "${PER_DEVICE_BATCH_SIZE}"
  --grad-accum-steps "${GRAD_ACCUM_STEPS}"
  --num-epochs "${NUM_EPOCHS}"
  --lr "${LR}"
  --weight-decay "${WEIGHT_DECAY}"
  --train-last-n-layers "${TRAIN_LAST_N_LAYERS}"
  --window-size "${WINDOW_SIZE}"
)

if [[ "${TRUST_REMOTE_CODE}" -eq 1 ]]; then
  TRAIN_CMD+=(--trust-remote-code)
fi
if [[ "${TRAIN_EMBEDDINGS}" -eq 1 ]]; then
  TRAIN_CMD+=(--train-embeddings)
fi
if [[ "${TRAIN_LM_HEAD}" -eq 1 ]]; then
  TRAIN_CMD+=(--train-lm-head)
fi
if [[ "${SAVE_EMBED_TOKENS}" -eq 1 ]]; then
  TRAIN_CMD+=(--save-embed-tokens)
fi
if [[ "${GRADIENT_CHECKPOINTING}" -eq 1 ]]; then
  TRAIN_CMD+=(--gradient-checkpointing)
fi
if [[ -n "${MAX_SAMPLES}" ]]; then
  TRAIN_CMD+=(--max-samples "${MAX_SAMPLES}")
fi

if [[ "${#TRAIN_EXTRA_ARGS[@]}" -gt 0 ]]; then
  TRAIN_CMD+=("${TRAIN_EXTRA_ARGS[@]}")
fi

echo "==> Training lolcats EAGLE drafter"
printf ' %q' "${TRAIN_CMD[@]}"
printf '\n'
"${TRAIN_CMD[@]}"
