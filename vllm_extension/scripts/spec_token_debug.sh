#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
  cat <<'EOF'
Usage:
  spec_token_debug.sh \
    --model-dir MODEL \
    [--eagle-dir DRAFTER] \
    [options] \
    [-- extra spec_decode.py args]

This script wraps examples/offline_inference/spec_decode.py and turns on:
  - --print-spec-tokens
  - per-step draft/sampled debug logging

Common options:
  --model-dir PATH_OR_HF_NAME         Required
  --eagle-dir PATH_OR_HF_NAME         Required for --method eagle/eagle3
  --draft-model PATH_OR_HF_NAME       Required for --method draft_model
  --method eagle|eagle3|draft_model   Default: eagle
  --num-spec-tokens N                 Default: 2
  --tp N                              Default: 1
  --output-len N                      Default: 64
  --temp FLOAT                        Default: 0
  --max-model-len N                   Default: 16384
  --max-batches N                     Default: 20
  --max-reqs N                        Default: 4
  --gpu-memory-utilization FLOAT      Default: 0.9
  --enable-chunked-prefill
  --disable-padded-drafter-batch
  --parallel-drafting
  --print-output
  --profile                           Sets LOLCATS_PROFILE=1

Anything after `--` is forwarded to spec_decode.py.

Example:
  bash scripts/spec_token_debug.sh \
    --model-dir /path/to/Qwen2 \
    --eagle-dir /path/to/lolcats_ckpt \
    --num-spec-tokens 2 \
    --output-len 32 \
    --profile \
    -- --dataset-name hf --dataset-path philschmid/mt-bench --num-prompts 1
EOF
}

MODEL_DIR=""
EAGLE_DIR=""
DRAFT_MODEL=""
METHOD="eagle"
NUM_SPEC_TOKENS=2
TP=1
OUTPUT_LEN=64
TEMP="0"
MAX_MODEL_LEN=16384
MAX_BATCHES=20
MAX_REQS=4
GPU_MEMORY_UTILIZATION="0.9"
ENABLE_CHUNKED_PREFILL=0
DISABLE_PADDED_DRAFTER_BATCH=0
PARALLEL_DRAFTING=0
PRINT_OUTPUT=0
PROFILE=0

EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-dir)
      MODEL_DIR="$2"
      shift 2
      ;;
    --eagle-dir)
      EAGLE_DIR="$2"
      shift 2
      ;;
    --draft-model)
      DRAFT_MODEL="$2"
      shift 2
      ;;
    --method)
      METHOD="$2"
      shift 2
      ;;
    --num-spec-tokens)
      NUM_SPEC_TOKENS="$2"
      shift 2
      ;;
    --tp)
      TP="$2"
      shift 2
      ;;
    --output-len)
      OUTPUT_LEN="$2"
      shift 2
      ;;
    --temp)
      TEMP="$2"
      shift 2
      ;;
    --max-model-len)
      MAX_MODEL_LEN="$2"
      shift 2
      ;;
    --max-batches)
      MAX_BATCHES="$2"
      shift 2
      ;;
    --max-reqs)
      MAX_REQS="$2"
      shift 2
      ;;
    --gpu-memory-utilization)
      GPU_MEMORY_UTILIZATION="$2"
      shift 2
      ;;
    --enable-chunked-prefill)
      ENABLE_CHUNKED_PREFILL=1
      shift
      ;;
    --disable-padded-drafter-batch)
      DISABLE_PADDED_DRAFTER_BATCH=1
      shift
      ;;
    --parallel-drafting)
      PARALLEL_DRAFTING=1
      shift
      ;;
    --print-output)
      PRINT_OUTPUT=1
      shift
      ;;
    --profile)
      PROFILE=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL_DIR}" ]]; then
  echo "--model-dir is required." >&2
  usage
  exit 1
fi

if [[ "${METHOD}" == "eagle" || "${METHOD}" == "eagle3" ]]; then
  if [[ -z "${EAGLE_DIR}" ]]; then
    echo "--eagle-dir is required for --method ${METHOD}." >&2
    exit 1
  fi
fi

if [[ "${METHOD}" == "draft_model" && -z "${DRAFT_MODEL}" ]]; then
  echo "--draft-model is required for --method draft_model." >&2
  exit 1
fi

SPEC_CMD=(
  "${PYTHON_BIN}"
  "${REPO_ROOT}/examples/offline_inference/spec_decode.py"
  --model-dir "${MODEL_DIR}"
  --method "${METHOD}"
  --num-spec-tokens "${NUM_SPEC_TOKENS}"
  --tp "${TP}"
  --output-len "${OUTPUT_LEN}"
  --temp "${TEMP}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --print-spec-tokens
  --spec-debug-max-batches "${MAX_BATCHES}"
  --spec-debug-max-reqs "${MAX_REQS}"
)

if [[ -n "${EAGLE_DIR}" ]]; then
  SPEC_CMD+=(--eagle-dir "${EAGLE_DIR}")
fi
if [[ -n "${DRAFT_MODEL}" ]]; then
  SPEC_CMD+=(--draft-model "${DRAFT_MODEL}")
fi
if [[ "${ENABLE_CHUNKED_PREFILL}" -eq 1 ]]; then
  SPEC_CMD+=(--enable-chunked-prefill)
fi
if [[ "${DISABLE_PADDED_DRAFTER_BATCH}" -eq 1 ]]; then
  SPEC_CMD+=(--disable-padded-drafter-batch)
fi
if [[ "${PARALLEL_DRAFTING}" -eq 1 ]]; then
  SPEC_CMD+=(--parallel-drafting)
fi
if [[ "${PRINT_OUTPUT}" -eq 1 ]]; then
  SPEC_CMD+=(--print-output)
fi
if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
  SPEC_CMD+=("${EXTRA_ARGS[@]}")
fi

echo "==> Running speculative token debug"
printf ' %q' "${SPEC_CMD[@]}"
printf '\n'

if [[ "${PROFILE}" -eq 1 ]]; then
  LOLCATS_PROFILE=1 "${SPEC_CMD[@]}"
else
  "${SPEC_CMD[@]}"
fi
