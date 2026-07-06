# LoLCATs × EAGLE Integration for vLLM

Research code and integration notes for combining **LoLCATs linear attention** with **EAGLE speculative decoding** in vLLM.

> Status: experimental integration. The training/export/debug pipeline is implemented, but this repository does **not** claim a verified end-to-end speedup yet.

## Why Combine Them?

LoLCATs and EAGLE accelerate different parts of autoregressive inference:

- **LoLCATs** changes attention inside the target model, aiming to reduce the cost of each forward/verification pass.
- **EAGLE** trains a lightweight drafter from target hidden states, proposes multiple future tokens, and lets the target model verify them in parallel. It aims to reduce the number of serial decoding steps.

They are therefore not direct replacements. The research question is whether their gains can compose:

```text
prompt
  -> LoLCATs target/verifier hidden states
  -> EAGLE drafter proposes K future tokens
  -> LoLCATs target verifies the draft in one pass
  -> accept the correct prefix
  -> continue decoding
```

Potential outcomes include:

1. both methods compose and improve throughput;
2. a faster target reduces the relative value of speculative decoding;
3. LoLCATs changes hidden-state quality and lowers EAGLE acceptance;
4. memory or integration overhead offsets theoretical gains.

The project is designed to measure these trade-offs rather than assume the answer.

## Implemented Work

### Dataset export

`export_lolcats_eagle_dataset.py`:

- reads text from JSONL or a Hugging Face dataset;
- runs the target/verifier model;
- exports `input_ids`, next-token labels, hidden states and attention masks;
- writes sharded `.pt` files for drafter training;
- supports multiple hidden-state layer selections and distributed data shards.

### Drafter training

`train_lolcats_eagle.py`:

- trains an EAGLE-style drafter from exported target hidden states;
- supports configurable LoLCATs attention settings;
- supports last-N-layer training, embedding/LM-head training and gradient checkpointing;
- saves a checkpoint that can be converted for vLLM inference.

### vLLM integration

The extension includes:

- a custom `lolcats_eagle` model/config;
- model registry and speculative configuration patches;
- hidden-state extraction and draft proposal integration;
- rejection-sampler and GPU-runner debugging hooks;
- checkpoint conversion and token-level debug scripts.

### Reliability/debugging

The implementation adds checks for:

- logit/label sequence-length mismatch;
- invalid or placeholder token IDs;
- token IDs outside the target vocabulary;
- proposal and target input shape inconsistencies;
- CUDA device-side assertions caused by invalid embedding indices.

## Current Pilot Result

The latest LoLCATs-side pilot run uses a Mistral-7B base model with LoLCATs linear/window attention, attention distillation, LoRA finetuning, and a runtime hybrid/window configuration.

On a small SCROLLS/ROUGE sanity check, the run produced:

| Metric | Value |
|---|---:|
| `scrolls_score` / ROUGE geometric mean | 37.6414 |
| ROUGE-1 | 49.2643 |
| ROUGE-2 | 28.2364 |
| ROUGE-L | 38.3405 |
| ROUGE-Lsum | 47.4058 |
| Number of predicted examples | 11 |

This result shows that the current LoLCATs target/verifier path can complete distillation, LoRA finetuning, generation, and task-level scoring without obvious quality collapse on the pilot sample.

It should not be read as a final performance claim. The sample size is small, and the vLLM/EAGLE composition still requires larger evaluation, acceptance-rate analysis, and latency measurements before any end-to-end speedup claim.

The vLLM/EAGLE side of the repository tracks the complementary integration work: hidden-state dataset export, EAGLE-style drafter training, custom model registration, speculative-token debugging, and invalid-token/CUDA assertion diagnostics.

## Repository Design

This repository intentionally does not copy the entire LoLCATs or vLLM codebases.

```text
.
├── patches/
│   ├── lolcats.patch        # modifications to tracked LoLCATs files
│   └── vllm.patch           # modifications to tracked vLLM files
├── lolcats_extension/
│   ├── scripts/
│   └── src/router/          # new LoLCATs-side router/controller modules
├── vllm_extension/
│   ├── examples/offline_inference/
│   ├── scripts/
│   ├── train.sh
│   └── vllm/...             # newly added model/config files
├── source_snapshot/
│   ├── lolcats/              # selected modified LoLCATs files
│   └── vllm/                 # selected modified vLLM files
├── docs/
│   ├── ARCHITECTURE.md
│   ├── IMPLEMENTATION.md
│   ├── DEBUGGING.md
│   └── EXPERIMENT_PLAN.md
├── tests/
├── LICENSE-LoLCATs
└── LICENSE-vLLM
```

Model checkpoints, Hugging Face caches, W&B runs, profiles and local datasets are excluded.

The patch files remain the authoritative complete diffs against the pinned upstream commits. The source snapshots expose the most important modified files directly on GitHub so that the implementation can be reviewed without reconstructing a patch.

## Technical Documentation

- [Architecture](docs/ARCHITECTURE.md): target/drafter data flow and runtime trust boundary.
- [Implementation Notes](docs/IMPLEMENTATION.md): LoLCATs-side and vLLM-side changes.
- [Debugging Record](docs/DEBUGGING.md): shape mismatch, invalid token, CUDA assertion, and acceptance diagnostics.
- [Experiment Plan](docs/EXPERIMENT_PLAN.md): controlled baselines, metrics, ablations, and claim criteria.

## Upstream Versions

The local implementation was developed against:

- LoLCATs upstream: `HazyResearch/lolcats`
  - commit `375df84f58417a57b78c875fa3f8fa76e84ab12e`
- vLLM upstream: `vllm-project/vllm`
  - commit `298e5108482e52fed40de315011c30e08342c979`

Both upstream projects use Apache-2.0. Their license files are preserved in this repository.

## Applying the Integration

Clone the exact upstream revisions:

```bash
git clone https://github.com/HazyResearch/lolcats.git
git -C lolcats checkout 375df84f58417a57b78c875fa3f8fa76e84ab12e

git clone https://github.com/vllm-project/vllm.git
git -C vllm checkout 298e5108482e52fed40de315011c30e08342c979
```

Apply tracked-file patches:

```bash
git -C lolcats apply /path/to/this-repo/patches/lolcats.patch
git -C vllm apply /path/to/this-repo/patches/vllm.patch
```

Copy newly added files while preserving relative paths:

```bash
cp -r lolcats_extension/* lolcats/
cp -r vllm_extension/* vllm/
```

Review the resulting diff before installing. vLLM evolves quickly, so newer revisions may require manual conflict resolution.

## Training Data Flow

```text
raw text
  -> tokenizer
  -> target/verifier forward pass
  -> target hidden states + next-token IDs
  -> sharded training dataset
  -> EAGLE-style drafter training
  -> converted vLLM checkpoint
  -> speculative decoding evaluation
```

The raw JSONL format accepts either:

```json
{"text": "example text"}
```

or:

```json
{"prompt": "example prompt"}
```

## Example Training

After installing the patched vLLM environment:

```bash
cd vllm

bash scripts/train_lolcats_eagle.sh \
  --base-model /path/to/base-model \
  --input-jsonl /path/to/train.jsonl \
  --dataset-dir /path/to/exported-shards \
  --output-dir /path/to/eagle-checkpoint \
  --export-max-length 2048 \
  --window-size 64 \
  --gradient-checkpointing \
  --force-export
```

Using a Hugging Face dataset:

```bash
bash scripts/train_lolcats_eagle.sh \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --hf-name tatsu-lab/alpaca \
  --dataset-dir /path/to/exported-shards \
  --output-dir /path/to/eagle-checkpoint
```

Token-level speculative debugging:

```bash
bash scripts/spec_token_debug.sh \
  --model-dir /path/to/target-model \
  --eagle-dir /path/to/eagle-checkpoint \
  --num-spec-tokens 2 \
  --output-len 32
```

## Evaluation Plan

A valid comparison should include:

| Configuration | Purpose |
|---|---|
| Standard target decoding | baseline |
| LoLCATs target only | attention-side gain |
| Standard target + EAGLE | speculative gain |
| LoLCATs target + EAGLE | compositional gain |

The current reported SCROLLS/ROUGE numbers are a LoLCATs-target pilot sanity check, not the final four-way latency comparison above.

Report at least:

- output quality / exact output agreement;
- acceptance length and acceptance rate;
- tokens per second;
- time to first token (TTFT);
- inter-token latency (ITL);
- peak GPU memory;
- prompt length and output length;
- warm/cold run distinction.

## Current Limitations

- No stable speedup claim has been established.
- The code was developed on a remote GPU environment and requires CUDA.
- There is not yet a dedicated automated test suite.
- LoLCATs hidden states may not match the assumptions of a standard EAGLE drafter.
- Results may depend strongly on model size, prompt length, draft length and kernel maturity.
- Upstream API changes can break the patches.

## Repository Checks

The lightweight repository tests verify required files and ensure that model weights or other large training artifacts are not committed:

```bash
python -m unittest discover -s tests -v
```

## What This Repository Demonstrates

The main contribution at this stage is a complete experimental path:

1. formulating LoLCATs and EAGLE as composable, not substitutable, mechanisms;
2. exporting verifier-side supervision;
3. training an EAGLE-style drafter;
4. registering and loading the model in vLLM;
5. tracing speculative tokens through proposal, verification and rejection;
6. exposing correctness checks needed to diagnose low-level CUDA failures.

## Attribution and License

This repository contains patches and extension files for:

- [HazyResearch/lolcats](https://github.com/HazyResearch/lolcats)
- [vllm-project/vllm](https://github.com/vllm-project/vllm)

The respective Apache-2.0 licenses are included as `LICENSE-LoLCATs` and `LICENSE-vLLM`. Upstream copyrights and SPDX headers must be retained.
