# Architecture

## 1. System Goal

This project studies whether two inference optimizations can be composed:

- LoLCATs reduces the cost of attention inside the target model.
- EAGLE reduces serial decoding steps by proposing several future tokens before target verification.

The combined system keeps the target model authoritative. Draft tokens never bypass target verification.

## 2. End-to-End Data Flow

```text
Training text
   |
   v
Target tokenizer
   |
   v
LoLCATs target forward pass
   |
   +--> input token IDs
   +--> next-token targets
   +--> selected hidden states
   +--> attention masks
            |
            v
      sharded .pt dataset
            |
            v
      EAGLE drafter training
            |
            v
      vLLM-compatible checkpoint
            |
            v
Runtime request
   |
   v
LoLCATs target hidden state
   |
   v
EAGLE draft proposal
   |
   v
Target batched verification
   |
   +--> accept verified prefix
   +--> reject from first mismatch
   |
   v
Continue autoregressive decoding
```

## 3. Training Components

### 3.1 Target-side supervision export

`export_lolcats_eagle_dataset.py` runs the target model on raw text and stores the supervision required by the drafter.

Each shard contains:

- `input_ids`;
- shifted next-token targets;
- one or more target hidden-state tensors;
- attention masks;
- sequence metadata.

The exporter supports local JSONL and Hugging Face datasets, configurable sequence length, batching, hidden-state layer selection, and dataset sharding.

### 3.2 Drafter

`train_lolcats_eagle.py` builds a small model that consumes target hidden representations and predicts future tokens.

The training path supports:

- configurable LoLCATs attention parameters;
- last-N-layer fine-tuning;
- optional embedding and LM-head training;
- gradient accumulation;
- gradient checkpointing;
- FP16, BF16, or FP32 training;
- checkpoint export for inference.

## 4. Runtime Components

### 4.1 Model registration

`lolcats_eagle.py` and the associated transformer config register the new architecture with vLLM.

The tracked vLLM changes add:

- configuration recognition;
- architecture registration;
- model loading;
- speculative configuration plumbing.

### 4.2 Draft proposal

During decoding, the drafter receives the current token and target-side hidden representation, then proposes a fixed number of future tokens.

The implementation explicitly validates:

- token dtype;
- token range;
- vocabulary compatibility;
- batch and sequence dimensions;
- proposal lengths.

### 4.3 Verification and rejection

The target model verifies the proposed sequence. The rejection sampler accepts the longest valid prefix and rejects tokens after the first mismatch.

Debug instrumentation was added around:

- draft token generation;
- target input assembly;
- rejection-sampler inputs and outputs;
- accepted-token counts;
- invalid placeholder propagation.

## 5. Why Composition Is Non-Trivial

A faster target does not guarantee a faster speculative system.

The combined result depends on:

```text
net gain =
  serial target steps avoided
  - drafter overhead
  - verification overhead
  - integration overhead
  - rejected-draft waste
```

LoLCATs may also alter target hidden representations. If these representations are harder for the drafter to model, acceptance rate can fall and erase the target-side speedup.

## 6. Repository Mapping

| Directory | Purpose |
|---|---|
| `vllm_extension/` | Newly added vLLM files |
| `lolcats_extension/` | Newly added LoLCATs router and analysis files |
| `source_snapshot/lolcats/` | Selected modified LoLCATs source files for direct review |
| `source_snapshot/vllm/` | Selected modified vLLM source files for direct review |
| `patches/` | Complete tracked-file diffs against pinned upstream commits |
| `docs/` | Design, implementation, debugging, and evaluation notes |

## 7. Trust Boundary

The target model remains authoritative. The drafter affects performance, not semantic correctness, provided that:

- all proposed tokens are verified;
- the rejection sampler is correct;
- invalid token IDs are rejected before embedding lookup;
- cache state is updated only for accepted tokens.

