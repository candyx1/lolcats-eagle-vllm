# LoLCATs × EAGLE for vLLM

**LoLCATs × EAGLE combines hybrid linear attention with speculative decoding.** LoLCATs reduces the work of attending to a long context. EAGLE lets a target model verify several proposed tokens in one forward pass.

Changing how the target attends to context also changes the hidden states its drafter sees. This project trains the drafter on representations from the adapted target and connects it to vLLM’s cache and verification logic. After attention distillation and LoRA fine-tuning, the Mistral-7B target scored **37.64 on 11 SCROLLS examples**.

[Core implementation](vllm_extension/vllm/model_executor/models/lolcats_eagle.py) · [Results](#results) · [Quick start](#quick-start) · [Trace a decoding step](#trace-a-decoding-step)

## Which token should the drafter predict?

Suppose the target reads `The capital of France` and generates `is`. Its latest hidden state still describes the prefix ending in `France`. The drafter can combine that state with the new token `is` to propose `Paris`.

| Prefix represented by the target state | Token supplied to the drafter | Token to predict |
| --- | --- | --- |
| The capital of | France | is |
| The capital of France | is | Paris |
| The capital of France is | Paris | . |

This one-token offset matters during training. The [exporter](vllm_extension/examples/offline_inference/export_lolcats_eagle_dataset.py) pairs the hidden state at position $t$ with the token at $t+1$ and uses the token at $t+2$ as the label. That gives the drafter the same information it receives when it starts a proposal in vLLM.

## How the models work together

1. **Distill attention.** Train LoLCATs layers to match the original Mistral-7B attention outputs. The [hybrid configuration](source_snapshot/lolcats/configs/model/distill_mistral_7b_lk_smd_wtk64_fd64_w01.yaml) applies softmax attention over the latest 64 tokens and summarizes older context with a learned linear attention state.
2. **Fine-tune the target.** Apply [LoRA](source_snapshot/lolcats/configs/experiment/finetune_lora_qkvo_alpaca_clean.yaml) to the query, key, value, and output projections. Run the adapted model over training text and save aligned hidden states, tokens, labels, and masks in PyTorch shards.
3. **Train the drafter.** Fuse each target state with a token embedding and train the model to predict the following token. The trainer writes weights and a `lolcats_eagle` configuration that vLLM can load.
4. **Verify a proposal.** The drafter proposes several tokens using the request’s cached context. The target scores the proposed positions in parallel. Under greedy decoding, vLLM keeps the matching prefix and takes the target’s token at the first disagreement.

## Results

### Generation quality on SCROLLS

The evaluation compares the fine-tuned **Mistral-7B-v0.1** target’s generations with reference answers on 11 SCROLLS examples.

| Model | SCROLLS score | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-Lsum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mistral-7B + LoLCATs + LoRA | **37.64** | **49.26** | **28.24** | **38.34** | **47.41** |

### What changed in the inference stack?

- **Attention across generation steps.** The [Transformers integration](source_snapshot/lolcats/src/model/modeling_llama.py) handles rotary position embeddings, causal masks, and dynamic cache updates as generation moves from the prompt to one token at a time.
- **Per-request caching.** The [vLLM drafter](vllm_extension/vllm/model_executor/models/lolcats_eagle.py) uses the engine’s block table to retrieve the keys and values for each request in a batch.
- **Token-level diagnostics.** The runner checks tensor shapes and token IDs after drafting and again before target execution. These [checks](docs/DEBUGGING.md) pinpoint whether a bad token ID came from the drafter or entered the batch during assembly.

## Quick start

To train a drafter, use a CUDA environment with PyTorch, Transformers, and Safetensors. Set `MODEL` to a local Hugging Face target checkpoint and `DATA` to a JSONL file with one `{"text": "..."}` record per line. Run from the repository root.

```bash
MODEL=/path/to/target
DATA=/path/to/train.jsonl
bash vllm_extension/scripts/train_lolcats_eagle.sh \
  --base-model "$MODEL" --input-jsonl "$DATA" \
  --dataset-dir outputs/shards --output-dir outputs/draft \
  --window-size 64 --gradient-checkpointing --grad-accum-steps 1
```

The first run exports the target states and writes `model.safetensors` and `config.json` to `outputs/draft`. Reuse the shards to compare training settings, or choose a new shard directory when changing the target or dataset.

## Trace a decoding step

The integration ships as patches against pinned upstream revisions, with [source snapshots](source_snapshot/) for browsing the modified files.

<details>
<summary>Prepare the LoLCATs and vLLM source trees</summary>

From this repository’s root, check out the two revisions, apply the patches, and copy the new modules.

```bash
git clone https://github.com/HazyResearch/lolcats.git
git -C lolcats checkout 375df84f58417a57b78c875fa3f8fa76e84ab12e
git -C lolcats apply "$PWD/patches/lolcats.patch"
cp -R lolcats_extension/. lolcats/

git clone https://github.com/vllm-project/vllm.git
git -C vllm checkout 298e5108482e52fed40de315011c30e08342c979
git -C vllm apply "$PWD/patches/vllm.patch"
cp -R vllm_extension/. vllm/
```

</details>

After installing the patched vLLM checkout in your CUDA environment, run a single prompt with two draft tokens per step. The trace shows the proposed and sampled tokens alongside the generated output.

```bash
bash vllm/scripts/spec_token_debug.sh \
  --model-dir "$MODEL" --eagle-dir "$PWD/outputs/draft" \
  --num-spec-tokens 2 --output-len 32 --print-output \
  -- --dataset-name random --num-prompts 1 --random-input-len 64
```

## Core modules

| Module | Role |
| --- | --- |
| [Distillation](source_snapshot/lolcats/src/trainer/distill_attention_xent_mse.py) and [hybrid attention](source_snapshot/lolcats/src/model/linear_attention/linear_window_attention_sw.py) | Train the local window and long-range attention state against the original model |
| [Dataset export](vllm_extension/examples/offline_inference/export_lolcats_eagle_dataset.py) | Align target representations with draft inputs and prediction labels |
| [Drafter training](vllm_extension/examples/offline_inference/train_lolcats_eagle.py) | Fit the fusion layer and selected decoder layers, then export the checkpoint |
| [GPU runner](source_snapshot/vllm/vllm/v1/worker/gpu_model_runner.py) and [rejection sampler](source_snapshot/vllm/vllm/v1/sample/rejection_sampler.py) | Assemble proposals, verify token IDs, and trace accepted prefixes |

[Architecture](docs/ARCHITECTURE.md) · [Implementation notes](docs/IMPLEMENTATION.md) · [Experiment design](docs/EXPERIMENT_PLAN.md)

Built on [LoLCATs](https://github.com/HazyResearch/lolcats) and [vLLM](https://github.com/vllm-project/vllm) under their respective Apache 2.0 licenses ([LoLCATs](LICENSE-LoLCATs), [vLLM](LICENSE-vLLM)).
