# Implementation Notes

## 1. LoLCATs-side Changes

The LoLCATs source snapshot exposes the main training and runtime modifications.

### Attention implementation

Key files:

- `src/model/linear_attention/linear_attention.py`
- `src/model/linear_attention/linear_window_attention_sw.py`
- `src/model/linear_attention/linear_window_attention_tk_gen.py`

The implementation experiments with windowed hybrid attention and configurable feature maps. Important parameters include:

- window size;
- feature dimension;
- learned-kernel type;
- kernel tying;
- window-factor initialization and training;
- pre-fusion and final normalization.

### Model integration

Key files:

- `src/model/modeling_llama.py`
- `src/model/modeling_mistral.py`

These files connect the modified attention modules to model forward passes and expose the hidden representations required for later EAGLE training.

### Training and routing

Key files:

- `src/trainer/default_lm.py`
- `src/trainer/distill_attention_xent_mse.py`
- `src/trainer/finetune_seq2seq.py`
- `lolcats_extension/src/router/`

The router modules represent an additional exploration of selecting runtime hybrid-attention actions based on sequence and model features. They are preserved because they form part of the broader adaptive-inference work, although they are not required for the minimal EAGLE integration.

## 2. vLLM-side Changes

### Custom model

`vllm/model_executor/models/lolcats_eagle.py` implements the custom drafter architecture and vLLM model interface.

### Configuration

The integration modifies:

- `vllm/config/speculative.py`;
- `vllm/transformers_utils/config.py`;
- `vllm/transformers_utils/configs/__init__.py`;
- `vllm/model_executor/models/registry.py`.

These changes allow the checkpoint architecture to be recognized and instantiated by vLLM.

### GPU execution

`vllm/v1/worker/gpu_model_runner.py` contains proposal-side integration and additional validation around token assembly.

The most important correctness checks are performed before the target embedding lookup, because CUDA device-side assertions otherwise surface asynchronously and obscure the true source of an invalid token.

### Rejection sampling

`vllm/v1/sample/rejection_sampler.py` includes debug and validation support for draft/target token alignment and accepted-prefix analysis.

## 3. Exported Dataset Schema

A training shard is a PyTorch object containing sequence-level records. Conceptually:

```python
{
    "input_ids": LongTensor[batch, sequence],
    "next_token_ids": LongTensor[batch, sequence],
    "hidden_states": FloatTensor[batch, sequence, hidden],
    "attention_mask": LongTensor[batch, sequence],
}
```

Exact storage details can change with selected layers and shard settings.

## 4. Checkpoint Lifecycle

```text
target model
  -> export hidden-state dataset
  -> train drafter
  -> save training checkpoint
  -> convert/save inference checkpoint
  -> load through vLLM model registry
```

The training and inference checkpoints must agree on:

- vocabulary size;
- hidden size;
- tokenizer;
- target architecture;
- selected hidden-state representation;
- attention configuration.

## 5. Reproducibility Risks

The following details must be recorded for every experiment:

- LoLCATs and vLLM upstream commits;
- base-model and tokenizer revisions;
- CUDA, PyTorch, and GPU type;
- sequence length and draft length;
- exported hidden-state layer IDs;
- training dtype and inference dtype;
- LoLCATs window and feature-map configuration;
- warmup and profiling procedure.

## 6. Why Source Snapshots and Patches Both Exist

The patch files are the authoritative representation of all modifications to tracked upstream files.

The source snapshots are included for reviewability:

- GitHub can render the implementation directly;
- readers do not need to mentally reconstruct large patches;
- important files can be linked from documentation;
- attribution remains explicit because the files live under an upstream-labelled directory and upstream licenses are preserved.

