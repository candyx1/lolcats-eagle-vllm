# Debugging Record

## 1. Logit/Target Length Mismatch

### Symptom

Cross-entropy reported different flattened batch sizes for logits and targets.

### Root cause class

The model output sequence and label sequence had been created from different tokenized views or shifted with inconsistent lengths.

### Diagnostic procedure

Log:

```text
raw_logits.shape
shift_logits.shape
shift_labels.shape
final logits.shape
final targets.shape
```

Then verify that the same attention mask and effective sequence length are used before flattening.

### General lesson

Never silently truncate one side without checking why the mismatch occurred. A shape fix can hide incorrect supervision.

## 2. CUDA Device-side Assert in Embedding

### Symptom

The vLLM engine failed inside `F.embedding` with a CUDA device-side assertion.

### Likely cause

At least one token ID was negative or greater than or equal to the target vocabulary size.

### Why the traceback was misleading

CUDA execution is asynchronous. The visible failure may appear after the code that created the invalid token.

### Added validation

Before proposal consumption and target embedding:

```text
assert integer token dtype
assert minimum token ID >= 0
assert maximum token ID < vocabulary size
assert expected batch and sequence shape
```

This converts an opaque GPU crash into a local error with the invalid range and tensor shape.

## 3. Placeholder Token Propagation

Some speculative paths use placeholder values while preparing variable-length batches. A placeholder must never enter the actual target input.

Checks were added at both boundaries:

1. immediately after drafter proposal;
2. immediately before target-model execution.

The two-boundary design helps determine whether the drafter emitted the value or a later batching step introduced it.

## 4. Hidden-state Alignment

The drafter must consume a hidden state corresponding to the same token position used by its next-token target.

Potential errors include:

- off-by-one shift;
- using a pre-normalization state during training and a post-normalization state during inference;
- exporting one layer and loading another;
- mixing padded and unpadded positions.

Recommended checks:

- store layer IDs in the dataset manifest;
- store the tokenizer and model revision;
- compare a tiny exported sample against a direct online forward pass;
- assert mask equality before loss computation.

## 5. Acceptance Debugging

Low acceptance can come from:

- an undertrained drafter;
- target/drafter tokenizer mismatch;
- hidden-state mismatch;
- incorrect tree or sequence alignment;
- LoLCATs-induced distribution changes;
- a draft length that is too aggressive.

Report acceptance by position, not only as one average:

```text
P(token 1 accepted)
P(token 2 accepted | token 1 accepted)
P(token 3 accepted | previous accepted)
...
```

The current SCROLLS/ROUGE pilot result should not be used as a proxy for speculative acceptance:

```text
scrolls_score = 37.6414
ROUGE-1 / ROUGE-2 = 49.2643 / 28.2364
num_predicted = 11
```

These numbers only show that one LoLCATs target/verifier configuration can complete a small generation-quality sanity check. Acceptance rate and router hit rate require separate drafter/verifier logging.

## 6. Performance Debugging

Correct speculative decoding can still be slower.

Measure:

- drafter time;
- target verification time;
- rejection-sampler time;
- cache update time;
- synchronization overhead;
- accepted tokens per verification pass.

Use CUDA synchronization only around profiling windows, because excessive synchronization changes the execution pattern being measured.

