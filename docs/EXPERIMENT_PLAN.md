# Experiment Plan

## 1. Objective

Determine whether LoLCATs target acceleration and EAGLE speculative decoding provide additive end-to-end benefits.

## 2. Required Baselines

| ID | Target | Speculation | Purpose |
|---|---|---|---|
| A | standard attention | disabled | original baseline |
| B | LoLCATs attention | disabled | isolate target-side gain |
| C | standard attention | EAGLE | isolate speculative gain |
| D | LoLCATs attention | EAGLE | measure composition |

## 2.1 Current Pilot Result

A LoLCATs-target sanity check has been completed before the full four-way latency comparison.

Configuration:

- base model: Mistral-7B;
- target attention: LoLCATs linear/window attention;
- training path: attention distillation followed by LoRA finetuning;
- runtime mode: hybrid/window configuration;
- evaluation: small SCROLLS/ROUGE generation run.

Observed pilot metrics:

| Metric | Value |
|---|---:|
| `scrolls_score` / ROUGE geometric mean | 37.6414 |
| ROUGE-1 | 49.2643 |
| ROUGE-2 | 28.2364 |
| ROUGE-L | 38.3405 |
| ROUGE-Lsum | 47.4058 |
| Number of predicted examples | 11 |

Interpretation: this supports the engineering claim that the LoLCATs target/verifier path can complete distillation, LoRA finetuning, generation, and scoring without an obvious pilot-sample quality collapse. It does not establish router hit rate, EAGLE acceptance quality, or end-to-end speedup.

## 3. Controlled Variables

Hold constant:

- model family and parameter count;
- tokenizer;
- prompts and generated token count;
- sampling configuration;
- dtype and tensor parallelism;
- GPU type;
- vLLM commit;
- warmup procedure.

## 4. Workloads

Use a matrix of:

- short, medium, and long prompts;
- short and long generations;
- batch sizes 1, 4, and 8 where memory permits;
- deterministic greedy decoding for correctness checks;
- representative instruction and reasoning datasets.

## 5. Primary Metrics

### Correctness

- exact agreement under greedy decoding;
- task score where exact agreement is inappropriate;
- invalid-token and runtime-failure count.

### Speculation

- average accepted draft length;
- acceptance rate by draft position;
- rejected tokens per request;
- target verification passes per generated token.

### Latency

- time to first token;
- inter-token latency;
- end-to-end request latency;
- p50, p90, and p99 latency.

### Throughput and Resources

- output tokens per second;
- requests per second;
- peak GPU memory;
- GPU utilization where available.

## 6. Ablations

### LoLCATs

- window size;
- feature dimension;
- feature map;
- preserved softmax layers;
- trainable versus fixed hybrid factors.

### EAGLE

- number of speculative tokens;
- trained target layers;
- hidden-state source layer;
- drafter training data size;
- drafter precision.

### Integration

- target hidden state before versus after final normalization;
- online versus exported hidden-state equivalence;
- LoLCATs target with a standard drafter versus a LoLCATs-aware drafter.

### Pilot-to-Full-Evaluation Follow-up

- increase the SCROLLS/ROUGE sample count beyond the current 11-example sanity check;
- run fixed LoLCATs action baselines such as small window, large window, linear, and hybrid;
- run oracle action sweeps and report hit rate plus regret if a router is evaluated;
- keep the pilot result separate from final vLLM/EAGLE latency claims.

## 7. Reporting Template

Every result table should include:

```text
hardware
software commits
model and tokenizer revision
prompt/output lengths
batch size
LoLCATs configuration
EAGLE configuration
quality metric
acceptance metric
TTFT / ITL / throughput
peak memory
```

## 8. Claim Threshold

Do not claim a speedup based on one prompt or one warm run.

A defensible claim requires:

- identical output-quality conditions;
- repeated runs;
- fixed workload;
- latency distribution rather than one average;
- explanation of acceptance behavior;
- comparison against all four configurations.

