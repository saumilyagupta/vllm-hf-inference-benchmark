# Benchmark Results — V100 32 GB · fp16

> **Date:** _fill after running_
> **GPU:** NVIDIA V100-SXM2–32 GB · CUDA _xx.x_ · Driver _xxx.xx_
> **Python:** 3.10 · PyTorch _x.x.x_ · vLLM _x.x.x_ · Transformers _x.x.x_

## Controlled Variables

| Parameter | Value |
|---|---|
| Prompts | 50 (short + medium mix) |
| Max output tokens | 128 |
| Batch size | 1 (sequential) |
| Temperature | 0 (greedy) |
| Warmup runs | 5 (discarded) |
| Dtype | fp16 |

## Results

| Model | Framework | TTFT mean (ms) | TTFT std (ms) | TTFT p50 (ms) | TTFT p99 (ms) | Throughput mean (tok/s) | Throughput std (tok/s) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | vLLM | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Qwen2.5-7B-Instruct | HF Transformers | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Llama-3.2-8B-Instruct | vLLM | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Llama-3.2-8B-Instruct | HF Transformers | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

## Observations

_Fill in after collecting results. Consider commenting on:_

1. **vLLM vs HF speedup** — how much faster is vLLM in TTFT and throughput?
2. **Qwen vs Llama** — any noticeable difference given similar parameter counts?
3. **TTFT variance** — is one framework more consistent than the other?
4. **Throughput ceiling** — are we hitting V100 memory bandwidth limits?

## Raw JSON

The benchmark script writes per-run JSON files:

```
results_vllm_qwen.json
results_hf_qwen.json
results_vllm_llama.json
results_hf_llama.json
```
