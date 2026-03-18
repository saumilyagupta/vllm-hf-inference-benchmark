# Qwen / Llama Inference Benchmark

> **TTFT + Throughput comparison** of Qwen2.5-7B-Instruct and Llama-3.2-8B-Instruct across vLLM and HuggingFace Transformers on a V100 32 GB GPU.

---

## Project Structure

```
qwen-llama-inference-bench/
├── benchmark.py           # CLI entry point — selects framework, model, domain
├── config.py              # All constants (MODEL_MAP, MAX_NEW_TOKENS, etc.)
├── prompts.py             # 62 domain-tagged prompts across 7 domains
├── utils.py               # Logging, GPU check, stats aggregation, display
├── backends/
│   ├── __init__.py        # Re-exports run_hf_benchmark, run_vllm_benchmark
│   ├── hf_backend.py      # HuggingFace Transformers benchmark logic
│   └── vllm_backend.py    # vLLM benchmark logic
├── setup.sh               # One-shot environment bootstrap
├── results.md             # Results table (fill after running)
└── README.md              # This file
```

## Quick Start

```bash
# 1. Bootstrap (installs vLLM, HF Transformers, downloads weights)
bash setup.sh

# 2. Run all 4 combinations
python benchmark.py --framework vllm --model qwen
python benchmark.py --framework vllm --model llama
python benchmark.py --framework hf   --model qwen
python benchmark.py --framework hf   --model llama

# 3. Run a single domain
python benchmark.py --framework vllm --model qwen --domain mathematics
python benchmark.py --framework hf   --model llama --domain philosophy

# 4. Enable verbose logging
python benchmark.py --framework vllm --model qwen --verbose

# 5. Check results
cat results_vllm_qwen.json
# … or see results.md
```

## Prompt Domains

| Domain | # Prompts | Coverage |
|---|---|---|
| **Mathematics** | 10 | Calculus, linear algebra, probability, number theory, proofs |
| **Science** | 10 | Physics, chemistry, biology, astronomy, earth science |
| **Philosophy** | 8 | Ethics, epistemology, metaphysics, logic, existentialism |
| **Social Sciences** | 8 | Economics, psychology, sociology, political science |
| **Coding & CS** | 10 | Algorithms, systems, databases, networking, cryptography |
| **General Knowledge** | 10 | History, geography, language, everyday facts |
| **Creative & Reasoning** | 6 | Analogies, creative writing, multi-step logic |
| **Total** | **62** | |

Use `--domain <name>` to run only a specific domain's prompts. Omit it to run all 62.

## Hardware & Software

| Component | Version |
|---|---|
| GPU | NVIDIA V100-SXM2–32 GB |
| CUDA | 11.8 / 12.x |
| Python | 3.10 |
| PyTorch | 2.x (pulled by vLLM) |
| vLLM | latest stable |
| Transformers | latest stable |

## Models

| Short name | HuggingFace ID | Parameters | fp16 VRAM |
|---|---|---|---|
| `qwen` | `Qwen/Qwen2.5-7B-Instruct` | ~7 B | ~14 GB |
| `llama` | `meta-llama/Llama-3.2-8B-Instruct` | ~8 B | ~16 GB |

## Metrics

| Metric | Definition | Why it matters |
|---|---|---|
| **TTFT** (Time to First Token) | ms from request → first generated token | User-perceived latency |
| **Throughput** (tok/s) | Output tokens ÷ wall time | Cost efficiency, serving capacity |

## Controlled Variables

All runs share identical settings:

- **62 prompts** (or filtered by domain) — short + medium + hard
- **max_new_tokens = 128**
- **batch_size = 1** (sequential, per-request)
- **temperature = 0** (greedy, deterministic)
- **5 warmup runs** discarded
- **dtype = fp16**

## Error Handling

The benchmark is designed to be resilient:

- **GPU OOM** — caught per-prompt, cache cleared, prompt skipped, run continues
- **Model load failures** — clear error message with fix suggestions
- **Missing frameworks** — import-time check with install instructions
- **Per-prompt exceptions** — logged and skipped without crashing the run
- **All errors tracked** — failed prompts recorded in the output JSON under `"errors"`
- **File + console logging** — `benchmark.log` captures DEBUG-level details

## Methodology Notes

### HF Transformers TTFT
Uses `TextIteratorStreamer` in a background thread. TTFT = wall-clock delta between `generate()` dispatch and first non-empty chunk.

### vLLM TTFT
Uses `LLM.generate()` offline API. Reads `RequestOutput.metrics.first_token_time − first_scheduled_time`. Falls back to wall-clock if metrics unavailable.

### Throughput
For both: `num_output_tokens / wall_time_seconds` (prompt tokens excluded).

---

## What I'd Try Next

### 1. FP8 / INT4 Quantization
Use `bitsandbytes` (NF4 / INT8) or `AutoAWQ` (INT4) to halve VRAM. Measure throughput vs. quality tradeoff.

### 2. Tensor Parallelism
With **2× V100s**, shard via `tensor_parallel_size=2` in vLLM. Expect ~1.6-1.8× throughput.

### 3. Flash Attention 2
V100 (SM 7.0) supports `flash-attn`. Enable with:
```python
model = AutoModelForCausalLM.from_pretrained(..., attn_implementation="flash_attention_2")
```

### 4. Batch Size Sweep
Run with batch_size ∈ {1, 4, 16, 32}. vLLM's continuous batching should scale much better than HF's static batching.

### 5. LMDeploy as a Third Framework
[LMDeploy](https://github.com/InternLM/lmdeploy) with TurboMind backend is V100-optimised.

### 6. Longer Contexts
Test with max_new_tokens ∈ {128, 512, 2048} and longer inputs (500+ tokens). KV-cache pressure becomes the bottleneck.

### 7. Concurrent Request Load Test
Simulate N concurrent users with vLLM's `AsyncLLMEngine` or `vllm serve`.

---

## License

MIT — do whatever you want with it.
