"""
backends/vllm_backend.py — vLLM benchmark backend.

Measures TTFT (via vLLM internal metrics) and throughput for a given model
using the vLLM offline engine.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from config import (
    DTYPE,
    MAX_MODEL_LEN,
)
from utils import print_section, format_chat, aggregate

logger = logging.getLogger("benchmark.vllm")


def run_vllm_benchmark(
    model_id: str, 
    prompts: list[str],
    max_tokens: int = 128,
    temperature: float = 0.0,
    num_warmup: int = 5,
    gpu_util: float = 0.70
) -> dict[str, Any]:
    """Run the vLLM offline benchmark.

    Args:
        model_id: HuggingFace model identifier (e.g. 'Qwen/Qwen2.5-7B-Instruct').
        prompts:  List of prompts to benchmark (after warmup).

    Returns:
        Summary dict with TTFT and throughput statistics.

    Raises:
        RuntimeError: If vLLM or the model fails to load.
    """
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is not installed. Run: pip install vllm"
        ) from exc

    print_section(f"vLLM · {model_id}")

    # ── Load model ──────────────────────────────────────────
    logger.info("Loading model %s via vLLM (dtype=%s) …", model_id, DTYPE)
    try:
        llm = LLM(
            model=model_id,
            dtype=DTYPE,
            trust_remote_code=True,
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=gpu_util,
            quantization="bitsandbytes",
            load_format="bitsandbytes",
            enforce_eager=True,  # Safer on older GPUs with bnb logic
        )
    except Exception as exc:
        logger.error("Failed to initialise vLLM engine for %s: %s", model_id, exc)
        raise RuntimeError(f"vLLM engine init failed for {model_id}") from exc

    sampling = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
    )

    # Get tokenizer for chat template
    try:
        tokenizer = llm.get_tokenizer()
    except Exception as exc:
        logger.error("Failed to get tokenizer from vLLM: %s", exc)
        raise RuntimeError("vLLM tokenizer retrieval failed") from exc

    logger.info("vLLM engine ready. Running benchmark …")

    # ── Benchmark loop ──────────────────────────────────────
    ttft_list: list[float] = []
    throughput_list: list[float] = []
    errors: list[dict[str, str]] = []
    responses_list: list[dict[str, Any]] = []

    total = num_warmup + len(prompts)

    for idx in range(total):
        is_warmup = idx < num_warmup
        prompt = prompts[idx % len(prompts)]
        prompt_idx = idx - num_warmup + 1
        tag = (f"[warmup {idx + 1}/{num_warmup}]" if is_warmup
               else f"[bench {prompt_idx}/{len(prompts)}]")

        try:
            ttft_ms, tps, n_tokens, gen_text = _run_single_prompt(
                llm, tokenizer, sampling, prompt
            )
        except Exception as exc:
            logger.error("%s Error on prompt %d: %s", tag, idx, exc)
            errors.append({"prompt_idx": idx, "error": str(exc)})
            continue

        if is_warmup:
            logger.debug("%s TTFT=%.1f ms  tok/s=%.1f (warmup, discarded)", tag, ttft_ms, tps)
            print(f"  {tag}  TTFT={ttft_ms:7.1f} ms  tok/s={tps:6.1f}  (discarded)")
        else:
            ttft_list.append(ttft_ms)
            throughput_list.append(tps)
            responses_list.append({
                "prompt": prompt,
                "response": gen_text.strip(),
                "ttft_ms": round(ttft_ms, 2),
                "throughput_tps": round(tps, 2)
            })
            logger.debug("%s TTFT=%.1f ms  tok/s=%.1f  tokens=%d", tag, ttft_ms, tps, n_tokens)
            print(f"  {tag}  TTFT={ttft_ms:7.1f} ms  tok/s={tps:6.1f}")

    if errors:
        logger.warning("%d prompt(s) failed during vLLM benchmark", len(errors))

    result = aggregate(ttft_list, throughput_list, model_id, "vllm")
    result["generations"] = responses_list
    if errors:
        result["errors"] = errors
    return result


# ─────────────────────────────────────────────────────────────
# Single-prompt execution
# ─────────────────────────────────────────────────────────────

def _run_single_prompt(
    llm: Any,
    tokenizer: Any,
    sampling: Any,
    prompt: str,
) -> tuple[float, float, int, str]:
    """Run a single prompt through vLLM and return (ttft_ms, tok_per_sec, num_tokens, gen_text).

    Uses vLLM's internal RequestOutput.metrics for accurate TTFT when available,
    falling back to wall-clock time otherwise.
    """
    # Apply chat template
    chat = format_chat(prompt)
    if hasattr(tokenizer, "apply_chat_template"):
        input_text = tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
    else:
        input_text = prompt

    # vLLM offline generate
    t_start = time.perf_counter()
    outputs = llm.generate([input_text], sampling)
    t_end = time.perf_counter()

    output = outputs[0]
    num_output_tokens = len(output.outputs[0].token_ids)
    gen_text = output.outputs[0].text
    wall_s = t_end - t_start

    # Extract TTFT from vLLM internal metrics (graceful fallback)
    metrics = getattr(output, "metrics", None)
    if (
        metrics is not None
        and getattr(metrics, "first_token_time", None) is not None
        and getattr(metrics, "first_scheduled_time", None) is not None
    ):
        ttft_ms = (metrics.first_token_time - metrics.first_scheduled_time) * 1000
    else:
        # Fallback: use wall-clock time (less accurate but safe)
        logger.debug("vLLM metrics unavailable for this request, using wall-clock TTFT")
        ttft_ms = wall_s * 1000

    tps = num_output_tokens / wall_s if wall_s > 0 else 0.0

    return ttft_ms, tps, num_output_tokens, gen_text
