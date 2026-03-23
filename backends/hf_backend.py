"""
backends/hf_backend.py — HuggingFace Transformers benchmark backend.

Measures TTFT (via TextIteratorStreamer) and throughput for a given model
using the HuggingFace Transformers library.
"""

from __future__ import annotations

import logging
import time
from threading import Thread
from typing import Any

import torch

from config import DTYPE
from utils import print_section, format_chat, aggregate

logger = logging.getLogger("benchmark.hf")


def run_hf_benchmark(
    model_id: str, 
    prompts: list[str],
    max_tokens: int = 128,
    temperature: float = 0.0,
    num_warmup: int = 5
) -> dict[str, Any]:
    """Run the HuggingFace Transformers benchmark.

    Args:
        model_id: HuggingFace model identifier (e.g. 'Qwen/Qwen2.5-7B-Instruct').
        prompts:  List of prompts to benchmark (after warmup).

    Returns:
        Summary dict with TTFT and throughput statistics.

    Raises:
        RuntimeError: If model loading fails entirely.
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace Transformers is not installed. "
            "Run: pip install transformers accelerate sentencepiece"
        ) from exc

    print_section(f"HF Transformers · {model_id}")

    # ── Load tokenizer ──────────────────────────────────────
    logger.info("Loading tokenizer for %s …", model_id)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except Exception as exc:
        logger.error("Failed to load tokenizer for %s: %s", model_id, exc)
        raise RuntimeError(f"Tokenizer load failed for {model_id}") from exc

    # ── Load model ──────────────────────────────────────────
    logger.info("Loading model %s (dtype=%s) …", model_id, DTYPE)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()
    except torch.cuda.OutOfMemoryError:
        logger.error("GPU OOM while loading %s. Try a smaller model or enable quantisation.", model_id)
        raise RuntimeError(f"GPU out of memory loading {model_id}")
    except Exception as exc:
        logger.error("Failed to load model %s: %s", model_id, exc)
        raise RuntimeError(f"Model load failed for {model_id}") from exc

    logger.info("Model loaded successfully on %s", next(model.parameters()).device)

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
                model, tokenizer, prompt, TextIteratorStreamer, max_tokens, temperature
            )
        except torch.cuda.OutOfMemoryError:
            logger.error("%s GPU OOM on prompt %d, skipping.", tag, idx)
            torch.cuda.empty_cache()
            errors.append({"prompt_idx": idx, "error": "GPU OOM"})
            continue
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
        logger.warning("%d prompt(s) failed during HF benchmark", len(errors))

    result = aggregate(ttft_list, throughput_list, model_id, "hf")
    result["generations"] = responses_list
    if errors:
        result["errors"] = errors
    return result


# ─────────────────────────────────────────────────────────────
# Single-prompt execution
# ─────────────────────────────────────────────────────────────

def _run_single_prompt(
    model: Any,
    tokenizer: Any,
    prompt: str,
    TextIteratorStreamer: type,
    max_tokens: int,
    temperature: float,
) -> tuple[float, float, int, str]:
    """Run a single prompt and return (ttft_ms, tok_per_sec, num_tokens, gen_text).

    Uses TextIteratorStreamer in a background thread to measure TTFT accurately.
    """
    # Apply chat template
    chat = format_chat(prompt)
    if hasattr(tokenizer, "apply_chat_template"):
        input_text = tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
    else:
        input_text = prompt

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    # Set up streamer
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    do_sample = temperature > 0.0

    gen_kwargs = dict(
        inputs=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        streamer=streamer,
    )

    t_start = time.perf_counter()

    # Generate in a background thread so we can iterate the streamer
    thread = Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    first_token_time = None
    num_output_tokens = 0
    chunks = []

    for text_chunk in streamer:
        if first_token_time is None and len(text_chunk) > 0:
            first_token_time = time.perf_counter()
        
        chunks.append(text_chunk)
        num_output_tokens += len(
            tokenizer.encode(text_chunk, add_special_tokens=False)
        )

    thread.join()
    t_end = time.perf_counter()

    # Fallback if streamer yielded nothing
    if first_token_time is None:
        first_token_time = t_end

    ttft_ms = (first_token_time - t_start) * 1000
    wall_s = t_end - t_start
    tps = num_output_tokens / wall_s if wall_s > 0 else 0.0
    gen_text = "".join(chunks)

    return ttft_ms, tps, num_output_tokens, gen_text
