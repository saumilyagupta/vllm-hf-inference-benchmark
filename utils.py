"""
utils.py — Shared helpers for the inference benchmark.

Provides:
    • setup_logging()   — file + console logging configuration
    • check_gpu()       — validates CUDA availability and logs GPU info
    • print_section()   — formatted section headers
    • format_chat()     — wraps a raw prompt into chat format
    • aggregate()       — computes mean/std/p50/p99 and returns a summary dict
"""

from __future__ import annotations

import logging
import os
import statistics
import sys
from typing import Any

from config import LOG_FILE

logger = logging.getLogger("benchmark")


# ─────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────

def setup_logging(verbose: bool = False) -> None:
    """Configure logging with both file and console handlers.

    Args:
        verbose: If True, set console level to DEBUG; otherwise INFO.
    """
    root = logging.getLogger("benchmark")
    root.setLevel(logging.DEBUG)

    # Remove existing handlers (safe for re-calls)
    root.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    root.addHandler(console)

    # File handler
    try:
        fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError as exc:
        root.warning("Could not create log file %s: %s", LOG_FILE, exc)


# ─────────────────────────────────────────────────────────────
# GPU validation
# ─────────────────────────────────────────────────────────────

def check_gpu(device_id: int = 0) -> dict[str, Any]:
    """Validate CUDA availability, pin to the specified GPU, and return info.

    This sets ``CUDA_VISIBLE_DEVICES`` so that downstream frameworks
    (HF Transformers, vLLM) see only the chosen physical GPU.

    Args:
        device_id: Physical CUDA device index (as shown by ``nvidia-smi``).

    Returns:
        Dict with keys: available, device_id, device_name, vram_gb, cuda_version.

    Raises:
        RuntimeError: If no CUDA GPU is detected or the device_id is invalid.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. Run: pip install torch"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. This benchmark requires a GPU. "
            "Check your driver / CUDA installation."
        )

    num_gpus = torch.cuda.device_count()
    if device_id < 0 or device_id >= num_gpus:
        raise RuntimeError(
            f"GPU device {device_id} not found. "
            f"Available devices: 0–{num_gpus - 1} ({num_gpus} GPUs detected)."
        )

    # Read info BEFORE restricting visibility
    device_name = torch.cuda.get_device_name(device_id)
    vram_bytes = torch.cuda.get_device_properties(device_id).total_memory
    vram_gb = vram_bytes / (1024 ** 3)
    cuda_version = torch.version.cuda or "unknown"

    # Pin to the selected GPU — all downstream code sees it as cuda:0
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    logger.info(
        "Pinned to GPU %d: %s (%.1f GB VRAM, CUDA %s)",
        device_id, device_name, vram_gb, cuda_version,
    )

    info = {
        "available": True,
        "device_id": device_id,
        "device_name": device_name,
        "vram_gb": round(vram_gb, 1),
        "cuda_version": cuda_version,
    }

    return info


# ─────────────────────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────────────────────

def print_section(title: str) -> None:
    """Print a formatted section header to stdout and log."""
    header = f"\n{'═' * 60}\n  {title}\n{'═' * 60}\n"
    print(header)
    logger.info("── %s ──", title)


# ─────────────────────────────────────────────────────────────
# Chat formatting
# ─────────────────────────────────────────────────────────────

def format_chat(prompt: str) -> list[dict[str, str]]:
    """Wrap a raw prompt into the standard chat message format."""
    return [{"role": "user", "content": prompt}]


# ─────────────────────────────────────────────────────────────
# Aggregation + reporting
# ─────────────────────────────────────────────────────────────

def aggregate(
    ttft_list: list[float],
    throughput_list: list[float],
    model_id: str,
    framework: str,
) -> dict[str, Any]:
    """Compute mean ± std, p50, p99 and return a summary dict.

    Args:
        ttft_list:       Per-prompt TTFT values in milliseconds.
        throughput_list:  Per-prompt throughput values in tok/s.
        model_id:        HuggingFace model identifier.
        framework:       Framework name ('hf' or 'vllm').

    Returns:
        Summary dict with all computed statistics.
    """
    if not ttft_list:
        logger.warning("No TTFT data collected for %s / %s", model_id, framework)
        return {
            "model": model_id,
            "framework": framework,
            "num_prompts": 0,
            "error": "No data collected",
        }

    sorted_ttft = sorted(ttft_list)
    p99_idx = min(int(len(sorted_ttft) * 0.99), len(sorted_ttft) - 1)

    result = {
        "model": model_id,
        "framework": framework,
        "num_prompts": len(ttft_list),
        "ttft_mean_ms": round(statistics.mean(ttft_list), 2),
        "ttft_std_ms": round(statistics.stdev(ttft_list), 2) if len(ttft_list) > 1 else 0.0,
        "ttft_p50_ms": round(statistics.median(ttft_list), 2),
        "ttft_p99_ms": round(sorted_ttft[p99_idx], 2),
        "throughput_mean_tps": round(statistics.mean(throughput_list), 2),
        "throughput_std_tps": round(statistics.stdev(throughput_list), 2) if len(throughput_list) > 1 else 0.0,
    }

    print_section("Results")
    print(f"  Model:      {model_id}")
    print(f"  Framework:  {framework}")
    print(f"  Prompts:    {result['num_prompts']}")
    print(f"  TTFT:       {result['ttft_mean_ms']:.1f} ± {result['ttft_std_ms']:.1f} ms   "
          f"(p50={result['ttft_p50_ms']:.1f}, p99={result['ttft_p99_ms']:.1f})")
    print(f"  Throughput: {result['throughput_mean_tps']:.1f} ± {result['throughput_std_tps']:.1f} tok/s")

    logger.info(
        "Results — %s / %s: TTFT=%.1f±%.1f ms, Throughput=%.1f±%.1f tok/s (%d prompts)",
        model_id, framework,
        result["ttft_mean_ms"], result["ttft_std_ms"],
        result["throughput_mean_tps"], result["throughput_std_tps"],
        result["num_prompts"],
    )

    return result
