"""
config.py — Central configuration for the inference benchmark.
All constants live here. Every other module imports from this file.
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────
# Model registry
# ─────────────────────────────────────────────────────────────
MODEL_MAP: dict[str, str] = {
    "qwen":  "Qwen/Qwen2.5-7B-Instruct",
    "llama": "meta-llama/Llama-3.2-8B-Instruct",
}

# ─────────────────────────────────────────────────────────────
# Generation parameters  (must be identical across all runs)
# ─────────────────────────────────────────────────────────────
MAX_NEW_TOKENS: int = 128
NUM_WARMUP: int     = 5
TEMPERATURE: float  = 0.0       # greedy — removes stochastic variance
DTYPE: str          = "float16"  # fp16 throughout

# ─────────────────────────────────────────────────────────────
# vLLM-specific
# ─────────────────────────────────────────────────────────────
GPU_MEMORY_UTILIZATION: float = 0.90
MAX_MODEL_LEN: int            = 2048

# ─────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────
DEFAULT_GPU_DEVICE: int = 0   # overridden by --gpu CLI flag

# ─────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────
LOG_FILE: str = "benchmark.log"
