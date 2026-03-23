#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  setup.sh — one-shot environment bootstrap for the
#  Qwen / Llama inference benchmark on a V100-32 GB
# ─────────────────────────────────────────────────────────────
set -euo pipefail

echo "══════════════════════════════════════════════════════════"
echo "  Phase 1 · Environment setup"
echo "══════════════════════════════════════════════════════════"

# ── 1. Upgrade pip ──────────────────────────────────────────
python -m pip install --upgrade pip

# ── 2. Install vLLM (installs PyTorch as a dependency) ──────
#    vLLM ships its own CUDA kernels; pip install is enough
#    for standard CUDA 11.8 / 12.x environments.
echo "▸ Installing vLLM …"
pip install vllm

# ── 3. Install HuggingFace ecosystem & Analysis Tools ───────
echo "▸ Installing HuggingFace ecosystem & Analysis Tools …"
pip install transformers accelerate sentencepiece protobuf bitsandbytes pandas matplotlib seaborn

# ── 4. Download model weights ───────────────────────────────
#    huggingface-cli is part of the transformers install.
#    Weights are cached under $HF_HOME (default: ~/.cache/huggingface).

if [ -f ".env" ]; then
    echo "▸ Found .env file, sourcing it for HF_TOKEN …"
    export $(grep -v '^#' .env | xargs)
fi

echo "▸ Downloading Qwen2.5-7B-Instruct-bnb-4bit …"
hf download unsloth/Qwen2.5-7B-Instruct-bnb-4bit

echo "▸ Downloading Meta-Llama-3.1-8B-Instruct-bnb-4bit …"
hf download unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit

echo ""
echo "✅  Setup complete.  Run the benchmark with:"
echo "    python benchmark.py --framework vllm   --model qwen"
echo "    python benchmark.py --framework hf     --model llama"
echo ""
