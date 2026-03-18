#!/usr/bin/env python3
"""
benchmark.py — Slim CLI entry point for the inference benchmark.

Usage:
    python benchmark.py --framework vllm  --model qwen
    python benchmark.py --framework hf    --model llama
    python benchmark.py --framework hf    --model qwen  --domain mathematics
    python benchmark.py --framework vllm  --model llama --domain science --verbose
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import MODEL_MAP, MAX_NEW_TOKENS, NUM_WARMUP, TEMPERATURE, DTYPE, DEFAULT_GPU_DEVICE
from prompts import get_all_prompts, get_prompts_by_domain, get_domain_names, get_prompt_summary
from utils import setup_logging, check_gpu, print_section
from backends import run_hf_benchmark, run_vllm_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TTFT + Throughput Benchmark — Qwen2.5-7B / Llama-3.2-8B × vLLM / HF Transformers",
    )
    parser.add_argument(
        "--framework", choices=["vllm", "hf"], required=True,
        help="Inference framework: 'vllm' or 'hf' (HuggingFace Transformers)",
    )
    parser.add_argument(
        "--model", choices=list(MODEL_MAP.keys()), required=True,
        help="Model shortname (e.g. 'qwen', 'llama')",
    )
    parser.add_argument(
        "--domain", type=str, default=None,
        help=f"Optional: run only prompts from this domain. Choices: {', '.join(get_domain_names())}",
    )
    parser.add_argument(
        "--gpu", type=int, default=DEFAULT_GPU_DEVICE,
        help=f"CUDA device index to use (default: {DEFAULT_GPU_DEVICE}). Check nvidia-smi for available GPUs.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to write JSON results (default: results_{framework}_{model}.json)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug-level logging",
    )
    args = parser.parse_args()

    # ── Logging ─────────────────────────────────────────────
    setup_logging(verbose=args.verbose)

    # ── GPU check ───────────────────────────────────────────
    try:
        gpu_info = check_gpu(device_id=args.gpu)
    except RuntimeError as exc:
        print(f"\n❌  {exc}\n", file=sys.stderr)
        sys.exit(1)

    # ── Resolve model + prompts ─────────────────────────────
    model_id = MODEL_MAP[args.model]

    if args.domain:
        try:
            prompts = get_prompts_by_domain(args.domain)
        except KeyError as exc:
            print(f"\n❌  {exc}\n", file=sys.stderr)
            sys.exit(1)
        domain_label = args.domain
    else:
        prompts = get_all_prompts()
        domain_label = "all"

    out_path = args.output or f"results_{args.framework}_{args.model}.json"

    # ── Summary banner ──────────────────────────────────────
    print_section(f"Benchmark:  {args.framework.upper()}  ×  {args.model}")
    print(f"  GPU:             {gpu_info['device_name']} ({gpu_info['vram_gb']} GB)")
    print(f"  Model ID:        {model_id}")
    print(f"  Domain:          {domain_label}")
    print(f"  Prompts:         {len(prompts)}")
    print(f"  Max new tokens:  {MAX_NEW_TOKENS}")
    print(f"  Warmup runs:     {NUM_WARMUP}")
    print(f"  Temperature:     {TEMPERATURE}")
    print(f"  Dtype:           {DTYPE}")
    print()

    # Show domain breakdown
    summary = get_prompt_summary()
    print("  Domain breakdown:")
    for name, count in sorted(summary.items()):
        marker = " ◀" if name == args.domain else ""
        print(f"    {name:25s} {count:3d} prompts{marker}")
    print()

    # ── Run benchmark ───────────────────────────────────────
    try:
        if args.framework == "vllm":
            result = run_vllm_benchmark(model_id, prompts)
        else:
            result = run_hf_benchmark(model_id, prompts)
    except RuntimeError as exc:
        print(f"\n❌  Benchmark failed: {exc}\n", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Benchmark interrupted by user.\n")
        sys.exit(130)

    # ── Persist results ─────────────────────────────────────
    result["domain"] = domain_label
    result["gpu"] = gpu_info

    Path(out_path).write_text(json.dumps(result, indent=2))
    print(f"\n💾  Results written to {out_path}\n")


if __name__ == "__main__":
    main()
