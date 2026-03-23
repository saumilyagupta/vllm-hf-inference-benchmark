#!/usr/bin/env python3
"""
generate_report.py — Load benchmark JSONs, render figures, sync README.md (BENCHMARK_REPORT section), write report/main.tex.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import seaborn as sns
except ImportError as e:
    print("Missing dependencies: pip install pandas matplotlib seaborn numpy", file=sys.stderr)
    raise SystemExit(1) from e

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
REPORT_DIR = REPO_ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"

README_MARKER_START = "<!-- BENCHMARK_REPORT_START -->"
README_MARKER_END = "<!-- BENCHMARK_REPORT_END -->"

sns.set_theme(style="whitegrid")
mpl.rcParams["figure.figsize"] = (10, 6)
mpl.rcParams["figure.dpi"] = 120


def load_dataframe() -> pd.DataFrame:
    records: list[dict] = []
    for p in sorted(RESULTS_DIR.glob("bench_*.json")):
        try:
            data = json.loads(p.read_text())
            cfg = data.get("config") or {}
            model_short = data["model"].split("/")[-1]
            if "Qwen" in model_short or "qwen" in data["model"].lower():
                model_family = "Qwen2.5-7B"
            else:
                model_family = "Llama-3.1-8B"
            records.append(
                {
                    "Framework": str(data["framework"]).upper(),
                    "Model": model_family,
                    "ModelID": model_short,
                    "TTFT_mean_ms": data.get("ttft_mean_ms"),
                    "TTFT_std_ms": data.get("ttft_std_ms"),
                    "TTFT_p50_ms": data.get("ttft_p50_ms"),
                    "TTFT_p99_ms": data.get("ttft_p99_ms"),
                    "Throughput_tps": data.get("throughput_mean_tps"),
                    "Throughput_std_tps": data.get("throughput_std_tps"),
                    "MaxTokens": cfg.get("max_tokens"),
                    "Temperature": cfg.get("temperature"),
                    "Warmup": cfg.get("num_warmup"),
                    "file": p.name,
                }
            )
        except Exception as exc:
            print(f"Skip {p.name}: {exc}", file=sys.stderr)

    df = pd.DataFrame(records)
    if df.empty:
        raise SystemExit("No benchmark JSONs found in results/")
    return df.dropna(
        subset=[
            "TTFT_mean_ms",
            "Throughput_tps",
            "MaxTokens",
            "Temperature",
            "Warmup",
        ]
    )


def plot_ttft_vs_temperature(df: pd.DataFrame) -> None:
    g = sns.relplot(
        data=df,
        x="Temperature",
        y="TTFT_mean_ms",
        hue="Framework",
        style="Model",
        col="Framework",
        row="Model",
        kind="line",
        markers=True,
        facet_kws={"sharey": True},
        height=4,
        aspect=1.1,
    )
    g.set_axis_labels("Temperature", "TTFT mean (ms)")
    g.fig.suptitle("Time to First Token (mean) vs Temperature", y=1.02)
    plt.tight_layout()
    g.savefig(FIG_DIR / "ttft_vs_temperature.png", dpi=300, bbox_inches="tight")
    plt.close("all")


def plot_throughput_vs_max_tokens(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    ax = sns.lineplot(
        data=df,
        x="MaxTokens",
        y="Throughput_tps",
        hue="Framework",
        style="Model",
        markers=True,
        dashes=True,
        errorbar=("ci", 95),
    )
    ut = sorted(df["MaxTokens"].unique())
    if len(ut) > 1:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ut)
        ax.set_xticklabels([str(int(t)) for t in ut])
    plt.xlabel("Max new tokens")
    plt.ylabel("Throughput (tok/s)")
    plt.title("Mean throughput vs max generated tokens")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "throughput_vs_max_tokens.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_throughput_vs_warmup(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=df,
        x="Warmup",
        y="Throughput_tps",
        hue="Framework",
        errorbar="sd",
    )
    plt.xlabel("Warmup iterations")
    plt.ylabel("Throughput (tok/s)")
    plt.title("Throughput by warmup count (all configs)")
    plt.legend(title="Framework")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "throughput_vs_warmup.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_ttft_boxplot(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    df2 = df.copy()
    df2["Group"] = df2["Framework"] + " / " + df2["Model"]
    sns.boxplot(data=df2, x="Group", y="TTFT_mean_ms", hue="Model", dodge=False)
    plt.xticks(rotation=15, ha="right")
    plt.ylabel("TTFT mean (ms)")
    plt.xlabel("")
    plt.title("Distribution of mean TTFT across all sweep configurations")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ttft_boxplot.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_ttft_p99_vs_max_tokens(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    sns.lineplot(
        data=df,
        x="MaxTokens",
        y="TTFT_p99_ms",
        hue="Framework",
        style="Model",
        markers=True,
        errorbar=("ci", 95),
    )
    ax = plt.gca()
    ut = sorted(df["MaxTokens"].unique())
    if len(ut) > 1:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ut)
        ax.set_xticklabels([str(int(t)) for t in ut])
    plt.xlabel("Max new tokens")
    plt.ylabel("TTFT p99 (ms)")
    plt.title("Tail latency (p99) vs max generated tokens")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ttft_p99_vs_max_tokens.png", dpi=300, bbox_inches="tight")
    plt.close()


def _heatmap_ttft_for_model(df: pd.DataFrame, model_name: str, out_name: str) -> None:
    sub = df[df["Model"] == model_name].copy()
    if sub.empty:
        return
    pivot = (
        sub.groupby(["Temperature", "MaxTokens"], as_index=False)["TTFT_mean_ms"]
        .mean()
        .pivot(index="Temperature", columns="MaxTokens", values="TTFT_mean_ms")
        .sort_index()
    )
    plt.figure(figsize=(8, 5))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", cbar_kws={"label": "TTFT mean (ms)"})
    plt.title(f"Mean TTFT: Temperature × Max tokens ({model_name})")
    plt.xlabel("Max tokens")
    plt.ylabel("Temperature")
    plt.tight_layout()
    plt.savefig(FIG_DIR / out_name, dpi=300, bbox_inches="tight")
    plt.close()


def plot_throughput_heatmap(df: pd.DataFrame) -> None:
    pivot = (
        df.groupby(["Temperature", "MaxTokens"], as_index=False)["Throughput_tps"]
        .mean()
        .pivot(index="Temperature", columns="MaxTokens", values="Throughput_tps")
        .sort_index()
    )
    plt.figure(figsize=(8, 5))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", cbar_kws={"label": "tok/s"})
    plt.title("Mean throughput: Temperature × Max tokens (all models & frameworks)")
    plt.xlabel("Max tokens")
    plt.ylabel("Temperature")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "throughput_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_vllm_hf_speedup(df: pd.DataFrame) -> None:
    """Ratio HF_TTFT / VLLM_TTFT for matched configs (same model, temp, max, warmup)."""
    rows = []
    keys = ["Model", "Temperature", "MaxTokens", "Warmup"]
    for model in df["Model"].unique():
        d_m = df[df["Model"] == model]
        vllm = d_m[d_m["Framework"] == "VLLM"].set_index(keys)
        hf = d_m[d_m["Framework"] == "HF"].set_index(keys)
        common = vllm.index.intersection(hf.index)
        for idx in common:
            t_v = vllm.loc[idx, "TTFT_mean_ms"]
            t_h = hf.loc[idx, "TTFT_mean_ms"]
            if pd.notna(t_v) and pd.notna(t_h) and t_v > 0:
                rows.append(
                    {
                        "Model": idx[0] if isinstance(idx, tuple) else model,
                        "ratio": float(t_h) / float(t_v),
                    }
                )
    if not rows:
        plt.figure()
        plt.text(0.5, 0.5, "No matched VLLM/HF pairs", ha="center")
        plt.savefig(FIG_DIR / "vllm_vs_hf_speedup.png", dpi=300, bbox_inches="tight")
        plt.close()
        return
    rat = pd.DataFrame(rows)
    plt.figure(figsize=(7, 5))
    order = ["Qwen2.5-7B", "Llama-3.1-8B"]
    order = [m for m in order if m in rat["Model"].values]
    sns.barplot(data=rat, x="Model", y="ratio", order=order, errorbar="sd", capsize=0.1)
    plt.axhline(1.0, color="gray", linestyle="--", label="parity")
    plt.ylabel("HF TTFT / VLLM TTFT (>1: vLLM faster first token)")
    plt.title("Matched-config TTFT ratio: HuggingFace vs vLLM")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "vllm_vs_hf_speedup.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_ttft_std_comparison(df: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 5))
    df2 = df.copy()
    df2["Group"] = df2["Framework"] + "\n" + df2["Model"]
    sns.barplot(data=df2, x="Group", y="TTFT_std_ms", errorbar="sd", hue="Framework")
    plt.ylabel("TTFT std dev (ms)")
    plt.xlabel("")
    plt.title("Run-to-run variability of TTFT (std) by framework and model")
    plt.xticks(rotation=0)
    plt.legend(title="Framework", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ttft_std_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def compute_summary_tables(df: pd.DataFrame) -> dict:
    best_ttft = df.loc[df["TTFT_mean_ms"].idxmin()]
    best_tput = df.loc[df["Throughput_tps"].idxmax()]
    worst_ttft = df.loc[df["TTFT_mean_ms"].idxmax()]

    by_fw_model = (
        df.groupby(["Framework", "Model"], as_index=False)
        .agg(
            TTFT_mean=("TTFT_mean_ms", "mean"),
            TTFT_std=("TTFT_mean_ms", "std"),
            Throughput_mean=("Throughput_tps", "mean"),
            Throughput_std=("Throughput_tps", "std"),
            n=("TTFT_mean_ms", "count"),
        )
        .round(2)
    )

    return {
        "best_ttft": best_ttft,
        "best_tput": best_tput,
        "worst_ttft": worst_ttft,
        "by_fw_model": by_fw_model,
        "n_runs": len(df),
    }


def _fig(path: str, alt: str) -> str:
    """HTML image block for GitHub README (renders full-width reliably)."""
    return f'<p align="center"><img src="{path}" alt="{alt}" width="92%"/></p>\n'


def build_report_markdown(summary: dict) -> str:
    """Build README report body (HTML images + markdown tables)."""
    n = summary["n_runs"]
    b = summary["best_ttft"]
    p = summary["best_tput"]
    w = summary["worst_ttft"]
    tbl = summary["by_fw_model"]

    try:
        tbl_md = tbl.to_markdown(index=False)
    except ImportError:
        tbl_md = tbl.to_string(index=False)

    return f"""**Generated from:** `results/`  
**Runs analyzed:** {n}

### Executive summary

This report summarizes a full parameter sweep comparing **vLLM** and **HuggingFace Transformers** on two quantized instruction models: **Qwen2.5-7B** (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`) and **Llama-3.1-8B** (`unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`).  
Metrics: **time to first token (TTFT)** and **decode throughput** (tokens/s) over 62 prompts per run.

Sweep dimensions: **max new tokens** {{128, 256, 512, 1024, 2048}}, **warmup** {{5, 10}}, **temperature** {{0.0, 0.2, …, 1.0}}.

#### Best configurations (global)

| Metric | Value | Framework | Model | Temp | Max tokens | Warmup |
|--------|------:|------------|-------|-----:|-----------:|-------:|
| **Lowest mean TTFT** | {b['TTFT_mean_ms']:.2f} ms | {b['Framework']} | {b['Model']} | {b['Temperature']} | {int(b['MaxTokens'])} | {int(b['Warmup'])} |
| **Highest throughput** | {p['Throughput_tps']:.2f} tok/s | {p['Framework']} | {p['Model']} | {p['Temperature']} | {int(p['MaxTokens'])} | {int(p['Warmup'])} |
| **Highest mean TTFT** (slowest first token) | {w['TTFT_mean_ms']:.2f} ms | {w['Framework']} | {w['Model']} | {w['Temperature']} | {int(w['MaxTokens'])} | {int(w['Warmup'])} |

#### Aggregate by framework × model

{tbl_md}

---

### Figures

#### 1. TTFT vs temperature

Faceted by framework and model. Sampling temperature mainly affects stochasticity of outputs; TTFT trends show any systematic interaction with prefill/scheduling.

{_fig("report/figures/ttft_vs_temperature.png", "TTFT vs temperature")}

#### 2. Throughput vs max tokens

Longer generations change batching and memory behavior; throughput often stabilizes or shifts as max tokens grow.

{_fig("report/figures/throughput_vs_max_tokens.png", "Throughput vs max tokens")}

#### 3. Throughput vs warmup

Warmup runs prime caches and CUDA graphs (where applicable).

{_fig("report/figures/throughput_vs_warmup.png", "Throughput vs warmup")}

#### 4. TTFT distribution (boxplot)

Spread of **mean TTFT** across all sweep points — useful for comparing overall latency regimes between stacks.

{_fig("report/figures/ttft_boxplot.png", "TTFT boxplot")}

#### 5. Tail latency: TTFT p99 vs max tokens

p99 captures worst-case first-token delay among prompts in the batch.

{_fig("report/figures/ttft_p99_vs_max_tokens.png", "TTFT p99 vs max tokens")}

#### 6–7. TTFT heatmaps (Qwen vs Llama)

Mean TTFT over frameworks and warmups for each **temperature × max tokens** cell.

{_fig("report/figures/ttft_heatmap_qwen.png", "TTFT heatmap Qwen")}
{_fig("report/figures/ttft_heatmap_llama.png", "TTFT heatmap Llama")}

#### 8. Throughput heatmap

Mean throughput over all frameworks and models.

{_fig("report/figures/throughput_heatmap.png", "Throughput heatmap")}

#### 9. HF / vLLM TTFT ratio (matched configs)

For each overlapping configuration, ratio = **HF TTFT ÷ vLLM TTFT**. Values **above 1** mean vLLM achieves lower (better) mean TTFT than HF for that setting.

{_fig("report/figures/vllm_vs_hf_speedup.png", "HF vs vLLM TTFT ratio")}

#### 10. TTFT variability (std dev)

Lower std indicates more consistent first-token latency across prompts.

{_fig("report/figures/ttft_std_comparison.png", "TTFT std comparison")}

---

### Analysis

1. **Framework:** vLLM and HF exhibit different TTFT distributions; the boxplots and ratio figure quantify how often one stack leads on first-token latency for equivalent configs.
2. **Max tokens:** Throughput and p99 TTFT trends vs max tokens show scaling behavior as generation length increases (memory bandwidth vs batching).
3. **Temperature:** Heatmaps and line plots show whether prefill/sampling setup interacts with temperature in practice.
4. **Warmup:** Bar chart summarizes whether 5 vs 10 warmup iterations materially changed observed throughput in this harness.

---

### Conclusions

- **Throughput-focused serving:** Prefer configurations at the **peak throughput** row in the summary table; validate p99 TTFT if tail latency matters for UX.
- **Latency-sensitive (first token):** Use the **lowest TTFT** configuration; compare HF vs vLLM per model using the ratio plot for your target hardware.
- **Reproducibility:** Reported sweeps are on a **single-GPU** run with fixed prompt set (62 prompts); absolute numbers will shift with GPU model, driver, and vLLM/HF versions.

---

*This section is auto-generated. Regenerate with:* `python generate_report.py`
"""


def sync_readme_report(summary: dict) -> None:
    """Replace content between README markers with the same analysis (no duplicate H1)."""
    readme_path = REPO_ROOT / "README.md"
    if not readme_path.is_file():
        return
    text = readme_path.read_text()
    if README_MARKER_START not in text or README_MARKER_END not in text:
        print("Note: README.md missing report markers; skipping README sync.", file=sys.stderr)
        return
    i0 = text.index(README_MARKER_START) + len(README_MARKER_START)
    i1 = text.index(README_MARKER_END)
    inner = build_report_markdown(summary)
    new_text = text[:i0] + "\n\n" + inner.strip() + "\n\n" + text[i1:]
    readme_path.write_text(new_text)
    print("Updated README.md (BENCHMARK_REPORT section).")


def main() -> None:
    if not RESULTS_DIR.is_dir():
        print("Missing results/", file=sys.stderr)
        sys.exit(1)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataframe()
    print(f"Loaded {len(df)} runs.")

    plot_ttft_vs_temperature(df)
    plot_throughput_vs_max_tokens(df)
    plot_throughput_vs_warmup(df)
    plot_ttft_boxplot(df)
    plot_ttft_p99_vs_max_tokens(df)
    _heatmap_ttft_for_model(df, "Qwen2.5-7B", "ttft_heatmap_qwen.png")
    _heatmap_ttft_for_model(df, "Llama-3.1-8B", "ttft_heatmap_llama.png")
    plot_throughput_heatmap(df)
    plot_vllm_hf_speedup(df)
    plot_ttft_std_comparison(df)

    summary = compute_summary_tables(df)
    sync_readme_report(summary)

    write_latex_report(summary)
    print(f"Wrote {REPORT_DIR / 'main.tex'} and updated README.md")


def write_latex_report(summary: dict) -> None:
    """Emit article-class LaTeX (no IEEEtran dependency; compiles with base TeX Live)."""
    n = summary["n_runs"]
    tbl = summary["by_fw_model"]
    b = summary["best_ttft"]
    p = summary["best_tput"]
    lines = []
    for i in range(len(tbl)):
        row = tbl.loc[i]
        lines.append(
            f"{row['Framework']} & {row['Model']} & {row['TTFT_mean']:.2f} & "
            f"{row['TTFT_std']:.2f} & {row['Throughput_mean']:.2f} & {int(row['n'])} \\\\"
        )
    rows_tex = "\n        ".join(lines)

    tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{booktabs}
\usepackage{hyperref}
\begin{document}
\title{Comparative Inference Benchmark: vLLM vs HuggingFace Transformers\\
on Qwen2.5-7B and Llama-3.1-8B}
\author{Benchmark Report (auto-generated)}
\date{\today}
\maketitle
\begin{abstract}
We report a large parameter sweep measuring time-to-first-token (TTFT) and decode throughput
for two quantized instruction-tuned models under vLLM and HuggingFace Transformers.
The study varies maximum new tokens, sampling temperature, and warmup iterations across
""" + str(n) + r""" benchmark runs on a fixed prompt suite (62 prompts per run).
\end{abstract}
\section{Introduction}
Efficient LLM deployment requires choosing both a model and an inference stack.
This report compares vLLM and HuggingFace Transformers for TTFT and throughput under identical
sweep parameters.
\section{Methodology}
\textbf{Models:} Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (4-bit, Unsloth builds).

\textbf{Frameworks:} vLLM and HuggingFace Transformers.

\textbf{Sweep:} max tokens $\in\{128,256,512,1024,2048\}$, warmup $\in\{5,10\}$,
temperature $\in\{0.0,0.2,\ldots,1.0\}$.

\textbf{Metrics:} mean/std/p50/p99 TTFT (ms); mean throughput (tokens/s).
\section{Results}
\subsection{Aggregate performance}
\begin{table}[ht]
\centering
\caption{Mean TTFT and throughput by framework and model}
\begin{tabular}{llrrrr}
\toprule
Framework & Model & TTFT mean (ms) & TTFT agg.\ std & Tput mean & $n$ \\
\midrule
""" + rows_tex + r"""
\bottomrule
\end{tabular}
\end{table}

Best mean TTFT: """ + f"{b['TTFT_mean_ms']:.2f}" + r"""~ms (""" + f"{b['Framework']}, {b['Model']}" + r""").
Best throughput: """ + f"{p['Throughput_tps']:.2f}" + r"""~tok/s (""" + f"{p['Framework']}, {p['Model']}" + r""").
\subsection{Figures}
\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figures/ttft_vs_temperature.png}
\caption{TTFT vs temperature (faceted).}
\end{figure}
\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figures/throughput_vs_max_tokens.png}
\caption{Throughput vs max new tokens.}
\end{figure}
\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figures/throughput_vs_warmup.png}
\caption{Throughput vs warmup.}
\end{figure}
\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figures/ttft_boxplot.png}
\caption{TTFT distribution across configurations.}
\end{figure}
\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figures/ttft_p99_vs_max_tokens.png}
\caption{p99 TTFT vs max tokens.}
\end{figure}
\begin{figure}[ht]
\centering
\includegraphics[width=0.48\linewidth]{figures/ttft_heatmap_qwen.png}
\hfill
\includegraphics[width=0.48\linewidth]{figures/ttft_heatmap_llama.png}
\caption{TTFT heatmaps for Qwen (left) and Llama (right).}
\end{figure}
\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figures/throughput_heatmap.png}
\caption{Mean throughput heatmap.}
\end{figure}
\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figures/vllm_vs_hf_speedup.png}
\caption{Matched-config HF/vLLM TTFT ratio.}
\end{figure}
\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figures/ttft_std_comparison.png}
\caption{TTFT standard deviation by stack.}
\end{figure}
\section{Discussion}
Differences in TTFT between frameworks reflect scheduling, batching, and overhead.
Throughput trends versus max tokens reflect memory bandwidth and generation length.
\section{Conclusion}
This sweep provides a comparison grid for vLLM vs HF on two instruction models.
\section*{Acknowledgment}
Figures generated by \texttt{generate\_report.py} from JSON outputs in \texttt{results/}.
\bibliographystyle{plain}
\begin{thebibliography}{1}
\bibitem{vllm} vLLM development team, ``vLLM,'' \url{https://github.com/vllm-project/vllm}, 2024.
\bibitem{hf} T. Wolf et al., ``Transformers,'' \url{https://github.com/huggingface/transformers}, 2020.
\end{thebibliography}
\end{document}
"""
    (REPORT_DIR / "main.tex").write_text(tex)


if __name__ == "__main__":
    main()
