#!/usr/bin/env python3
"""
analyze.py - Parse JSON results from the parameter sweep benchmark
             and generate comparative graphs using Seaborn/Matplotlib.
"""
import json
import logging
import sys
from pathlib import Path

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    print("❌ Missing dependencies! Run: pip install pandas matplotlib seaborn")
    sys.exit(1)

# Configure plot style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def main():
    results_dir = Path("results")
    if not results_dir.exists():
        print("❌ 'results/' directory not found. Have you run the sweep?")
        sys.exit(1)

    analysis_dir = Path("analysis")
    analysis_dir.mkdir(exist_ok=True)

    records = []
    
    # Parse all JSONs
    for p in results_dir.glob("bench_*.json"):
        try:
            data = json.loads(p.read_text())
            cfg = data.get("config", {})
            records.append({
                "Framework": data["framework"].upper(),
                "Model": data["model"].split("/")[-1], # keep basename
                "TTFT Mean (ms)": data.get("ttft_mean_ms"),
                "Throughput (tok/s)": data.get("throughput_mean_tps"),
                "Max Tokens": cfg.get("max_tokens"),
                "Temperature": cfg.get("temperature"),
                "Warmup": cfg.get("num_warmup"),
            })
        except Exception as e:
            print(f"Skipping {p.name}: {e}")

    if not records:
        print("❌ No valid benchmark JSONs found in 'results/'.")
        sys.exit(1)

    df = pd.DataFrame(records).dropna()
    print(f"📊 Loaded {len(df)} benchmark runs for analysis.")

    if len(df) == 0:
        print("❌ No valid data could be constructed from JSONs. Exiting.")
        sys.exit(1)

    # 1. TTFT vs Temperature
    plt.figure()
    sns.lineplot(data=df, x="Temperature", y="TTFT Mean (ms)", hue="Framework", style="Model", markers=True)
    plt.title("First Token Time (TTFT) vs Temperature")
    plt.savefig(analysis_dir / "ttft_vs_temp.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Throughput vs Warmup
    plt.figure()
    sns.barplot(data=df, x="Warmup", y="Throughput (tok/s)", hue="Framework", errorbar=None)
    plt.title("Serving Throughput by Warmup Iterations")
    plt.savefig(analysis_dir / "throughput_vs_warmup.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Throughput vs Max Tokens
    plt.figure()
    sns.lineplot(data=df, x="Max Tokens", y="Throughput (tok/s)", hue="Framework", style="Model", markers=True)
    plt.title("Sustained Throughput vs Max Generated Tokens")
    # Log scale X for better viewing powers of 2 (if we have varied max token sizes)
    unique_tokens = sorted(df["Max Tokens"].unique())
    if len(unique_tokens) > 1:
        plt.xscale('log', base=2)
        plt.xticks(unique_tokens, [str(int(t)) for t in unique_tokens])
    plt.savefig(analysis_dir / "throughput_vs_max_tokens.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Framework Comparison Heatmap or Boxplot (Distribution of TTFT across frameworks)
    plt.figure()
    sns.boxplot(data=df, x="Framework", y="TTFT Mean (ms)", hue="Model")
    plt.title("TTFT Distribution Across Frameworks and Models (All configs)")
    plt.savefig(analysis_dir / "ttft_framework_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Find the absolute best config for TTFT and Throughput
    best_ttft = df.loc[df['TTFT Mean (ms)'].idxmin()]
    best_tput = df.loc[df['Throughput (tok/s)'].idxmax()]

    print("\n🏆 Absolute Best Configurations:")
    print("-------------------------------------")
    print("🌟 Best First Token Time (TTFT):")
    print(f"   Value:       {best_ttft['TTFT Mean (ms)']} ms")
    print(f"   Framework:   {best_ttft['Framework']}")
    print(f"   Model:       {best_ttft['Model']}")
    print(f"   Config:      Temp={best_ttft['Temperature']}, MaxTokens={best_ttft['Max Tokens']}, Warmup={best_ttft['Warmup']}")
    
    print("\n🌟 Best Throughput:")
    print(f"   Value:       {best_tput['Throughput (tok/s)']} tok/s")
    print(f"   Framework:   {best_tput['Framework']}")
    print(f"   Model:       {best_tput['Model']}")
    print(f"   Config:      Temp={best_tput['Temperature']}, MaxTokens={best_tput['Max Tokens']}, Warmup={best_tput['Warmup']}")

    print(f"\n✅ All graphs successfully saved to {analysis_dir}/")

if __name__ == "__main__":
    main()
