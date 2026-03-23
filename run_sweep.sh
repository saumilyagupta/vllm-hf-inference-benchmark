#!/bin/bash
# run_sweep.sh - Orchestrates a parameter sweep for the inference benchmark

# Variables
MODELS=("qwen" "llama")
FRAMEWORKS=("vllm" "hf")
MAX_TOKENS=(128 256 512 1024 2048)
WARMUPS=(5 10)
TEMPERATURES=(0.0 0.2 0.4 0.6 0.8 1.0)
GPU=6

mkdir -p results

echo "🚀 Starting Full Parameter Sweep..."

for model in "${MODELS[@]}"; do
    for fw in "${FRAMEWORKS[@]}"; do
        for mt in "${MAX_TOKENS[@]}"; do
            for w in "${WARMUPS[@]}"; do
                for t in "${TEMPERATURES[@]}"; do
                    # Run the benchmark
                    echo "================================================================"
                    echo "Running: $fw x $model | temp=$t warmup=$w max_tokens=$mt"
                    echo "================================================================"
                    
                    python benchmark.py \
                        --framework "$fw" \
                        --model "$model" \
                        --gpu $GPU \
                        --max-tokens $mt \
                        --warmup $w \
                        --temperature $t \
                        --gpu-util 0.70
                        
                    if [ $? -ne 0 ]; then
                        echo "❌ Run failed for $fw $model. Continuing to next..."
                    fi
                done
            done
        done
    done
done

echo "✅ Sweep complete! Results saved to results/ directory."
echo "Run 'python analyze.py' to generate graphs."
