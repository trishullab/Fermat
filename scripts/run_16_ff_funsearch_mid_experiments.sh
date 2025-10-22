#!/bin/bash

# Script to run 16 FunSearch experiments using ff_funsearch-mid config
# Runs in 4 batches of 4 parallel experiments each
# Automatically aggregates and visualizes results

set -e

echo "Starting 16 FunSearch experiments using ff_funsearch-mid config"
echo "Running in 4 batches of 4 parallel experiments each"
echo "=================================================================="

# Configuration
NUM_PARALLEL_RUNS=4        # Run 4 experiments in parallel per batch
TOTAL_EXPERIMENTS=16       # Total experiments we want to run
NUM_BATCHES=$((TOTAL_EXPERIMENTS / NUM_PARALLEL_RUNS))  # 4 batches of 4
AGGREGATION_SCRIPT="scripts/aggregate_funsearch_results.py"

# Check if the aggregation script exists
if [ ! -f "$AGGREGATION_SCRIPT" ]; then
    echo "Error: Aggregation script not found at $AGGREGATION_SCRIPT"
    echo "Please ensure the aggregation script exists."
    exit 1
fi

# Ensure aggregation script is executable
chmod +x "$AGGREGATION_SCRIPT"

# Create timestamp for this batch
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR="outputs/ff_funsearch_mid_16_experiments_${TIMESTAMP}"

echo "Output will be organized under: $OUTPUT_BASE_DIR"
echo "Starting $NUM_PARALLEL_RUNS parallel experiments per batch..."

# Array to store all experiment directories for later aggregation
ALL_EXPERIMENT_DIRS=()

# Run experiments in batches
for batch_num in $(seq 1 $NUM_BATCHES)
do
    echo ""
    echo "=========================================="
    echo "Starting Batch $batch_num of $NUM_BATCHES"
    echo "=========================================="
    
    # Launch experiments in this batch
    for i in $(seq 1 $NUM_PARALLEL_RUNS)
    do
        experiment_num=$(( (batch_num - 1) * NUM_PARALLEL_RUNS + i ))
        echo "Launching experiment $experiment_num of $TOTAL_EXPERIMENTS..."
        
        # Run ff_funsearch-mid config directly
        (cd "$(dirname "$0")/.." && \
         nohup poetry run python -m frame.funsearch.main \
           --config-name ff_funsearch-mid \
           > "experiment_${experiment_num}.log" 2>&1 &)
        
        # Small delay between launches
        if [ "$i" -lt "$NUM_PARALLEL_RUNS" ]; then
            sleep 3
        fi
    done
    
    echo "Batch $batch_num: All $NUM_PARALLEL_RUNS experiments launched. Waiting for completion..."
    wait
    
    echo "Batch $batch_num completed!"
    
    # Find the experiment directories from this batch (most recent 4 directories)
    RECENT_DIRS=$(find outputs/funsearch_runs -maxdepth 2 -type d -name "*" | sort | tail -n $NUM_PARALLEL_RUNS)
    for dir in $RECENT_DIRS; do
        ALL_EXPERIMENT_DIRS+=("$dir")
    done
    
    echo "Batch $batch_num experiments:"
    for dir in $RECENT_DIRS; do
        echo "  - $dir"
    done
done

echo ""
echo "All $TOTAL_EXPERIMENTS experiments completed!"

echo "Found all $TOTAL_EXPERIMENTS experiment directories:"
for dir in "${ALL_EXPERIMENT_DIRS[@]}"; do
    echo "  - $dir"
done

# Create aggregation output directory
AGGREGATION_OUTPUT_DIR="$OUTPUT_BASE_DIR/aggregation_results"
mkdir -p "$AGGREGATION_OUTPUT_DIR"

echo ""
echo "Aggregating results..."
echo "===================="

# Run the aggregation script
python "$AGGREGATION_SCRIPT" "${ALL_EXPERIMENT_DIRS[@]}" --output-dir "$AGGREGATION_OUTPUT_DIR" --plot

echo ""
echo "Experiment batch completed!"
echo "=========================="
echo "Individual experiment results:"
for dir in "${ALL_EXPERIMENT_DIRS[@]}"; do
    echo "  - $dir"
done
echo ""
echo "Aggregated results:"
echo "  - $AGGREGATION_OUTPUT_DIR/aggregation_summary.txt"
echo "  - $AGGREGATION_OUTPUT_DIR/convergence_curves.png"
echo ""
echo "Summary:"
echo "  - Total experiments: $TOTAL_EXPERIMENTS"
echo "  - Batches: $NUM_BATCHES (each with $NUM_PARALLEL_RUNS experiments)"
echo "  - Config: ff_funsearch-mid"
echo "  - Iterations per experiment: 64"
echo "  - Island reset frequency: 10 iterations"
echo "  - Evaluation episodes: 16"
echo "  - Evaluation timeout: 60 seconds"
