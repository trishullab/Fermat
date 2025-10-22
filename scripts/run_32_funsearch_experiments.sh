#!/bin/bash

# Script to run 4 FunSearch experiments in parallel and aggregate results
# Each experiment runs with 16 rollouts (episodes)

set -e

echo "Starting $TOTAL_EXPERIMENTS FunSearch experiments in $NUM_BATCHES batches of $NUM_PARALLEL_RUNS..."
echo "Each experiment runs with 16 rollouts"
echo "=================================================================="

# Configuration
NUM_PARALLEL_RUNS=4        # Run 4 experiments in parallel per batch
TOTAL_EXPERIMENTS=32       # Total experiments we want to run
NUM_BATCHES=$((TOTAL_EXPERIMENTS / NUM_PARALLEL_RUNS))  # 8 batches of 4
FUNSEARCH_SCRIPT="scripts/run_funsearch_16_rollouts.sh"
AGGREGATION_SCRIPT="scripts/aggregate_funsearch_results.py"

# Check if the FunSearch script exists
if [ ! -f "$FUNSEARCH_SCRIPT" ]; then
    echo "Error: FunSearch script not found at $FUNSEARCH_SCRIPT"
    echo "Please create the script first or modify this path."
    exit 1
fi

# Ensure scripts are executable
chmod +x "$FUNSEARCH_SCRIPT"
chmod +x "$AGGREGATION_SCRIPT"

# Create timestamp for this batch
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR="outputs/funsearch_parallel_run_${TIMESTAMP}"

echo "Output will be organized under: $OUTPUT_BASE_DIR"
echo "Starting $NUM_PARALLEL_RUNS parallel experiments..."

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
        
        # Each experiment will create its own Hydra output directory
        (bash "$FUNSEARCH_SCRIPT" &)
        
        # Small delay between launches
        if [ "$i" -lt "$NUM_PARALLEL_RUNS" ]; then
            sleep 2
        fi
    done
    
    echo "Batch $batch_num: All $NUM_PARALLEL_RUNS experiments launched. Waiting for completion..."
    wait
    
    echo "Batch $batch_num completed!"
    
    # Find the experiment directories from this batch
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
echo "  - Rollouts per experiment: 16"
echo "  - Total rollouts: $((TOTAL_EXPERIMENTS * 16))"
