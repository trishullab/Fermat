#!/bin/bash

# Simple script to run exactly 4 FunSearch experiments using ff_funsearch-mid config
# Waits for all 4 to complete before finishing

set -e

echo "Starting 4 FunSearch experiments using ff_funsearch-mid config"
echo "All 4 will run in parallel and we'll wait for completion"
echo "=================================================================="

# Configuration
NUM_EXPERIMENTS=4
AGGREGATION_SCRIPT="scripts/aggregate_funsearch_results.py"

# Check if the aggregation script exists
if [ ! -f "$AGGREGATION_SCRIPT" ]; then
    echo "Error: Aggregation script not found at $AGGREGATION_SCRIPT"
    echo "Please ensure the aggregation script exists."
    exit 1
fi

# Ensure aggregation script is executable
chmod +x "$AGGREGATION_SCRIPT"

# Create timestamp for this run
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_BASE_DIR="outputs/ff_funsearch_mid_4_experiments_${TIMESTAMP}"

echo "Output will be organized under: $OUTPUT_BASE_DIR"
echo "Starting $NUM_EXPERIMENTS experiments..."

# Array to store experiment directories
EXPERIMENT_DIRS=()

# Launch all 4 experiments
for i in $(seq 1 $NUM_EXPERIMENTS)
do
    echo "Launching experiment $i of $NUM_EXPERIMENTS..."
    
    # Run ff_funsearch-mid config directly
    (cd "$(dirname "$0")/.." && \
     nohup poetry run python -m frame.funsearch.main \
       --config-name ff_funsearch-mid \
       > "experiment_${i}.log" 2>&1 &)
    
    # Small delay between launches
    if [ "$i" -lt "$NUM_EXPERIMENTS" ]; then
        sleep 5
    fi
done

echo "All $NUM_EXPERIMENTS experiments launched. Waiting for completion..."

# Wait for all background jobs to complete
while [ $(jobs -r | wc -l) -gt 0 ]; do
    running_count=$(jobs -r | wc -l)
    echo "Still running: $running_count experiments..."
    sleep 60
done

echo "All $NUM_EXPERIMENTS experiments completed!"

# Find the experiment directories (most recent 4 directories)
RECENT_DIRS=$(find outputs/funsearch_runs -maxdepth 2 -type d -name "*" | sort | tail -n $NUM_EXPERIMENTS)
for dir in $RECENT_DIRS; do
    EXPERIMENT_DIRS+=("$dir")
done

echo "Found experiment directories:"
for dir in "${EXPERIMENT_DIRS[@]}"; do
    echo "  - $dir"
done

# Create aggregation output directory
AGGREGATION_OUTPUT_DIR="$OUTPUT_BASE_DIR/aggregation_results"
mkdir -p "$AGGREGATION_OUTPUT_DIR"

echo ""
echo "Aggregating results..."
echo "===================="

# Run the aggregation script
python "$AGGREGATION_SCRIPT" "${EXPERIMENT_DIRS[@]}" --output-dir "$AGGREGATION_OUTPUT_DIR" --plot

echo ""
echo "Experiment batch completed!"
echo "=========================="
echo "Individual experiment results:"
for dir in "${EXPERIMENT_DIRS[@]}"; do
    echo "  - $dir"
done
echo ""
echo "Aggregated results:"
echo "  - $AGGREGATION_OUTPUT_DIR/aggregation_summary.txt"
echo "  - $AGGREGATION_OUTPUT_DIR/convergence_curves.png"
echo ""
echo "Summary:"
echo "  - Total experiments: $NUM_EXPERIMENTS"
echo "  - Config: ff_funsearch-mid"
echo "  - Iterations per experiment: 64"
echo "  - Island reset frequency: 10 iterations"
echo "  - Evaluation episodes: 16"
echo "  - Evaluation timeout: 60 seconds"

