#!/bin/bash

# Script to run all finite field FunSearch experiments concurrently using screen sessions
# This allows running multiple experiments on a cluster without a job scheduler

set -e

echo "Starting all finite field FunSearch experiments concurrently..."
echo "============================================================"

# Array of all finite field FunSearch experiments
experiments=(
    "ff_run_funsearch_no_abstraction"
    # "ff_run_funsearch_with_abstraction"
)

# Function to start an experiment in a screen session
start_experiment() {
    local experiment=$1
    local screen_name="${experiment}"
    
    echo "Starting $experiment in screen session: $screen_name"
    
    # Create a new screen session and run the experiment
    screen -dmS "$screen_name" bash -c "
        echo 'Starting $experiment at $(date)'
        cd $(pwd)
        ./scripts/${experiment}.sh
        echo 'Finished $experiment at $(date)'
        # Keep screen session open for 10 seconds to see the final output
        sleep 10
    "
    
    echo "Started $experiment in screen session: $screen_name"
}

# Kill any existing ff_run_funsearch screen sessions
echo "Cleaning up any existing ff_run_funsearch screen sessions..."
screen -ls | grep ff_run_funsearch_ | awk '{print $1}' | xargs -I {} screen -S {} -X quit 2>/dev/null || true

# Start all experiments
for experiment in "${experiments[@]}"; do
    start_experiment "$experiment"
    # Small delay between starting sessions
    sleep 2
done

echo ""
echo "All FunSearch experiments started!"
echo "=================================="
echo "Screen sessions created:"
for experiment in "${experiments[@]}"; do
    echo "  - ${experiment}"
done

echo ""
echo "To monitor progress, run:"
echo "  screen -ls"
echo ""
echo "To attach to a specific session:"
echo "  screen -r <experiment_name>"
echo ""
echo "To list all screen sessions:"
echo "  screen -ls"
echo ""
echo "To kill all ff_run_funsearch sessions:"
echo "  for s in \$(screen -ls | grep ff_run_funsearch_ | awk '{print \$1}'); do screen -S \$s -X quit; done" 