#!/bin/bash

# Script to run all finite field HR experiments concurrently using screen sessions
# This allows running multiple experiments on a cluster without a job scheduler

set -e

echo "Starting all finite field HR experiments concurrently..."
echo "======================================================"

# Array of all finite field HR experiments
experiments=(
    # "ff_hr_comprehensibility_100_episodes"
    # "ff_hr_parsimony_100_episodes"
    # "ff_hr_productivity_100_episodes"
    # "ff_hr_applicability_100_episodes"
    "ff_hr_equal_weight_100_episodes"
    # "ff_hr_novelty_100_episodes"
    # "ff_hr_weighted_by_perf_100_episodes"
    "ff_all_zero_100_episodes"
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

# Kill any existing ff_hr screen sessions
echo "Cleaning up any existing ff_hr screen sessions..."
screen -ls | grep ff_hr_ | awk '{print $1}' | xargs -I {} screen -S {} -X quit 2>/dev/null || true
screen -ls | grep ff_all_zero_100_episodes | awk '{print $1}' | xargs -I {} screen -S {} -X quit 2>/dev/null || true

# Start all experiments
for experiment in "${experiments[@]}"; do
    start_experiment "$experiment"
    # Small delay between starting sessions
    sleep 2
done

echo ""
echo "All experiments started!"
echo "======================="
echo "Screen sessions created:"
for experiment in "${experiments[@]}"; do
    echo "  - ${experiment}"
done

echo ""
echo "To monitor progress, run:"
echo "  ./scripts/monitor_ff_hr_experiments.sh"
echo ""
echo "To attach to a specific session:"
echo "  screen -r <experiment_name>"
echo ""
echo "To list all screen sessions:"
echo "  screen -ls" 