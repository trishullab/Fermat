#!/bin/bash
# Script to monitor all finite field HR experiments

echo "Monitoring finite field HR experiments..."
echo "========================================"

# List of all HR experiments
experiments=(
    "ff_hr_comprehensibility_100_episodes"
    "ff_hr_parsimony_100_episodes"
    "ff_hr_productivity_100_episodes"
    "ff_hr_applicability_100_episodes"
    "ff_hr_equal_weight_100_episodes"
    "ff_hr_novelty_100_episodes"
    "ff_hr_weighted_by_perf_100_episodes"
    "ff_all_zero_100_episodes"
)

echo ""
echo "Screen Sessions Status:"
echo "----------------------"
screen -ls | grep ff_hr_ || echo "No ff_hr screen sessions found"

echo ""
echo "Process Status:"
echo "---------------"
for experiment in "${experiments[@]}"; do
    # Check if the process is running
    if pgrep -f "${experiment}.sh" > /dev/null; then
        echo "✓ $experiment: RUNNING"
    else
        echo "✗ $experiment: NOT RUNNING"
    fi
done

echo ""
echo "Recent Output Files (last 10 lines of each):"
echo "--------------------------------------------"
for experiment in "${experiments[@]}"; do
    # Look for output files in the outputs directory
    output_dir="outputs"
    if [ -d "$output_dir" ]; then
        # Find the most recent output file for this experiment
        latest_file=$(find "$output_dir" -name "*${experiment}*" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
        if [ -n "$latest_file" ] && [ -f "$latest_file" ]; then
            echo ""
            echo "=== $experiment ==="
            echo "File: $latest_file"
            echo "Last 10 lines:"
            tail -10 "$latest_file" 2>/dev/null || echo "Could not read file"
        fi
    fi
done

echo ""
echo "Quick Commands:"
echo "---------------"
echo "  - List all screen sessions: screen -ls"
echo "  - Attach to a session: screen -r ff_hr_<experiment_name>"
echo "  - Kill all ff_hr sessions: for s in \$(screen -ls | grep ff_hr_ | awk '{print \$1}'); do screen -S \$s -X quit; done"
echo "  - Monitor this script: watch -n 30 ./scripts/monitor_ff_hr_experiments.sh" 