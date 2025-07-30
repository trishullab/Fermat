#!/bin/bash

# Script to monitor finite field FunSearch experiments running in screen sessions

echo "Monitoring finite field FunSearch experiments..."
echo "=============================================="

# Array of all finite field FunSearch experiments
experiments=(
    "ff_run_funsearch_test"
    "ff_run_funsearch_no_abstraction"
    "ff_run_funsearch_with_abstraction"
    "ff_run_funsearch_smaller_budget"
)

echo "Screen Sessions Status:"
echo "----------------------"
screen -ls | grep ff_run_funsearch_ || echo "No ff_run_funsearch screen sessions found"

echo ""
echo "Process Status:"
echo "---------------"

# Check if each experiment is running
for experiment in "${experiments[@]}"; do
    if pgrep -f "${experiment}.sh" > /dev/null; then
        echo "✓ $experiment: RUNNING"
    else
        echo "✗ $experiment: NOT RUNNING"
    fi
done

echo ""
echo "Recent Output Files (last 10 lines of each):"
echo "--------------------------------------------"

# Check for log files in the logs directory
logs_dir="logs"
if [ -d "$logs_dir" ]; then
    for experiment in "${experiments[@]}"; do
        # Look for log files that might contain the experiment name
        log_files=$(find "$logs_dir" -name "*${experiment}*" -type f 2>/dev/null | head -5)
        if [ -n "$log_files" ]; then
            echo ""
            echo "=== $experiment ==="
            for log_file in $log_files; do
                if [ -f "$log_file" ]; then
                    echo "File: $log_file"
                    echo "Last 10 lines:"
                    tail -10 "$log_file" 2>/dev/null || echo "  (Could not read file)"
                    echo ""
                fi
            done
        fi
    done
else
    echo "No logs directory found at $logs_dir"
fi

echo ""
echo "Quick Commands:"
echo "---------------"
echo "  - List all screen sessions: screen -ls"
echo "  - Attach to a session: screen -r <experiment_name>"
echo "  - Kill all ff_run_funsearch sessions: for s in \$(screen -ls | grep ff_run_funsearch_ | awk '{print \$1}'); do screen -S \$s -X quit; done"
echo "  - Monitor this script: watch -n 30 ./scripts/monitor_ff_funsearch_experiments.sh" 