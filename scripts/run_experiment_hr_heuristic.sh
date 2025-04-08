#!/bin/bash
# Script to run an experiment with the HR heuristic policy
echo "Running experiment with HR interestingness measures..."

# Enable interestingness debugging output
export INTERESTINGNESS_DEBUG=1

# Go to the project root directory
cd "$(dirname "$0")/.."

# Run the experiment with the HR configuration
python -m frame.theory_builder \
  --config-name succ_zero_heuristic_experiment

echo "Experiment completed!" 