#!/bin/bash
# Script to run FunSearch experiment with 16 rollouts (episodes)

echo "Running FunSearch experiment with 16 rollouts..."

# Go to the project root directory
cd "$(dirname "$0")/.."

echo "Running with 16 rollouts per experiment..."

# Run the FunSearch main script using Hydra overrides
# Override the evaluation episodes to 16
nohup python -m frame.funsearch.main \
  --config-name funsearch-test \
  frame.evaluation_episodes_M=16 \
  frame.evaluation_timeout_seconds=120 \
  iterations=24 \
  > funsearch_16_rollouts.log 2>&1 &

echo "FunSearch experiment with 16 rollouts started!"
echo "Results will be saved in Hydra output directory."
echo "Log file: funsearch_16_rollouts.log"
