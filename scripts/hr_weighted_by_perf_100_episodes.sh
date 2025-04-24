#!/bin/bash
# Script to run an experiment with a standard policy (not interestingness-guided)

echo "Running experiment with interestingness-guided policy with the weighted-by-performance interestingness function of HR measures..."

# Go to the project root directory
cd "$(dirname "$0")/.."

# TODO(George; 4/23): Add the path once the weights have been decided by the other experiments.
# Run the experiment with the standard policy config
python -m frame.theory_builder \
  --config-name succ_zero_standard_experiment \
  experiment.num_episodes=100 \
  ++policy.params.interestingness_function_path=""


echo "Experiment completed!" 