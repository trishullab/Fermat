#!/bin/bash
# Script to run an experiment with a standard policy (not interestingness-guided)

echo "Running experiment with interestingness-guided policy with the comprehensibility interestingness function..."

# Go to the project root directory
cd "$(dirname "$0")/.."

# Run the experiment with the standard policy config
python -m frame.theory_builder \
  --config-name succ_zero_standard_experiment \
  experiment.num_episodes=100 \
  ++policy.params.interestingness_function_path="/frame/interestingness/learning/baselines/hr_comprehensibility.py"


echo "Experiment completed!" 