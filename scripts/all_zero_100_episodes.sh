#!/bin/bash
# Script to run an experiment with a standard policy (not interestingness-guided)

echo "Running experiment with interestingness-guided policy with the all-zero interestingness function..."

# Go to the project root directory
cd "$(dirname "$0")/.."

# Run the experiment with the standard policy config
python -m frame.theory_builder \
  --config-name biased_policy_experiment \
  experiment.num_episodes=1 \
  experiment.max_steps=200 \
  experiment.episode_timeout_seconds=90 \
  experiment.num_workers=1 \
  z3_usage.use_z3_prover=true \
  z3_usage.use_z3_example_search=true \
  ++policy.params.interestingness_function_path="frame/interestingness/learning/baselines/all_zero.py"


echo "Experiment completed!" 