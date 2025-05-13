#!/bin/bash
# Script to run an experiment with a standard policy (not interestingness-guided)

echo "Running experiment with interestingness-guided policy with the applicability interestingness function..."

# Go to the project root directory
cd "$(dirname "$0")/.."

# Run the experiment with the standard policy config
python -m frame.theory_builder \
  --config-name succ_zero_standard_experiment \
  experiment.num_episodes=20 \
  experiment.num_workers=4 \
  experiment.max_steps=500 \
  ++policy.params.interestingness_function_path="frame/interestingness/learning/baselines/ground_truths.py"


echo "Experiment completed!" 


#   z3_usage.use_z3_prover=true \
#   z3_usage.use_z3_example_search=true \