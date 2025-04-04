#!/bin/bash
# Script to run an experiment with a standard policy (not interestingness-guided)

echo "Running experiment with standard policy (concept_biased_random)..."

# Go to the project root directory
cd "$(dirname "$0")/.."

# Run the experiment with a standard policy
# Note: Using _target_ parameter to specify policy class instead of just policy=concept_biased_random
python -m frame.run_succ_zero_with_theory_builder \
  experiment.max_steps=5 \
  "policy._target_=frame.policies.concept_biased_random_policy.ConceptBiasedRandomPolicy" \
  "policy.temperature=1.0"

echo "Experiment completed!" 