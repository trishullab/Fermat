#!/bin/bash
# Script to run an experiment that generates a new interestingness function with an LLM
# and uses it in a mathematical discovery experiment.

echo "Running experiment with generated interestingness function..."

# Go to the project root directory
cd "$(dirname "$0")/.."

# Fix issue with doubled path in model config file loading
export MODEL_CONFIG_DIR="$(pwd)/frame/configs/models"
export PROMPT_TEMPLATE_DIR="$(pwd)/frame/configs/prompts"

echo "Using model config directory: $MODEL_CONFIG_DIR"
echo "Using prompt template directory: $PROMPT_TEMPLATE_DIR"

# Run the experiment with interestingness function generation
python -m frame.run_succ_zero_with_theory_builder \
  experiment.max_steps=5 \
  "policy._target_=frame.policies.interestingness_guided_policy.InterestingnessGuidedPolicy" \
  "policy.concept_selection=DIRECT_INTERESTINGNESS" \
  "policy.action_selection=SIMULATE_AND_SCORE" \
  "policy.generate_interestingness=True"

echo "Experiment completed!" 