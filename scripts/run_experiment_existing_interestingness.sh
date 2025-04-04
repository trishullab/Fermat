#!/bin/bash
# Script to run an experiment using an existing interestingness function
# instead of generating a new one.

echo "Running experiment with existing interestingness function..."

# Go to the project root directory
cd "$(dirname "$0")/.."

# First, check if there are any existing interestingness functions
INTERESTINGNESS_DIR="frame/interestingness/learning/generated_programs"
mkdir -p "$INTERESTINGNESS_DIR"

# Find the most recent interestingness function
INTERESTINGNESS_PATH=$(find "$INTERESTINGNESS_DIR" -name "interestingness_*.py" -type f -print0 2>/dev/null | xargs -0 ls -t 2>/dev/null | head -n 1)

# If no interestingness function found, use the test function
if [ -z "$INTERESTINGNESS_PATH" ]; then
  echo "No existing interestingness functions found. Using test function instead."
  INTERESTINGNESS_PATH="tests/interestingness/test_programs/complex_test.py"
fi

# Get absolute path
INTERESTINGNESS_PATH="$(pwd)/$INTERESTINGNESS_PATH"
echo "Using interestingness function: $INTERESTINGNESS_PATH"

# Run the experiment with the selected interestingness function
python -m frame.run_succ_zero_with_theory_builder \
  experiment.max_steps=5 \
  "policy._target_=frame.policies.interestingness_guided_policy.InterestingnessGuidedPolicy" \
  "policy.concept_selection=DIRECT_INTERESTINGNESS" \
  "policy.action_selection=SIMULATE_AND_SCORE" \
  "policy.interestingness_function_path=$INTERESTINGNESS_PATH"

echo "Experiment completed!" 