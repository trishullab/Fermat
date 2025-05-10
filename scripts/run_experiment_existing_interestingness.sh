#!/bin/bash
# Script to run an experiment using an existing interestingness function
# instead of generating a new one.

echo "Running experiment with existing interestingness function..."

# Go to the project root directory
cd "$(dirname "$0")/.."

# Enable interestingness debugging
export INTERESTINGNESS_DEBUG=1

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

# TODO(George; 4/23): THIS IS FOR TESTING SPECIFIC PATHS!
# Run the experiment with the existing interestingness config
python -m frame.theory_builder \
  --config-name succ_zero_existing_interestingness_experiment \
  experiment.num_episodes=64 \
  experiment.max_steps=1000 \
  experiment.episode_timeout_seconds=100 \
  experiment.num_workers=32 \
  z3_usage.use_z3_prover=true \
  z3_usage.use_z3_example_search=true \
  "+policy.params.interestingness_function_path=$INTERESTINGNESS_PATH"

echo "Experiment completed!" 