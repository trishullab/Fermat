#!/bin/bash
# Script to run FunSearch with a smaller budget, using Hydra defaults.

echo "Running FunSearch experiment with smaller budget (using defaults from ff_funsearch-low-budget.yaml)..."

# --- Configurable Parameters ---
# Most parameters are now expected to be set in configs/ff_funsearch-low-budget.yaml
# You can still override specific ones via the command line below if needed.
# OUTPUT_DIR is now managed by Hydra.
# --- End Configurable Parameters ---

# Go to the project root directory
cd "$(dirname "$0")/.."

# Hydra will create the output directory.

echo "Output directory will be managed by Hydra."
echo "Running with defaults from ff_funsearch-low-budget.yaml and:"
echo "  Budget: REDUCED"

# Run the FunSearch main script using Hydra overrides
# Using the low budget configuration.
nohup poetry run python -m frame.funsearch.main \
  --config-name ff_funsearch-low-budget \
  # abstraction.enabled=false

echo "FunSearch experiment with smaller budget completed!"
# Output directory location depends on Hydra configuration (e.g., ./outputs/YYYY-MM-DD/HH-MM-SS)
echo "Results saved in Hydra output directory." 