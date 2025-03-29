#!/usr/bin/env python3
"""
Script to update the discovered_names in the JSON files with the original values
from the GROUND_TRUTH_ENTITIES dictionary in ground_truth_entities.py.
"""

import os
import json
import glob
from typing import Dict, Set

# Original discovered names mapping from the code
ORIGINAL_DISCOVERED_NAMES = {
    "add": {"iterate_(successor)"},
    "double": {
        "matched_(add_indices_[0, 1])",
        "specialized_(multiply_at_0_to_two)",
        "specialized_(multiply_at_1_to_two)",
    },
    "multiply": {"iterate_(add_with_zero)"},
    "square": {
        "matched_(multiply_indices_[0, 1])",
        "specialized_(power_at_1_to_two)",
    },
    "is_square": {"exists_(square_indices_[0])"},
    "power": {"iterate_(multiply_with_one)"},
    "divides": {
        "exists_(multiply_indices_[0])",
        "exists_(multiply_indices_[1])",
    },
    "one": {"specialized_(successor_at_0_to_zero)"},
    "two": {"specialized_(successor_at_0_to_one)"},
    "three": {"specialized_(successor_at_0_to_two)"},
    "four": {"specialized_(successor_at_0_to_three)"},
    "is_even": {
        "exists_(double_indices_[0])",
        "specialized_(divides_at_0_to_two)",
    },
    "is_odd": {"not_(is_even)"},
    "tau": {"size_of_(divides_indices_[0])"},
    "leq_than": {
        "exists_(add_indices_[0])",
        "exists_(add_indices_[1])",
    },
    "gt_than": {"not_(leq_than)"},
    "tau_of_tau": {"compose_(tau_with_tau_output_to_input_map={0: 0})"},
    "cube": {"specialized_(power_at_1_to_three)"},
    "triple": {
        "specialized_(multiply_at_0_to_three)",
        "specialized_(multiply_at_1_to_three)",
    },
    "ternary_power": {"specialized_(power_at_0_to_three)"},
    "add_zero": {
        "specialized_(add_at_0_to_zero)",
        "specialized_(add_at_1_to_zero)",
    },
    "multiply_zero": {
        "specialized_(multiply_at_0_to_zero)",
        "specialized_(multiply_at_1_to_zero)",
    },
    "multiply_one": {
        "specialized_(multiply_at_0_to_one)",
        "specialized_(multiply_at_1_to_one)",
    },
    "power_zero": {"specialized_(power_at_0_to_zero)"},
    "power_one": {"specialized_(power_at_0_to_one)"},
    "geq_one": {"specialized_(leq_than_at_0_to_one)"},
    "geq_zero": {"specialized_(leq_than_at_0_to_zero)"},
    "geq_two": {"specialized_(leq_than_at_0_to_two)"},
    "gt_zero": {"specialized_(gt_than_at_1_to_zero)"},
    "gt_one": {"specialized_(gt_than_at_0_to_one)"},
    "equiv_geq_one_gt_zero": {"equiv_geq_one_gt_zero"},
    "is_0_mod_3": {"specialized_(divides_at_0_to_three)"},
    "not_(divides)": {"not_(divides)"},
    "is_nonunit_divisor_of": {
        "compose_(divides_with_geq_two_shared_vars={0:0})",
        "compose_(divides_with_gt_one_shared_vars={0: 0})",
    },
    "is_proper_divisor_of": {"compose_(divides_with_gt_than_shared_vars={0:1,1:0})"},
}


def update_discovered_names():
    """Update the discovered_names in JSON files with original values."""
    # Path to the directory containing ground truth entity JSON files
    ground_truth_dir = os.path.join(os.path.dirname(__file__), "ground_truth")

    # Find all JSON files in the ground_truth directory
    json_files = glob.glob(os.path.join(ground_truth_dir, "*.json"))

    updated_count = 0
    for json_file in json_files:
        try:
            # Load the JSON file
            with open(json_file, "r") as f:
                entity_data = json.load(f)

            canonical_name = entity_data["canonical_name"]

            # Check if we have original discovered names for this entity
            if canonical_name in ORIGINAL_DISCOVERED_NAMES:
                original_names = ORIGINAL_DISCOVERED_NAMES[canonical_name]

                # Update the discovered_names in the JSON
                entity_data["discovered_names"] = list(original_names)

                # Write the updated data back to the file
                with open(json_file, "w") as f:
                    json.dump(
                        entity_data, f, indent=4, sort_keys=False, ensure_ascii=False
                    )

                print(f"Updated discovered_names for {canonical_name}")
                updated_count += 1

        except Exception as e:
            print(f"Error updating {os.path.basename(json_file)}: {e}")

    print(f"\nUpdate complete: {updated_count} files updated")


if __name__ == "__main__":
    update_discovered_names()
