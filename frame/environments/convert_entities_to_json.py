#!/usr/bin/env python3
"""
Script to convert ground truth entities from the dictionary in ground_truth_entities.py
to individual JSON files in the ground_truth directory.
"""

import os
import json
import inspect
import importlib.util
from pathlib import Path

# Load the ground_truth_entities module
spec = importlib.util.spec_from_file_location(
    "ground_truth_entities",
    os.path.join(os.path.dirname(__file__), "ground_truth_entities.py"),
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# Create ground_truth directory if it doesn't exist
ground_truth_dir = os.path.join(os.path.dirname(__file__), "ground_truth")
Path(ground_truth_dir).mkdir(exist_ok=True)

# Remove empty/corrupted files if they exist
for json_file in os.listdir(ground_truth_dir):
    if json_file.endswith(".json"):
        file_path = os.path.join(ground_truth_dir, json_file)
        if os.path.getsize(file_path) == 0:
            print(f"Removing empty file: {json_file}")
            os.remove(file_path)

# Get the existing entity names that have already been converted to JSON
existing_json_files = set()
for json_file in os.listdir(ground_truth_dir):
    if json_file.endswith(".json"):
        existing_json_files.add(json_file.replace(".json", ""))

# Counter for created and skipped files
created_count = 0
skipped_count = 0

# Convert each entity to a JSON file
for name, entity in module.GROUND_TRUTH_ENTITIES.items():
    # Skip entities that have already been converted
    if name in existing_json_files:
        print(f"Skipping {name}.json (already exists)")
        skipped_count += 1
        continue

    # Convert entity to a JSON-serializable dictionary
    entity_data = {
        "canonical_name": entity.canonical_name,
        "entity_type": entity.entity_type.name.lower(),
        "description": entity.description,
        "discovered_names": (
            list(entity.discovered_names) if entity.discovered_names else []
        ),
    }

    # Add computational_implementation as a string if it exists
    if entity.computational_implementation:
        try:
            # For lambda functions, extract the basic signature
            if hasattr(entity.computational_implementation, "__code__"):
                code = entity.computational_implementation.__code__
                arg_count = code.co_argcount

                # Get argument names if available
                if hasattr(code, "co_varnames") and arg_count > 0:
                    args = ", ".join(code.co_varnames[:arg_count])
                else:
                    # Fallback to generic arg names
                    args = ", ".join(
                        [chr(97 + i) for i in range(arg_count)]
                    )  # a, b, c, ...

                # Handle special cases for common arithmetic operations
                func_str = str(entity.computational_implementation)
                if "lambda a, b: a + b" in func_str:
                    impl_str = "lambda a, b: a + b"
                elif "lambda a: a + a" in func_str:
                    impl_str = "lambda a: a + a"
                elif "lambda a, b: a * b" in func_str:
                    impl_str = "lambda a, b: a * b"
                elif "lambda a, n: a ** n" in func_str:
                    impl_str = "lambda a, n: a ** n"
                elif "lambda a, b: b % a == 0" in func_str:
                    impl_str = "lambda a, b: b % a == 0"
                else:
                    # Generic representation for other functions
                    impl_str = f"lambda {args}: ..."
            else:
                impl_str = "lambda: ..."
        except Exception as e:
            print(f"Error extracting function for {name}: {e}")
            impl_str = "lambda: ..."

        entity_data["computational_implementation"] = impl_str

    # Write to JSON file
    output_file = os.path.join(ground_truth_dir, f"{name}.json")
    with open(output_file, "w") as f:
        json.dump(entity_data, f, indent=4, sort_keys=False, ensure_ascii=False)

    print(f"Created {name}.json")
    created_count += 1

# Verify and fix any JSON files with syntax errors
for json_file in os.listdir(ground_truth_dir):
    if json_file.endswith(".json"):
        file_path = os.path.join(ground_truth_dir, json_file)
        try:
            with open(file_path, "r") as f:
                data = json.load(f)

            # Clean up any trailing commas in computational_implementation
            if "computational_implementation" in data:
                impl = data["computational_implementation"]
                if impl.endswith(","):
                    data["computational_implementation"] = impl.rstrip(",")
                    with open(file_path, "w") as f:
                        json.dump(
                            data, f, indent=4, sort_keys=False, ensure_ascii=False
                        )
                    print(f"Fixed trailing comma in {json_file}")
        except json.JSONDecodeError:
            print(f"Error in {json_file}, attempting to fix...")
            try:
                # Try to read and clean the file
                with open(file_path, "r") as f:
                    content = f.read()

                # Fix common issues in the JSON
                content = content.replace(",}", "}")  # Remove trailing commas
                content = content.replace(",,", ",")  # Remove duplicate commas

                # Try to parse and validate
                data = json.loads(content)

                # Rewrite the fixed file
                with open(file_path, "w") as f:
                    json.dump(data, f, indent=4, sort_keys=False, ensure_ascii=False)
                print(f"Fixed {json_file}")
            except Exception as e:
                print(f"Could not fix {json_file}: {e}")

print(
    f"\nConversion complete: {created_count} files created, {skipped_count} files skipped."
)
