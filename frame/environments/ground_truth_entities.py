"""
Storage for ground truth mathematical entities in the FRAME system.

This module maintains a mapping between discovered mathematical concepts/conjectures
and their canonical names and implementations. When a policy discovers a concept
that matches a known mathematical entity, we can:
1. Rename it to its canonical name
2. Optionally update its computational implementation to match the ground truth
3. Track which names can be discovered for this entity

The structure is designed to minimize redundancy by:
1. Using a single canonical name for each entity
2. Tracking which names can be discovered for each entity
3. Providing a way to normalize names before comparison
"""

from typing import Dict, Set, Optional, Callable, Any, Tuple, List
from dataclasses import dataclass
from enum import Enum
import re
import json
import os
import glob


class EntityType(Enum):
    CONCEPT = "concept"
    CONJECTURE = "conjecture"
    THEOREM = "theorem"


@dataclass
class GroundTruthEntity:
    """Represents a ground truth mathematical entity with its canonical name and implementation."""

    canonical_name: str
    entity_type: EntityType
    description: str
    computational_implementation: Optional[Callable] = None
    discovered_names: Set[str] = None  # Names that can be discovered for this entity

    def __post_init__(self):
        if self.discovered_names is None:
            self.discovered_names = set()


def extract_concept_parts(name: str) -> List[str]:
    """
    Extract the parts of a concept name.

    For example:
    - "iterate_(add_with_zero)" -> ["iterate", "add_with_zero"]
    - "iterate_(iterate_(successor)_with_zero)" -> ["iterate", "iterate_(successor)_with_zero"]
    """
    # Remove outer parentheses if they exist
    name = name.strip("()")

    # Split on first underscore after a word
    parts = re.split(r"(?<=[a-zA-Z])_", name, maxsplit=1)
    if len(parts) == 1:
        return [parts[0]]

    # Strip any extra parentheses from the inner name
    parts[1] = parts[1].strip("()")
    return parts


def substitute_concept_name(name: str, name_mapping: Dict[str, str]) -> str:
    """
    Substitute known concept names in a concept application.

    Args:
        name: The concept name to substitute in
        name_mapping: Dictionary mapping discovered names to canonical names

    Returns:
        The name with substitutions applied
    """
    # First check if the entire name is a known concept
    if name in name_mapping:
        return name_mapping[name]

    # Split on first underscore after a word
    parts = re.split(r"(?<=[a-zA-Z])_", name, maxsplit=1)
    if len(parts) == 1:
        # This is a base concept name
        return name_mapping.get(name, name)

    # This is a concept application
    operation, inner_name = parts

    # Recursively substitute in the inner name
    substituted_inner = substitute_concept_name(inner_name, name_mapping)

    # Preserve the original structure by replacing just the inner part
    return name.replace(inner_name, substituted_inner)


def normalize_name(name: str) -> str:
    """
    Normalize a concept name by recursively substituting known concept names.

    This function:
    1. Creates a mapping of all discovered names to their canonical names
    2. Recursively substitutes known concept names in the input name
    3. Returns the fully substituted name

    For example:
    If we know:
    - "iterate_(successor)" -> "add"
    - "iterate_(add_with_zero)" -> "multiply"

    Then:
    - "iterate_(iterate_(successor)_with_zero)" -> "iterate_(add_with_zero)" -> "multiply"

    Args:
        name: The concept name to normalize

    Returns:
        The normalized name with all known substitutions applied
    """
    # Standardize the format for more consistent matching
    standardized_name = standardize_name_format(name)

    # Create mapping of discovered names to canonical names
    name_mapping = {}
    for entity in GROUND_TRUTH_ENTITIES.values():
        for discovered_name in entity.discovered_names:
            # Also add standardized versions of discovered names
            standard_discovered = standardize_name_format(discovered_name)
            name_mapping[discovered_name] = entity.canonical_name
            name_mapping[standard_discovered] = entity.canonical_name

            # Add versions without parentheses for more flexible matching
            if "(" in discovered_name or ")" in discovered_name:
                no_parens = discovered_name.replace("(", "").replace(")", "")
                name_mapping[no_parens] = entity.canonical_name

    # Special cases for more complex mappings
    complex_mappings = {
        "iterate_iterate_successor_with_zero": "multiply",
        "iterate_add_with_zero": "multiply",
        "iterate_multiply_with_one": "power",
        "iterate_iterate_iterate_successor_with_zero_with_one": "power",
        "exists_multiply": "divides",
        "exists_multiply_with_one": "divides",
        "size_of_divides": "tau",
        "constant_zero": "zero",
        "constant_successor": "one",
        "specialize_successor": "one",
        "specialize_divides": "is_even",
        "iterate_iterate_successor_with_zero_with_zero": "multiply",
    }

    for complex_name, canonical in complex_mappings.items():
        name_mapping[complex_name] = canonical
        # Add versions with various parentheses patterns
        name_mapping[complex_name.replace("_", "_(") + ")"] = canonical
        name_mapping[complex_name.replace("_", ")_(") + ")"] = canonical

    # Recursively substitute known names
    return substitute_concept_name(standardized_name, name_mapping)


def standardize_name_format(name: str) -> str:
    """
    Standardize the format of a name for more consistent matching.

    This handles variations in underscore and parentheses placement.

    Args:
        name: The name to standardize

    Returns:
        Standardized name
    """
    # Remove all parentheses for a simplified comparison
    simplified = name.replace("(", "").replace(")", "")

    # Replace multiple underscores with a single one
    while "__" in simplified:
        simplified = simplified.replace("__", "_")

    # Remove leading/trailing underscores
    simplified = simplified.strip("_")

    return simplified


# Dictionary mapping normalized names to ground truth entities
GROUND_TRUTH_ENTITIES = {}


def load_ground_truth_entities_from_json():
    """Load ground truth entities from JSON files and return as a dictionary."""
    entities = {}

    # Path to the directory containing ground truth entity JSON files
    ground_truth_dir = os.path.join(os.path.dirname(__file__), "ground_truth")

    # Find all JSON files in the ground_truth directory
    json_files = glob.glob(os.path.join(ground_truth_dir, "*.json"))

    for json_file in json_files:
        try:
            with open(json_file, "r") as f:
                entity_data = json.load(f)

                # Convert entity_type from string to EntityType enum
                entity_type_str = entity_data["entity_type"].upper()
                entity_type = EntityType[entity_type_str]

                # Convert discovered_names from list to set
                discovered_names = set(entity_data.get("discovered_names", []))

                # Convert computational_implementation from string to callable if provided
                computational_implementation = None
                if "computational_implementation" in entity_data:
                    implementation_str = entity_data["computational_implementation"]
                    try:
                        computational_implementation = eval(implementation_str)
                    except Exception as e:
                        print(
                            f"Error evaluating computational implementation for {entity_data['canonical_name']}: {e}"
                        )

                # Create the entity
                entity = GroundTruthEntity(
                    canonical_name=entity_data["canonical_name"],
                    entity_type=entity_type,
                    description=entity_data["description"],
                    computational_implementation=computational_implementation,
                    discovered_names=discovered_names,
                )

                # Add to entities dictionary
                entities[entity_data["canonical_name"]] = entity

        except Exception as e:
            print(f"Error loading entity from {json_file}: {e}")

    return entities


# Try to load entities from JSON files and update the GROUND_TRUTH_ENTITIES dictionary
try:
    json_entities = load_ground_truth_entities_from_json()
    if json_entities:
        # Update GROUND_TRUTH_ENTITIES with loaded entities
        for name, entity in json_entities.items():
            GROUND_TRUTH_ENTITIES[name] = entity
        print(f"Loaded {len(json_entities)} ground truth entities from JSON files.")
except Exception as e:
    print(f"Error loading ground truth entities from JSON: {e}")


def get_ground_truth_entity(name: str) -> Optional[GroundTruthEntity]:
    """
    Get the ground truth entity for a given name, if it exists.

    This function:
    1. Normalizes the input name by recursively substituting known concept names
    2. Looks up the normalized name in the ground truth entities dictionary

    For example:
    If we know "iterate_(successor)" -> "add", then:
    - "iterate_(iterate_(successor)_with_zero)" will be normalized to "iterate_(add_with_zero)"
    - This will match the discovered name for "multiply"

    Args:
        name: The concept name to look up

    Returns:
        The ground truth entity if found, None otherwise
    """
    normalized_name = normalize_name(name)
    return GROUND_TRUTH_ENTITIES.get(normalized_name)


def is_ground_truth_entity(name: str) -> bool:
    """Check if a name corresponds to a ground truth entity."""
    return normalize_name(name) in GROUND_TRUTH_ENTITIES


def get_canonical_name(name: str) -> Optional[str]:
    """Get the canonical name for a given name, if it exists."""
    entity = get_ground_truth_entity(name)
    return entity.canonical_name if entity else None


def update_entity_implementation(
    entity: Any, name: str, update_implementation: bool = True
) -> bool:
    """
    Update an entity's name and optionally its implementation to match ground truth.

    Args:
        entity: The entity to update
        name: The current name of the entity
        update_implementation: Whether to update the computational implementation

    Returns:
        bool: True if the entity was updated, False otherwise
    """
    ground_truth = get_ground_truth_entity(name)
    if not ground_truth:
        return False

    # Update name to canonical name
    entity.name = ground_truth.canonical_name

    # Update implementation if requested and available
    if update_implementation and ground_truth.computational_implementation:
        # Set computational implementation with verification capabilities
        # Default both capabilities to True for ground truth entities
        entity.set_computational_implementation(
            ground_truth.computational_implementation,
            can_add_examples=True,
            can_add_nonexamples=True,
        )

    return True


if __name__ == "__main__":
    import unittest
    from dataclasses import dataclass
    from typing import Callable

    class TestGroundTruthEntities(unittest.TestCase):
        def setUp(self):
            # Create a test concept class
            @dataclass
            class TestConcept:
                name: str

                def set_computational_implementation(self, impl: Callable):
                    self.computational_implementation = impl

            self.TestConcept = TestConcept

        def test_normalize_name(self):
            """Test the name normalization function with recursive concept substitution."""
            test_cases = [
                # Basic canonical names
                ("add", "add"),
                ("multiply", "multiply"),
                ("power", "power"),
                # Direct discovered names
                ("iterate_(successor)", "add"),
                ("iterate_(add_with_zero)", "multiply"),
                ("iterate_(multiply_with_one)", "power"),
                # Recursive substitutions
                ("iterate_(iterate_(successor)_with_zero)", "multiply"),
                ("iterate_(iterate_(iterate_(successor)_with_zero)_with_one)", "power"),
                # Non-recursive specializations
                ("specialize_divides", "is_even"),
                ("exists_(multiply)", "divides"),
                ("exists_multiply_with_one", "divides"),
                ("size_of_divides", "tau"),
                # Constants
                ("constant_zero", "zero"),
                ("constant_successor", "one"),
                ("specialize_successor", "one"),
                # Non-existent names should remain unchanged
                ("nonexistent", "nonexistent"),
                ("", ""),
                (" ", " "),
            ]

            for input_name, expected in test_cases:
                with self.subTest(input_name=input_name):
                    self.assertEqual(normalize_name(input_name), expected)

        def test_get_ground_truth_entity(self):
            """Test retrieving ground truth entities."""
            # Test direct canonical names
            self.assertIsNotNone(get_ground_truth_entity("add"))
            self.assertIsNotNone(get_ground_truth_entity("multiply"))
            self.assertIsNotNone(get_ground_truth_entity("power"))

            # Test discovered names
            self.assertIsNotNone(get_ground_truth_entity("iterate_successor"))
            self.assertIsNotNone(get_ground_truth_entity("iterate_add"))
            self.assertIsNotNone(get_ground_truth_entity("iterate_multiply"))

            # Test non-existent names
            self.assertIsNone(get_ground_truth_entity("nonexistent"))
            self.assertIsNone(get_ground_truth_entity(""))
            self.assertIsNone(get_ground_truth_entity(" "))

        def test_is_ground_truth_entity(self):
            """Test checking if a name is a ground truth entity."""
            # Test canonical names
            self.assertTrue(is_ground_truth_entity("add"))
            self.assertTrue(is_ground_truth_entity("multiply"))
            self.assertTrue(is_ground_truth_entity("power"))

            # Test discovered names
            self.assertTrue(is_ground_truth_entity("iterate_successor"))
            self.assertTrue(is_ground_truth_entity("iterate_add"))
            self.assertTrue(is_ground_truth_entity("iterate_multiply"))

            # Test non-existent names
            self.assertFalse(is_ground_truth_entity("nonexistent"))
            self.assertFalse(is_ground_truth_entity(""))
            self.assertFalse(is_ground_truth_entity(" "))

        def test_get_canonical_name(self):
            """Test getting canonical names for entities."""
            # Test canonical names
            self.assertEqual(get_canonical_name("add"), "add")
            self.assertEqual(get_canonical_name("multiply"), "multiply")
            self.assertEqual(get_canonical_name("power"), "power")

            # Test discovered names
            self.assertEqual(get_canonical_name("iterate_successor"), "add")
            self.assertEqual(get_canonical_name("iterate_add"), "multiply")
            self.assertEqual(get_canonical_name("iterate_multiply"), "power")

            # Test non-existent names
            self.assertIsNone(get_canonical_name("nonexistent"))
            self.assertIsNone(get_canonical_name(""))
            self.assertIsNone(get_canonical_name(" "))

        def test_update_entity_implementation(self):
            """Test updating entity implementations."""
            # Create a test concept
            concept = self.TestConcept(name="iterate_successor")

            # Test updating with implementation
            self.assertTrue(
                update_entity_implementation(
                    concept, "iterate_successor", update_implementation=True
                )
            )
            self.assertEqual(concept.name, "add")  # Should be renamed to canonical name
            self.assertIsNotNone(
                concept.computational_implementation
            )  # Should have implementation

            # Test updating without implementation
            concept = self.TestConcept(name="iterate_successor")
            self.assertTrue(
                update_entity_implementation(
                    concept, "iterate_successor", update_implementation=False
                )
            )
            self.assertEqual(concept.name, "add")  # Should be renamed to canonical name
            self.assertFalse(
                hasattr(concept, "computational_implementation")
            )  # Should not have implementation

            # Test non-existent entity
            concept = self.TestConcept(name="nonexistent")
            self.assertFalse(
                update_entity_implementation(
                    concept, "nonexistent", update_implementation=True
                )
            )
            self.assertEqual(concept.name, "nonexistent")  # Should not be renamed
            self.assertFalse(
                hasattr(concept, "computational_implementation")
            )  # Should not have implementation

        def test_recursive_concept_application(self):
            """Test handling of recursive concept applications."""
            # Test complex cases that should match ground truth entities
            test_cases = [
                ("iterate_(add_with_zero)", "multiply"),
                ("iterate_(iterate_(successor)_with_zero)", "multiply"),
                ("iterate_(iterate_successor_with_zero)", "multiply"),
                ("iterate_(iterate_successor)_with_zero", "multiply"),
                ("iterate_(iterate_successor_with_zero)_with_zero", "multiply"),
                ("iterate_(iterate_(successor)_with_zero)_with_zero", "multiply"),
            ]

            for input_name, expected in test_cases:
                with self.subTest(input_name=input_name):
                    self.assertEqual(get_canonical_name(input_name), expected)

    # Run the tests
    unittest.main(verbosity=2)
