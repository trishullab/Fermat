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
  
    # Check if there are any applied production rules to parse
    if '(' not in name:
        return name

    expr = name.replace("(", "[") # so that we can recurse over nested parentheses
    expr = expr.replace(")", "]")

    # Process the base case - a string with exactly one pair of brackets
    def _process_base_case(expr):
        # Extract the parts before, inside, and after the parentheses
        start_paren_idx = expr.find('[')
        end_paren_idx = expr.find(']')
        
        before_paren = expr[:start_paren_idx]
        inside_paren = expr[start_paren_idx+1:end_paren_idx]

        # the only mappings that can happen are formatted: RULE_(stuff_in_parenthesis)
        underscore_positions = [m.start() for m in re.finditer('_', before_paren)]
        if len(underscore_positions) <= 1:
            rule_idx = 0
        else:
            rule_idx = underscore_positions[-2]+1
        rule = before_paren[rule_idx:]
        innermost = rule + "(" + inside_paren + ")" # revert "[]" to "()"
        proc_innermost = name_mapping.get(innermost, innermost)

        print(f"base | i {innermost} | p {proc_innermost}")
        return expr[:rule_idx] + proc_innermost + expr[end_paren_idx+1:]
    
    def _process_level(expr, name_mapping):
        open_count = expr.count('[')
        close_count = expr.count(']')

        if open_count == 1 and close_count == 1:
            return _process_base_case(expr)
        
        # Recursion: 
        start_idx = expr.find('[', 0, expr.find(']')) #outer layer
        end_idx = expr.rfind(']', start_idx)

        # Extract the content inside the parentheses
        inner_content = expr[start_idx+1:end_idx]
        
        # Process the inner content recursively
        processed_inner = _process_level(inner_content, name_mapping)
        print(f"i {inner_content} | p {processed_inner}")

        # Replace innermost with processed content
        new_expr = expr[:start_idx] + "(" + processed_inner + ")" 

        print(f"new expr {new_expr}")
        result = name_mapping.get(new_expr, new_expr) + expr[end_idx+1:]
        print(f"result {result}")
        return result

    return _process_level(expr, name_mapping)

def strip_asterisks(name: str) -> str:
    """
    Strip trailing asterisks from a name.
    
    Args:
        name: The name to strip asterisks from
        
    Returns:
        The name with trailing asterisks removed
    """
    return name.rstrip('*')

def normalize_name(name: str) -> str:
    """
    Normalize a concept name by recursively substituting known concept names.
    
    This function:
    1. Strips any trailing asterisks from the name
    2. Creates a mapping of all discovered names to their canonical names
    3. Recursively substitutes known concept names in the input name
    4. Returns the fully substituted name
    
    For example:
    If we know:
    - "iterate_(successor)" -> "add"
    - "iterate_(add_with_zero)" -> "multiply"
    
    Then:
    - "iterate_(iterate_(successor)_with_zero)*" -> "iterate_(add_with_zero)" -> "multiply"
    
    Args:
        name: The concept name to normalize
        
    Returns:
        The normalized name with all known substitutions applied
    """
    # Strip any trailing asterisks first
    name = strip_asterisks(name)
    
    # Create mapping of discovered names to canonical names
    name_mapping = {}
    for entity in GROUND_TRUTH_ENTITIES.values():
        for discovered_name in entity.discovered_names:
            name_mapping[discovered_name] = entity.canonical_name
    
    # Recursively substitute known names
    return substitute_concept_name(name, name_mapping)

# Dictionary mapping normalized names to ground truth entities
GROUND_TRUTH_ENTITIES: Dict[str, GroundTruthEntity] = {
    # Arithmetic concepts
    "add": GroundTruthEntity(
        canonical_name="add",
        entity_type=EntityType.CONCEPT,
        description="Addition of natural numbers",
        computational_implementation=lambda a, b: a + b,
        discovered_names={"iterate_(successor)"}
    ),
    "double": GroundTruthEntity(
        canonical_name="double",
        entity_type=EntityType.CONCEPT,
        description="Double of a natural number",
        computational_implementation=lambda a: a + a,
        discovered_names={"matched_(add_indices_[0, 1])", "specialized_(multiply_at_0_to_two)", "specialized_(multiply_at_1_to_two)"}
    ),
    "multiply": GroundTruthEntity(
        canonical_name="multiply",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of natural numbers",
        computational_implementation=lambda a, b: a * b,
        discovered_names={"iterate_(add_with_zero)"}
    ),
    "square": GroundTruthEntity(
        canonical_name="square",
        entity_type=EntityType.CONCEPT,
        description="Square of a natural number",
        computational_implementation=lambda a: a * a,
        discovered_names={"matched_(multiply_indices_[0, 1])", "specialized_(power_at_1_to_two)"}
    ),
    "is_square": GroundTruthEntity(
        canonical_name="is_square",
        entity_type=EntityType.CONCEPT,
        description="Squareness predicate",
        computational_implementation=lambda a: a**0.5 == int(a**0.5),
        discovered_names={"exists_(square_indices_[0])"}
    ),
    "power": GroundTruthEntity(
        canonical_name="power",
        entity_type=EntityType.CONCEPT,
        description="Exponentiation of natural numbers",
        computational_implementation=lambda a, n: a ** n,
        discovered_names={"iterate_(multiply_with_one)"}
    ),
    "divides": GroundTruthEntity(
        canonical_name="divides",
        entity_type=EntityType.CONCEPT,
        description="Divisibility relation",
        computational_implementation=lambda a, b: b != 0 and a % b == 0,
        discovered_names={"exists_(multiply_indices_[0])", "exists_(multiply_indices_[1])"} # Note(George; 3/22): Duplication occurs because multiplication commutes.
    ),
    "one": GroundTruthEntity(
        canonical_name="one",
        entity_type=EntityType.CONCEPT,
        description="The natural number 1",
        computational_implementation=lambda: 1,
        discovered_names={"specialized_(successor_at_0_to_zero)"}
    ),
    "two": GroundTruthEntity(
        canonical_name="two",
        entity_type=EntityType.CONCEPT,
        description="The natural number 2",
        computational_implementation=lambda: 2,
        discovered_names={"specialized_(successor_at_0_to_one)"} 
    ),
    "three": GroundTruthEntity(
        canonical_name="three",
        entity_type=EntityType.CONCEPT,
        description="The natural number 3",
        computational_implementation=lambda: 3,
        discovered_names={"specialized_(successor_at_0_to_two)"} 
    ),
    "four": GroundTruthEntity(
        canonical_name="four",
        entity_type=EntityType.CONCEPT,
        description="The natural number 4",
        computational_implementation=lambda: 4,
        discovered_names={"specialized_(successor_at_0_to_three)"} 
    ),
    "is_even": GroundTruthEntity( # TODO(George; 3/22): Failure in specialize for some reason, fix this. (when using two obtained via specialize on successor)
        canonical_name="is_even",
        entity_type=EntityType.CONCEPT,
        description="Evenness predicate",
        computational_implementation=lambda n: n % 2 == 0,
        discovered_names={"exists_(double_indices_[0])", "specialized_(divides_at_0_to_two)"}
    ),
    "is_odd": GroundTruthEntity(
        canonical_name="is_odd",
        entity_type=EntityType.CONCEPT,
        description="Oddness predicate",
        computational_implementation=lambda n: n % 2 == 1,
        discovered_names={"not_(is_even)"}
    ),
    "tau": GroundTruthEntity( # TODO(George; 3/23): In general this should probably not have a computational implementation because we cannot just use the examples known in the universe to compute it.
        canonical_name="tau",
        entity_type=EntityType.CONCEPT,
        description="Number of divisors function",
        computational_implementation=lambda n: len([d for d in range(1, n+1) if n % d == 0]),
        discovered_names={"size_of_(divides_indices_[0])"}
    ),
    "leq_than": GroundTruthEntity(
        canonical_name="leq_than",
        entity_type=EntityType.CONCEPT,
        description="Less than or equal to predicate",
        computational_implementation=lambda a, b: a <= b,
        discovered_names={"exists_(add_indices_[0])", "exists_(add_indices_[1])"} # Note(George; 3/22): Duplication occurs because addition commutes.
    ),
    "gt_than": GroundTruthEntity(
        canonical_name="gt_than",
        entity_type=EntityType.CONCEPT,
        description="Greater than predicate",
        computational_implementation=lambda a, b: a > b,
        discovered_names={"not_(leq_than)"} 
    ),
    "tau_of_tau": GroundTruthEntity( # Note(George; 3/23): HR discovered concept
        canonical_name="tau_of_tau",
        entity_type=EntityType.CONCEPT,
        description="Tau of tau",
        computational_implementation=lambda n: len([d for d in range(1, len([k for k in range(1, n+1) if n % k == 0]) + 1) if len([k for k in range(1, n+1) if n % k== 0]) % d == 0]),
        discovered_names={"compose_(tau_with_tau_output_to_input_map={0: 0})"}
    ),
    "cube": GroundTruthEntity(
        canonical_name="cube",
        entity_type=EntityType.CONCEPT,
        description="Cube of a natural number",
        computational_implementation=lambda a: a * a * a,
        discovered_names={"specialized_(power_at_1_to_three)"}
    ),
    "triple": GroundTruthEntity(
        canonical_name="triple",
        entity_type=EntityType.CONCEPT,
        description="Triple of a natural number",
        computational_implementation=lambda a: a * 3,
        discovered_names={"specialized_(multiply_at_0_to_three)", "specialized_(multiply_at_1_to_three)"}
    ),
    "ternary_power": GroundTruthEntity(
        canonical_name="ternary_power",
        entity_type=EntityType.CONCEPT,
        description="Ternary power of a natural number",
        computational_implementation=lambda a: 3 ** a,
        discovered_names={"specialized_(power_at_0_to_three)"}
    ),
    "add_zero": GroundTruthEntity(
        canonical_name="add_zero",
        entity_type=EntityType.CONCEPT,
        description="Addition of zero",
        computational_implementation=lambda a: a + 0,
        discovered_names={"specialized_(add_at_0_to_zero)", "specialized_(add_at_1_to_zero)"}
    ),
    "multiply_zero": GroundTruthEntity(
        canonical_name="multiply_zero",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of zero",
        computational_implementation=lambda a: a * 0,
        discovered_names={"specialized_(multiply_at_0_to_zero)", "specialized_(multiply_at_1_to_zero)"}
    ),
    "multiply_one": GroundTruthEntity(
        canonical_name="multiply_one",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of one",
        computational_implementation=lambda a: a * 1,
        discovered_names={"specialized_(multiply_at_0_to_one)", "specialized_(multiply_at_1_to_one)"}
    ),
    "power_zero": GroundTruthEntity(
        canonical_name="power_zero",
        entity_type=EntityType.CONCEPT,
        description="Power of zero",
        computational_implementation=lambda a: a ** 0,
        discovered_names={"specialized_(power_at_0_to_zero)"}
    ),
    "power_one": GroundTruthEntity(
        canonical_name="power_one",
        entity_type=EntityType.CONCEPT,
        description="Power of one",
        computational_implementation=lambda a: a ** 1,
        discovered_names={"specialized_(power_at_0_to_one)"}
    ),
    "geq_one": GroundTruthEntity(
        canonical_name="geq_one",
        entity_type=EntityType.CONCEPT,
        description="Greater than or equal to one predicate",
        computational_implementation=lambda a: a >= 1,
        discovered_names={"specialized_(leq_than_at_0_to_one)"}
    ),
    "geq_zero": GroundTruthEntity(
        canonical_name="geq_zero",
        entity_type=EntityType.CONCEPT,
        description="Greater than or equal to zero predicate",
        computational_implementation=lambda a: a >= 0,
        discovered_names={"specialized_(leq_than_at_0_to_zero)"}
    ),
    "geq_two": GroundTruthEntity(
        canonical_name="geq_two",
        entity_type=EntityType.CONCEPT,
        description="Greater than or equal to two predicate",
        computational_implementation=lambda a: a >= 2,
        discovered_names={"specialized_(leq_than_at_0_to_two)"}
    ),
    "gt_zero": GroundTruthEntity(
        canonical_name="gt_one",
        entity_type=EntityType.CONCEPT,
        description="Greater than one predicate",
        computational_implementation=lambda a: a > 0,
        discovered_names={"specialized_(gt_than_at_1_to_zero)"}
    ),
    "gt_one": GroundTruthEntity(
        canonical_name="gt_one",
        entity_type=EntityType.CONCEPT,
        description="Greater than one predicate",
        computational_implementation=lambda a: a > 1,
        discovered_names={"specialized_(gt_than_at_0_to_one)"}
    ),
    # Note(George; 3/24): geq_than and lt_than are just order swapped of args from leq_than and gt_than.
    "equiv_geq_one_gt_zero": GroundTruthEntity(
        canonical_name="equiv_geq_one_gt_zero",
        entity_type=EntityType.CONJECTURE,
        description="Equivalence conjecture between greater than or equal to one and greater than zero predicate",
        discovered_names={"equiv_geq_one_gt_zero"}
    ),
    "is_0_mod_3": GroundTruthEntity(
        canonical_name="is_0_mod_3",
        entity_type=EntityType.CONCEPT,
        description="0 modulo 3 predicate",
        computational_implementation=lambda a: a % 3 == 0,
        discovered_names={"specialized_(divides_at_0_to_three)"}
    ),
    "is_not_divisor_of": GroundTruthEntity( # Note(George; 3/25): This is a ground truth concept, but its name does not differ. I think it is important we indicate that the model finds this.
        canonical_name="is_not_divisor_of", # Note(Sabrina; 4/16): Changed canonical name from discovered name
        entity_type=EntityType.CONCEPT,
        description="Not divides predicate",
        computational_implementation=lambda a, b: not b % a == 0,
        discovered_names={"not_(divides)"}
    ),
    "is_nonunit_divisor_of": GroundTruthEntity(
        canonical_name="is_nonunit_divisor_of",
        entity_type=EntityType.CONCEPT,
        description="Is nonunit divisor of predicate",
        computational_implementation=lambda a, b: b % a == 0 and a > 1,
        discovered_names={"compose_(divides_with_geq_two_shared_vars={0:0})", "compose_(divides_with_gt_one_shared_vars={0: 0})"}
    ),
    "is_proper_divisor_of": GroundTruthEntity(
        canonical_name="is_proper_divisor_of",
        entity_type=EntityType.CONCEPT,
        description="Is proper divisor of predicate",
        computational_implementation=lambda a, b: b % a == 0 and a > 1 and a != b,
        discovered_names={"compose_(divides_with_gt_than_shared_vars={0:1,1:0})"}
    ),
}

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

def update_entity_implementation(entity: Any, name: str, update_implementation: bool = True) -> bool:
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
            can_add_nonexamples=True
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
                def set_computational_implementation(self, impl: Callable, can_add_examples: bool,
                                                     can_add_nonexamples: bool):
                    self.computational_implementation = impl
                    self.can_add_examples = can_add_examples
                    self.can_add_nonexamples = can_add_nonexamples
            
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
                # TODO(Sabrina; 4/17): add recursive substitution with >1 concat'd nested structures

                # Non-recursive specializations
                ("specialized_(divides_at_0_to_two)", "is_even"),
                # ("exists_(multiply)", "divides"),
                ("exists_(multiply_indices_[0])", "divides"),
                ("size_of_(divides_indices_[0])", "tau"),
                
                # Constants
                # TODO(Sabrina; 4/16): Constant rule in REPL
                # ("constant_zero", "zero"),
                # ("constant_successor", "one"),
                ("specialized_(successor_at_0_to_zero)", "one"),
                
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
            self.assertIsNotNone(get_ground_truth_entity("iterate_(successor)"))
            self.assertIsNotNone(get_ground_truth_entity("iterate_(add_with_zero)"))
            self.assertIsNotNone(get_ground_truth_entity("iterate_(multiply_with_one)"))
            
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
            self.assertTrue(is_ground_truth_entity("iterate_(successor)"))
            self.assertTrue(is_ground_truth_entity("iterate_(add_with_zero)"))
            self.assertTrue(is_ground_truth_entity("iterate_(multiply_with_one)"))
            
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
            self.assertEqual(get_canonical_name("iterate_(successor)"), "add")
            self.assertEqual(get_canonical_name("iterate_(add_with_zero)"), "multiply")
            self.assertEqual(get_canonical_name("iterate_(multiply_with_one)"), "power")
            
            # Test non-existent names
            self.assertIsNone(get_canonical_name("nonexistent"))
            self.assertIsNone(get_canonical_name(""))
            self.assertIsNone(get_canonical_name(" "))
        
        def test_update_entity_implementation(self):
            """Test updating entity implementations."""
            # Create a test concept
            concept = self.TestConcept(name="iterate_(successor)")
            
            # Test updating with implementation
            self.assertTrue(update_entity_implementation(concept, "iterate_(successor)", update_implementation=True))
            self.assertEqual(concept.name, "add")  # Should be renamed to canonical name
            self.assertIsNotNone(concept.computational_implementation)  # Should have implementation
            
            # Test updating without implementation
            concept = self.TestConcept(name="iterate_(successor)")
            self.assertTrue(update_entity_implementation(concept, "iterate_(successor)", update_implementation=False))
            self.assertEqual(concept.name, "add")  # Should be renamed to canonical name
            self.assertFalse(hasattr(concept, 'computational_implementation'))  # Should not have implementation
            
            # Test non-existent entity
            concept = self.TestConcept(name="nonexistent")
            self.assertFalse(update_entity_implementation(concept, "nonexistent", update_implementation=True))
            self.assertEqual(concept.name, "nonexistent")  # Should not be renamed
            self.assertFalse(hasattr(concept, 'computational_implementation'))  # Should not have implementation
        
        def test_recursive_concept_application(self):
            """Test handling of recursive concept applications."""
            # Test complex cases that should match ground truth entities
            test_cases = [
                ("iterate_(add_with_zero)", "multiply"),
                ("iterate_(iterate_(successor)_with_zero)", "multiply"),
                # ("iterate_(iterate_(successor_with_zero)", "multiply"),
                # ("iterate_(iterate_successor)_with_zero", "multiply"),
                # ("iterate_(iterate_successor_with_zero)_with_zero", "multiply"),
                # ("iterate_(iterate_(successor)_with_zero)_with_zero", "multiply"),
            ]
            
            for input_name, expected in test_cases:
                with self.subTest(input_name=input_name):
                    self.assertEqual(get_canonical_name(input_name), expected)
    
    # Run the tests
    unittest.main(verbosity=2) 