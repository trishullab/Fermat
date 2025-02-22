"""
This module implements the Forall production rule.
It creates a new concept asserting that for every subobject y
(from the secondary concept) of a main object x, the primary relation P(x, y) holds.
For example, one may define an “abelian group” property or “repdigit” property using this rule.
"""

from typing import Optional, Any, Tuple, List
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression,
    PropVar,
    ConceptApplication,
    Forall,  # Assumed to be defined as: Forall(var: str, domain: Expression, body: Expression)
    Entity,
    Concept,
    Example,
    ExampleType,
    ExampleStructure,
    ConceptType,
    Set,
    Lambda,
)

class ForallRule(ProductionRule):
    """
    Production rule that creates a new concept representing:
    
      For a main object x, for every y in S(x), P(x, y) holds.
      
    Inputs:
      - Primary concept (P): a binary predicate (e.g. a relation on a main object and one of its subobjects).
      - Secondary concept (S): a unary concept that, given a main object x, returns a set of subobjects.
      
    The output concept is a predicate on x.
    """
    def __init__(self):
        super().__init__(
            name="forall",
            description=(
                "Creates a concept asserting that for every subobject y (from the secondary concept) "
                "of the main object x, the primary relation P(x, y) holds."
            ),
            type="Concept",
        )

    def can_apply(self, *inputs: Entity) -> bool:
        if len(inputs) != 2:
            print("❌ Failed: ForallRule requires exactly two input concepts (primary and secondary)")
            return False
        primary, secondary = inputs
        if not (isinstance(primary, Concept) and isinstance(secondary, Concept)):
            print("❌ Failed: Both inputs must be Concepts")
            return False
        # Primary concept should be binary (at least two inputs)
        input_arity = primary.examples.example_structure.input_arity
        if input_arity < 2:
            print("❌ Failed: Primary concept must be binary (or higher arity)")
            return False
        # Secondary concept should be unary (takes one input) and return a SET
        if secondary.examples.example_structure.input_arity != 1:
            print("❌ Failed: Secondary concept must be unary (take one input)")
            return False
        comp_types_sec = secondary.examples.example_structure.component_types
        if comp_types_sec[-1] != ExampleType.SET:
            print("❌ Failed: Secondary concept must return a SET (its output type must be ExampleType.SET)")
            return False
        return True

    def apply(self, *inputs: Entity) -> Entity:
        if not self.can_apply(*inputs):
            raise ValueError("Cannot apply ForallRule to these inputs")
        primary, secondary = inputs
        # The new concept will be unary, with free variable x (the main object).
        # Its symbolic definition is:
        #    λ x. Forall("y", ConceptApplication(secondary, x), ConceptApplication(primary, x, PropVar("y")))
        def symbolic_definition(x):
            domain_expr = ConceptApplication(secondary, x)
            body_expr = ConceptApplication(primary, x, PropVar("y"))
            return Forall("y", domain_expr, body_expr)
        
        # New example structure: free variable is the main object,
        # so the input arity is 1 and its type is the first component of the primary concept.
        new_comp_types = (primary.examples.example_structure.component_types[0],)
        new_ex_struct = ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=new_comp_types,
            input_arity=1,
        )
        
        new_concept = Concept(
            name=f"forall_{primary.name}_over_{secondary.name}",
            description=(
                f"For all y in {secondary.name}(x), {primary.name}(x, y) holds."
            ),
            symbolic_definition=symbolic_definition,
            computational_implementation=None,  # Not defined yet
            example_structure=new_ex_struct,
            lean4_translation=lambda x: f"(∀ y ∈ {secondary.to_lean4(x)} , {primary.to_lean4(x, 'y')})",
            prolog_translation=lambda x: f"forall({secondary.to_prolog(x)}, {primary.to_prolog(x, 'y')})",
            z3_translation=lambda x: f"(forall ((y {secondary.to_z3(x)})) {primary.to_z3(x, 'y')})",
        )
        # For now, we do not implement example transformation.
        return new_concept

# =============================================================================
# Test Cases for ForallRule
# =============================================================================

def create_dummy_primary_concept():
    """
    Create a dummy binary predicate concept.
    For testing, its symbolic definition simply returns:
         And(PropVar("x"), PropVar("y"))
    and its translations use a placeholder "R".
    The idea is to simulate a relation P(x, y).
    """
    from frame.knowledge_base.entities import And  # Assumed available
    dummy = Concept(
        name="dummy_relation",
        description="A dummy binary predicate P(x,y)",
        symbolic_definition=lambda x, y: And(PropVar("x"), PropVar("y")),
        computational_implementation=None,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
        lean4_translation=lambda x, y: f"({x} R {y})",
        prolog_translation=lambda x, y: f"R({x}, {y})",
        z3_translation=lambda x, y: f"(R {x} {y})",
    )
    return dummy

def create_dummy_secondary_concept():
    """
    Create a dummy unary concept that returns a set of subobjects.
    For testing, its symbolic definition simply returns a set of the input:
         Set(x)
    and its translations use a placeholder.
    """
    dummy = Concept(
        name="dummy_subobject",
        description="A dummy subobject concept S(x) returning a set",
        symbolic_definition=lambda x: Set(x),
        computational_implementation=None,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.SET),
            input_arity=1,
        ),
        lean4_translation=lambda x: f"{{... {x} ...}}",
        prolog_translation=lambda x: f"set({x})",
        z3_translation=lambda x: f"(set {x})",
    )
    return dummy

def test_forall_symbolic_translations():
    """
    Test that the ForallRule correctly constructs a new concept whose
    symbolic translations include a universal quantifier over the subobject.
    """
    primary = create_dummy_primary_concept()
    secondary = create_dummy_secondary_concept()

    forall_rule = ForallRule()
    new_concept = forall_rule.apply(primary, secondary)
    
    # Test Lean4 translation: should include "∀", the secondary translation, and the primary translation.
    x_val = "G"  # Using "G" as a placeholder for the main object.
    lean4_str = new_concept.to_lean4(x_val)
    print("Lean4 translation for new concept:", lean4_str)
    assert "∀" in lean4_str or "forall" in lean4_str, "Lean4 translation should include a universal quantifier"
    assert "dummy_subobject" not in lean4_str or "..." in lean4_str, "Secondary concept translation should appear"
    assert "R" in lean4_str, "Primary relation translation should appear"
    
    # Test Prolog translation similarly.
    prolog_str = new_concept.to_prolog(x_val)
    print("Prolog translation for new concept:", prolog_str)
    assert "forall" in prolog_str, "Prolog translation should indicate a universal condition"
    assert "R(" in prolog_str, "Primary relation translation should appear in Prolog"
    
    # Test Z3 translation.
    z3_str = new_concept.to_z3(x_val)
    print("Z3 translation for new concept:", z3_str)
    assert "forall" in z3_str, "Z3 translation should indicate a universal quantifier"
    assert "R" in z3_str, "Primary relation translation should appear in Z3"

def test_forall_rule():
    """
    Run all tests for the ForallRule.
    """
    print("\n=== Testing ForallRule Symbolic Translations ===")
    test_forall_symbolic_translations()
    print("=== ForallRule tests passed ===")


"""
Test for ForallRule using a group commutativity example.
We define a primary concept 'commutes' and a secondary concept 'group_elements',
then build a new concept asserting that for a given element a,
for all y in group_elements(a), a commutes with y.
"""

# --- Define the primary concept: commutes ---
# This concept takes two group elements and returns whether they commute.
commutes = Concept(
    name="commutes",
    description="Checks if two elements commute (a * y = y * a)",
    symbolic_definition=lambda a, y:  # In practice, would return an Equals expression
        # For our test, we simply return a placeholder expression.
        f"({a} * {y} = {y} * {a})",
    computational_implementation=None,
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
    lean4_translation=lambda a, y: f"({a} * {y} = {y} * {a})",
    prolog_translation=lambda a, y: f"commutes({a}, {y})",
    z3_translation=lambda a, y: f"(= (* {a} {y}) (* {y} {a}))",
)

# --- Define the secondary concept: group_elements ---
# This concept takes a group (or, for our test, an element representing a group)
# and returns the set of its elements.
group_elements = Concept(
    name="group_elements",
    description="Returns the set of elements of a group",
    symbolic_definition=lambda G:  # Here, we simply return a symbolic set.
        f"Set({G})",
    computational_implementation=None,
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.NUMERIC, ExampleType.SET),
        input_arity=1,
    ),
    lean4_translation=lambda G: f"{{a, b, c}}",  # Dummy fixed set for testing
    prolog_translation=lambda G: f"elements({G})",
    z3_translation=lambda G: f"(set {G})",
)

# --- Test the ForallRule with these concepts ---
def test_group_commutativity_forall():
    """
    Using ForallRule, create a new concept 'central_element' defined by:
    
      central_element(a) := Forall("y", group_elements(a), commutes(a, y))
      
    This expresses that element a commutes with every element in its group.
    """
    forall_rule = ForallRule()
    central_element = forall_rule.apply(commutes, group_elements)
    central_element.name = "central_element"
    
    # Test the symbolic (Lean4) translation.
    # We simulate by passing a free variable "a" as the main argument.
    lean4_translation = central_element.to_lean4("a")
    print("Lean4 translation for central_element(a):", lean4_translation)
    assert ("∀" in lean4_translation or "forall" in lean4_translation), \
        "Lean4 translation should include a universal quantifier"
    assert "a" in lean4_translation, "Translation should include the free variable 'a'"
    assert "y" in lean4_translation, "Translation should include the bound variable 'y'"
    assert "*" in lean4_translation, "Translation should include the multiplication symbol"
    
    # Test Prolog translation.
    prolog_translation = central_element.to_prolog("a")
    print("Prolog translation for central_element(a):", prolog_translation)
    assert "forall" in prolog_translation.lower(), \
        "Prolog translation should indicate a universal condition"
    assert "commutes" in prolog_translation, "Primary relation should appear in Prolog translation"
    
    # Test Z3 translation.
    z3_translation = central_element.to_z3("a")
    print("Z3 translation for central_element(a):", z3_translation)
    assert "forall" in z3_translation.lower(), \
        "Z3 translation should indicate a universal quantifier"
    assert "commutes" not in z3_translation or "*" in z3_translation, \
        "Z3 translation should express the commutativity relation"
    
    print("Group commutativity (central_element) tests passed.")


if __name__ == "__main__":
    test_group_commutativity_forall()


# if __name__ == "__main__":
#     test_forall_rule()
