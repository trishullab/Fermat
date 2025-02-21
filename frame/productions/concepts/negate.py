"""
This module implements the Negate production rule for creating logical negations.
"""

from typing import List, Optional, Set, Tuple, Any
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression, Not, PropVar, ConceptApplication,
    Entity, Concept, Example, ExampleType, ExampleStructure, ConceptType
)

class NegateRule(ProductionRule):
    """
    Production rule that takes a predicate concept and produces its logical negation.
    
    For example:
    - Given is_even(n) = (n mod 2 = 0)
    - Produces is_odd(n) = ¬(n mod 2 = 0)
    """
    
    def __init__(self):
        super().__init__(
            name="negation",
            description="Creates a new concept by negating an existing concept",
            type="Concept"
        )
    
    def can_apply(self, *inputs: Entity) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements:
        1. Single input concept
        2. Input concept must be a predicate (returns boolean)
        """
        print("Checking requirements:")
        
        if len(inputs) != 1 or not isinstance(inputs[0], Concept):
            print("❌ Failed: Must have exactly one input of type Concept")
            return False
            
        concept = inputs[0]
        print(f"✓ Input is a concept: {concept.name}")
        
        # Check that the concept is a predicate
        if concept.examples.example_structure.concept_type != ConceptType.PREDICATE:
            print("❌ Failed: Input concept must be a predicate")
            return False
            
        print("✓ Input concept is a predicate")
        return True
    
    def apply(self, *inputs: Entity) -> Entity:
        """
        Apply the negation rule to create a new concept.
        
        Given a concept C, creates ¬C with:
        - Symbolic definition: Not(C(...))
        - Computational implementation: not C(...)
        - Examples and nonexamples swapped
        """
        if not self.can_apply(*inputs):
            raise ValueError("Cannot apply Negation to these inputs")
            
        concept = inputs[0]
        
        def negate_compute(*args):
            """Helper function to negate the computation"""
            return not concept.compute(*args)
        
        # Create the new concept that represents the negation
        new_concept = Concept(
            name=f"not_{concept.name}",
            description=f"Negation of {concept.name}",
            symbolic_definition=lambda *args: Not(ConceptApplication(concept, *args)),
            computational_implementation=negate_compute,
            example_structure=concept.examples.example_structure  # Negation preserves structure
        )
        
        # Transform examples from the base concept
        self.transform_examples(new_concept, *inputs)
        
        return new_concept
        
    def transform_examples(self, new_concept: Entity, *inputs: Entity):
        """
        Transform examples by negating them - examples become nonexamples and vice versa.
        """
        concept = inputs[0]
        
        # Transform examples to nonexamples
        for ex in concept.examples.get_examples():
            try:
                new_concept.add_nonexample(ex.value)
            except ValueError:
                continue
                
        # Transform nonexamples to examples
        for ex in concept.examples.get_nonexamples():
            try:
                new_concept.add_example(ex.value)
            except ValueError:
                continue

def test_negate():
    """Test the negate production rule using is_even concept"""
    print("\n=== Testing Negate Production Rule ===")
    
    from frame.knowledge_base.demonstrations import is_even
    
    # First populate is_even with some examples
    is_even.add_example((2,))  # Single-element tuple for unary predicate
    is_even.add_example((4,))
    is_even.add_example((6,))
    is_even.add_example((8,))
    
    is_even.add_nonexample((1,))
    is_even.add_nonexample((3,))
    is_even.add_nonexample((5,))
    is_even.add_nonexample((7,))
    
    print("\nCreated is_even concept with examples:")
    print(f"Examples: {[ex.value for ex in is_even.examples.get_examples()]}")
    print(f"Nonexamples: {[ex.value for ex in is_even.examples.get_nonexamples()]}")
    
    # Create and apply Negate
    negate = NegateRule()
    print("\nChecking if rule can be applied to is_even...")
    can_apply = negate.can_apply(is_even)
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create is_odd...")
        is_odd = negate.apply(is_even)
        
        # Show transformed examples
        print("\nTransformed examples:")
        print(f"Examples: {[ex.value for ex in is_odd.examples.get_examples()]}")
        print(f"Nonexamples: {[ex.value for ex in is_odd.examples.get_nonexamples()]}")
        
        # Test some computations
        test_cases = [1, 2, 3, 4, 5]
        print("\nTesting computations:")
        for n in test_cases:
            result = is_odd.compute(n)
            print(f"is_odd({n}) = {result}")
            
        # Test translations
        print("\nTesting translations:")
        n = PropVar("n")
        symbolic_expr = is_odd(n)
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
        
        return is_odd
    return None

if __name__ == "__main__":
    test_negate() 