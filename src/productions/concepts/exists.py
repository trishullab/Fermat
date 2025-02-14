"""
This module implements the Exists production rule for factoring out arguments via existential quantification.
"""

from typing import List, Optional, Set, Tuple, Any
from ..base import ProductionRule
from knowledge_base.entities import (
    Expression, Exists, PropVar, ConceptApplication, Nat, NatDomain, And,
    Entity, Concept, Example, ExampleType, ExampleStructure, ConceptType
)
from knowledge_base.demonstrations import divides, is_even

# TODO(George; 2/14): Deliberate on whether the exists rule should allow ``existing out'' all of the arguments to form a conjecture.
class ExistsRule(ProductionRule):
    """
    Production rule that takes a concept and produces a new concept by existentially
    quantifying over some of its arguments.
    
    For example:
    - Given divides_and_even(a,b) = divides(b,a) ∧ is_even(b)
    - Produces exists_divides_and_even(a) = ∃b. divides(b,a) ∧ is_even(b)
    
    The rule:
    1. Takes a concept and indices of arguments to quantify over
    2. Creates new symbolic definition with existential quantifiers
    3. Creates computational implementation that searches for witnesses
    4. Transforms examples based on existence of witnesses
    """
    
    def __init__(self):
        super().__init__(
            name="exists",
            description="Creates a new concept by existentially quantifying over selected arguments",
            type="Concept"
        )
    
    def can_apply(self, *inputs: Entity, indices_to_quantify: List[int]) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements:
        1. Single input concept
        2. Input concept must take multiple arguments
        3. Indices to quantify must be valid for the concept's arity
        4. At least one argument must remain unquantified
        """
        print("Checking requirements:")
        
        if len(inputs) != 1 or not isinstance(inputs[0], Concept):
            print("❌ Failed: Must have exactly one input of type Concept")
            return False
            
        concept = inputs[0]
        print(f"✓ Input is a concept: {concept.name}")
        
        try:
            # Get input arity from example structure
            arity = concept.examples.example_structure.input_arity
            if arity <= 1:
                print("❌ Failed: Concept must take multiple arguments")
                return False
                
            print(f"✓ Concept takes {arity} arguments")
            
            # Validate indices to quantify
            if not indices_to_quantify:
                print("❌ Failed: Must specify at least one index to quantify")
                return False
                
            if max(indices_to_quantify) >= arity:
                print("❌ Failed: Indices to quantify exceed concept arity")
                return False
                
            if len(indices_to_quantify) >= arity:
                print("❌ Failed: Cannot quantify over all arguments")
                return False
                
            print(f"✓ Valid indices to quantify: {indices_to_quantify}")
            return True
            
        except AttributeError as e:
            print(f"❌ Failed: {str(e)}")
            return False
    
    def apply(self, *inputs: Entity, indices_to_quantify: List[int]) -> Entity:
        """
        Apply the exists rule to create a new concept.
        
        For binary predicate P(x,y), creates exists y. P(x,y)
        Note: This rule only provides a symbolic definition, no computational implementation.
        """
        if not self.can_apply(*inputs, indices_to_quantify=indices_to_quantify):
            raise ValueError("Cannot apply Exists to these inputs")
            
        concept = inputs[0]
        
        # Create new concept with reduced arity
        component_types = concept.examples.example_structure.component_types
        new_types = tuple(
            t for i, t in enumerate(component_types)
            if i not in indices_to_quantify
        )
        
        new_concept = Concept(
            name=f"exists_{concept.name}",
            description=f"Existential quantification over {concept.name}",
            symbolic_definition=lambda *args: self._build_exists_expr(
                concept, args, indices_to_quantify
            ),
            computational_implementation=None,  # No computational implementation
            example_structure=ExampleStructure(
                concept_type=concept.examples.example_structure.concept_type,
                component_types=new_types,
                input_arity=len(new_types)
            )
        )
        
        # Store indices_to_quantify for use in transform_examples
        new_concept._indices_to_quantify = indices_to_quantify
        
        # Transform examples
        self._transform_examples(new_concept, concept)
        
        return new_concept

    def _transform_examples(self, new_concept: Entity, concept: Entity):
        """Transform examples from the base concept into examples for the existential concept."""
        # Get indices_to_quantify that was stored during apply
        indices_to_quantify = new_concept._indices_to_quantify
        
        # Transform positive examples only - we can't make nonexamples without proof
        for ex in concept.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
            
            # Extract the non-quantified inputs
            inputs = tuple(
                val for i, val in enumerate(ex.value)
                if i not in indices_to_quantify
            )
            
            try:
                new_concept.add_example(inputs)
            except ValueError:
                continue

    def _build_exists_expr(self, concept: Concept, args: Tuple[Any, ...], indices_to_quantify: List[int]) -> Expression:
        """Build symbolic expression with existential quantifiers"""
        # Map unquantified arguments to their positions
        arg_map = {}
        arg_idx = 0
        for i in range(concept.examples.example_structure.input_arity):
            if i not in indices_to_quantify:
                arg_map[i] = args[arg_idx]
                arg_idx += 1
        
        # Build inner expression
        inner_args = []
        for i in range(concept.examples.example_structure.input_arity):
            if i in indices_to_quantify:
                inner_args.append(PropVar(f"y{i}"))  # Use PropVar for quantified variables
            else:
                inner_args.append(arg_map[i])
        inner_expr = ConceptApplication(concept, *inner_args)
        
        # Wrap with existential quantifiers
        expr = inner_expr
        for i in reversed(indices_to_quantify):
            expr = Exists(f"y{i}", NatDomain(), expr)
        return expr

# ==============================
# TESTING THE PRODUCTION RULE
# ==============================

def create_divides_and_even_concept():
    """Helper to create a concept for numbers with an even divisor"""
    concept = Concept(
        name="divides_and_even",
        description="Tests if b divides a and b is even",
        symbolic_definition=lambda a, b: And(
            ConceptApplication(divides, b, a),
            ConceptApplication(is_even, b)
        ),
        computational_implementation=lambda a, b: b != 0 and a % b == 0 and b % 2 == 0,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2
        )
    )
    
    # Add examples with just the input values (a,b)
    concept.add_example((4, 2))    # 2 divides 4 and is even -> True
    concept.add_example((6, 2))    # 2 divides 6 and is even -> True
    concept.add_example((8, 4))    # 4 divides 8 and is even -> True
    concept.add_example((12, 6))   # 6 divides 12 and is even -> True
    
    # Add nonexamples with just the input values (a,b)
    concept.add_nonexample((4, 3))    # 3 divides 4 but isn't even -> False
    concept.add_nonexample((7, 2))    # 2 is even but doesn't divide 7 -> False
    concept.add_nonexample((9, 3))    # 3 isn't even -> False
    concept.add_nonexample((10, 5))   # 5 isn't even -> False
    
    return concept

def test_exists():
    """Test the exists production rule"""
    print("\n=== Testing Exists Production Rule ===")
    
    # Create divides_and_even concept
    divides_and_even = create_divides_and_even_concept()
    print("\nCreated divides_and_even concept with examples:")
    print(f"Examples: {[ex.value for ex in divides_and_even.examples.get_examples()]}")
    print(f"Nonexamples: {[ex.value for ex in divides_and_even.examples.get_nonexamples()]}")
    
    # Create and apply Exists
    exists = ExistsRule()
    print("\nChecking if rule can be applied to divides_and_even...")
    can_apply = exists.can_apply(divides_and_even, indices_to_quantify=[1])  # Quantify over second argument
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create has_even_divisor...")
        has_even_divisor = exists.apply(divides_and_even, indices_to_quantify=[1])
        
        # Show transformed examples
        print("\nTransformed examples:")
        print(f"Examples: {[ex.value for ex in has_even_divisor.examples.get_examples()]}")
        
        # Test translations
        print("\nTesting translations:")
        n = PropVar("n")
        symbolic_expr = has_even_divisor(n)
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
        
        return has_even_divisor
    return None

if __name__ == "__main__":
    test_exists() 