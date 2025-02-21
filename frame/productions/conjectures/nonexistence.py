"""
This module implements the Nonexistence production rule for generating conjectures about the
nonexistence of inputs satisfying certain properties.

For example:
- "There are no odd perfect numbers"
- "There are no prime numbers which are also square numbers"
"""

from typing import List, Optional, Set, Tuple, Any
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression, PropVar, ConceptApplication, Forall, NatDomain,
    Entity, Concept, Conjecture, Example, ExampleType, ExampleStructure, ConceptType,
    Equals, Not, And, Exists, Nat
)
from frame.knowledge_base.demonstrations import (
    is_perfect, is_odd, is_prime, multiplication
)

class NonexistenceRule(ProductionRule):
    """
    Production rule that takes a concept and produces a conjecture stating that
    there are no inputs that satisfy the concept.
    
    For predicates P: A₁ × ... × Aₙ → Bool, produces:
    ∀x₁...xₙ. ¬P(x₁,...,xₙ)
    
    For functions f: A₁ × ... × Aₙ → B and value v, produces:
    ∀x₁...xₙ. ¬(f(x₁,...,xₙ) = v)
    
    Example:
    - Given is_odd_perfect(n) = is_odd(n) ∧ is_perfect(n)
    - Produces conjecture that ∀n. ¬(is_odd(n) ∧ is_perfect(n))
    """
    
    def __init__(self):
        super().__init__(
            name="nonexistence",
            description="Creates a conjecture stating that no inputs satisfy a concept",
            type="Conjecture"
        )
    
    def can_apply(self, *inputs: Entity, target_value: Optional[Any] = None) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements:
        1. Single input concept
        2. For predicates: no positive examples
        3. For functions: no examples mapping to target_value
        4. Must have some nonexamples to support conjecture
        """
        print("Checking requirements:")
        
        if len(inputs) != 1 or not isinstance(inputs[0], Concept):
            print("❌ Failed: Must have exactly one input of type Concept")
            return False
            
        concept = inputs[0]
        print(f"✓ Input is a concept: {concept.name}")
        
        # Get examples and check if any contradict nonexistence
        examples = concept.examples.get_examples()
        
        if concept.examples.example_structure.concept_type == ConceptType.PREDICATE:
            if examples:
                print("❌ Failed: Predicate has positive examples")
                return False
        else:  # Function case
            if target_value is None:
                print("❌ Failed: Must specify target value for function")
                return False
                
            # Check if any examples map to target value
            for ex in examples:
                if ex.value[-1] == target_value:  # Check output value
                    print("❌ Failed: Function has examples mapping to target value")
                    return False
        
        # Must have some nonexamples to support conjecture
        if not concept.examples.get_nonexamples():
            print("❌ Failed: Must have nonexamples to support nonexistence")
            return False
            
        print("✓ Valid concept for nonexistence conjecture")
        return True
    
    def apply(self, *inputs: Entity, target_value: Optional[Any] = None) -> Entity:
        """
        Apply the nonexistence rule to create a new conjecture.
        
        For predicates P: A₁ × ... × Aₙ → Bool:
        ∀x₁...xₙ. ¬P(x₁,...,xₙ)
        
        For functions f: A₁ × ... × Aₙ → B and value v:
        ∀x₁...xₙ. ¬(f(x₁,...,xₙ) = v)
        """
        if not self.can_apply(*inputs, target_value=target_value):
            raise ValueError("Cannot apply Nonexistence to these inputs")
            
        concept = inputs[0]
        arity = concept.examples.example_structure.input_arity
        
        # Create variables for quantification
        vars = [PropVar(f"x{i}") for i in range(arity)]
        
        # Build the nonexistence expression
        if concept.examples.example_structure.concept_type == ConceptType.PREDICATE:
            nonexist_expr = Not(ConceptApplication(concept, *vars))
        else:
            nonexist_expr = Not(
                Equals(ConceptApplication(concept, *vars), Nat(target_value))
            )
        
        # Note(George; 2/18): If we expand quantification to support many variables without nesting, modify here.
        # Wrap with universal quantifiers
        expr = nonexist_expr
        for i in reversed(range(arity)):
            expr = Forall(f"x{i}", NatDomain(), expr)
        
        # Create the conjecture with the same example structure as the input concept
        conjecture = Conjecture(
            name=f"no_{concept.name}",
            description=f"Conjecture that no inputs satisfy {concept.name}",
            symbolic_definition=lambda: expr,
            example_structure=concept.examples.example_structure
        )
        
        return conjecture

def create_odd_perfect_concept():
    """Helper to create a concept for odd perfect numbers"""
    # TODO(George; 2/18): Use concept production rules (And) to create this concept
    # For now, create it directly for testing
    concept = Concept(
        name="is_odd_perfect",
        description="Tests if a number is both odd and perfect",
        symbolic_definition=lambda n: And(
            ConceptApplication(is_odd, n),
            ConceptApplication(is_perfect, n)
        ),
        computational_implementation=lambda n:
            is_odd.compute(n) and is_perfect.compute(n),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=1
        )
    )
    
    # Add nonexamples (no known examples exist!)
    concept.add_nonexample((1,))  # Not perfect
    concept.add_nonexample((3,))  # Not perfect
    concept.add_nonexample((5,))  # Not perfect
    concept.add_nonexample((6,))  # Not odd
    concept.add_nonexample((28,))  # Not odd
    
    return concept

def create_prime_square_concept():
    """Helper to create a concept for prime square numbers"""
    # TODO(George; 2/18): Use concept production rules (And) to create this concept
    # For now, create it directly for testing
    concept = Concept(
        name="is_prime_square",
        description="Tests if a number is both prime and a perfect square",
        symbolic_definition=lambda n: And(
            ConceptApplication(is_prime, n),
            Exists("k", NatDomain(),
                Equals(n, ConceptApplication(multiplication, PropVar("k"), PropVar("k")))
            )
        ),
        computational_implementation=lambda n:
            is_prime.compute(n) and int(n ** 0.5) ** 2 == n,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=1
        )
    )
    
    # Add nonexamples (no examples exist - a square number has at least two factors)
    concept.add_nonexample((1,))  # Not prime
    concept.add_nonexample((2,))  # Not square
    concept.add_nonexample((3,))  # Not square
    concept.add_nonexample((4,))  # Not prime
    concept.add_nonexample((9,))  # Not prime
    concept.add_nonexample((16,))  # Not prime
    concept.add_nonexample((25,))  # Not prime
    
    return concept

def test_nonexistence():
    """Test the Nonexistence production rule"""
    print("\n=== Testing Nonexistence Production Rule ===")
    
    # Test 1: No odd perfect numbers
    print("\n--- Testing Odd Perfect Numbers ---")
    odd_perfect = create_odd_perfect_concept()
    print("\nCreated odd_perfect concept with examples:")
    print(f"Examples: {[ex.value for ex in odd_perfect.examples.get_examples()]}")
    print(f"Nonexamples: {[ex.value for ex in odd_perfect.examples.get_nonexamples()]}")
    
    # Create and apply Nonexistence
    nonexistence = NonexistenceRule()
    print("\nChecking if rule can be applied to odd_perfect...")
    can_apply = nonexistence.can_apply(odd_perfect)
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create no_odd_perfect_numbers conjecture...")
        no_odd_perfect = nonexistence.apply(odd_perfect)
        
        # Show symbolic form
        print("\nSymbolic form of conjecture:")
        symbolic_expr = no_odd_perfect.symbolic()
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
    
    # Test 2: No prime square numbers
    print("\n--- Testing Prime Square Numbers ---")
    prime_square = create_prime_square_concept()
    print("\nCreated prime_square concept with examples:")
    print(f"Examples: {[ex.value for ex in prime_square.examples.get_examples()]}")
    print(f"Nonexamples: {[ex.value for ex in prime_square.examples.get_nonexamples()]}")
    
    print("\nChecking if rule can be applied to prime_square...")
    can_apply = nonexistence.can_apply(prime_square)
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create no_prime_squares conjecture...")
        no_prime_squares = nonexistence.apply(prime_square)
        
        # Show symbolic form
        print("\nSymbolic form of conjecture:")
        symbolic_expr = no_prime_squares.symbolic()
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
        
        return no_odd_perfect, no_prime_squares
    return None, None

if __name__ == "__main__":
    test_nonexistence() 