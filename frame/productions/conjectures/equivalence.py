"""
This module implements the Equivalence production rule for generating conjectures about concept equivalence.
"""

from typing import List, Optional, Set, Tuple, Any, Dict, Type
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression, Var, ConceptApplication, Forall, NatDomain,
    Entity, Concept, Conjecture, Example, ExampleType, ExampleStructure, ConceptType,
    Equals, Implies, And, Exists, Nat, Fold, Lambda
)

class EquivalenceRule(ProductionRule):
    """
    Production rule that takes two concepts with matching arities and produces a conjecture stating their equivalence.
    
    For functions f, g: A₁ × ... × Aₙ → B, produces:
    ∀x₁...xₙ. f(x₁,...,xₙ) = g(x₁,...,xₙ)
    
    For predicates P, Q: A₁ × ... × Aₙ → Bool, produces:
    ∀x₁...xₙ. P(x₁,...,xₙ) ↔ Q(x₁,...,xₙ)
    
    Examples:
    - Given is_even_perfect(n) and is_mersenne_form(n)
    - Produces conjecture that n is an even perfect number iff 
      it is of the form 2^k * (2^(k+1) - 1) where 2^(k+1) - 1 is prime
    
    - Given add1(n) and successor(n)
    - Produces conjecture that add1(n) = successor(n) for all n
    """
    
    def __init__(self):
        super().__init__(
            name="equivalence",
            description="Creates a conjecture stating that two concepts are equivalent",
            type="Conjecture"
        )
    
    def determine_verification_capabilities(self, *inputs: Entity) -> Tuple[bool, bool]:
        """
        Determine verification capabilities for equivalence conjectures.
        
        For equivalence conjectures, verification capabilities depend on the constituent concepts:
        - For examples: We can verify an example of equivalence if both concepts can verify examples.
        - For nonexamples: We can verify a nonexample of equivalence if either concept can verify nonexamples.
        
        Returns:
            Tuple[bool, bool]: (can_add_examples, can_add_nonexamples)
        """
        if len(inputs) != 2:
            return False, False
            
        concept1, concept2 = inputs
        
        # For equivalence (A ⟷ B), we can verify an example if both A and B can be verified
        concept1_can_add_examples = concept1.can_add_examples
        concept2_can_add_examples = concept2.can_add_examples
        
        # For nonexamples (cases where equivalence fails), we need at least one concept 
        # to be able to verify nonexamples
        concept1_can_add_nonexamples = concept1.can_add_nonexamples
        concept2_can_add_nonexamples = concept2.can_add_nonexamples
        
        return (concept1_can_add_examples and concept2_can_add_examples,
                concept1_can_add_nonexamples or concept2_can_add_nonexamples)
    
    def get_input_types(self) -> List[List[Tuple[Type, Any]]]:
        """
        Returns the valid input types for this production rule.
        
        Returns:
            A list of lists, where each inner list represents a valid combination of input types.
            Each element in the inner list is a tuple of (type, subtype).
        """
        return [
            [(Concept, ConceptType.PREDICATE), (Concept, ConceptType.PREDICATE)],
            [(Concept, ConceptType.FUNCTION), (Concept, ConceptType.FUNCTION)]
        ]
    
    def get_valid_parameterizations(self, *inputs: Entity) -> List[Dict[str, Any]]:
        """
        Get valid parameterizations for creating an equivalence conjecture.
        
        Args:
            *inputs: Two concepts (predicates or functions) to create an equivalence between
            
        Returns:
            List of valid parameter dictionaries (empty dict for this rule as it requires no additional parameters)
        """
        # Check if the rule can be applied to these inputs
        if not self.can_apply(*inputs, verbose=False):
            return []
            
        # Equivalence rule doesn't require any additional parameters
        return [{}]

    def can_apply(self, *inputs: Entity, verbose: bool = True) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements:
        1. Two input concepts
        2. Both must be either functions or predicates
        3. Must have same arity and matching types
        4. Examples and nonexamples must be consistent between concepts
        5. The two concepts must be different (not the same concept)
        
        Args:
            *inputs: Input entities to check
            verbose: Whether to print debug information
        """
        if verbose:
            print("Checking requirements:")
        
        if len(inputs) != 2 or not all(isinstance(x, Concept) for x in inputs):
            if verbose:
                print("❌ Failed: Must have exactly two inputs of type Concept")
            return False
            
        concept1, concept2 = inputs
        
        # Note(George; 3/27): Removed a check for the same concept name as this is not strong enough to tell if two concepts are different with ground truth entity renaming.

        if verbose:
            print(f"✓ Inputs are concepts: {concept1.name}, {concept2.name}")
        
        # Check that both are the same type (function or predicate)
        if (concept1.examples.example_structure.concept_type != 
            concept2.examples.example_structure.concept_type):
            if verbose:
                print("❌ Failed: Both concepts must be the same type (function or predicate)")
            return False
            
        # Check arities match
        if (concept1.examples.example_structure.input_arity != 
            concept2.examples.example_structure.input_arity):
            if verbose:
                print("❌ Failed: Concepts must have the same arity")
            return False
            
        # Check types match
        if concept1.examples.example_structure.component_types != concept2.examples.example_structure.component_types:
            if verbose:
                print("❌ Failed: Concepts must have matching types")
            return False

        # Note(George; 2/15): This is written assuming the tables are not populated with precisely the same inputs
        # For example, whenever generating a new counterexample, all entities with the same example structure will add this
        # example to their table, as a global consistency check and to ensure that there is a distinction between
        # an implication conjecture and an equivalence conjecture. 
        
        # Check example consistency
        examples1 = set(ex.value for ex in concept1.examples.get_examples())
        examples2 = set(ex.value for ex in concept2.examples.get_examples())
        common_examples = examples1.intersection(examples2)
        
        nonexamples1 = set(ex.value for ex in concept1.examples.get_nonexamples())
        nonexamples2 = set(ex.value for ex in concept2.examples.get_nonexamples())
        common_nonexamples = nonexamples1.intersection(nonexamples2)
        
        # Check for contradictions
        if examples1.intersection(nonexamples2) or examples2.intersection(nonexamples1):
            if verbose:
                print("❌ Failed: Concepts have contradicting examples/nonexamples")
            return False
            
        # Ensure there are some shared examples or nonexamples
        if not (common_examples or common_nonexamples):
            if verbose:
                print("❌ Failed: Concepts have no common examples or nonexamples")
            return False
                
        if verbose:
            print("✓ Valid concepts for equivalence")
        return True

    def apply(self, *inputs: Entity) -> Entity:
        """
        Apply the equivalence rule to create a new conjecture.
        
        For functions f, g: A₁ × ... × Aₙ → B:
        ∀x₁...xₙ₋₁. f(x₁,...,xₙ₋₁) = g(x₁,...,xₙ₋₁)
        
        For predicates P, Q: A₁ × ... × Aₙ → Bool:
        ∀x₁...xₙ. P(x₁,...,xₙ) ↔ Q(x₁,...,xₙ)
        """
        if not self.can_apply(*inputs, verbose=False):
            raise ValueError("Cannot apply Equivalence to these inputs")
            
        concept1, concept2 = inputs
        arity = concept1.examples.example_structure.input_arity
        is_predicate = concept1.examples.example_structure.concept_type == ConceptType.PREDICATE
        
        # Determine verification capabilities
        can_add_examples, can_add_nonexamples = self.determine_verification_capabilities(*inputs)
        
        # Create variables for quantification
        vars = [Var(f"x{i}") for i in range(arity)]
        
        # Build the equivalence expression
        if is_predicate:
            # For predicates: P ↔ Q is equivalent to (P → Q) ∧ (Q → P)
            equiv_expr = And(
                Implies(
                    ConceptApplication(concept1, *vars),
                    ConceptApplication(concept2, *vars)
                ),
                Implies(
                    ConceptApplication(concept2, *vars),
                    ConceptApplication(concept1, *vars)
                )
            )
        else:
            # For functions: direct equality
            input_arity = concept1.examples.example_structure.input_arity
            equiv_expr = Equals(
                ConceptApplication(concept1, *vars[:input_arity]),  # Only use input variables
                ConceptApplication(concept2, *vars[:input_arity])   # Only use input variables
            )
        
        # Wrap with universal quantifiers
        expr = equiv_expr
        for i in reversed(range(arity)):
            expr = Forall(f"x{i}", NatDomain(), expr)
        
        # Create the conjecture with the same example structure as the input concepts
        conjecture = Conjecture(
            name=f"equiv_{concept1.name}_{concept2.name}",
            description=f"Conjecture that {concept1.name} and {concept2.name} are equivalent",
            symbolic_definition=lambda: expr,
            example_structure=concept1.examples.example_structure,
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples
        )
        
        return conjecture

def create_subtraction_concept():
    """Helper to create a subtraction concept"""
    from frame.knowledge_base.demonstrations import addition
    
    concept = Concept(
        name="subtraction",
        description="Subtraction of natural numbers (returns 0 if result would be negative)",
        symbolic_definition=lambda a, b: 
            Exists("k", NatDomain(),
                And(
                    ConceptApplication(addition, b, Var("k")),
                    Equals(Var("k"), a)
                )
            ),
        computational_implementation=lambda a, b: max(0, a - b),
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2
        )
    )
    
    # Add examples
    concept.add_example((5, 3, 2))  # 5 - 3 = 2
    concept.add_example((7, 4, 3))  # 7 - 4 = 3
    concept.add_example((3, 5, 0))  # 3 - 5 = 0 (no negative numbers)
    concept.add_example((10, 7, 3))  # 10 - 7 = 3
    
    return concept

def create_power_concept():
    """Helper to create a power concept"""
    from frame.knowledge_base.demonstrations import multiplication
    from frame.productions.concepts.map_iterate import one_concept
    
    concept = Concept(
        name="power",
        description="Power function a^n defined by repeated multiplication",
        symbolic_definition=lambda a, n:
            Fold(n, one_concept.symbolic(), Lambda("x", multiplication(Var("x"), a))),
        computational_implementation=lambda a, n: a ** n,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2
        )
    )
    
    # Add examples
    concept.add_example((2, 3, 8))   # 2^3 = 8
    concept.add_example((3, 2, 9))   # 3^2 = 9
    concept.add_example((2, 4, 16))  # 2^4 = 16
    concept.add_example((5, 2, 25))  # 5^2 = 25
    
    return concept

def create_mersenne_form_concept():
    """Helper to create a concept for numbers of the form 2^k * (2^(k+1) - 1) where 2^(k+1) - 1 is prime"""
    from frame.knowledge_base.demonstrations import is_prime, multiplication, addition
    
    power = create_power_concept()
    subtraction = create_subtraction_concept()
    
    concept = Concept(
        name="is_mersenne_form",
        description="Tests if n is of the form 2^k * (2^(k+1) - 1) where 2^(k+1) - 1 is prime",
        symbolic_definition=lambda n:
            Exists("k", NatDomain(),
                And(
                    ConceptApplication(is_prime,
                        ConceptApplication(subtraction,
                            ConceptApplication(power, Nat(2), 
                                ConceptApplication(addition, Var("k"), Nat(1))
                            ),
                            Nat(1)
                        )
                    ),
                    Equals(n,
                        ConceptApplication(multiplication,
                            ConceptApplication(power, Nat(2), Var("k")),
                            ConceptApplication(subtraction,
                                ConceptApplication(power, Nat(2), 
                                    ConceptApplication(addition, Var("k"), Nat(1))
                                ),
                                Nat(1)
                            )
                        )
                    )
                )
            ),
        computational_implementation=lambda n:
            any(
                is_prime.compute(2**(k+1) - 1) and
                n == 2**k * (2**(k+1) - 1)
                for k in range(1, int(n ** 0.5) + 1)
            ),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=1
        ),
        lean4_translation=lambda n: f"(∃ k : ℕ, is_prime(2^(k+1) - 1) ∧ {n} = 2^k * (2^(k+1) - 1))",
        prolog_translation=lambda n: f"exists(k, nat, (is_prime(minus(power(2, plus(k, 1)), 1)), equals({n}, times(power(2, k), minus(power(2, plus(k, 1)), 1)))))",
        z3_translation=lambda n: f"(exists ((k Int)) (and (is_prime (- (^ 2 (+ k 1)) 1)) (= {n} (* (^ 2 k) (- (^ 2 (+ k 1)) 1)))))"
    )
    
    # Add examples (first few even perfect numbers)
    concept.add_example((6,))    # 6 = 2^1 * (2^2 - 1), and 3 is prime
    concept.add_example((28,))   # 28 = 2^2 * (2^3 - 1), and 7 is prime
    concept.add_example((496,))  # 496 = 2^4 * (2^5 - 1), and 31 is prime
    
    # Add nonexamples
    concept.add_nonexample((4,))   # Not of the required form
    concept.add_nonexample((10,))  # Not of the required form
    concept.add_nonexample((15,))  # Not of the required form
    
    return concept

def create_add1_concept():
    """Helper to create an add1 concept"""
    from frame.knowledge_base.demonstrations import addition
    from frame.knowledge_base.entities import Succ, Zero

    concept = Concept(
        name="add1",
        description="Add 1 to a natural number",
        symbolic_definition=lambda n: Lambda("x", addition(Var("x"), Succ(Zero()))),
        computational_implementation=lambda n: n + 1,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1
        )
    )
    
    # Add examples
    concept.add_example((0, 1))  # 0 + 1 = 1
    concept.add_example((1, 2))  # 1 + 1 = 2
    concept.add_example((2, 3))  # 2 + 1 = 3
    concept.add_example((3, 4))  # 3 + 1 = 4
    concept.add_example((4, 5))  # 4 + 1 = 5
    
    return concept

def test_equivalence():
    """Test the Equivalence production rule"""
    from frame.productions.concepts.map_iterate import create_successor_concept

    print("\n=== Testing Equivalence Production Rule ===")
    
    # Test predicate equivalence
    from frame.knowledge_base.demonstrations import is_perfect, is_even
    even_perfect = Concept(
        name="is_even_perfect",
        description="Tests if n is an even perfect number",
        symbolic_definition=lambda n:
            And(
                ConceptApplication(is_even, n),
                ConceptApplication(is_perfect, n)
            ),
        computational_implementation=lambda n:
            is_even.compute(n) and is_perfect.compute(n),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=1
        )
    )
    
    # Add examples (first few even perfect numbers)
    even_perfect.add_example((6,))
    even_perfect.add_example((28,))
    even_perfect.add_example((496,))
    
    # Add nonexamples
    even_perfect.add_nonexample((4,))   # Even but not perfect
    even_perfect.add_nonexample((10,))  # Even but not perfect
    even_perfect.add_nonexample((15,))  # Not even
    
    # Create concept for Mersenne form numbers
    mersenne_form = create_mersenne_form_concept()
    
    # Test function equivalence
    add1 = create_add1_concept()
    successor = create_successor_concept()

    # Create and apply Equivalence
    equivalence = EquivalenceRule()
    
    # Test get_input_types
    print("\nTesting get_input_types:")
    input_types = equivalence.get_input_types()
    print(f"Valid input types: {input_types}")
    
    # Test predicate equivalence
    print("\nTesting predicate equivalence (even_perfect ↔ mersenne_form)...")
    can_apply = equivalence.can_apply(even_perfect, mersenne_form)
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create predicate conjecture...")
        conjecture = equivalence.apply(even_perfect, mersenne_form)
        
        # Show symbolic form
        print("\nSymbolic form of conjecture:")
        symbolic_expr = conjecture.symbolic()
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
    
    # Test function equivalence
    print("\nTesting function equivalence (add1 ↔ successor)...")
    can_apply = equivalence.can_apply(add1, successor)
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create function conjecture...")
        conjecture = equivalence.apply(add1, successor)
        print("\nSymbolic form of function conjecture:")
        symbolic_expr = conjecture.symbolic()

        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        
        return conjecture
    return None

if __name__ == "__main__":
    test_equivalence() 