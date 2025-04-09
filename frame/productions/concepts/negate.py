"""
This module implements the Negate production rule for creating logical negations.
"""

from typing import List, Optional, Tuple, Any, Dict, Type, Union
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Not,
    Var,
    ConceptApplication,
    Entity,
    Concept,
    ConceptType,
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
            type="Concept",
        )

    def determine_verification_capabilities(self, *inputs: Entity) -> Tuple[bool, bool]:
        """
        Negation flips the verification capabilities of the input concept.

        If a concept C can reliably verify examples but not non-examples,
        then NOT(C) can reliably verify non-examples but not examples.

        Returns:
            Tuple[bool, bool]: (can_add_examples, can_add_nonexamples)
        """
        if not inputs:
            return True, True

        # Get capabilities of the input concept
        input_concept = inputs[0]
        input_can_add_examples = input_concept.can_add_examples
        input_can_add_nonexamples = input_concept.can_add_nonexamples

        # Negation flips the capabilities
        return input_can_add_nonexamples, input_can_add_examples

    def get_input_types(
        self,
    ) -> List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]:
        """
        Get the types of inputs this rule expects.

        Returns:
            List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]:
                A list containing a single tuple for the predicate concept
        """
        return [(Concept, ConceptType.PREDICATE)]

    def get_valid_parameterizations(self, *inputs: Entity) -> List[Dict[str, Any]]:
        """
        Get valid parameterizations for negating the given concept.

        Args:
            *inputs: A single predicate concept to negate

        Returns:
            List of valid parameter dictionaries (empty for this rule as it requires no parameters)
        """
        # Check if the inputs match the expected input types
        if not self.check_input_types(*inputs):
            return []

        # The negate rule doesn't require any additional parameters
        return [{}]  # Return a list with a single empty dictionary

    def can_apply(self, *inputs: Entity, verbose: bool = True) -> bool:
        """
        Check if this rule can be applied to the inputs.

        Requirements:
        1. Single input concept
        2. Input concept must be a predicate (returns boolean)

        Args:
            *inputs: Input entities to check
            verbose: Whether to print debug information
        """
        if verbose:
            print("Checking requirements:")

        if len(inputs) != 1 or not isinstance(inputs[0], Concept):
            if verbose:
                print("❌ Failed: Must have exactly one input of type Concept")
            return False

        concept = inputs[0]
        if verbose:
            print(f"✓ Input is a concept: {concept.name}")

        # Check that the concept is a predicate
        if concept.examples.example_structure.concept_type != ConceptType.PREDICATE:
            if verbose:
                print("❌ Failed: Input concept must be a predicate")
            return False

        if verbose:
            print("✓ Input concept is a predicate")
        return True

    def apply(self, *inputs: Entity) -> Entity:
        """
        Apply the negation rule to create a new concept.

        Given a concept C, creates ¬C with:
        - Symbolic definition: Not(C(...))
        - Computational implementation: not C(...) (if C has a computational implementation)
        - Examples and nonexamples swapped
        """
        concept = inputs[0]

        def negate_compute(*args):
            """Helper function to negate the computation"""
            try:
                result = concept.compute(*args)
                if result is not None:
                    return not result
                return None
            except Exception:
                raise ValueError(f"Error negating concept {concept.name}")

        # Get verification capabilities (flipped from input)
        can_add_examples, can_add_nonexamples = (
            self.determine_verification_capabilities(*inputs)
        )

        # Create the new concept that represents the negation
        new_concept = Concept(
            name=f"not_({concept.name})",
            description=f"Negation of {concept.name}",
            symbolic_definition=lambda *args: Not(ConceptApplication(concept, *args)),
            computational_implementation=(
                negate_compute if concept.has_computational_implementation() else None
            ),
            example_structure=concept.examples.example_structure,  # Negation preserves structure
            z3_translation=self._transform_z3_translation,
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples,
        )

        # Transform examples from the base concept
        self._transform_examples(concept, new_concept)

        return new_concept

    def _transform_z3_translation(self, concept: Concept, new_concept: Concept) -> None:
        """Transform the Z3 translation of the original concept to the negated concept."""
        concept.z3_translation = (
            lambda *args: f"""
n := Exec({concept.to_z3(*args)});
return Not(n)
"""
        )

    def _transform_examples(self, concept: Concept, new_concept: Concept) -> None:
        """Transform examples and nonexamples from the original concept to the negated concept.

        Args:
            concept: The original concept.
            new_concept: The negated concept.
        """
        # Add the nonexamples of the original concept as examples of the negated concept
        for nonexample in concept.examples.get_nonexamples():
            new_concept.add_example(nonexample.value)

        # Add the examples of the original concept as nonexamples of the negated concept
        for example in concept.examples.get_examples():
            new_concept.add_nonexample(example.value)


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

    # Test get_input_types
    print("\nTesting get_input_types:")
    input_types = negate.get_input_types()
    print(f"Expected input types: {input_types}")

    # Test get_valid_parameterizations
    print("\nTesting get_valid_parameterizations:")

    # Valid input (predicate concept)
    valid_params = negate.get_valid_parameterizations(is_even)
    print(f"Valid parameterizations for is_even: {valid_params}")

    # Create a non-predicate concept to test invalid input
    from frame.knowledge_base.entities import (
        Concept,
        ExampleStructure,
        ConceptType,
        ExampleType,
    )

    # Create a simple function concept (not a predicate)
    add_one = Concept(
        name="add_one",
        description="Add 1 to a number",
        symbolic_definition=lambda x: ConceptApplication(add_one, x),
        computational_implementation=lambda x: x + 1,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1,
        ),
    )

    invalid_params = negate.get_valid_parameterizations(add_one)
    print(f"Valid parameterizations for add_one (should be empty): {invalid_params}")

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
        n = Var("n")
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
