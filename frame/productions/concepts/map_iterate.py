"""
This module implements the MapIterate production rule for iterating functions.
"""

from typing import List, Optional, Set, Tuple, Any, Union, Dict, Type
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression,
    Lambda,
    Var,
    ConceptApplication,
    Fold,
    Nat,
    Succ,
    Zero,
    Entity,
    Concept,
    Example,
    ExampleType,
    ExampleStructure,
    ConceptType,
)


class MapIterateRule(ProductionRule):
    """
    A production rule that applies a fold operation to a function concept, optionally with an accumulator concept.

    Inputs either:
    1. A unary function f: domain -> domain to create g(a,n) that applies f to a, n times
       Example: successor -> addition
    2. A binary function f: domain × domain -> domain and an accumulator concept to create
       g(a,n) that applies f(_, a) n times starting from the accumulator
       Example: (addition, zero) -> multiplication
               (multiplication, one) -> power
    """

    def __init__(self):
        super().__init__(
            name="map_iteration",
            description="Creates a new concept by folding/iterating a function",
            type="Concept",
        )

    def get_input_types(
        self,
    ) -> List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]:
        """
        Get the types of inputs this rule expects.

        Returns:
            List[List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]]:
                A list of alternative input type specifications, where each alternative is a list of tuples.
                This rule accepts either:
                - A single unary function concept
                - A binary function concept and a constant/function concept with arity 0
        """
        # This rule can accept either:
        # 1. A single unary function (input_arity=1)
        # 2. A binary function (input_arity=2) and a constant concept (input_arity=0)
        return [
            [(Concept, ConceptType.FUNCTION)],  # Option 1: Single unary function
            [
                (Concept, ConceptType.FUNCTION),
                (
                    Concept,
                    [ConceptType.FUNCTION, ConceptType.CONSTANT],
                ),  # Allow both FUNCTION and CONSTANT
            ],  # Option 2: Binary function + constant
        ]

    def get_valid_parameterizations(self, *inputs: Entity) -> List[Dict[str, Any]]:
        """
        Get valid parameterizations for map iteration.

        Args:
            *inputs: Either a single unary function or a binary function and an accumulator

        Returns:
            List of valid parameter dictionaries (empty for this rule as it requires no parameters)
        """
        # This rule doesn't require any parameters, so just check if we can apply it
        if not self.can_apply(*inputs, verbose=False):
            return []  # Invalid inputs
        return [{}]

    def can_apply(self, *inputs: Entity, verbose: bool = True) -> bool:
        """
        Check if this rule can be applied to the inputs.

        Requirements for unary function:
        1. Single input concept
        2. Input concept must be a unary function
        3. Types must be numeric
        4. Output arity must be 1

        Requirements for binary function:
        1. Two input concepts: function and accumulator
        2. First input must be a binary function
        3. Second input must be a constant (arity 0)
        4. Types must be numeric
        5. Output arity must be 1

        Args:
            *inputs: Input entities to check
            verbose: Whether to print debug information
        """
        if verbose:
            print("Checking requirements:")

        # First check if inputs match any of our expected input type alternatives
        if not self.check_input_types(*inputs):
            if verbose:
                print("❌ Failed: Inputs don't match expected types")
            return False

        # Check if we have valid inputs
        if not inputs or not all(isinstance(x, Concept) for x in inputs):
            if verbose:
                print("❌ Failed: All inputs must be concepts")
            return False

        base_concept = inputs[0]
        if verbose:
            print(f"✓ First input is a concept: {base_concept.name}")

        # Check that the concept is a function
        if base_concept.examples.example_structure.concept_type != ConceptType.FUNCTION:
            if verbose:
                print("❌ Failed: First input concept must be a function")
            return False

        # Get input arity
        input_arity = base_concept.examples.example_structure.input_arity

        # Unary function case
        if input_arity == 1:
            if len(inputs) != 1:
                if verbose:
                    print("❌ Failed: Unary function requires exactly one input")
                return False

            if verbose:
                print("✓ Valid unary function")
        # Binary function case
        elif input_arity == 2:
            if len(inputs) != 2:
                if verbose:
                    print("❌ Failed: Binary function requires exactly two inputs")
                return False

            acc_concept = inputs[1]
            if not isinstance(acc_concept, Concept):
                if verbose:
                    print("❌ Failed: Second input must be a concept")
                return False

            if acc_concept.examples.example_structure.input_arity != 0:
                if verbose:
                    print("❌ Failed: Second input must be a constant (arity 0)")
                return False

            if verbose:
                print(f"✓ Second input is a constant concept: {acc_concept.name}")
        else:
            if verbose:
                print("❌ Failed: Function must be unary or binary")
            return False

        # Check that all types are numeric
        component_types = base_concept.examples.example_structure.component_types
        if not all(t == ExampleType.NUMERIC for t in component_types):
            if verbose:
                print("❌ Failed: Function must map numeric domain to numeric domain")
            return False

        # Check that output arity is 1
        output_arity = len(component_types) - input_arity
        if output_arity != 1:
            if verbose:
                print(
                    f"❌ Failed: Function must have output arity of 1, but got {output_arity}"
                )
            return False

        # For binary function case, check the accumulator concept
        if input_arity == 2 and len(inputs) == 2:
            acc_concept = inputs[1]
            if not isinstance(acc_concept, Concept):
                if verbose:
                    print("❌ Failed: Second input must be a concept")
                return False

            if (
                not hasattr(acc_concept.examples, "example_structure")
                or acc_concept.examples.example_structure.concept_type
                not in [ConceptType.FUNCTION, ConceptType.CONSTANT]
                or acc_concept.examples.example_structure.input_arity != 0
            ):
                if verbose:
                    print(
                        "❌ Failed: Second input must be a constant concept (arity 0)"
                    )
                return False

        if verbose:
            print(
                f"✓ Valid {'binary' if input_arity == 2 else 'unary'} function domain -> domain with output arity 1"
            )
        return True

    def determine_verification_capabilities(self, *inputs: Entity) -> Tuple[bool, bool]:
        """
        Determine whether the resulting map_iterate concept can verify examples and nonexamples.
        
        For both unary and binary function cases:
        - Can verify examples if the input function can verify examples
        - Can verify nonexamples if the input function can verify nonexamples
        
        For binary functions, we also need the accumulator concept to be reliable.
        
        Args:
            *inputs: Input entities to determine capabilities for
            
        Returns:
            Tuple[bool, bool]: (can_add_examples, can_add_nonexamples)
        """
        if not inputs or not all(isinstance(x, Concept) for x in inputs):
            return (False, False)
            
        base_concept = inputs[0]
        is_binary = base_concept.examples.example_structure.input_arity == 2
        
        # Default to assuming capabilities are reliable unless we know otherwise
        can_add_examples = base_concept.can_add_examples
        can_add_nonexamples = base_concept.can_add_nonexamples
        
        if is_binary and len(inputs) > 1:
            acc_concept = inputs[1]
            # For binary function, we also need the accumulator to be reliable
            acc_can_add_examples = acc_concept.can_add_examples
            acc_can_add_nonexamples = acc_concept.can_add_nonexamples
            
            can_add_examples = can_add_examples and acc_can_add_examples
            can_add_nonexamples = can_add_nonexamples and acc_can_add_nonexamples
        
        return (can_add_examples, can_add_nonexamples)

    def apply(self, *inputs: Entity) -> Entity:
        """
        Apply the map iteration rule to create a new concept.

        For unary function f: domain -> domain:
        - Creates g: domain × nat -> domain where g(a,n) applies f to a, n times

        For binary function f: domain × domain -> domain and accumulator acc:
        - Creates g: domain × nat -> domain where g(a,n) applies f(a, _) n times starting from acc
        """
        if not self.can_apply(*inputs):
            raise ValueError("Cannot apply MapIteration to these inputs")

        base_concept = inputs[0]
        is_binary = base_concept.examples.example_structure.input_arity == 2
        
        # Determine verification capabilities
        can_add_examples, can_add_nonexamples = self.determine_verification_capabilities(*inputs)

        def iterate_compute(a, n):
            """Helper function to compute iteration"""
            if n < 0:
                raise ValueError("Number of iterations must be non-negative")

            if is_binary:
                acc_concept = inputs[1]
                result = acc_concept.compute()
                for _ in range(n):
                    result = base_concept.compute(a, result)
            else:
                # For addition: a + n = applying successor to a, n times
                # When n = 0, we should return a (no iterations)
                result = a
                for _ in range(n):
                    result = base_concept.compute(result)
            return result

        # Create the new concept that represents folding/iteration
        new_concept = Concept(
            name=f"iterate_({base_concept.name})" if not is_binary else f"iterate_({base_concept.name}_with_{inputs[1].name})",
            description=f"Applies {base_concept.name} iteratively",
            symbolic_definition=lambda a, n: Fold(
                n,  # Number of iterations
                inputs[1].symbolic() if is_binary else a,  # Starting value
                Lambda(
                    "x",
                    ConceptApplication(base_concept, a, Var("x"))
                    if is_binary
                    else ConceptApplication(base_concept, Var("x")),
                ),  # Step function
            ),
            computational_implementation=iterate_compute,
            example_structure=ExampleStructure(
                concept_type=ConceptType.FUNCTION,
                component_types=(
                    ExampleType.NUMERIC,
                    ExampleType.NUMERIC,
                    ExampleType.NUMERIC,
                ),
                input_arity=2,  # Takes two inputs: value and iteration count
            ),
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples,
        )

        # Transform examples
        self._transform_examples(new_concept, base_concept)

        return new_concept

    def _transform_examples(self, new_concept: Entity, base_concept: Entity):
        """Transform examples from the base concept into examples for the iterated concept."""
        # Get a sample of examples from the base concept
        examples = base_concept.examples.get_examples()
        is_binary = base_concept.examples.example_structure.input_arity == 2

        for ex in examples:
            if not isinstance(ex.value, tuple):
                continue

            if is_binary:
                if len(ex.value) != 3:  # input1, input2, output
                    continue
                input_val = ex.value[1]  # Use second input as the value to iterate with
            else:
                if len(ex.value) != 2:  # input and output
                    continue
                input_val = ex.value[0]

            # Create examples with different iteration counts
            iterations = [0, 1, 2]  # Keep a small set of examples
            for n in iterations:
                try:
                    result = new_concept.compute(input_val, n)
                    new_concept.add_example((input_val, n, result))
                except (ValueError, TypeError):
                    continue


def create_successor_concept():
    """Helper to create a successor concept with examples"""
    succ = Concept(
        name="successor",
        description="The successor function n -> n+1",
        symbolic_definition=lambda n: Succ(n),
        computational_implementation=lambda n: n + 1,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1,
        ),
    )

    # Add examples - each example is (input, output)
    succ.add_example((0, 1))  # 0 -> 1
    succ.add_example((1, 2))  # 1 -> 2
    succ.add_example((2, 3))  # 2 -> 3
    succ.add_example((3, 4))  # 3 -> 4
    succ.add_example((4, 5))  # 4 -> 5
    succ.add_example((5, 6))  # 5 -> 6
    succ.add_example((6, 7))  # 6 -> 7
    succ.add_example((7, 8))  # 7 -> 8
    succ.add_example((8, 9))  # 8 -> 9
    succ.add_example((9, 10))  # 9 -> 10

    return succ


# Zero and One concepts for use as accumulators in tests
zero_concept = Concept(
    name="zero",
    description="The constant zero",
    symbolic_definition=lambda: Zero(),
    computational_implementation=lambda: 0,
    example_structure=ExampleStructure(
        concept_type=ConceptType.CONSTANT,
        component_types=(ExampleType.NUMERIC,),
        input_arity=0,
    ),
)
zero_concept.add_example((0,))  # Add example with the constant's value

one_concept = Concept(
    name="one",
    description="The constant one",
    symbolic_definition=lambda: Nat(1),
    computational_implementation=lambda: 1,
    example_structure=ExampleStructure(
        concept_type=ConceptType.CONSTANT,
        component_types=(ExampleType.NUMERIC,),
        input_arity=0,
    ),
)
one_concept.add_example((1,))  # Add example with the constant's value


def test_map_iteration():
    """Test the map iteration production rule"""
    print("\n=== Testing MapIterate Production Rule ===")

    # Create a unary function (successor)
    succ = create_successor_concept()

    print("\nCreated successor concept with examples:")
    print(f"Examples: {[ex.value for ex in succ.examples.get_examples()]}")

    # Create MapIterate rule
    map_iterate = MapIterateRule()

    # Test get_input_types
    print("\nTesting get_input_types:")
    input_types = map_iterate.get_input_types()
    print(f"Expected input types: {input_types}")

    # Test get_valid_parameterizations
    print("\nTesting get_valid_parameterizations:")

    # Test with unary function (successor)
    print("\nTesting with unary function (successor):")
    valid_params_unary = map_iterate.get_valid_parameterizations(succ)
    print(f"Valid parameterizations for successor: {valid_params_unary}")

    # Test with binary function (addition) and accumulator (zero)
    from frame.knowledge_base.demonstrations import addition

    print("\nTesting with binary function (addition) and accumulator (zero):")
    valid_params_binary = map_iterate.get_valid_parameterizations(
        addition, zero_concept
    )
    print(f"Valid parameterizations for addition + zero: {valid_params_binary}")

    # Test with invalid inputs
    print("\nTesting with invalid inputs:")

    # Test with binary function but no accumulator
    invalid_params1 = map_iterate.get_valid_parameterizations(addition)
    print(
        f"Valid parameterizations for addition without accumulator (should be empty): {invalid_params1}"
    )

    # Test with unary function and accumulator (should be invalid)
    invalid_params2 = map_iterate.get_valid_parameterizations(succ, zero_concept)
    print(
        f"Valid parameterizations for successor with accumulator (should be empty): {invalid_params2}"
    )

    # Test applying the rule to successor (should create addition)
    print("\n--- Testing Unary Function Case: Successor -> Addition ---")
    print("\nChecking if rule can be applied to successor...")
    can_apply_unary = map_iterate.can_apply(succ)
    print(f"Can apply: {can_apply_unary}")

    if can_apply_unary:
        print("\nApplying rule to create addition...")
        addition_concept = map_iterate.apply(succ)

        # Show transformed examples
        print("\nTransformed examples:")
        print(
            f"Examples: {[ex.value for ex in addition_concept.examples.get_examples()]}"
        )

        # Test some computations
        test_cases = [(2, 3), (5, 0), (1, 4)]
        print("\nTesting computations:")
        for a, n in test_cases:
            result = addition_concept.compute(a, n)
            print(f"{a} + {n} = {result}")

    # Test applying the rule to addition + zero (should create multiplication)
    print("\n--- Testing Binary Function Case: Addition + Zero -> Multiplication ---")
    print("\nChecking if rule can be applied to addition + zero...")
    can_apply_binary = map_iterate.can_apply(addition, zero_concept)
    print(f"Can apply: {can_apply_binary}")

    if can_apply_binary:
        print("\nApplying rule to create multiplication...")
        multiplication_concept = map_iterate.apply(addition, zero_concept)

        # Show transformed examples
        print("\nTransformed examples:")
        print(
            f"Examples: {[ex.value for ex in multiplication_concept.examples.get_examples()]}"
        )

        # Test some computations
        test_cases = [(2, 3), (5, 0), (4, 1)]
        print("\nTesting computations:")
        for a, n in test_cases:
            result = multiplication_concept.compute(a, n)
            print(f"{a} * {n} = {result}")

    # Test applying the rule to multiplication + one (should create power)
    print("\n--- Testing Binary Function Case: Multiplication + One -> Power ---")

    # Create multiplication concept if not already created
    if "multiplication_concept" not in locals():
        from frame.knowledge_base.demonstrations import multiplication

        multiplication_concept = multiplication

    print("\nChecking if rule can be applied to multiplication + one...")
    can_apply_power = map_iterate.can_apply(multiplication_concept, one_concept)
    print(f"Can apply: {can_apply_power}")

    if can_apply_power:
        print("\nApplying rule to create power...")
        power_concept = map_iterate.apply(multiplication_concept, one_concept)

        # Show transformed examples
        print("\nTransformed examples:")
        print(f"Examples: {[ex.value for ex in power_concept.examples.get_examples()]}")

        # Test some computations
        test_cases = [(2, 3), (5, 0), (3, 2)]
        print("\nTesting computations:")
        for a, n in test_cases:
            result = power_concept.compute(a, n)
            print(f"{a}^{n} = {result}")

    # Return only the concepts that were successfully created
    return_concepts = []
    if "addition_concept" in locals():
        return_concepts.append(addition_concept)
    if "multiplication_concept" in locals():
        return_concepts.append(multiplication_concept)
    if "power_concept" in locals():
        return_concepts.append(power_concept)

    # print all concept names
    print("\nCreated concepts:")
    for concept in return_concepts:
        print(concept.name)

    return tuple(return_concepts) if return_concepts else None


if __name__ == "__main__":
    test_map_iteration()