"""
This module implements the Specialize production rule for specializing predicates by fixing arguments.
"""

from typing import List, Optional, Tuple, Any, Dict, Type, Union
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Var,
    ConceptApplication,
    Entity,
    Concept,
    ExampleType,
    ExampleStructure,
    ConceptType,
    Equals,
    SetCardinality,
    Nat,
)


class SpecializeRule(ProductionRule):
    """
    Production rule that takes a predicate or function concept and produces a new concept
    by fixing one of its arguments to a specific value.

    For example:
    - Given proper_divisors_count(n, k) which checks if k is the number of proper divisors of n
    - Applying SpecializeRule with index=1 and value=one_concept
    - Produces specialized_proper_divisors_count_at_1_to_one(n) which checks if n has exactly one proper divisor

    Or for functions:
    - Given tau(n, m) which returns the number of divisors of n in m
    - Applying SpecializeRule with index=1 and value=two_concept
    - Produces specialized_tau_at_1_to_two(n) which returns whether n has exactly 2 divisors (is prime)

    Special cases:
    1. Function outputs:
    - When index_to_specialize equals the function's input_arity, we're specializing the output
    - For example, specializing tau(n) with index=1 and two_concept creates a predicate is_prime(n) that checks if tau(n) == 2
    - This produces an Equals(function, value) concept

    2. Value concepts:
    - The value concept can be either:
      a) A constant concept (preferred)
      b) A function or predicate whose output type matches the specialized argument
    """

    def __init__(self, verbose: bool = False):
        super().__init__(
            name="specialize",
            description="Creates a new concept by fixing one argument of a predicate or function to a specific value, or by specializing a function's output",
            type="Concept",
        )
        self.verbose = verbose

    def get_input_types(
        self,
    ) -> List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]:
        """
        Get the types of inputs this rule expects.

        Returns:
            List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]:
                A list containing tuples for:
                1. The concept to specialize (function or predicate)
                2. The value concept (constant, function, or predicate)
        """
        return [
            (
                Concept,
                [ConceptType.FUNCTION, ConceptType.PREDICATE],
            ),  # First input: function or predicate
            (
                Concept,
                [ConceptType.CONSTANT, ConceptType.FUNCTION],
            ),  # Second input: constant preferred
        ]

    def get_valid_parameterizations(self, *inputs: Entity) -> List[Dict[str, Any]]:
        """
        Get valid parameterizations for specializing the given concepts.

        Args:
            *inputs: Two concepts - the concept to specialize and the value concept

        Returns:
            List[Dict[str, Any]]: List of valid parameter dictionaries, each containing:
            - index_to_specialize: The index of the argument to specialize
        """
        if len(inputs) != 2 or not all(isinstance(x, Concept) for x in inputs):
            return []

        concept, value_concept = inputs
        concept_type = concept.examples.example_structure.concept_type
        input_arity = concept.examples.example_structure.input_arity

        if input_arity == 0:
            return []

        # Get value type based on concept type
        value_type = value_concept.examples.example_structure.concept_type
        if value_type == ConceptType.CONSTANT:
            value_output_type = (
                value_concept.examples.example_structure.component_types[0]
            )
        elif value_type == ConceptType.PREDICATE:
            return []
        else:
            # For functions, use their output type
            value_output_type = (
                value_concept.examples.example_structure.component_types[-1]
            )

        valid_parameterizations = []

        # Check each possible index for specialization
        for index in range(input_arity):
            # Check type compatibility for input specialization
            concept_type_at_index = concept.examples.example_structure.component_types[
                index
            ]
            if concept_type_at_index == value_output_type:
                valid_parameterizations.append({"index_to_specialize": index})

        # Check for output specialization (only for functions)
        if concept_type == ConceptType.FUNCTION:
            # Check type compatibility for output specialization
            function_output_type = concept.examples.example_structure.component_types[
                -1
            ]

            # Check if the function has more than one output variable
            output_count = (
                len(concept.examples.example_structure.component_types) - input_arity
            )

            if function_output_type == value_output_type and output_count <= 1:
                valid_parameterizations.append({"index_to_specialize": input_arity})

        return valid_parameterizations

    def can_apply(
        self, *inputs: Entity, index_to_specialize: int, verbose: bool = True
    ) -> bool:
        """
        Check if this rule can be applied to the inputs.

        Requirements:
        1. Two input concepts:
           - First must be function or predicate
           - Second can be constant, function of arity 0
        2. For input specialization: index must be < input_arity
        3. For output specialization: index must equal input_arity and concept must be a function
        4. Types must match at specialization point
        """
        if verbose:
            print("\nChecking if SpecializeRule can be applied:")

        if len(inputs) != 2 or not all(isinstance(x, Concept) for x in inputs):
            if verbose:
                print("❌ Failed: Must have exactly two inputs of type Concept")
            return False

        concept, value_concept = inputs
        if verbose:
            print(f"✓ First input is a concept: {concept.name}")
            print(f"✓ Second input is a concept: {value_concept.name}")

        # Get concept types
        concept_type = concept.examples.example_structure.concept_type
        value_type = value_concept.examples.example_structure.concept_type

        # Check that first concept is function or predicate
        if concept_type not in [ConceptType.FUNCTION, ConceptType.PREDICATE]:
            if verbose:
                print("❌ Failed: First concept must be a function or predicate")
            return False

        # Check that value concept is valid type
        if value_type not in [
            ConceptType.CONSTANT,
            ConceptType.FUNCTION,
        ]:
            if verbose:
                print(
                    "❌ Failed: Value concept must be a constant, function, or predicate"
                )
            return False

        if value_concept.examples.example_structure.input_arity != 0:
            if verbose:
                print("❌ Failed: Value concept must have arity 0")
            return False

        if not (value_concept.has_computational_implementation() or len(value_concept.examples.get_examples()) > 0):
            if verbose:
                print("❌ Failed: Value concept must have a computational implementation or examples")
            return False

        input_arity = concept.examples.example_structure.input_arity

        # Check if we're specializing the output (index equals input_arity)
        is_output_specialization = index_to_specialize == input_arity

        # Handle output specialization case
        if is_output_specialization:
            if concept_type != ConceptType.FUNCTION:
                if verbose:
                    print(
                        "❌ Failed: For output specialization, concept must be a function"
                    )
                return False

            # Check if the function has more than one output variable
            output_count = (
                len(concept.examples.example_structure.component_types) - input_arity
            )
            if output_count > 1:
                if verbose:
                    print(
                        "❌ Failed: Cannot specialize output of a function with multiple outputs"
                    )
                return False

            # Check type compatibility between function output and value
            function_output_type = concept.examples.example_structure.component_types[
                -1
            ]
            value_output_type = (
                value_concept.examples.example_structure.component_types[0]
            )

            if function_output_type != value_output_type:
                if verbose:
                    print("❌ Failed: Type mismatch between function output and value")
                return False

            if verbose:
                print("✓ Valid function output to specialize")
            return True

        # Handle input specialization case
        # Check minimum arity
        min_arity = 2 if concept_type == ConceptType.PREDICATE else 1
        if input_arity < min_arity:
            if verbose:
                print(f"❌ Failed: Concept must take at least {min_arity} arguments")
            return False

        # Validate specialization index
        if not (0 <= index_to_specialize < input_arity):
            if verbose:
                print("❌ Failed: Invalid specialization index")
            return False

        # Check type compatibility
        concept_type_at_index = concept.examples.example_structure.component_types[
            index_to_specialize
        ]
        value_output_type = value_concept.examples.example_structure.component_types[0]

        if concept_type_at_index != value_output_type:
            if verbose:
                print("❌ Failed: Type mismatch between concept argument and value")
            return False

        if verbose:
            print("✓ Valid concept to specialize")
        return True

    def determine_verification_capabilities(self, *inputs: Entity, index_to_specialize: int) -> Tuple[bool, bool]:
        """
        Determine verification capabilities for specialization.
        
        For specialization, verification capabilities depend on the input concept and value concept:
        - For output specialization (checking if output equals a value):
          We need the original function to reliably compute outputs.
        - For input specialization:
          We need the original concept to be able to verify examples/nonexamples.
          
        Returns:
            Tuple[bool, bool]: (can_add_examples, can_add_nonexamples)
        """
        if not inputs or len(inputs) < 2:
            return True, True
            
        concept, value_concept = inputs
        
        # Get capabilities of base concept
        concept_can_add_examples = getattr(concept, "can_add_examples", True)
        concept_can_add_nonexamples = getattr(concept, "can_add_nonexamples", True)
        
        # Get capabilities of value concept
        value_can_add_examples = getattr(value_concept, "can_add_examples", True)
        
        # Get input arity to determine if this is output specialization
        input_arity = concept.examples.example_structure.input_arity
        is_output_specialization = (index_to_specialize == input_arity)
        
        # For output specialization, we need both the function and value concept to be reliable
        if is_output_specialization:
            return (concept_can_add_examples and value_can_add_examples, 
                   concept_can_add_nonexamples and value_can_add_examples)
        
        # For input specialization, inherit capabilities from the base concept
        return concept_can_add_examples, concept_can_add_nonexamples

    def apply(
        self, *inputs: Entity, index_to_specialize: int, verbose: bool = False
    ) -> Entity:
        """
        Apply the specialization rule to create a new concept.

        Args:
            *inputs: The concept to specialize and the value concept
            index_to_specialize: Index of argument to fix
            verbose: Whether to print debug information

        Returns:
            Entity: The specialized concept
        """
        if not self.can_apply(
            *inputs, index_to_specialize=index_to_specialize, verbose=verbose
        ):
            raise ValueError("Cannot apply Specialization to these inputs")

        concept, value_concept = inputs
        value_name = value_concept.name
        fixed_value = self._get_fixed_value(value_concept)
        
        # Get verification capabilities
        can_add_examples, can_add_nonexamples = self.determine_verification_capabilities(
            *inputs, index_to_specialize=index_to_specialize
        )

        # Handle output specialization for functions
        if index_to_specialize == concept.examples.example_structure.input_arity:
            new_concept = self._create_output_specialized_concept(
                concept, fixed_value, value_name, can_add_examples, can_add_nonexamples
            )
        else:
            new_concept = self._create_input_specialized_concept(
                concept, index_to_specialize, fixed_value, value_name, 
                can_add_examples, can_add_nonexamples
            )

        # Transform examples
        self._transform_examples(new_concept, concept, index_to_specialize, fixed_value)
        return new_concept

    def _get_fixed_value(self, value_concept: Entity) -> Any:
        """Extract the fixed value from a value concept."""
        try:
            if (
                value_concept.examples.example_structure.concept_type
                == ConceptType.CONSTANT
            ):
                try:
                    return value_concept.compute()
                except (AttributeError, TypeError):
                    example = next(iter(value_concept.examples.get_examples()))
                    return (
                        example.value[0]
                        if isinstance(example.value, tuple)
                        else example.value
                    )
            else:
                try:
                    return value_concept.compute()
                except (AttributeError, TypeError):
                    example = next(iter(value_concept.examples.get_examples()))
                    return example.value[-1]
        except (StopIteration, AttributeError, TypeError) as e:
            raise ValueError(
                f"Could not determine fixed value from value concept {value_concept.name}. "
                "Make sure it either has a compute() method or examples."
            )

    def _create_output_specialized_concept(
        self, concept: Entity, fixed_value: Any, value_name: str,
        can_add_examples: bool, can_add_nonexamples: bool
    ) -> Entity:
        """Create a new concept that checks if the output equals the fixed value."""

        def _compute_output_specialized(concept, *args):
            return concept.compute(*args) == fixed_value

        return Concept(
            name=f"specialized_({concept.name}_output_eq_{value_name})",
            description=f"Specialization of {concept.name} checking if output equals {fixed_value}",
            symbolic_definition=lambda *args: Equals(
                ConceptApplication(concept, *args), Nat(fixed_value)
            ),
            computational_implementation=lambda *args: _compute_output_specialized(concept, *args)
                if concept.has_computational_implementation()
                else None,
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=concept.examples.example_structure.component_types[:-1],
                input_arity=concept.examples.example_structure.input_arity,
            ),
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples,
        )

    def _create_input_specialized_concept(
        self, concept: Entity, index_to_specialize: int, fixed_value: Any, value_name: str,
        can_add_examples: bool, can_add_nonexamples: bool
    ) -> Entity:
        """Create a new concept with one input specialized to a fixed value."""
        concept_type = concept.examples.example_structure.concept_type

        # Create new type tuple without the specialized argument
        component_types = list(concept.examples.example_structure.component_types)
        component_types.pop(index_to_specialize)
        new_arity = (
            len(component_types) - 1
            if concept_type == ConceptType.FUNCTION
            else len(component_types)
        )

        # Special case: zero-arity predicate
        if concept_type == ConceptType.PREDICATE and new_arity == 0:
            component_types = tuple()
        else:
            component_types = tuple(component_types)

        def specialized_symbolic(*args):
            """Create symbolic definition with fixed value"""
            return ConceptApplication(
                concept,
                *[
                    (
                        args[i]
                        if i < index_to_specialize
                        else (
                            args[i - 1] if i > index_to_specialize else Nat(fixed_value)
                        )
                    )
                    for i in range(concept.examples.example_structure.input_arity)
                ],
            )

        def specialized_compute(*args):
            """Insert fixed value at specialized index"""
            full_args = list(args)
            full_args.insert(index_to_specialize, fixed_value)
            return concept.compute(*full_args)

        return Concept(
            name=f"specialized_({concept.name}_at_{index_to_specialize}_to_{value_name})",
            description=f"Specialization of {concept.name} with argument {index_to_specialize} fixed to {fixed_value}",
            symbolic_definition=specialized_symbolic,
            computational_implementation=
                specialized_compute 
                    if concept.has_computational_implementation() else None,
            example_structure=ExampleStructure(
                concept_type=concept_type,
                component_types=component_types,
                input_arity=new_arity,
            ),
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples,
        )

    def _transform_examples(
        self, new_concept: Entity, concept: Entity, index_to_specialize: int, value: Any
    ):
        """Transform examples from the base concept to the specialized concept.

        For each example in the base concept:
        1. Check if the specialized argument matches the fixed value
        2. If it matches, create a new example without that argument
        3. If it doesn't match, create a nonexample (for input specialization)
        4. Add the new example/nonexample to the specialized concept
        """

        # Transform positive examples
        for ex in concept.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue

            # Create a new example with the specialized argument removed
            new_args = list(ex.value)

            # Check if this example has the right value at the specified index
            if ex.value[index_to_specialize] == value:
                # Remove the specialized argument
                new_args.pop(index_to_specialize)

                # Add the new example to the new concept
                try:
                    if new_args:  # If there are still arguments left
                        new_concept.add_example(tuple(new_args))
                    else:  # If no arguments left, add a simple True example
                        new_concept.add_example((True,))
                except ValueError:
                    continue
            else:
                # For input specialization, examples that don't match become nonexamples
                # Remove the specialized argument
                new_args.pop(index_to_specialize)

                # Add as nonexample
                try:
                    if new_args:  # If there are still arguments left
                        new_concept.add_nonexample(tuple(new_args))
                except ValueError:
                    continue
                # add non example
        # Transform negative examples (if available)
        if hasattr(concept.examples, "get_nonexamples"):
            for ex in concept.examples.get_nonexamples():
                if not isinstance(ex.value, tuple):
                    continue

                # Create a new example with the specialized argument removed
                new_args = list(ex.value)

                # Check if this example has the right value at the specified index
                if ex.value[index_to_specialize] == value:
                    # Remove the specialized argument
                    new_args.pop(index_to_specialize)

                    # Add the new nonexample to the new concept
                    try:
                        if new_args:  # If there are still arguments left
                            new_concept.add_nonexample(tuple(new_args))
                        else:  # If no arguments left, add a simple False example
                            new_concept.add_nonexample((False,))
                    except ValueError:
                        continue


def create_proper_divisors_count_concept():
    """Helper to create a concept for checking number of proper divisors"""
    from frame.knowledge_base.demonstrations import proper_divisors

    concept = Concept(
        name="proper_divisors_count",
        description="Checks if k is the number of proper divisors of n",
        symbolic_definition=lambda n, k: Equals(
            k, SetCardinality(ConceptApplication(proper_divisors, n))
        ),
        computational_implementation=lambda n, k: len(proper_divisors.compute(n)) == k,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
    )

    # Add examples
    concept.add_example((4, 2))  # 4 has two proper divisors: 1, 2
    concept.add_example((6, 3))  # 6 has three proper divisors: 1, 2, 3
    concept.add_example((8, 3))  # 8 has three proper divisors: 1, 2, 4
    concept.add_example((7, 1))  # 7 has one proper divisor: 1

    # Add nonexamples
    concept.add_nonexample((4, 3))  # 4 doesn't have three proper divisors
    concept.add_nonexample((6, 2))  # 6 doesn't have two proper divisors
    concept.add_nonexample((8, 2))  # 8 doesn't have two proper divisors
    concept.add_nonexample((7, 2))  # 7 doesn't have two proper divisors

    return concept


def test_specialize():
    """Test the Specialize production rule"""
    print("\n=== Testing Specialize Production Rule ===")

    # Create proper_divisors_count concept
    proper_divisors_count = create_proper_divisors_count_concept()
    print("\nCreated proper_divisors_count concept with examples:")
    print(
        f"Examples: {[ex.value for ex in proper_divisors_count.examples.get_examples()]}"
    )
    print(
        f"Nonexamples: {[ex.value for ex in proper_divisors_count.examples.get_nonexamples()]}"
    )

    # Create one concept for specialization
    from frame.productions.concepts.map_iterate import one_concept

    # Import multiply concept from demonstrations
    from frame.knowledge_base.demonstrations import multiplication

    # Create Specialize rule
    specialize = SpecializeRule()

    # Test get_input_types
    print("\nTesting get_input_types:")
    input_types = specialize.get_input_types()
    print(f"Expected input types: {input_types}")

    # Test get_valid_parameterizations
    print("\nTesting get_valid_parameterizations:")

    # Test with proper_divisors_count and one_concept
    valid_params_pdc = specialize.get_valid_parameterizations(
        proper_divisors_count, one_concept
    )
    print(
        f"Valid parameterizations for proper_divisors_count and one_concept: {valid_params_pdc}"
    )

    # Test with multiplication and one_concept
    valid_params_mult = specialize.get_valid_parameterizations(
        multiplication, one_concept
    )
    print(
        f"Valid parameterizations for multiplication and one_concept: {valid_params_mult}"
    )

    # Test applying the rule to proper_divisors_count
    print("\nChecking if rule can be applied to proper_divisors_count...")
    can_apply = specialize.can_apply(
        proper_divisors_count, one_concept, index_to_specialize=1
    )
    print(f"Can apply: {can_apply}")

    if can_apply:
        print("\nApplying rule to create has_one_proper_divisor...")
        has_one_proper_divisor = specialize.apply(
            proper_divisors_count, one_concept, index_to_specialize=1
        )

        # Show transformed examples
        print("\nTransformed examples:")
        print(
            f"Examples: {[ex.value for ex in has_one_proper_divisor.examples.get_examples()]}"
        )
        print(
            f"Nonexamples: {[ex.value for ex in has_one_proper_divisor.examples.get_nonexamples()]}"
        )

        # Test some computations
        test_cases = [2, 3, 4, 5, 6, 7, 8, 9]
        print("\nTesting computations:")
        for n in test_cases:
            result = has_one_proper_divisor.compute(n)
            print(f"has_one_proper_divisor({n}) = {result}")

        # Test translations
        print("\nTesting translations:")
        n = Var("n")
        symbolic_expr = has_one_proper_divisor(n)

        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())

    # Test specializing successor with zero
    print("\n=== Testing Specializing Successor with Zero ===")

    # Create successor and zero concepts
    from frame.productions.concepts.map_iterate import (
        create_successor_concept,
        zero_concept,
    )

    successor = create_successor_concept()
    zero = zero_concept

    print(
        f"Successor concept: {successor.name}, type: {successor.examples.example_structure.concept_type}, arity: {successor.examples.example_structure.input_arity}"
    )
    print(
        f"Zero concept: {zero.name}, type: {zero.examples.example_structure.concept_type}, arity: {zero.examples.example_structure.input_arity}"
    )

    # Test get_valid_parameterizations
    valid_params = specialize.get_valid_parameterizations(successor, zero)
    print(f"\nValid parameterizations for successor and zero: {valid_params}")

    # Check if rule can be applied
    can_apply = specialize.can_apply(successor, zero, index_to_specialize=0)
    print(f"\nCan apply specialize rule to successor and zero: {can_apply}")

    if can_apply:
        # Apply the rule to create "one" concept
        one = specialize.apply(successor, zero, index_to_specialize=0)

        print(f"\nCreated concept: {one.name}")
        print(f"Type: {one.examples.example_structure.concept_type}")
        print(f"Input arity: {one.examples.example_structure.input_arity}")
        print(f"Component types: {one.examples.example_structure.component_types}")

        # Test computation
        result = one.compute()
        print(f"\nComputation result: {result}")

    return has_one_proper_divisor if "has_one_proper_divisor" in locals() else None


if __name__ == "__main__":
    test_specialize()
