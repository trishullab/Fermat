"""
This module implements the Constant production rule for creating constant concepts.

A constant concept represents a fixed mathematical object. This rule can create constants in two ways:
1. Taking an existing constant concept and applying a function to it
2. Taking an example from a concept and creating a constant concept from it
"""

from typing import Optional, Any, Tuple, List, Dict, Type, Union
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Entity,
    Concept,
    Example,
    ExampleType,
    ExampleStructure,
    ConceptType,
    ConceptApplication,
)


class ConstantRule(ProductionRule):
    """
    Production rule that creates constant concepts in two ways:
    1. By applying a function to an existing constant
    2. By converting an example into a constant concept
    """

    def __init__(self, verbose: bool = False):
        super().__init__(
            name="constant",
            description="Creates a new constant concept either by applying a function to an existing constant or by converting an example",
            type="Concept",
        )
        self.verbose = verbose

    def get_input_types(
        self,
    ) -> List[
        List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]
    ]:
        """Return the expected input types for this rule.

        The constant rule has two valid input patterns:
        1. A constant concept and a function concept
        2. Any concept with an example parameter
        """
        return [
            # Case 1: Function application to constant
            [(Concept, ConceptType.CONSTANT), (Concept, ConceptType.FUNCTION)],
            # Case 2: Create from example (any concept type)
            [(Concept, None)],  # Example parameter handled separately
        ]

    def get_valid_parameterizations(self, *inputs: Entity) -> List[Dict[str, Any]]:
        """Return valid parameterizations for creating constants from the given inputs.

        For function application (2 inputs), no additional parameters needed.
        For example-based creation (1 input), generate parameterizations for each valid example.
        """
        if len(inputs) == 2:
            # Function application case - no parameters needed
            return [{}]

        elif len(inputs) == 1 and isinstance(inputs[0], Concept):
            # Example-based case - generate parameterizations for each example
            concept = inputs[0]
            parameterizations = []

            # Add parameterizations for examples
            for example in concept.examples.get_examples():
                parameterizations.append({"example": example})

            return parameterizations

        return []

    def can_apply(
        self, *inputs: Entity, example: Optional[Example] = None, verbose: bool = True
    ) -> bool:
        """
        Check if this rule can be applied to the inputs.

        Two valid cases:
        1. Two inputs: (constant_concept, function_concept)
           - First concept must be a constant
           - Second concept must be a function
           - Function's first input type must match constant's output type

        2. One input: example from any concept
           - Example must be valid for its concept
        """
        if verbose:
            print("\nChecking if ConstantRule can be applied:")
            print(f"Number of inputs: {len(inputs)}")
            print(f"Example provided: {example is not None}")

        if example is not None:
            # Case 2: Creating from example
            if len(inputs) != 1:
                if verbose:
                    print(
                        "❌ Failed: Must provide exactly one concept when using example"
                    )
                return False

            if not isinstance(inputs[0], Concept):
                if verbose:
                    print("❌ Failed: Input must be a concept")
                return False

            concept = inputs[0]
            if verbose:
                print(f"✓ Input is a concept: {concept.name}")

            if not concept.examples.example_structure.validate_example(example.value):
                if verbose:
                    print(
                        f"❌ Failed: Example {example.value} is not valid for concept {concept.name}"
                    )
                return False

            if verbose:
                print("✓ Example is valid for the concept")
            return True

        else:
            # Case 1: Function application to constant
            if len(inputs) != 2:
                if verbose:
                    print(
                        "❌ Failed: Must provide constant concept and function concept"
                    )
                return False

            if not all(isinstance(inp, Concept) for inp in inputs):
                if verbose:
                    print("❌ Failed: All inputs must be concepts")
                return False

            constant, func = inputs
            if verbose:
                print(f"Checking constant concept: {constant.name}")
                print(f"Checking function concept: {func.name}")

            # Check types
            if constant.examples.example_structure.concept_type != ConceptType.CONSTANT:
                if verbose:
                    print(
                        f"❌ Failed: First concept must be a constant, got {constant.examples.example_structure.concept_type}"
                    )
                return False

            if func.examples.example_structure.concept_type != ConceptType.FUNCTION:
                if verbose:
                    print(
                        f"❌ Failed: Second concept must be a function, got {func.examples.example_structure.concept_type}"
                    )
                return False

            if verbose:
                print("✓ Concept types are valid")

            # Check type compatibility
            constant_type = constant.examples.example_structure.component_types[0]
            func_input_type = func.examples.example_structure.component_types[0]

            if constant_type != func_input_type:
                if verbose:
                    print(
                        f"❌ Failed: Type mismatch - constant type {constant_type} does not match function input type {func_input_type}"
                    )
                return False

            if verbose:
                print("✓ Types are compatible")
            return True

    def determine_verification_capabilities(self, *inputs: Entity, example: Optional[Example] = None) -> Tuple[bool, bool]:
        """
        Determine verification capabilities for constant concepts.
        
        Constants generally have high verification reliability:
        - For constants created from examples, they are inherently verifiable.
        - For constants created by applying a function to a constant, we need both 
          the function and the constant to be reliable.
          
        Returns:
            Tuple[bool, bool]: (can_add_examples, can_add_nonexamples)
        """
        # Constants don't have nonexamples, so we'll always return True for the second value
        # They either are or aren't the specific constant value
        
        # Creating constant from example
        if example is not None:
            return True, True
            
        # Applying function to constant
        if len(inputs) == 2:
            constant, func = inputs
            constant_can_add_examples = getattr(constant, "can_add_examples", True)
            func_can_add_examples = getattr(func, "can_add_examples", True)
            
            # Need both the constant and function to be reliable
            return constant_can_add_examples and func_can_add_examples, True
            
        return True, True

    def apply(self, *inputs: Entity, example: Optional[Example] = None) -> Entity:
        """
        Apply the constant rule to create a new concept.

        Two cases:
        1. Apply function to constant: creates new constant of function's output type
        2. Convert example to constant: creates constant matching example's type
        """
        if not self.can_apply(*inputs, example=example, verbose=self.verbose):
            raise ValueError("Cannot apply Constant rule to these inputs")

        if example is not None:
            # Case 2: Create from example
            concept = inputs[0]
            return self._create_from_example(concept, example)
        else:
            # Case 1: Function application
            constant, func = inputs
            return self._apply_function_to_constant(constant, func)

    def _create_from_example(self, concept: Concept, example: Example) -> Concept:
        """Create a constant concept from an example"""
        if self.verbose:
            print(
                f"\nCreating constant from example {example.value} of concept {concept.name}"
            )

        value = example.value

        # If the example is a single value (not a tuple), wrap it
        if not isinstance(value, tuple):
            value = (value,)

        try:
            # Get the type of the example
            if concept.examples.example_structure.concept_type == ConceptType.FUNCTION:
                # For functions, use the output type
                output_type = concept.examples.example_structure.component_types[-1]
                component_types = (output_type,)
                if self.verbose:
                    print(f"Using function output type: {output_type}")
            else:
                # For other concepts, use all types
                component_types = concept.examples.example_structure.component_types[
                    -1:
                ]
                if self.verbose:
                    print(f"Using concept types: {component_types}")

            def constant_compute():
                return value[
                    -1
                ]  # Return the last value (output for functions, value for others)
                
            # Constants created from examples are inherently verifiable
            can_add_examples, can_add_nonexamples = True, True

            new_concept = Concept(
                name=f"constant_({concept.name}_with_{value[-1]})",
                description=f"Constant value {value[-1]} derived from {concept.name}",
                symbolic_definition=lambda: value[-1],
                computational_implementation=constant_compute,
                example_structure=ExampleStructure(
                    concept_type=ConceptType.CONSTANT,
                    component_types=component_types,
                    input_arity=0,
                ),
                can_add_examples=can_add_examples,
                can_add_nonexamples=can_add_nonexamples,
            )

            # Add the value as an example
            new_concept.add_example(value[-1:])

            if self.verbose:
                print(f"✓ Successfully created constant concept: {new_concept.name}")

            return new_concept

        except Exception as e:
            if self.verbose:
                print(f"❌ Failed to create constant concept: {str(e)}")
            raise

    def _apply_function_to_constant(self, constant: Concept, func: Concept) -> Concept:
        """Create a new constant by applying a function to an existing constant"""
        if self.verbose:
            print(f"\nApplying function {func.name} to constant {constant.name}")

        try:
            # Determine verification capabilities
            can_add_examples, can_add_nonexamples = self.determine_verification_capabilities(constant, func)

            def constant_compute():
                const_val = constant.compute()
                return func.compute(const_val)

            # Get output type from function
            output_type = func.examples.example_structure.component_types[-1]
            if self.verbose:
                print(f"Function output type: {output_type}")

            new_concept = Concept(
                name=f"constant_({func.name}_with_{constant.name})",
                description=f"Constant obtained by applying {func.name} to {constant.name}",
                symbolic_definition=lambda: ConceptApplication(func, constant()),
                computational_implementation=constant_compute,
                example_structure=ExampleStructure(
                    concept_type=ConceptType.CONSTANT,
                    component_types=(output_type,),
                    input_arity=0,
                ),
                can_add_examples=can_add_examples,
                can_add_nonexamples=can_add_nonexamples,
            )

            # Try to compute and add as example
            try:
                result = constant_compute()
                new_concept.add_example((result,))
                if self.verbose:
                    print(f"✓ Successfully computed result: {result}")
            except Exception as e:
                if self.verbose:
                    print(f"❌ Failed to compute result: {str(e)}")

            if self.verbose:
                print(f"✓ Successfully created constant concept: {new_concept.name}")

            return new_concept

        except Exception as e:
            if self.verbose:
                print(f"❌ Failed to create constant concept: {str(e)}")
            raise


def test_constant():
    """Test the constant production rule"""
    print("\n=== Testing Constant Production Rule ===")

    # Import multiplication from demonstrations
    from frame.knowledge_base.demonstrations import multiplication

    # Create a simple constant concept (number 5)
    five = Concept(
        name="five",
        description="The natural number 5",
        symbolic_definition=lambda: 5,
        computational_implementation=lambda: 5,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
    )
    five.add_example((5,))

    # Create square function
    square = Concept(
        name="square",
        description="Square of a number",
        symbolic_definition=lambda x: ConceptApplication(multiplication, x, x),
        computational_implementation=lambda x: x * x,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1,
        ),
    )

    # Test case 1: Apply function to constant
    constant = ConstantRule()
    print("\nTesting function application to constant...")
    can_apply = constant.can_apply(five, square)
    print(f"Can apply: {can_apply}")

    if can_apply:
        twenty_five = constant.apply(five, square)
        print(f"\nCreated constant concept: {twenty_five.name}")
        print(f"Computing value: {twenty_five.compute()}")
        print(f"Examples: {[ex.value for ex in twenty_five.examples.get_examples()]}")

    # Test case 2: Create from example
    from frame.knowledge_base.demonstrations import is_prime

    # Add an example to is_prime
    is_prime.add_example((7,))  # 7 is prime
    example = next(iter(is_prime.examples.get_examples()))

    print("\nTesting constant creation from example...")
    can_apply = constant.can_apply(is_prime, example=example)
    print(f"Can apply: {can_apply}")

    if can_apply:
        seven = constant.apply(is_prime, example=example)
        print(f"\nCreated constant concept: {seven.name}")
        print(f"Computing value: {seven.compute()}")
        print(f"Examples: {[ex.value for ex in seven.examples.get_examples()]}")

    return twenty_five, seven


if __name__ == "__main__":
    test_constant()
