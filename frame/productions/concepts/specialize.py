"""
This module implements the Specialize production rule for specializing predicates by fixing arguments.
"""

from typing import List, Optional, Set, Tuple, Any, Dict, Type, Union
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression, Var, ConceptApplication,
    Entity, Concept, Example, ExampleType, ExampleStructure, ConceptType, Equals, SetCardinality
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
    
    Special case for function outputs:
    - When index_to_specialize equals the function's input_arity, we're specializing the output
    - For example, specializing tau(n) with index=1 and two_concept creates a predicate is_prime(n) that checks if tau(n) == 2
    - This produces an Equals(function, value) concept
    
    Note on implementation approach:
    We detect output specialization by checking if index_to_specialize equals the function's input_arity.
    This allows us to handle both input specialization and output specialization with a single parameter.
    For a function with input_arity=n:
    - Indices 0 to n-1 refer to input arguments
    - Index n refers to the output
    
    This approach simplifies the API while maintaining the ability to specialize both inputs and outputs.
    """
    
    def __init__(self):
        super().__init__(
            name="specialize",
            description="Creates a new concept by fixing one argument of a predicate or function to a specific value, or by specializing a function's output",
            type="Concept"
        )
    
    def get_input_types(self) -> List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]:
        """
        Get the types of inputs this rule expects.
        
        Returns:
            List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]: 
                A list containing tuples for the concept (function or predicate) and the value concept
        """
        return [
            (Concept, [ConceptType.FUNCTION, ConceptType.PREDICATE]),  # First input: function or predicate
            (Concept, None)  # Second input: any concept (used as a value)
        ]
    
    def get_valid_parameterizations(self, *inputs: Entity) -> List[Dict[str, Any]]:
        """
        Get valid parameterizations for specializing the given concepts.
        
        Args:
            *inputs: Two concepts - the concept to specialize and the value concept
            
        Returns:
            List[Dict[str, Any]]: List of valid parameter dictionaries, each containing:
            - index_to_specialize: The index of the argument to specialize
            
        Note:
            For a function with input_arity=n:
            - Indices 0 to n-1 refer to input arguments
            - Index n refers to the output (only valid for functions)
        """
        # Check if we have the right number and types of inputs
        if len(inputs) != 2 or not all(isinstance(x, Concept) for x in inputs):
            return []
            
        concept, value_concept = inputs
        concept_type = concept.examples.example_structure.concept_type
        input_arity = concept.examples.example_structure.input_arity
        
        # Value concepts must have some output
        if len(value_concept.examples.example_structure.component_types) == 0:
            return []
            
        # Value concept must be a zero-arity function (a constant) or a predicate
        if value_concept.examples.example_structure.concept_type == ConceptType.FUNCTION:
            if value_concept.examples.example_structure.input_arity != 0:
                return []

        valid_parameterizations = []
        
        # Check each possible index for specialization
        for index in range(input_arity):
            # Check type compatibility for input specialization
            concept_type_at_index = concept.examples.example_structure.component_types[index]
            value_type = value_concept.examples.example_structure.component_types[-1]  # Use output type
            
            if concept_type_at_index == value_type:
                valid_parameterizations.append({"index_to_specialize": index})
        
        # Check for output specialization (only for functions)
        if concept_type == ConceptType.FUNCTION:
            # Check type compatibility for output specialization
            function_output_type = concept.examples.example_structure.component_types[-1]
            value_type = value_concept.examples.example_structure.component_types[-1]
            
            # Check if the function has more than one output variable
            output_count = len(concept.examples.example_structure.component_types) - input_arity
            
            if function_output_type == value_type and output_count <= 1:
                valid_parameterizations.append({"index_to_specialize": input_arity})
        
        return valid_parameterizations

    def can_apply(self, *inputs: Entity, index_to_specialize: int, verbose: bool = True) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements:
        1. Two input concepts: concept and value
        2. First input must be a predicate or function
        3. For input specialization: index must be < input_arity
        4. For output specialization: index must equal input_arity and concept must be a function
        5. Types must match at specialization point
        6. Value concept must be a zero-arity function (a constant) or a predicate
        """
        if verbose:
            print("Checking requirements:")
        
        if len(inputs) != 2 or not all(isinstance(x, Concept) for x in inputs):
            if verbose:
                print("❌ Failed: Must have exactly two inputs of type Concept")
            return False
            
        concept, value_concept = inputs
        if verbose:
            print(f"✓ First input is a concept: {concept.name}")
            print(f"✓ Second input is a concept: {value_concept.name}")
        
        # Check that value_concept is a zero-arity function (a constant) or a predicate
        if value_concept.examples.example_structure.concept_type == ConceptType.FUNCTION:
            if value_concept.examples.example_structure.input_arity != 0:
                if verbose:
                    print("❌ Failed: Value concept must be a zero-arity function (a constant)")
                return False
        
        concept_type = concept.examples.example_structure.concept_type
        input_arity = concept.examples.example_structure.input_arity
        
        # Check if we're specializing the output (index equals input_arity)
        is_output_specialization = (index_to_specialize == input_arity)
        
        # Handle output specialization case
        if is_output_specialization:
            # Check that the concept is a function
            if concept_type != ConceptType.FUNCTION:
                if verbose:
                    print("❌ Failed: For output specialization, concept must be a function")
                return False
                
            # Check if the function has more than one output variable
            # Note(George; 2/27): This is a temporary restriction to prevent the rule from being applied to functions with multiple outputs, can be generalized.
            output_count = len(concept.examples.example_structure.component_types) - input_arity
            if output_count > 1:
                if verbose:
                    print("❌ Failed: Cannot specialize output of a function with more than one output variable")
                return False
                
            # Check type compatibility between function output and value
            function_output_type = concept.examples.example_structure.component_types[-1]
            value_type = value_concept.examples.example_structure.component_types[-1]  # Use output type
            if function_output_type != value_type:
                if verbose:
                    print("❌ Failed: Type mismatch between function output and value")
                return False
                
            if verbose:
                print("✓ Valid function output to specialize")
            return True
        
        # Handle input specialization case
        # Check that the concept is a predicate or function
        if concept_type != ConceptType.PREDICATE and concept_type != ConceptType.FUNCTION:
            if verbose:
                print("❌ Failed: First input concept must be a predicate or function")
            return False
            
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
        concept_type_at_index = concept.examples.example_structure.component_types[index_to_specialize]
        value_type = value_concept.examples.example_structure.component_types[-1]  # Use output type
        if concept_type_at_index != value_type:
            if verbose:
                print("❌ Failed: Type mismatch between concept argument and value")
            return False
            
        if verbose:
            print("✓ Valid concept to specialize")
        return True

    def apply(self, *inputs: Entity, index_to_specialize: int, verbose: bool = False) -> Entity:
        """
        Apply the specialization rule to create a new concept.
        
        For input specialization (index < input_arity):
          For predicate P(x1,...,xn) and value v, creates new predicate P'(x1,...,x{i-1},x{i+1},...,xn)
          where P'(...) = P(...,v,...)
          
          For function F(x1,...,xn) and value v, creates new function F'(x1,...,x{i-1},x{i+1},...,xn)
          where F'(...) = F(...,v,...)
        
        For output specialization (index == input_arity and concept is a function):
          For function F(x1,...,xn) and value v, creates new predicate P(x1,...,xn)
          where P(...) = (F(...) == v)
        """
        if not self.can_apply(*inputs, index_to_specialize=index_to_specialize, verbose=verbose):
            raise ValueError("Cannot apply Specialize to these inputs")
            
        concept, value_concept = inputs
        concept_type = concept.examples.example_structure.concept_type
        input_arity = concept.examples.example_structure.input_arity
        
        # Check if we're specializing the output (index equals input_arity)
        is_output_specialization = (index_to_specialize == input_arity)
        
        # Handle output specialization case
        if is_output_specialization:
            function = concept
            value = value_concept
            
            def output_specialized_compute(*args):
                """Helper function to check if function output equals value"""
                # Check if the function has a compute method
                if not hasattr(function, 'compute') or function.compute is None:
                    # If no compute function, return None or a default value
                    return None
                
                # Check if the value has a compute method
                if not hasattr(value, 'compute') or value.compute is None:
                    # If no compute function, return None or a default value
                    return None
                
                try:
                    function_result = function.compute(*args)
                    value_result = value.compute()
                    return function_result == value_result
                except (TypeError, AttributeError):
                    # Handle case where compute method exists but isn't callable
                    # or returns a non-callable value
                    return None
            
            # Create a predicate concept that checks if function output equals value
            new_concept = Concept(
                name=f"{function.name}_equals_{value.name}",
                description=f"Checks if {function.name}(...) equals {value.name}",
                symbolic_definition=lambda *args: Equals(
                    ConceptApplication(function, *args),
                    value.symbolic()
                ),
                computational_implementation=output_specialized_compute,
                example_structure=ExampleStructure(
                    concept_type=ConceptType.PREDICATE,
                    component_types=function.examples.example_structure.component_types[:-1],  # Remove output type
                    input_arity=function.examples.example_structure.input_arity
                )
            )
            
            if (not hasattr(value, 'compute') or value.compute is None) or (not hasattr(function, 'compute') or function.compute is None):
                pass
            else:
                # Transform examples for output specialization
                self._transform_examples_output_specialization(new_concept, function, value)
            
            return new_concept
        
        # Handle input specialization case (original behavior)
        def specialized_compute(*args):
            """
            Compute function for the specialized concept.
            For functions, returns the computed value.
            For predicates, returns True/False.
            """
            # Check if the value concept has a compute function
            if not hasattr(value_concept, 'compute') or value_concept.compute is None:
                # If no compute function, return None or a default value
                return None
            
            try:
                # Get the value to insert
                value = value_concept.compute()
                
                # Create full argument list by inserting the value at the right position
                full_args = list(args)
                full_args.insert(index_to_specialize, value)
                
                # For predicates, we need to handle the order of arguments correctly
                if concept_type == ConceptType.PREDICATE:
                    # The compute function should return True/False
                    result = concept.compute(*full_args)
                    # For predicates, ensure we return a boolean value
                    return bool(result)
                else:
                    # For functions, just pass through the computed value
                    return concept.compute(*full_args)
            except Exception as e:
                # Log the error for debugging
                print(f"Error in specialized_compute: {str(e)}")
                # Handle case where compute method exists but isn't callable
                # or returns a non-callable value
                return None
        
        # Create new type tuple without the specialized argument
        component_types = list(concept.examples.example_structure.component_types)
        removed_type = component_types.pop(index_to_specialize)
        
        # Calculate the new input arity based on the concept type
        if concept_type == ConceptType.FUNCTION:
            # For functions, input_arity should be the original input_arity minus 1
            # (since we removed one input)
            input_arity = input_arity - 1
        else:
            # For predicates, input_arity is the same as the number of component types
            input_arity = len(component_types)
        
        # Define the symbolic definition based on the specialization
        if input_arity == 0 and concept_type == ConceptType.FUNCTION:
            # Special case for functions with no inputs after specialization
            symbolic_def = lambda *args: ConceptApplication(
                concept,
                value_concept.symbolic()
            )
        else:
            # General case for functions with remaining inputs or predicates
            symbolic_def = lambda *args: ConceptApplication(
                concept,
                *[
                    value_concept.symbolic() if i == index_to_specialize 
                    else args[i if i < index_to_specialize else i-1]
                    for i in range(concept.examples.example_structure.input_arity)
                ]
            )
        
        # Create the new concept
        new_concept = Concept(
            name=f"specialized_{concept.name}_at_{index_to_specialize}_to_{value_concept.name}",
            description=f"Specialization of {concept.name} with argument {index_to_specialize} fixed to {value_concept.name}",
            symbolic_definition=symbolic_def,
            computational_implementation=specialized_compute,
            example_structure=ExampleStructure(
                concept_type=concept_type,  # Preserve the original concept type
                component_types=tuple(component_types),
                input_arity=input_arity
            )
        )
        
        # Transform examples for input specialization
        self._transform_examples_input_specialization(new_concept, concept, value_concept, index_to_specialize)
        
        return new_concept
        
    def _transform_examples_input_specialization(self, new_concept: Entity, concept: Entity, value_concept: Entity, index_to_specialize: int):
        """
        Transform examples for input specialization by:
        1. Filtering to keep only examples where the specified argument matches the value
        2. Removing the specialized argument from the remaining examples
        3. Verifying that the examples are valid for the new concept
        """
        try:
            # Check if value_concept is a zero-arity function (a constant) or a predicate
            if value_concept.examples.example_structure.concept_type == ConceptType.FUNCTION:
                if value_concept.examples.example_structure.input_arity != 0:
                    # Skip example transformation for non-zero arity functions
                    return
            
            value = value_concept.compute()
            print(f"Specializing with value: {value}")
        except (TypeError, AttributeError):
            # If value_concept.compute() raises an error, we can't transform examples
            return
        
        # Check if the concept is a predicate
        is_predicate = concept.examples.example_structure.concept_type == ConceptType.PREDICATE
        print(f"Is predicate: {is_predicate}")
        
        # Transform positive examples
        print("Transforming positive examples:")
        for ex in concept.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
                
            print(f"  Example: {ex.value}")
            
            # Check if this example has the right value at the specified index
            if ex.value[index_to_specialize] != value:
                print(f"    Skipping: value at index {index_to_specialize} is {ex.value[index_to_specialize]}, not {value}")
                continue
                
            # Create a new example with the specialized argument removed
            new_args = list(ex.value)
            new_args.pop(index_to_specialize)
            print(f"    New args: {tuple(new_args)}")
            
            # Add the new example to the new concept
            if new_args:  # If there are still arguments left
                try:
                    # Try to compute the result for the new example
                    result = new_concept.compute(*new_args)
                    print(f"    Compute result: {result}")
                    
                    # Only add as a positive example if the result is True
                    if result:
                        print(f"    Adding as positive example: {tuple(new_args)}")
                        new_concept.add_example(tuple(new_args))
                    else:
                        print(f"    Adding as negative example: {tuple(new_args)}")
                        new_concept.add_nonexample(tuple(new_args))
                except Exception as e:
                    print(f"    Error computing: {str(e)}")
                    continue
            else:  # If no arguments left, add a simple True example
                try:
                    result = new_concept.compute()
                    print(f"    Compute result (no args): {result}")
                    if result:
                        print(f"    Adding as positive example: True")
                        new_concept.add_example(True)
                    else:
                        print(f"    Adding as negative example: False")
                        new_concept.add_nonexample(False)
                except Exception as e:
                    print(f"    Error computing (no args): {str(e)}")
                    continue
                
        # Transform negative examples (if available)
        if hasattr(concept.examples, 'get_nonexamples'):
            print("Transforming negative examples:")
            for ex in concept.examples.get_nonexamples():
                if not isinstance(ex.value, tuple):
                    continue
                    
                print(f"  Nonexample: {ex.value}")
                
                # Check if this example has the right value at the specified index
                if ex.value[index_to_specialize] != value:
                    print(f"    Skipping: value at index {index_to_specialize} is {ex.value[index_to_specialize]}, not {value}")
                    continue
                    
                # Create a new example with the specialized argument removed
                new_args = list(ex.value)
                new_args.pop(index_to_specialize)
                print(f"    New args: {tuple(new_args)}")
                
                # Add the new example to the new concept
                if new_args:  # If there are still arguments left
                    try:
                        # Try to compute the result for the new example
                        result = new_concept.compute(*new_args)
                        print(f"    Compute result: {result}")
                        
                        # Only add as a negative example if the result is False
                        if not result:
                            print(f"    Adding as negative example: {tuple(new_args)}")
                            new_concept.add_nonexample(tuple(new_args))
                        else:
                            print(f"    Adding as positive example: {tuple(new_args)}")
                            new_concept.add_example(tuple(new_args))
                    except Exception as e:
                        print(f"    Error computing: {str(e)}")
                        continue
                else:  # If no arguments left, add a simple False example
                    try:
                        result = new_concept.compute()
                        print(f"    Compute result (no args): {result}")
                        if not result:
                            print(f"    Adding as negative example: False")
                            new_concept.add_nonexample(False)
                        else:
                            print(f"    Adding as positive example: True")
                            new_concept.add_example(True)
                    except Exception as e:
                        print(f"    Error computing (no args): {str(e)}")
                        continue
    
    def _transform_examples_output_specialization(self, new_concept: Entity, function: Entity, value: Entity):
        """
        Transform examples for output specialization by:
        1. Converting function examples to predicate examples based on whether the output equals the value
        """
        try:
            value_result = value.compute()
        except (TypeError, AttributeError):
            # If value.compute() raises an error, we can't transform examples
            return
        
        # Process all examples
        for ex in function.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
                
            # Split into inputs and output
            inputs = ex.value[:-1]
            output = ex.value[-1]
            
            # Check if output equals value
            if output == value_result:
                try:
                    new_concept.add_example(inputs)
                except ValueError:
                    continue
            else:
                try:
                    new_concept.add_nonexample(inputs)
                except ValueError:
                    continue

def create_proper_divisors_count_concept():
    """Helper to create a concept for checking number of proper divisors"""
    from frame.knowledge_base.demonstrations import proper_divisors
    
    concept = Concept(
        name="proper_divisors_count",
        description="Checks if k is the number of proper divisors of n",
        symbolic_definition=lambda n, k: Equals(
            k,
            SetCardinality(ConceptApplication(proper_divisors, n))
        ),
        computational_implementation=lambda n, k: len(proper_divisors.compute(n)) == k,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2
        )
    )
    
    # Add examples
    concept.add_example((4, 2))    # 4 has two proper divisors: 1, 2
    concept.add_example((6, 3))    # 6 has three proper divisors: 1, 2, 3
    concept.add_example((8, 3))    # 8 has three proper divisors: 1, 2, 4
    concept.add_example((7, 1))    # 7 has one proper divisor: 1
    
    # Add nonexamples
    concept.add_nonexample((4, 3))    # 4 doesn't have three proper divisors
    concept.add_nonexample((6, 2))    # 6 doesn't have two proper divisors
    concept.add_nonexample((8, 2))    # 8 doesn't have two proper divisors
    concept.add_nonexample((7, 2))    # 7 doesn't have two proper divisors
    
    return concept

def test_specialize():
    """Test the Specialize production rule"""
    print("\n=== Testing Specialize Production Rule ===")
    
    # Create proper_divisors_count concept
    proper_divisors_count = create_proper_divisors_count_concept()
    print("\nCreated proper_divisors_count concept with examples:")
    print(f"Examples: {[ex.value for ex in proper_divisors_count.examples.get_examples()]}")
    print(f"Nonexamples: {[ex.value for ex in proper_divisors_count.examples.get_nonexamples()]}")
    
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
    valid_params_pdc = specialize.get_valid_parameterizations(proper_divisors_count, one_concept)
    print(f"Valid parameterizations for proper_divisors_count and one_concept: {valid_params_pdc}")
    
    # Test with multiplication and one_concept
    valid_params_mult = specialize.get_valid_parameterizations(multiplication, one_concept)
    print(f"Valid parameterizations for multiplication and one_concept: {valid_params_mult}")
    
    # Test applying the rule to proper_divisors_count
    print("\nChecking if rule can be applied to proper_divisors_count...")
    can_apply = specialize.can_apply(proper_divisors_count, one_concept, index_to_specialize=1)
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create has_one_proper_divisor...")
        has_one_proper_divisor = specialize.apply(
            proper_divisors_count, one_concept, index_to_specialize=1
        )
        
        # Show transformed examples
        print("\nTransformed examples:")
        print(f"Examples: {[ex.value for ex in has_one_proper_divisor.examples.get_examples()]}")
        print(f"Nonexamples: {[ex.value for ex in has_one_proper_divisor.examples.get_nonexamples()]}")
        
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
    from frame.productions.concepts.map_iterate import create_successor_concept, zero_concept
    successor = create_successor_concept()
    zero = zero_concept
    
    print(f"Successor concept: {successor.name}, type: {successor.examples.example_structure.concept_type}, arity: {successor.examples.example_structure.input_arity}")
    print(f"Zero concept: {zero.name}, type: {zero.examples.example_structure.concept_type}, arity: {zero.examples.example_structure.input_arity}")
    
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

    return has_one_proper_divisor if 'has_one_proper_divisor' in locals() else None

if __name__ == "__main__":
    test_specialize() 