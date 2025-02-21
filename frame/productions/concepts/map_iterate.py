"""
This module implements the MapIterate production rule for iterating functions.
"""

from typing import List, Optional, Set, Tuple, Any, Union
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression, Lambda, PropVar, ConceptApplication, Fold, Nat, Succ, Zero,
    Entity, Concept, Example, ExampleType, ExampleStructure, ConceptType
)

class MapIterateRule(ProductionRule):
    """
    Production rule that takes either:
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
            type="Concept"
        )
    
    def can_apply(self, *inputs: Entity) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements for unary function:
        1. Single input concept
        2. Input concept must be a unary function
        3. Types must be numeric
        
        Requirements for binary function:
        1. Two input concepts: function and accumulator
        2. First input must be a binary function
        3. Second input must be a constant (arity 0)
        4. Types must be numeric
        """
        print("Checking requirements:")
        
        if not inputs or not all(isinstance(x, Concept) for x in inputs):
            print("❌ Failed: All inputs must be concepts")
            return False
            
        base_concept = inputs[0]
        print(f"✓ First input is a concept: {base_concept.name}")
        
        # Check that the concept is a function
        if base_concept.examples.example_structure.concept_type != ConceptType.FUNCTION:
            print("❌ Failed: First input concept must be a function")
            return False
            
        # Get input arity
        input_arity = base_concept.examples.example_structure.input_arity
        
        if input_arity == 1:  # Unary function case
            if len(inputs) != 1:
                print("❌ Failed: Unary function requires exactly one input")
                return False
        elif input_arity == 2:  # Binary function case
            if len(inputs) != 2:
                print("❌ Failed: Binary function requires two inputs")
                return False
                
            acc_concept = inputs[1]
            if acc_concept.examples.example_structure.input_arity != 0:
                print("❌ Failed: Second input must be a constant (arity 0)")
                return False
                
            print(f"✓ Second input is a constant concept: {acc_concept.name}")
        else:
            print("❌ Failed: Function must be unary or binary")
            return False
            
        # Check that all types are numeric
        component_types = base_concept.examples.example_structure.component_types
        if not all(t == ExampleType.NUMERIC for t in component_types):
            print("❌ Failed: Function must map numeric domain to numeric domain")
            return False
            
        print(f"✓ Valid {'binary' if input_arity == 2 else 'unary'} function domain -> domain")
        return True
    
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
            name=f"iterate_{base_concept.name}",
            description=f"Applies {base_concept.name} iteratively",
            symbolic_definition=lambda a, n: Fold(
                n,  # Number of iterations
                inputs[1].symbolic() if is_binary else a,  # Starting value
                Lambda("x", 
                    ConceptApplication(base_concept, a, PropVar("x")) if is_binary 
                    else ConceptApplication(base_concept, PropVar("x")))
            ),
            computational_implementation=iterate_compute,
            example_structure=ExampleStructure(
                concept_type=ConceptType.FUNCTION,
                component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
                input_arity=2  # Takes two inputs: value and iteration count
            )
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
            input_arity=1
        )
    )
    
    # Add examples - each example is (input, output)
    succ.add_example((0, 1))  # 0 -> 1
    succ.add_example((1, 2))  # 1 -> 2
    succ.add_example((2, 3))  # 2 -> 3
    succ.add_example((3, 4))  # 3 -> 4
    succ.add_example((4, 5))  # 4 -> 5
    
    return succ

# Zero and One concepts for use as accumulators in tests
zero_concept = Concept(
    name="zero",
    description="The constant zero",
    symbolic_definition=lambda: Zero(),
    computational_implementation=lambda: 0,
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.NUMERIC,),
        input_arity=0
    )
)

one_concept = Concept(
    name="one",
    description="The constant one",
    symbolic_definition=lambda: Nat(1),
    computational_implementation=lambda: 1,
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.NUMERIC,),
        input_arity=0
    )
)

def test_map_iteration():
    """Test the MapIteration production rule"""
    print("\n=== Testing MapIteration ===")
    
    # Test 1: successor -> addition
    print("\n--- Testing successor -> addition ---")
    succ_concept = create_successor_concept()
    
    map_iter = MapIterateRule()
    print("\nChecking if rule can be applied to successor...")
    can_apply = map_iter.can_apply(succ_concept)
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create addition through iteration...")
        add_concept = map_iter.apply(succ_concept)
        add_concept.name = "addition"
        
        # Test computations
        test_cases = [(3, 2), (0, 5), (5, 0)]
        print("\nTesting computations:")
        for a, b in test_cases:
            result = add_concept.compute(a, b)
            print(f"{a} + {b} = {result}")
            add_concept.add_example((a, b, result))
    
        # Test 2: addition -> multiplication
        print("\n--- Testing addition -> multiplication ---")
        print("\nChecking if rule can be applied to addition with zero...")
        can_apply = map_iter.can_apply(add_concept, zero_concept)
        print(f"Can apply: {can_apply}")
        
        if can_apply:
            print("\nApplying rule to create multiplication through iteration...")
            multiply_concept = map_iter.apply(add_concept, zero_concept)
            multiply_concept.name = "multiplication"
            
            # Test computations
            test_cases = [(2, 3), (3, 4), (5, 0), (0, 5)]
            print("\nTesting computations:")
            for a, b in test_cases:
                result = multiply_concept.compute(a, b)
                print(f"{a} * {b} = {result}")
                multiply_concept.add_example((a, b, result))
            
            # Test 3: multiplication -> power
            print("\n--- Testing multiplication -> power ---")
            print("\nChecking if rule can be applied to multiplication with one...")
            can_apply = map_iter.can_apply(multiply_concept, one_concept)
            print(f"Can apply: {can_apply}")
            
            if can_apply:
                print("\nApplying rule to create power through iteration...")
                power_concept = map_iter.apply(multiply_concept, one_concept)
                power_concept.name = "power"
                
                # Test computations
                test_cases = [(2, 3), (3, 2), (5, 0), (0, 5)]
                print("\nTesting computations:")
                for a, b in test_cases:
                    result = power_concept.compute(a, b)
                    print(f"{a}^{b} = {result}")
                    power_concept.add_example((a, b, result))
                
                # Test symbolic expressions
                print("\nTesting symbolic expressions:")
                a, b = PropVar("a"), PropVar("b")
                print(f"Addition: {add_concept.symbolic(a, b)}")
                print(f"Multiplication: {multiply_concept.symbolic(a, b)}")
                print(f"Power: {power_concept.symbolic(a, b)}")
                
                return add_concept, multiply_concept, power_concept
    
    return None, None, None

if __name__ == "__main__":
    test_map_iteration() 