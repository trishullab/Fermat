"""
This module implements the Specialize production rule for specializing predicates by fixing arguments.
"""

from typing import List, Optional, Set, Tuple, Any
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression, PropVar, ConceptApplication,
    Entity, Concept, Example, ExampleType, ExampleStructure, ConceptType, Equals, SetCardinality
)

class SpecializeRule(ProductionRule):
    """
    Production rule that takes a predicate concept and produces a new predicate concept
    by fixing one of its arguments to a specific value.
    
    For example:
    - Given proper_divisors_count(n, k) which checks if k is the number of proper divisors of n
    - Applying SpecializeRule with index=1 and value=one_concept
    - Produces specialized_proper_divisors_count_at_1_to_one(n) which checks if n has exactly one proper divisor
    """
    
    def __init__(self):
        super().__init__(
            name="specialize",
            description="Creates a new concept by fixing one argument of a predicate to a specific value",
            type="Concept"
        )
    
    def can_apply(self, *inputs: Entity, index_to_specialize: int) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements:
        1. Two input concepts: predicate and value
        2. First input must be a predicate
        3. First input must have at least 2 arguments
        4. Index to specialize must be valid
        5. Types must match at specialization point
        """
        print("Checking requirements:")
        
        if len(inputs) != 2 or not all(isinstance(x, Concept) for x in inputs):
            print("❌ Failed: Must have exactly two inputs of type Concept")
            return False
            
        predicate, value_concept = inputs
        print(f"✓ First input is a concept: {predicate.name}")
        print(f"✓ Second input is a concept: {value_concept.name}")
        
        # Check that the first concept is a predicate
        if predicate.examples.example_structure.concept_type != ConceptType.PREDICATE:
            print("❌ Failed: First input concept must be a predicate")
            return False
            
        # Check minimum arity
        input_arity = predicate.examples.example_structure.input_arity
        if input_arity < 2:
            print("❌ Failed: Predicate must take at least 2 arguments")
            return False
            
        # Validate specialization index
        if not (0 <= index_to_specialize < input_arity):
            print("❌ Failed: Invalid specialization index")
            return False
            
        # Check type compatibility
        predicate_type = predicate.examples.example_structure.component_types[index_to_specialize]
        value_type = value_concept.examples.example_structure.component_types[-1]  # Use output type
        if predicate_type != value_type:
            print("❌ Failed: Type mismatch between predicate argument and value")
            return False
            
        print("✓ Valid predicate to specialize")
        return True
    
    def apply(self, *inputs: Entity, index_to_specialize: int) -> Entity:
        """
        Apply the specialization rule to create a new concept.
        
        For predicate P(x1,...,xn) and value v, creates new predicate P'(x1,...,x{i-1},x{i+1},...,xn)
        where P'(...) = P(...,v,...)
        """
        if not self.can_apply(*inputs, index_to_specialize=index_to_specialize):
            raise ValueError("Cannot apply Specialize to these inputs")
            
        predicate, value_concept = inputs
        
        def specialized_compute(*args):
            """Helper function to compute with specialized argument"""
            # Insert the value at the specified index
            full_args = list(args)
            value = value_concept.compute()
            full_args.insert(index_to_specialize, value)
            return predicate.compute(*full_args)
        
        # Create new type tuple without the specialized argument
        component_types = list(predicate.examples.example_structure.component_types)
        removed_type = component_types.pop(index_to_specialize)
        
        # Create the new concept
        new_concept = Concept(
            name=f"specialized_{predicate.name}_at_{index_to_specialize}_to_{value_concept.name}",
            description=f"Specialization of {predicate.name} with argument {index_to_specialize} fixed to {value_concept.name}",
            symbolic_definition=lambda *args: ConceptApplication(
                predicate,
                *[
                    value_concept.symbolic() if i == index_to_specialize 
                    else args[i if i < index_to_specialize else i-1]
                    for i in range(len(component_types) + 1)
                ]
            ),
            computational_implementation=specialized_compute,
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=tuple(component_types),
                input_arity=len(component_types)  # Keep all types except the specialized one
            )
        )
        
        # Transform examples
        self._transform_examples(new_concept, predicate, value_concept, index_to_specialize)
        
        return new_concept
        
    def _transform_examples(self, new_concept: Entity, predicate: Entity, 
                          value_concept: Entity, index_to_specialize: int):
        """
        Transform examples by:
        1. Filtering to keep only examples where the specified argument matches the value
        2. Removing the specialized argument from the remaining examples
        """
        value = value_concept.compute()
        
        # Transform positive examples
        for ex in predicate.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
                
            # Check if this example has the right value at the specified index
            if ex.value[index_to_specialize] != value:
                continue
                
            # Create new example without the specialized argument
            new_values = tuple(
                v for i, v in enumerate(ex.value) 
                if i != index_to_specialize
            )
            
            try:
                new_concept.add_example(new_values)
            except ValueError:
                continue
                
        # Similarly transform nonexamples
        for ex in predicate.examples.get_nonexamples():
            if not isinstance(ex.value, tuple):
                continue
                
            if ex.value[index_to_specialize] != value:
                continue
                
            new_values = tuple(
                v for i, v in enumerate(ex.value) 
                if i != index_to_specialize
            )
            
            try:
                new_concept.add_nonexample(new_values)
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
    
    # Create and apply Specialize
    specialize = SpecializeRule()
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
        n = PropVar("n")
        symbolic_expr = has_one_proper_divisor(n)
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
        
        return has_one_proper_divisor
    return None

if __name__ == "__main__":
    test_specialize() 