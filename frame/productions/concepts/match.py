"""
This module implements the Match production rule for specializing concepts by making multiple arguments equal.

For example:
- Given multiply(a,b) = a * b
- Applying MatchRule with indices [0,1] produces square(n) = n * n
"""

from typing import List, Optional, Set, Tuple, Any
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression, PropVar, ConceptApplication,
    Entity, Concept, Example, ExampleType, ExampleStructure, ConceptType
)

class MatchRule(ProductionRule):
    """
    Production rule that takes a concept and produces a new concept by making
    multiple arguments take the same value.
    
    For example:
    - Given multiply(a,b) = a * b
    - Produces square(n) = multiply(n,n)
    
    The rule:
    1. Takes a concept and indices of arguments to match
    2. Creates new symbolic definition where specified arguments are the same
    3. Creates computational implementation that passes the same value to matched arguments
    4. Transforms examples by filtering for cases where specified arguments are equal
    """
    
    def __init__(self):
        super().__init__(
            name="match",
            description="Creates a new concept by making multiple arguments take the same value",
            type="Concept"
        )
    
    def can_apply(self, *inputs: Entity, indices_to_match: List[int]) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements:
        1. Single input concept
        2. Input concept must take multiple arguments
        3. Indices to match must be valid for the concept's arity
        4. At least two indices must be specified to match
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
            
            # Validate indices to match
            if len(indices_to_match) < 2:
                print("❌ Failed: Must specify at least two indices to match")
                return False
                
            if max(indices_to_match) >= arity:
                print("❌ Failed: Indices to match exceed concept arity")
                return False
                
            # Check that all indices have the same type
            component_types = concept.examples.example_structure.component_types
            base_type = component_types[indices_to_match[0]]
            if not all(component_types[i] == base_type for i in indices_to_match):
                print("❌ Failed: All matched arguments must have the same type")
                return False
                
            print(f"✓ Valid indices to match: {indices_to_match}")
            return True
            
        except AttributeError as e:
            print(f"❌ Failed: {str(e)}")
            return False
    
    def apply(self, *inputs: Entity, indices_to_match: List[int]) -> Entity:
        """
        Apply the match rule to create a new concept.
        
        For n-ary concept C(x1,...,xn), creates new concept where specified indices
        take the same value. For example, C(x,y,z) with indices [0,2] becomes C'(x,y)
        where C'(a,b) = C(a,b,a).
        """
        if not self.can_apply(*inputs, indices_to_match=indices_to_match):
            raise ValueError("Cannot apply Match to these inputs")
            
        concept = inputs[0]
        input_arity = concept.examples.example_structure.input_arity
        component_types = concept.examples.example_structure.component_types
        
        # Create mapping from old indices to new indices
        # Indices being matched will map to the same new index
        old_to_new = {}
        new_index = 0
        for i in range(input_arity):  # Only map input indices
            if i in indices_to_match:
                if not any(i2 in old_to_new for i2 in indices_to_match):
                    # First matched index gets a new index
                    old_to_new[i] = new_index
                    new_index += 1
                else:
                    # Other matched indices use the same new index
                    old_to_new[i] = old_to_new[indices_to_match[0]]
            else:
                old_to_new[i] = new_index
                new_index += 1
        
        def matched_compute(*args):
            """Helper function to compute with matched arguments"""
            # Expand args back to original arity
            expanded_args = []
            for i in range(input_arity):  # Only expand input indices
                expanded_args.append(args[old_to_new[i]])
            return concept.compute(*expanded_args)
        
        # Create new type with reduced arity
        new_types = []
        seen_indices = set()
        for i in range(input_arity):  # Only consider input indices
            if old_to_new[i] not in seen_indices:
                new_types.append(component_types[i])
                seen_indices.add(old_to_new[i])
        # Add output type
        new_types.append(component_types[-1])
        new_types = tuple(new_types)
        
        # Create the new concept
        new_concept = Concept(
            name=f"matched_{concept.name}",
            description=f"Specialization of {concept.name} with arguments {indices_to_match} made equal",
            symbolic_definition=lambda *args: ConceptApplication(
                concept,
                *[args[old_to_new[i]] for i in range(input_arity)]  # Only use input indices
            ),
            computational_implementation=matched_compute,
            example_structure=ExampleStructure(
                concept_type=concept.examples.example_structure.concept_type,
                component_types=new_types,
                input_arity=len(new_types) - 1  # Subtract 1 for output type
            )
        )
        
        # Store indices_to_match for use in transform_examples
        new_concept._indices_to_match = indices_to_match
        new_concept._old_to_new = old_to_new
        
        # Transform examples
        self._transform_examples(new_concept, concept)
        
        return new_concept
        
    def _transform_examples(self, new_concept: Entity, concept: Entity):
        """
        Transform examples from the base concept into examples for the specialized concept.
        Only keep examples where the specified indices have equal values.
        """
        indices_to_match = new_concept._indices_to_match
        old_to_new = new_concept._old_to_new
        input_arity = concept.examples.example_structure.input_arity
        
        for ex in concept.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
                
            # Check if values at indices to match are equal
            values = [ex.value[i] for i in indices_to_match]
            if not all(v == values[0] for v in values):
                continue
                
            # Create new example with reduced arity
            new_values = []
            seen_indices = set()
            for i in range(input_arity):  # Only consider input indices
                if old_to_new[i] not in seen_indices:
                    new_values.append(ex.value[i])
                    seen_indices.add(old_to_new[i])
            # Add output value
            new_values.append(ex.value[-1])
            
            try:
                new_concept.add_example(tuple(new_values))
            except ValueError:
                continue
                
        # Similarly transform nonexamples
        for ex in concept.examples.get_nonexamples():
            if not isinstance(ex.value, tuple):
                continue
                
            # For nonexamples, we only keep ones where the matched indices are equal
            # (since these prove the specialized concept can still be false)
            values = [ex.value[i] for i in indices_to_match]
            if not all(v == values[0] for v in values):
                continue
                
            new_values = []
            seen_indices = set()
            for i in range(input_arity):  # Only consider input indices
                if old_to_new[i] not in seen_indices:
                    new_values.append(ex.value[i])
                    seen_indices.add(old_to_new[i])
            # Add output value
            new_values.append(ex.value[-1])
            
            try:
                new_concept.add_nonexample(tuple(new_values))
            except ValueError:
                continue

def test_match():
    """Test the match production rule"""
    print("\n=== Testing Match Production Rule ===")
    
    print("\n--- Testing Binary Multiplication ---")
    # Create multiplication concept
    multiply = Concept(
        name="multiply",
        description="Multiplication of two numbers",
        symbolic_definition=lambda a, b: ConceptApplication(multiply, a, b),
        computational_implementation=lambda a, b: a * b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2
        ),
        lean4_translation=lambda a, b: f"({a} * {b})",
        prolog_translation=lambda a, b: f"times({a}, {b}, Result)",
        z3_translation=lambda a, b: f"(* {a} {b})"
    )
    
    # Add some examples
    multiply.add_example((2, 3, 6))  # 2 * 3 = 6
    multiply.add_example((3, 3, 9))  # 3 * 3 = 9 (this will be kept for square)
    multiply.add_example((4, 4, 16))  # 4 * 4 = 16 (this will be kept for square)
    multiply.add_example((2, 5, 10))  # 2 * 5 = 10
    
    # Add some nonexamples (incorrect results)
    multiply.add_nonexample((2, 2, 5))  # 2 * 2 ≠ 5
    multiply.add_nonexample((3, 3, 8))  # 3 * 3 ≠ 8
    
    print("\nCreated multiply concept with examples:")
    print(f"Examples: {[ex.value for ex in multiply.examples.get_examples()]}")
    print(f"Nonexamples: {[ex.value for ex in multiply.examples.get_nonexamples()]}")
    
    # Create and apply Match
    match = MatchRule()
    print("\nChecking if rule can be applied to multiply...")
    can_apply = match.can_apply(multiply, indices_to_match=[0, 1])  # Match both arguments
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create square...")
        square = match.apply(multiply, indices_to_match=[0, 1])
        
        # Show transformed examples
        print("\nTransformed examples:")
        print(f"Examples: {[ex.value for ex in square.examples.get_examples()]}")
        print(f"Nonexamples: {[ex.value for ex in square.examples.get_nonexamples()]}")
        
        # Test some computations
        test_cases = [1, 2, 3, 4, 5]
        print("\nTesting computations:")
        for n in test_cases:
            result = square.compute(n)
            print(f"{n}² = {result}")
            
        # Test translations
        print("\nTesting translations:")
        n = PropVar("n")
        symbolic_expr = square(n)
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
    
    print("\n--- Testing Ternary Multiplication ---")
    # Create ternary multiplication concept
    multiply3 = Concept(
        name="multiply3",
        description="Multiplication of three numbers",
        symbolic_definition=lambda a, b, c: ConceptApplication(multiply3, a, b, c),
        computational_implementation=lambda a, b, c: a * b * c,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=3
        ),
        lean4_translation=lambda a, b, c: f"({a} * {b} * {c})",
        prolog_translation=lambda a, b, c: f"times3({a}, {b}, {c}, Result)",
        z3_translation=lambda a, b, c: f"(* {a} (* {b} {c}))"
    )
    
    # Add examples for ternary multiplication
    multiply3.add_example((2, 3, 4, 24))    # 2 * 3 * 4 = 24
    multiply3.add_example((2, 2, 2, 8))     # 2 * 2 * 2 = 8
    multiply3.add_example((1, 2, 3, 6))     # 1 * 2 * 3 = 6
    multiply3.add_example((3, 3, 3, 27))    # 3 * 3 * 3 = 27
    
    # Add nonexamples
    multiply3.add_nonexample((2, 2, 2, 9))  # 2 * 2 * 2 ≠ 9
    multiply3.add_nonexample((3, 3, 3, 28)) # 3 * 3 * 3 ≠ 28
    
    print("\nCreated multiply3 concept with examples:")
    print(f"Examples: {[ex.value for ex in multiply3.examples.get_examples()]}")
    print(f"Nonexamples: {[ex.value for ex in multiply3.examples.get_nonexamples()]}")
    
    # Test matching first two arguments
    print("\nTesting matching first two arguments (a=b)...")
    can_apply = match.can_apply(multiply3, indices_to_match=[0, 1])
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        square_times = match.apply(multiply3, indices_to_match=[0, 1])
        print("\nTransformed examples for square_times (n² * c):")
        print(f"Examples: {[ex.value for ex in square_times.examples.get_examples()]}")
        print(f"Nonexamples: {[ex.value for ex in square_times.examples.get_nonexamples()]}")
        
        # Test computations
        print("\nTesting computations:")
        test_cases = [(2, 3), (3, 2), (2, 2)]
        for n, c in test_cases:
            result = square_times.compute(n, c)
            print(f"{n}² * {c} = {result}")
    
    # Test matching all arguments
    print("\nTesting matching all arguments (a=b=c)...")
    can_apply = match.can_apply(multiply3, indices_to_match=[0, 1, 2])
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        cube = match.apply(multiply3, indices_to_match=[0, 1, 2])
        print("\nTransformed examples for cube (n³):")
        print(f"Examples: {[ex.value for ex in cube.examples.get_examples()]}")
        print(f"Nonexamples: {[ex.value for ex in cube.examples.get_nonexamples()]}")
        
        # Test computations
        print("\nTesting computations:")
        test_cases = [1, 2, 3]
        for n in test_cases:
            result = cube.compute(n)
            print(f"{n}³ = {result}")
            
        # Test translations
        print("\nTesting translations:")
        n = PropVar("n")
        symbolic_expr = cube(n)
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
    
    return square, square_times, cube

if __name__ == "__main__":
    test_match() 