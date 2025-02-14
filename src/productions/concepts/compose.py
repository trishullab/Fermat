"""
This module implements the Compose production rule for composing functions.
"""

from typing import List, Optional, Set, Tuple, Any
from ..base import ProductionRule
from knowledge_base.entities import (
    Expression, Lambda, PropVar, ConceptApplication, Nat,
    Entity, Concept, Example, ExampleType, ExampleStructure, ConceptType
)
from .map_iterate import test_map_iteration

class ComposeRule(ProductionRule):
    """
    Production rule that takes two functions f and g and produces their composition h
    where h applies g to the output of f.
    
    For example:
    - Given f: A₁ × ... × Aₙ -> B₁ × ... × Bₘ
    - And g: B₁ × ... × Bₘ -> C₁ × ... × Cₖ
    - Produces h: A₁ × ... × Aₙ -> C₁ × ... × Cₖ
    where h(x₁,...,xₙ) = g(f(x₁,...,xₙ))
    """
    
    def __init__(self):
        super().__init__(
            name="compose",
            description="Creates a new concept by composing two functions",
            type="Concept"
        )
    
    def can_apply(self, *inputs: Entity) -> bool:
        """
        Check if this rule can be applied to the inputs.
        
        Requirements:
        1. Two input concepts
        2. Both must be functions
        3. Output types of f must match input types of g
        4. Number of outputs from f must match number of inputs to g
        """
        print("Checking requirements:")
        
        if len(inputs) != 2 or not all(isinstance(x, Concept) for x in inputs):
            print("❌ Failed: Must have exactly two inputs of type Concept")
            return False
            
        g_concept, f_concept = inputs  # g ∘ f, so g is applied to output of f
        print(f"✓ Inputs are concepts: {g_concept.name}, {f_concept.name}")
        
        try:
            # Check that both are functions
            if (g_concept.examples.example_structure.concept_type != ConceptType.FUNCTION or
                f_concept.examples.example_structure.concept_type != ConceptType.FUNCTION):
                print("❌ Failed: Both concepts must be functions")
                return False
            
            # Get input/output arities
            f_input_arity = f_concept.examples.example_structure.input_arity
            g_input_arity = g_concept.examples.example_structure.input_arity
            
            # For functions, component types includes both inputs and outputs
            # The last (input_arity) types are outputs
            f_output_types = f_concept.examples.example_structure.component_types[-g_input_arity:]
            g_input_types = g_concept.examples.example_structure.component_types[:g_input_arity]
            
            print(f"f output types: {f_output_types}")
            print(f"g input types: {g_input_types}")
            
            # Check that number of outputs from f matches number of inputs to g
            if len(f_output_types) != len(g_input_types):
                print("❌ Failed: Number of outputs from f must match number of inputs to g")
                return False
            
            # Check that types match
            if f_output_types != g_input_types:
                print("❌ Failed: Output types of f must match input types of g")
                return False
                
            print("✓ Types match for composition")
                
        except AttributeError as e:
            print(f"❌ Failed: {str(e)}")
            return False
            
        return True
    
    def apply(self, *inputs: Entity) -> Entity:
        """
        Apply the composition rule to create a new concept.
        
        For functions:
        f: A₁ × ... × Aₙ -> B₁ × ... × Bₘ
        g: B₁ × ... × Bₘ -> C₁ × ... × Cₖ
        Creates h: A₁ × ... × Aₙ -> C₁ × ... × Cₖ
        where h(x₁,...,xₙ) = g(f(x₁,...,xₙ))
        """
        if not self.can_apply(*inputs):
            raise ValueError("Cannot apply Compose to these inputs")
            
        g_concept, f_concept = inputs  # g ∘ f
        
        def compose_compute(*args):
            """Helper function to compute composition"""
            # First apply f to get intermediate results
            intermediate = f_concept.compute(*args)
            # If f returns a single value but g expects multiple inputs, wrap in tuple
            if (not isinstance(intermediate, tuple) and 
                g_concept.examples.example_structure.input_arity > 1):
                intermediate = (intermediate,)
            # If f returns multiple values but g expects single input, unpack
            elif (isinstance(intermediate, tuple) and 
                  g_concept.examples.example_structure.input_arity == 1):
                intermediate = intermediate[0]
            # Apply g to intermediate results
            if isinstance(intermediate, tuple):
                return g_concept.compute(*intermediate)
            return g_concept.compute(intermediate)
        
        # Get input and output types for the composed function
        f_input_types = f_concept.examples.example_structure.component_types[:f_concept.examples.example_structure.input_arity]
        g_output_types = g_concept.examples.example_structure.component_types[g_concept.examples.example_structure.input_arity:]
        composed_types = f_input_types + g_output_types
        
        # Create the new concept that represents composition
        new_concept = Concept(
            name=f"{g_concept.name}_compose_{f_concept.name}",
            description=f"Composition of {g_concept.name} ∘ {f_concept.name}",
            symbolic_definition=lambda *args: ConceptApplication(
                g_concept,
                ConceptApplication(f_concept, *args)
            ),
            computational_implementation=compose_compute,
            example_structure=ExampleStructure(
                concept_type=ConceptType.FUNCTION,
                component_types=composed_types,
                input_arity=len(f_input_types)
            )
        )
        
        # Transform examples
        self._transform_examples(new_concept, g_concept, f_concept)
        
        return new_concept
        
    def _transform_examples(self, new_concept: Entity, g_concept: Entity, f_concept: Entity):
        """
        Transform examples from the input concepts into examples for the composed concept.
        
        For functions f and g where:
        - f(x₁,...,xₙ) = (y₁,...,yₘ)
        - g(y₁,...,yₘ) = (z₁,...,zₖ)
        Creates example: h(x₁,...,xₙ) = (z₁,...,zₖ)
        """
        # Get examples from both concepts
        f_examples = f_concept.examples.get_examples()
        g_examples = g_concept.examples.get_examples()
        
        # Create a map of g's input values to their outputs
        g_map = {}
        for ex in g_examples:
            if not isinstance(ex.value, tuple):
                continue
            
            g_input_arity = g_concept.examples.example_structure.input_arity
            g_inputs = ex.value[:g_input_arity]
            g_outputs = ex.value[g_input_arity:]
            
            if len(g_outputs) == 1:
                g_outputs = g_outputs[0]
            g_map[g_inputs if g_input_arity > 1 else g_inputs[0]] = g_outputs
        
        # For each f example, try to find a matching g example
        for f_ex in f_examples:
            if not isinstance(f_ex.value, tuple):
                continue
            
            f_input_arity = f_concept.examples.example_structure.input_arity
            f_inputs = f_ex.value[:f_input_arity]
            f_outputs = f_ex.value[f_input_arity:]
            
            # Normalize f outputs to match g input format
            if len(f_outputs) == 1:
                f_outputs = f_outputs[0]
            elif g_concept.examples.example_structure.input_arity == 1:
                f_outputs = f_outputs[0]
            else:
                f_outputs = tuple(f_outputs)
            
            # If we have g(f(inputs)) = outputs, create example
            if f_outputs in g_map:
                try:
                    if isinstance(g_map[f_outputs], tuple):
                        new_concept.add_example(f_inputs + g_map[f_outputs])
                    else:
                        new_concept.add_example(f_inputs + (g_map[f_outputs],))
                except ValueError:
                    continue

# ==============================
# TESTING THE PRODUCTION RULE
# TODO(George; 2/13): Refactor this test later. Perhaps add different examples.
# ==============================

def test_compose():
    """Test the Compose production rule"""
    print("\n=== Testing Compose ===")
    
    # First get the addition concept from MapIteration
    add_by_succ, add2_concept = test_map_iteration()
    if not add_by_succ:
        print("Failed to create addition concept")
        return
        
    # Create add3 concept
    add3_concept = Concept(
        name="add3",
        description="Adds 3 to a number",
        symbolic_definition=lambda n: ConceptApplication(add_by_succ, n, Nat(3)),
        computational_implementation=lambda n: add_by_succ.compute(n, 3),
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1
        )
    )
    
    # Test add3 with some examples
    test_cases = [0, 1, 5, 10]
    print("\nTesting add3 concept:")
    for n in test_cases:
        result = add3_concept.compute(n)
        print(f"{n} + 3 = {result}")
        # Add example with input and output as a tuple
        add3_concept.add_example((n, result))
    
    # Create and apply Compose
    compose = ComposeRule()
    print("\nChecking if rule can be applied to add3 ∘ add2...")
    can_apply = compose.can_apply(add3_concept, add2_concept)
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to compose add3 ∘ add2...")
        add5_concept = compose.apply(add3_concept, add2_concept)
        
        # Test computations
        test_cases = [0, 1, 5, 10]
        print("\nTesting computations:")
        for n in test_cases:
            result = add5_concept.compute(n)
            print(f"{n} + 5 = {result}")
            # Add example with input and output as a tuple
            add5_concept.add_example((n, result))
            
        # Test translations
        print("\nTesting translations:")
        n = PropVar("n")
        symbolic_expr = add5_concept(n)
        
        print("\nLean4 translation:")
        print(symbolic_expr.to_lean4())
        print("\nProlog translation:")
        print(symbolic_expr.to_prolog())
        print("\nZ3 translation:")
        print(symbolic_expr.to_z3())
        
        return add5_concept
    return None

if __name__ == "__main__":
    test_compose() 