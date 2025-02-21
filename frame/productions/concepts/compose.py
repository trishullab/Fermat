"""
This module implements the Compose production rule for composing concepts.

The rule supports two types of composition:

1. Function Composition (g ∘ f):
   For functions f: X₁ × ... × Xₙ → Y₁ × ... × Yₘ and g: Z₁ × ... × Zₖ → W
   Given:
   - output_to_input_map: Dict[int, int] mapping f's output indices to g's input indices
   - parameter_indices: List[int] of g's input indices to become parameters
   Creates h where:
   h(x₁,...,xₙ,p₁,...,pᵢ) = g(v₁,...,vₖ)
   where:
   - vⱼ = f(x₁,...,xₙ)ᵢ if j is mapped from output i in output_to_input_map
   - vⱼ = pᵢ if j is the i-th index in parameter_indices

2. Predicate Composition:
   For predicates P: X₁ × ... × Xₙ → Bool and Q: Z₁ × ... × Zₖ → Bool
   Given same mapping as above, creates R where:
   R(x₁,...,xₙ,p₁,...,pᵢ) = P(x₁,...,xₙ) ∧ Q(v₁,...,vₖ)
   where vⱼ values follow same rules as function composition

The mapping must satisfy:
- Each input index of g appears exactly once (either in output_to_input_map values or parameter_indices)
- If dont_swap=True, mapped inputs must preserve order
- If allow_repeated=False, each output can only be used once
"""

from typing import List, Optional, Set, Tuple, Any, Dict
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression,
    Lambda,
    PropVar,
    ConceptApplication,
    Nat,
    Entity,
    Concept,
    Example,
    ExampleType,
    ExampleStructure,
    ConceptType,
    And,
    Not,
    Equals,
    SetCardinality,
    Exists,
    NatDomain,
)
from frame.knowledge_base.demonstrations import multiplication, addition, proper_divisors, divides, is_even

def validate_mapping(
    output_to_input_map: Dict[int, int],
    parameter_indices: List[int],
    inner_concept: Concept,
    outer_concept: Concept,
    dont_swap: bool = False,
    allow_repeated: bool = False
) -> bool:
    """Validates mapping between concepts."""
    try:
        # Get arities
        inner_out_arity = (len(inner_concept.examples.example_structure.component_types) - 
                          inner_concept.examples.example_structure.input_arity)
        outer_in_arity = outer_concept.examples.example_structure.input_arity
        
        # Check indices are in bounds
        for out_idx, in_idx in output_to_input_map.items():
            if out_idx >= inner_out_arity or in_idx >= outer_in_arity:
                return False
                
        # Check parameter indices are valid
        if any(i >= outer_in_arity for i in parameter_indices):
            return False
            
        # Check all outer inputs are accounted for
        mapped_inputs = set(output_to_input_map.values())
        param_inputs = set(parameter_indices)
        if mapped_inputs.union(param_inputs) != set(range(outer_in_arity)):
            return False
            
        # Check for overlapping assignments
        if mapped_inputs.intersection(param_inputs):
            return False
            
        # Check order preservation if required
        if dont_swap:
            sorted_outputs = sorted(output_to_input_map.keys())
            sorted_inputs = sorted(output_to_input_map[k] for k in sorted_outputs)
            if sorted_inputs != list(range(min(sorted_inputs), max(sorted_inputs) + 1)):
                return False
                
        # Check repeated use of outputs
        if not allow_repeated:
            if len(set(output_to_input_map.keys())) != len(output_to_input_map):
                return False
                
        return True
        
    except (AttributeError, IndexError):
        return False

class ComposeRule(ProductionRule):
    """
    Production rule that composes two concepts in three ways:

    1. Function Composition (g ∘ f):
       For functions f: X₁ × ... × Xₙ → Y₁ × ... × Yₘ and g: Z₁ × ... × Zₖ → W
       Given output_to_input_map: Dict[int, int] mapping f's outputs to g's inputs
       Creates h where h(x₁,...,xₙ,p₁,...,pᵢ) = g(v₁,...,vₖ)
       where vⱼ = f(x₁,...,xₙ)ᵢ if j is mapped from output i
       Note: Currently each output can only be used once (future: allow multiple uses)

    2. Predicate Composition:
       For predicates P: X₁ × ... × Xₙ → Bool and Q: Y₁ × ... × Yₘ → Bool
       Given shared_vars: Dict[int, int] mapping variables to be made equal
       Creates R where R has arity (n + m - |shared_vars|)
       Result is conjunction of P and Q with shared variables made equal
       Note: Three-way equalities are not allowed

    3. Function-to-Predicate Composition:
       For function f: X₁ × ... × Xₙ → Y₁ × ... × Yₘ and predicate P: Z₁ × ... × Zₖ → Bool
       Given output_to_input_map: Dict[int, int] mapping f's outputs to P's inputs
       Creates R where R(x₁,...,xₙ,p₁,...,pᵢ) = P(v₁,...,vₖ)
       All function outputs must be used, predicate may have additional inputs
    """
    
    def __init__(self):
        super().__init__(
            name="compose",
            description="Creates a new concept by composing two concepts",
            type="Concept"
        )
    
    def _validate_function_composition(
        self, inner: Concept, outer: Concept, output_to_input_map: Dict[int, int]
    ) -> bool:
        """Validate function composition requirements."""
        if inner.examples.example_structure.concept_type != ConceptType.FUNCTION:
            print("❌ Failed: Inner concept must be a function")
            return False
        if outer.examples.example_structure.concept_type != ConceptType.FUNCTION:
            print("❌ Failed: Outer concept must be a function")
            return False

        inner_out_arity = len(inner.examples.example_structure.component_types) - inner.examples.example_structure.input_arity
        outer_in_arity = outer.examples.example_structure.input_arity

        # Check output arity constraint
        if inner_out_arity > outer_in_arity:
            print("❌ Failed: Inner function has more outputs than outer function has inputs")
            return False

        # Check all outputs are used
        used_outputs = set(output_to_input_map.keys())
        if len(used_outputs) != inner_out_arity:
            print("❌ Failed: All outputs of inner function must be used")
            return False

        # Check type compatibility
        inner_types = inner.examples.example_structure.component_types
        outer_types = outer.examples.example_structure.component_types
        inner_in_arity = inner.examples.example_structure.input_arity

        for out_idx, in_idx in output_to_input_map.items():
            inner_out_type = inner_types[inner_in_arity + out_idx]
            outer_in_type = outer_types[in_idx]
            if inner_out_type != outer_in_type:
                print(f"❌ Failed: Type mismatch - output {out_idx} to input {in_idx}")
                return False

        return True

    def _validate_predicate_composition(
        self, pred1: Concept, pred2: Concept, shared_vars: Dict[int, int]
    ) -> bool:
        """Validate predicate composition requirements."""
        if pred1.examples.example_structure.concept_type != ConceptType.PREDICATE:
            print("❌ Failed: First concept must be a predicate")
            return False
        if pred2.examples.example_structure.concept_type != ConceptType.PREDICATE:
            print("❌ Failed: Second concept must be a predicate")
            return False

        # Check shared variables have compatible types
        types1 = pred1.examples.example_structure.component_types
        types2 = pred2.examples.example_structure.component_types

        for idx1, idx2 in shared_vars.items():
            if types1[idx1] != types2[idx2]:
                print(f"❌ Failed: Type mismatch between shared variables {idx1} and {idx2}")
                return False

        return True

    def _validate_function_to_predicate(
        self, func: Concept, pred: Concept, output_to_input_map: Dict[int, int]
    ) -> bool:
        """Validate function-to-predicate composition requirements."""
        if func.examples.example_structure.concept_type != ConceptType.FUNCTION:
            print("❌ Failed: First concept must be a function")
            return False
        if pred.examples.example_structure.concept_type != ConceptType.PREDICATE:
            print("❌ Failed: Second concept must be a predicate")
            return False

        # Check all outputs are used
        func_out_arity = len(func.examples.example_structure.component_types) - func.examples.example_structure.input_arity
        used_outputs = set(output_to_input_map.keys())
        if len(used_outputs) != func_out_arity:
            print("❌ Failed: All outputs of function must be used")
            return False

        # Check type compatibility
        func_types = func.examples.example_structure.component_types
        pred_types = pred.examples.example_structure.component_types
        func_in_arity = func.examples.example_structure.input_arity

        for out_idx, in_idx in output_to_input_map.items():
            func_out_type = func_types[func_in_arity + out_idx]
            pred_in_type = pred_types[in_idx]
            if func_out_type != pred_in_type:
                print(f"❌ Failed: Type mismatch - output {out_idx} to input {in_idx}")
                return False

        return True

    def can_apply(self, *inputs: Entity, output_to_input_map: Dict[int, int] = None, 
                 shared_vars: Dict[int, int] = None) -> bool:
        """
        Check if composition can be applied to the inputs.
        
        Args:
            *inputs: Two concepts to compose
            output_to_input_map: For function composition, maps outputs to inputs
            shared_vars: For predicate composition, maps variables to be shared
        """
        if len(inputs) != 2 or not all(isinstance(x, Concept) for x in inputs):
            print("❌ Failed: Must have exactly two inputs of type Concept")
            return False

        concept1, concept2 = inputs
        type1 = concept1.examples.example_structure.concept_type
        type2 = concept2.examples.example_structure.concept_type

        # Determine composition type and validate
        if type1 == type2 == ConceptType.FUNCTION:
            if shared_vars is not None:
                print("❌ Failed: Function composition requires output_to_input_map")
                return False
            return self._validate_function_composition(concept1, concept2, output_to_input_map)

        elif type1 == type2 == ConceptType.PREDICATE:
            if output_to_input_map is not None:
                print("❌ Failed: Predicate composition requires shared_vars")
                return False
            return self._validate_predicate_composition(concept1, concept2, shared_vars)

        elif type1 == ConceptType.FUNCTION and type2 == ConceptType.PREDICATE:
            if shared_vars is not None:
                print("❌ Failed: Function-to-predicate composition requires output_to_input_map")
                return False
            return self._validate_function_to_predicate(concept1, concept2, output_to_input_map)

        print("❌ Failed: Invalid combination of concept types")
        return False

    def apply(self, *inputs: Entity, output_to_input_map: Dict[int, int] = None,
             shared_vars: Dict[int, int] = None) -> Entity:
        """
        Apply composition to create a new concept.
        
        Args:
            *inputs: Two concepts to compose
            output_to_input_map: For function/predicate composition, maps outputs to inputs
            shared_vars: For predicate composition, maps variables to be shared
        """
        if not self.can_apply(*inputs, output_to_input_map=output_to_input_map,
                            shared_vars=shared_vars):
            raise ValueError("Cannot apply Compose to these inputs with given mapping")

        concept1, concept2 = inputs
        type1 = concept1.examples.example_structure.concept_type
        type2 = concept2.examples.example_structure.concept_type

        if type1 == type2 == ConceptType.FUNCTION:
            return self._compose_functions(concept1, concept2, output_to_input_map)
        elif type1 == type2 == ConceptType.PREDICATE:
            return self._compose_predicates(concept1, concept2, shared_vars)
        else:  # Function to predicate
            return self._compose_function_to_predicate(concept1, concept2, output_to_input_map)

    def _compose_functions(
        self, inner: Concept, outer: Concept, output_to_input_map: Dict[int, int]
    ) -> Concept:
        """Implement function composition."""
        inner_in_arity = inner.examples.example_structure.input_arity
        outer_in_arity = outer.examples.example_structure.input_arity
        
        def symbolic_definition(*args):
            """Build function composition g(f(...))"""
            # First apply inner function
            inner_result = ConceptApplication(inner, *args[:inner_in_arity])
            
            # Build outer function arguments
            outer_args = [None] * outer_in_arity
            for out_idx, in_idx in output_to_input_map.items():
                outer_args[in_idx] = inner_result[out_idx]
            
            # Fill remaining arguments from additional parameters
            param_start = inner_in_arity
            for i in range(outer_in_arity):
                if i not in output_to_input_map.values():
                    outer_args[i] = args[param_start]
                    param_start += 1
            
            return ConceptApplication(outer, *outer_args)

        def compute(*args):
            """Compute composition by applying functions in sequence"""
            # Apply inner function
            inner_result = inner.compute(*args[:inner_in_arity])
            if not isinstance(inner_result, tuple):
                inner_result = (inner_result,)
            
            # Build outer function arguments
            outer_args = [None] * outer_in_arity
            for out_idx, in_idx in output_to_input_map.items():
                outer_args[in_idx] = inner_result[out_idx]
            
            # Fill remaining arguments from additional parameters
            param_start = inner_in_arity
            for i in range(outer_in_arity):
                if i not in output_to_input_map.values():
                    outer_args[i] = args[param_start]
                    param_start += 1
            
            return outer.compute(*outer_args)

        # Calculate new types
        inner_types = inner.examples.example_structure.component_types
        outer_types = outer.examples.example_structure.component_types
        
        # Input types are inner function inputs plus parameters for unmapped outer inputs
        input_types = list(inner_types[:inner_in_arity])
        for i in range(outer_in_arity):
            if i not in output_to_input_map.values():
                input_types.append(outer_types[i])
        
        # Output types come from outer function
        output_types = list(outer_types[outer_in_arity:])
        
        new_concept = Concept(
            name=f"compose_{inner.name}_{outer.name}",
            description=f"Function composition of {inner.name} and {outer.name}",
            symbolic_definition=symbolic_definition,
            computational_implementation=compute,
            example_structure=ExampleStructure(
                concept_type=ConceptType.FUNCTION,
                component_types=tuple(input_types + output_types),
                input_arity=len(input_types)
            )
        )
        
        self._transform_function_examples(new_concept, inner, outer, output_to_input_map)
        return new_concept

    def _compose_predicates(
        self, pred1: Concept, pred2: Concept, shared_vars: Dict[int, int]
    ) -> Concept:
        """Implement predicate composition."""
        arity1 = pred1.examples.example_structure.input_arity
        arity2 = pred2.examples.example_structure.input_arity
        
        def symbolic_definition(*args):
            """Build conjunction of predicates with shared variables"""
            # Split args into parts for each predicate
            args1 = [None] * arity1
            args2 = [None] * arity2
            
            # Track which arguments have been used
            used_args = set()
            arg_idx = 0
            
            # Fill shared variables
            for idx1, idx2 in shared_vars.items():
                args1[idx1] = args[arg_idx]
                args2[idx2] = args[arg_idx]
                used_args.add(idx1)
                arg_idx += 1
            
            # Fill remaining variables for pred1
            for i in range(arity1):
                if i not in used_args:
                    args1[i] = args[arg_idx]
                    arg_idx += 1
            
            # Fill remaining variables for pred2
            used_args = set(shared_vars.values())
            for i in range(arity2):
                if i not in used_args:
                    args2[i] = args[arg_idx]
                    arg_idx += 1
            
            return And(
                ConceptApplication(pred1, *args1),
                ConceptApplication(pred2, *args2)
            )

        def compute(*args):
            """Compute conjunction of predicates"""
            # Similar logic to symbolic_definition
            args1 = [None] * arity1
            args2 = [None] * arity2
            
            used_args = set()
            arg_idx = 0
            
            # Fill shared variables
            for idx1, idx2 in shared_vars.items():
                args1[idx1] = args[arg_idx]
                args2[idx2] = args[arg_idx]
                used_args.add(idx1)
                arg_idx += 1
            
            # Fill remaining variables for pred1
            for i in range(arity1):
                if i not in used_args:
                    args1[i] = args[arg_idx]
                    arg_idx += 1
            
            # Fill remaining variables for pred2
            used_args = set(shared_vars.values())
            for i in range(arity2):
                if i not in used_args:
                    args2[i] = args[arg_idx]
                    arg_idx += 1
            
            return pred1.compute(*args1) and pred2.compute(*args2)

        # Calculate new types
        types1 = pred1.examples.example_structure.component_types
        types2 = pred2.examples.example_structure.component_types
        
        # New arity is sum of arities minus shared variables
        new_arity = arity1 + arity2 - len(shared_vars)
        
        # Collect types in order: shared vars, remaining pred1 vars, remaining pred2 vars
        new_types = []
        used_types1 = set()
        
        # First add types for shared variables
        for idx1, _ in shared_vars.items():
            new_types.append(types1[idx1])
            used_types1.add(idx1)
        
        # Add remaining types from pred1
        for i in range(arity1):
            if i not in used_types1:
                new_types.append(types1[i])
        
        # Add remaining types from pred2
        used_types2 = set(shared_vars.values())
        for i in range(arity2):
            if i not in used_types2:
                new_types.append(types2[i])

        new_concept = Concept(
            name=f"compose_{pred1.name}_{pred2.name}",
            description=f"Predicate composition of {pred1.name} and {pred2.name}",
            symbolic_definition=symbolic_definition,
            computational_implementation=compute,
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=tuple(new_types),
                input_arity=new_arity
            )
        )
        
        self._transform_predicate_examples(new_concept, pred1, pred2, shared_vars)
        return new_concept

    def _compose_function_to_predicate(
        self, func: Concept, pred: Concept, output_to_input_map: Dict[int, int]
    ) -> Concept:
        """Implement function-to-predicate composition."""
        func_in_arity = func.examples.example_structure.input_arity
        pred_in_arity = pred.examples.example_structure.input_arity
        
        def symbolic_definition(*args):
            """Build predicate application to function outputs"""
            # First apply function
            func_result = ConceptApplication(func, *args[:func_in_arity])
            
            # Build predicate arguments
            pred_args = [None] * pred_in_arity
            for out_idx, in_idx in output_to_input_map.items():
                pred_args[in_idx] = func_result[out_idx]
            
            # Fill remaining arguments from additional parameters
            param_start = func_in_arity
            for i in range(pred_in_arity):
                if i not in output_to_input_map.values():
                    pred_args[i] = args[param_start]
                    param_start += 1
            
            return ConceptApplication(pred, *pred_args)

        def compute(*args):
            """Compute by applying function then predicate"""
            # Apply function
            func_result = func.compute(*args[:func_in_arity])
            if not isinstance(func_result, tuple):
                func_result = (func_result,)
            
            # Build predicate arguments
            pred_args = [None] * pred_in_arity
            for out_idx, in_idx in output_to_input_map.items():
                pred_args[in_idx] = func_result[out_idx]
            
            # Fill remaining arguments from additional parameters
            param_start = func_in_arity
            for i in range(pred_in_arity):
                if i not in output_to_input_map.values():
                    pred_args[i] = args[param_start]
                    param_start += 1
            
            return pred.compute(*pred_args)

        # Calculate new types
        func_types = func.examples.example_structure.component_types
        pred_types = pred.examples.example_structure.component_types
        
        # Input types are function inputs plus parameters for unmapped predicate inputs
        input_types = list(func_types[:func_in_arity])
        for i in range(pred_in_arity):
            if i not in output_to_input_map.values():
                input_types.append(pred_types[i])

        new_concept = Concept(
            name=f"compose_{func.name}_{pred.name}",
            description=f"Function-to-predicate composition of {func.name} and {pred.name}",
            symbolic_definition=symbolic_definition,
            computational_implementation=compute,
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=tuple(input_types),
                input_arity=len(input_types)
            )
        )
        
        self._transform_function_to_predicate_examples(new_concept, func, pred, output_to_input_map)
        return new_concept

    def _transform_function_examples(
        self, 
        new_concept: Entity, 
        outer_concept: Entity, 
        inner_concept: Entity,
        output_to_input_map: Dict[int, int]
    ):
        """Transform examples based on function composition mapping."""
        # Get examples from both concepts
        inner_examples = inner_concept.examples.get_examples()
        outer_examples = outer_concept.examples.get_examples()
        
        # Get arities
        inner_in_arity = inner_concept.examples.example_structure.input_arity
        outer_in_arity = outer_concept.examples.example_structure.input_arity
        
        # For each inner example, try to find matching outer examples
        for inner_ex in inner_examples:
            if not isinstance(inner_ex.value, tuple):
                continue
                
            inner_inputs = inner_ex.value[:inner_in_arity]
            inner_outputs = inner_ex.value[inner_in_arity:]
            
            # For each outer example, try to match outputs to inputs
            for outer_ex in outer_examples:
                if not isinstance(outer_ex.value, tuple):
                    continue
                    
                outer_inputs = outer_ex.value[:outer_in_arity]
                outer_output = outer_ex.value[outer_in_arity:]
                
                # Check if inner outputs match required outer inputs according to mapping
                matches = True
                for out_idx, in_idx in output_to_input_map.items():
                    if inner_outputs[out_idx] != outer_inputs[in_idx]:
                        matches = False
                        break
                
                if matches:
                    # Create new example
                    new_values = inner_inputs + outer_output
                    
                    try:
                        # Verify with compute method if available
                        if hasattr(new_concept, 'compute'):
                            computed = new_concept.compute(*new_values[:-1])
                            if computed == new_values[-1]:
                                new_concept.add_example(new_values)
                        else:
                            new_concept.add_example(new_values)
                    except ValueError:
                        continue

    def _transform_predicate_examples(
        self, 
        new_concept: Entity, 
        pred1: Entity, 
        pred2: Entity,
        shared_vars: Dict[int, int]
    ):
        """Transform examples based on predicate composition mapping."""
        # Get examples from both predicates
        pred1_examples = pred1.examples.get_examples()
        pred2_examples = pred2.examples.get_examples()
        
        # Get arities
        arity1 = pred1.examples.example_structure.input_arity
        arity2 = pred2.examples.example_structure.input_arity
        
        # For each example from pred1, try to find matching examples from pred2
        for pred1_ex in pred1_examples:
            if not isinstance(pred1_ex.value, tuple):
                continue
                
            pred1_args = pred1_ex.value[:arity1]
            
            # For each example from pred2, try to find matching examples
            for pred2_ex in pred2_examples:
                if not isinstance(pred2_ex.value, tuple):
                    continue
                    
                pred2_args = pred2_ex.value[:arity2]
                
                # Check if pred1 and pred2 arguments match
                matches = True
                for idx1, idx2 in shared_vars.items():
                    if pred1_args[idx1] != pred2_args[idx2]:
                        matches = False
                        break
                
                if matches:
                    # Create new example
                    new_values = pred1_args + pred2_args
                    
                    try:
                        # Verify with compute method if available
                        if hasattr(new_concept, 'compute'):
                            computed = new_concept.compute(*new_values[:-1])
                            if computed == new_values[-1]:
                                new_concept.add_example(new_values)
                        else:
                            new_concept.add_example(new_values)
                    except ValueError:
                        continue

    def _transform_function_to_predicate_examples(
        self, 
        new_concept: Entity, 
        func: Entity, 
        pred: Entity,
        output_to_input_map: Dict[int, int]
    ):
        """Transform examples based on function-to-predicate composition mapping."""
        # Get examples from both function and predicate
        func_examples = func.examples.get_examples()
        pred_examples = pred.examples.get_examples()
        
        # Get arities
        func_in_arity = func.examples.example_structure.input_arity
        pred_in_arity = pred.examples.example_structure.input_arity
        
        # For each example from function, try to find matching examples from predicate
        for func_ex in func_examples:
            if not isinstance(func_ex.value, tuple):
                continue
                
            func_args = func_ex.value[:func_in_arity]
            
            # For each example from predicate, try to find matching examples
            for pred_ex in pred_examples:
                if not isinstance(pred_ex.value, tuple):
                    continue
                    
                pred_args = pred_ex.value[:pred_in_arity]
                
                # Check if function and predicate arguments match
                matches = True
                for out_idx, in_idx in output_to_input_map.items():
                    if func_args[out_idx] != pred_args[in_idx]:
                        matches = False
                        break
                
                if matches:
                    # Create new example
                    new_values = func_args + pred_args
                    
                    try:
                        # Verify with compute method if available
                        if hasattr(new_concept, 'compute'):
                            computed = new_concept.compute(*new_values[:-1])
                            if computed == new_values[-1]:
                                new_concept.add_example(new_values)
                        else:
                            new_concept.add_example(new_values)
                    except ValueError:
                        continue

# ==============================
# TEST CONCEPTS AND FUNCTIONS
# ==============================

def create_proper_divisors_count():
    """Create proper divisors count concept"""
    concept = Concept(
        name="proper_divisors_count",
        description="Count the number of proper divisors of m",
        symbolic_definition=lambda m: SetCardinality(ConceptApplication(proper_divisors, m)),
        computational_implementation=lambda m: len(proper_divisors.compute(m)),
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1
        )
    )
    
    # Add examples
    concept.add_example((6, 3))   # 6 has 3 proper divisors: 1,2,3
    concept.add_example((8, 3))   # 8 has 3 proper divisors: 1,2,4
    concept.add_example((12, 5))  # 12 has 5 proper divisors: 1,2,3,4,6
    
    return concept

def create_triple_product():
    """Helper to create a triple product concept through composition"""
    from frame.knowledge_base.demonstrations import multiplication
    
    # Create triple product by composing multiplication with itself
    compose = ComposeRule()
    
    # Map output of first multiplication to first input of second multiplication
    # and make the second input a parameter
    triple_product_mapping = {
        0: 0  # Map first multiplication output to first input of second multiplication
    }
    
    # Create triple product
    triple_product = compose.apply(multiplication, multiplication,
                                output_to_input_map=triple_product_mapping,
                                parameter_indices=[1],  # Second input becomes a parameter
                                dont_swap=True,
                                allow_repeated=False)
    triple_product.name = "triple_product"
    
    # Add examples
    triple_product.add_example((2, 3, 4, 24))  # 2 * 3 * 4 = 24
    triple_product.add_example((1, 2, 3, 6))   # 1 * 2 * 3 = 6
    triple_product.add_example((2, 2, 2, 8))   # 2 * 2 * 2 = 8
    
    return triple_product

def create_quad_sum():
    """Create function that computes a + b + c + d by composing addition with itself"""
    compose = ComposeRule()
    
    # First create triple sum using addition
    triple_sum_mapping = {
        0: 0,  # Map first sum output to first input of outer addition
    }
    triple_sum = compose.apply(addition, addition,
                             output_to_input_map=triple_sum_mapping,
                             parameter_indices=[1],
                             dont_swap=True,
                             allow_repeated=False)
    triple_sum.name = "triple_sum"
    
    # Now create quad sum using triple sum
    quad_sum_mapping = {
        0: 0,  # Map triple sum output to first input of addition
    }
    quad_sum = compose.apply(addition, triple_sum,
                            output_to_input_map=quad_sum_mapping,
                            parameter_indices=[1],
                            dont_swap=True,
                            allow_repeated=False)
    quad_sum.name = "quad_sum"
    
    # Add examples
    quad_sum.add_example((1, 2, 3, 4, 10))  # 1 + 2 + 3 + 4 = 10
    quad_sum.add_example((2, 2, 2, 2, 8))   # 2 + 2 + 2 + 2 = 8
    quad_sum.add_example((0, 1, 2, 3, 6))   # 0 + 1 + 2 + 3 = 6
    
    return quad_sum

def create_sum_product_pair():
    """Helper to create a concept that maps (x,y) to (x+y, x*y)"""
    from frame.knowledge_base.demonstrations import addition, multiplication
    
    concept = Concept(
        name="sum_product_pair",
        description="Maps (x,y) to (x+y, x*y)",
        symbolic_definition=lambda x, y: (
            ConceptApplication(addition, x, y),
            ConceptApplication(multiplication, x, y)
        ),
        computational_implementation=lambda x, y: (x + y, x * y),
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, 
                           ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2
        )
    )
    
    # Add examples
    concept.add_example((2, 3, 5, 6))   # (2,3) -> (2+3=5, 2*3=6)
    concept.add_example((1, 4, 5, 4))   # (1,4) -> (1+4=5, 1*4=4)
    concept.add_example((3, 3, 6, 9))   # (3,3) -> (3+3=6, 3*3=9)
    
    return concept

def test_predicate_composition():
    """Test composing predicates like is_even and is_square"""
    print("\n--- Testing Predicate Composition ---")
    
    # Create is_even and is_square predicates for testing
    from frame.knowledge_base.demonstrations import is_even
    
    # Create is_square predicate
    is_square = Concept(
        name="is_square",
        description="Tests if a number is a perfect square",
        symbolic_definition=lambda n: 
            Exists("k", NatDomain(),
                Equals(n, ConceptApplication(multiplication, PropVar("k"), PropVar("k")))
            ),
        computational_implementation=lambda n: int(n ** 0.5) ** 2 == n,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=1
        )
    )
    
    # Add examples for is_square
    is_square.add_example((0,))
    is_square.add_example((1,))
    is_square.add_example((4,))
    is_square.add_example((9,))
    is_square.add_example((16,))
    is_square.add_nonexample((2,))
    is_square.add_nonexample((3,))
    is_square.add_nonexample((5,))
    
    # Create and apply Compose
    compose = ComposeRule()
    print("\nChecking if rule can be applied to is_even and is_square...")
    can_apply = compose.can_apply(
        is_even, is_square,
        shared_vars={0: 0}  # Share the first variable between predicates
    )
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create even_square...")
        even_square = compose.apply(
            is_even, is_square,
            shared_vars={0: 0}  # Share the first variable between predicates
        )
        even_square.name = "even_square"
        
        # Test computations
        test_cases = [0, 1, 2, 3, 4, 9, 16, 25]
        print("\nTesting computations:")
        for n in test_cases:
            result = even_square.compute(n)
            print(f"even_square({n}) = {result}")
            if result:
                even_square.add_example((n,))
            else:
                even_square.add_nonexample((n,))
        
        return even_square
    return None

def test_function_composition():
    """Test basic function composition (add2 ∘ add3 = add5)"""
    print("\n--- Testing Basic Function Composition ---")
    compose = ComposeRule()
    
    # Create add2 concept (x -> x + 2)
    add2 = Concept(
        name="add2",
        description="Adds 2 to a number",
        symbolic_definition=lambda x: ConceptApplication(addition, x, Nat(2)),
        computational_implementation=lambda x: x + 2,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1
        )
    )
    
    # Add examples for add2
    add2.add_example((2, 4))  # 2 + 2 = 4
    add2.add_example((3, 5))  # 3 + 2 = 5
    add2.add_example((0, 2))  # 0 + 2 = 2
    
    # Create add3 concept (x -> x + 3)
    add3 = Concept(
        name="add3",
        description="Adds 3 to a number",
        symbolic_definition=lambda x: ConceptApplication(addition, x, Nat(3)),
        computational_implementation=lambda x: x + 3,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1
        )
    )
    
    # Add examples for add3
    add3.add_example((2, 5))  # 2 + 3 = 5
    add3.add_example((3, 6))  # 3 + 3 = 6
    add3.add_example((0, 3))  # 0 + 3 = 3
    
    print("\nChecking if rule can be applied to add3 ∘ add2...")
    can_apply = compose.can_apply(add3, add2,
                                output_to_input_map={0: 0})  # Map output of add2 to input of add3
    print(f"Can apply: {can_apply}")
    
    add5 = None
    if can_apply:
        print("\nApplying rule to create add5...")
        add5 = compose.apply(add3, add2,
                           output_to_input_map={0: 0})  # Map output of add2 to input of add3
        add5.name = "add5"
        
        # Test computations
        test_cases = [0, 1, 2, 3, 4]
        print("\nTesting computations:")
        for x in test_cases:
            result = add5.compute(x)
            print(f"add5({x}) = {result}")  # Should be x + 5
            add5.add_example((x, result))
    
    return add2, add3, add5

def test_proper_divisors_composition():
    """Test composing proper divisors count with square"""
    print("\n--- Testing Proper Divisors Count Composition ---")
    compose = ComposeRule()
    proper_divs_count = create_proper_divisors_count()
    
    # Create square function from multiplication using match
    from frame.productions.concepts.match import MatchRule
    match = MatchRule()
    square = match.apply(multiplication, indices_to_match=[0, 1])
    square.name = "square"
    
    # Add examples for square
    square.add_example((2, 4))   # 2^2 = 4
    square.add_example((3, 9))   # 3^2 = 9
    square.add_example((4, 16))  # 4^2 = 16
    
    # Create a composition that squares the count of proper divisors
    print("\nChecking if rule can be applied to proper_divisors_count...")
    can_apply = compose.can_apply(proper_divs_count, square,
                                output_to_input_map={0: 0})  # Map output to input of square
    print(f"Can apply: {can_apply}")
    
    proper_divs_squared = None
    if can_apply:
        print("\nApplying rule to create proper_divs_count_squared...")
        proper_divs_squared = compose.apply(proper_divs_count, square,
                                          output_to_input_map={0: 0})  # Map output to input of square
        proper_divs_squared.name = "proper_divs_count_squared"
        
        # Test computations
        test_cases = [6, 8, 12]  # Numbers with known proper divisor counts
        print("\nTesting computations:")
        for n in test_cases:
            result = proper_divs_squared.compute(n)
            print(f"proper_divs_count_squared({n}) = {result}")  # Should be square of divisor count
            proper_divs_squared.add_example((n, result))
    
    return proper_divs_squared

def test_compose():
    """Test the compose production rule"""
    print("\n=== Testing Compose Production Rule ===")
    
    # Test basic function composition
    print("\n--- Testing Basic Function Composition ---")
    add2, add3, add5 = test_function_composition()
    
    if add5 is not None:
        # Test proper divisors count composition
        print("\n--- Testing Proper Divisors Count Composition ---")
        proper_divs_squared = test_proper_divisors_composition()
        
        # Test predicate composition
        even_square = test_predicate_composition()
        
        return add2, add3, add5, proper_divs_squared, even_square
    return None, None, None, None, None

if __name__ == "__main__":
    print("\nRunning compose.py directly...")
    
    # Run all test functions
    print("\n=== Testing Basic Function Composition ===")
    add2, add3, add5 = test_function_composition()
    
    print("\n=== Testing Proper Divisors Composition ===")
    proper_divs_squared = test_proper_divisors_composition()
    
    print("\n=== Testing Predicate Composition ===")
    even_square = test_predicate_composition()
    
    if even_square is not None:
        print("\nSuccessfully created even_square predicate")
        print("Examples:", [ex.value for ex in even_square.examples.get_examples()])
        print("Nonexamples:", [ex.value for ex in even_square.examples.get_nonexamples()])
