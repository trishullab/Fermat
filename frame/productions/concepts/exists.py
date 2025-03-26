"""
This module implements the Exists production rule for factoring out arguments via existential quantification.
"""

from typing import List, Optional, Set, Tuple, Any, Dict, Type
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression,
    Exists,
    Var,
    ConceptApplication,
    Nat,
    NatDomain,
    And,
    Entity,
    Concept,
    Example,
    ExampleType,
    ExampleStructure,
    ConceptType,
    Equals,
)
from frame.knowledge_base.demonstrations import divides, is_even, addition, multiplication
import itertools
import random

# Maximum limit for searching witnesses in existential quantification
# TODO(George; 3/25): Extract this to a configuration file or make it configurable per rule
MAX_SEARCH_LIMIT = 100  # Maximum number of combinations to try
MAX_VALUE_PER_VAR = 5   # Maximum value for each variable

# TODO(George; 2/14): Deliberate on whether the exists rule should allow ``existing out'' all of the arguments to form a conjecture.
class ExistsRule(ProductionRule):
    """
    Production rule that takes a concept and produces a new concept by existentially
    quantifying over some of its arguments.

    For example:
    - Given divides_and_even(a,b) = divides(b,a) ∧ is_even(b)
    - Produces exists_divides_and_even(a) = ∃b. divides(b,a) ∧ is_even(b)

    The rule:
    1. Takes a concept and indices of arguments to quantify over
    2. Creates new symbolic definition with existential quantifiers
    3. Creates computational implementation that searches for witnesses
    4. Transforms examples based on existence of witnesses
    """

    def __init__(self):
        super().__init__(
            name="exists",
            description="Creates a new concept by existentially quantifying over selected arguments",
            type="Concept",
        )

    def determine_verification_capabilities(self, *inputs: Entity) -> Tuple[bool, bool]:
        """
        Existential quantification can reliably verify positive examples (by finding a witness)
        but cannot reliably verify negative examples (would require checking all possible values).
        
        This capability is further restricted by the input concept's capabilities:
        - If the input concept cannot reliably verify examples, the result also cannot
        - If the input concept cannot reliably verify non-examples, it doesn't affect 
          this rule's inherent inability to verify non-examples
        
        Returns:
            Tuple[bool, bool]: (can_add_examples, can_add_nonexamples)
        """
        if not inputs:
            return True, False
        
        # The inherent capabilities of existential quantification
        inherent_can_add_examples = True
        inherent_can_add_nonexamples = False
        
        # Get the capabilities of the input concept
        input_concept = inputs[0]
        input_can_add_examples = getattr(input_concept, "can_add_examples", True)
        input_can_add_nonexamples = getattr(input_concept, "can_add_nonexamples", True)
        
        # For existential quantification:
        # - We can add examples only if the input concept can reliably verify examples
        # - We inherently cannot add non-examples (even if input can)
        can_add_examples = inherent_can_add_examples and input_can_add_examples
        can_add_nonexamples = inherent_can_add_nonexamples  # Always False
        
        return can_add_examples, can_add_nonexamples

    def get_input_types(self) -> List[Tuple[Type, List[ConceptType]]]:
        """Return the expected input types for this rule.
        
        The exists rule accepts a single concept that must be either a predicate or a function.
        """
        return [
            (Concept, [ConceptType.PREDICATE, ConceptType.FUNCTION])
        ]

    def get_valid_parameterizations(self, *inputs: Any) -> List[Dict[str, Any]]:
        """Return valid parameterizations for existentially quantifying the given concept.
        
        Args:
            *inputs: A single concept to apply the exists rule to.
            
        Returns:
            A list of dictionaries, where each dictionary contains a key 'indices_to_quantify'
            with a list of valid indices that can be quantified over.
        """
        if len(inputs) != 1:
            return []
        
        concept = inputs[0]
        if not isinstance(concept, Concept):
            return []
            
        if concept.examples.example_structure.concept_type not in [ConceptType.PREDICATE, ConceptType.FUNCTION]:
            return []
            
        # Get the input arity of the concept
        input_arity = concept.examples.example_structure.input_arity
        
        # Generate all possible combinations of indices to quantify
        # We start from combinations of size 1 (quantify over one index)
        valid_parameterizations = []
        
        # Limit the number of parameterizations to avoid combinatorial explosion
        max_parameterizations = 100
        
        # Generate all possible combinations of indices to quantify
        for size in range(1, input_arity + 1):
            for indices in itertools.combinations(range(input_arity), size):
                valid_parameterizations.append({
                    'indices_to_quantify': list(indices)
                })
                
                if len(valid_parameterizations) >= max_parameterizations:
                    return valid_parameterizations
                    
        return valid_parameterizations

    def can_apply(self, *inputs: Entity, indices_to_quantify: List[int], verbose: bool = True) -> bool:
        """
        Check if this rule can be applied to the inputs.

        Requirements:
        1. Single input concept
        2. For predicates: Input concept must take multiple arguments
        3. For functions: Input concept must take at least one argument
        4. Indices to quantify must be valid for the concept's arity
        5. At least one argument must remain unquantified for predicates
        
        Args:
            *inputs: Input entities to check
            indices_to_quantify: List of indices to quantify
            verbose: Whether to print debug information
        """
        if verbose:
            print("Checking requirements:")
            print(f"Number of inputs: {len(inputs)}")
            if len(inputs) > 0:
                print(f"First input type: {type(inputs[0])}")
                print(f"First input module: {type(inputs[0]).__module__}")
                print(f"Is instance check: {isinstance(inputs[0], Concept)}")
                print(f"Concept class module: {Concept.__module__}")

        if len(inputs) != 1 or not isinstance(inputs[0], Concept):
            if verbose:
                print("❌ Failed: Must have exactly one input of type Concept")
            return False

        concept = inputs[0]
        if verbose:
            print(f"✓ Input is a concept: {concept.name}")

        try:
            # Get input arity from example structure
            arity = concept.examples.example_structure.input_arity
            is_function = concept.examples.example_structure.concept_type == ConceptType.FUNCTION
            
            if is_function:
                if arity < 1:
                    if verbose:
                        print("❌ Failed: Function must take at least one argument")
                    return False
            else:  # Predicate case
                if arity <= 1:
                    if verbose:
                        print("❌ Failed: Predicate must take multiple arguments")
                    return False

            if verbose:
                print(f"✓ Concept takes {arity} arguments")

            # Validate indices to quantify
            if not indices_to_quantify:
                if verbose:
                    print("❌ Failed: Must specify at least one index to quantify")
                return False

            if is_function and max(indices_to_quantify) > arity:
                if verbose:
                    print("❌ Failed: Indices to quantify exceed concept arity")
                return False

            if not is_function and len(indices_to_quantify) >= arity:
                if verbose:
                    print("❌ Failed: Cannot quantify over all arguments for predicates")
                return False

            # Add check in can_apply to prevent quantifying over outputs
            if is_function:
                num_inputs = concept.examples.example_structure.input_arity
                if any(i >= num_inputs for i in indices_to_quantify):
                    if verbose:
                        print("❌ Failed: Cannot quantify over function outputs")
                    return False

            if verbose:
                print(f"✓ Valid indices to quantify: {indices_to_quantify}")
            return True

        except AttributeError as e:
            if verbose:
                print(f"❌ Failed: {str(e)}")
            return False

    def apply(self, *inputs: Entity, indices_to_quantify: List[int]) -> Entity:
        """
        Apply the exists rule to create a new concept.

        For predicates P(x₁,...,xₙ), creates a new predicate that existentially quantifies
        over the specified arguments.

        For functions f(x₁,...,xₙ) = (y₁,...,yₘ), creates a predicate P(...,y₁,...,yₘ) that checks 
        if there exist values for the quantified arguments such that f(...) = (y₁,...,yₘ). 
        The arity depends on how many arguments are quantified:
        - Quantify some inputs: P(...,y₁,...,yₘ) with arity = n - |quantified| + m
        - Quantify all inputs: P(y₁,...,yₘ) with arity = m
        """
        if not self.can_apply(*inputs, indices_to_quantify=indices_to_quantify):
            raise ValueError("Cannot apply Exists to these inputs")

        concept = inputs[0]
        is_function = concept.examples.example_structure.concept_type == ConceptType.FUNCTION

        # Create new concept with reduced arity
        component_types = concept.examples.example_structure.component_types
        print(f"\nExistsRule.apply - Initial component types: {component_types}")

        if is_function:
            # For functions, keep unquantified inputs and all outputs
            num_inputs = concept.examples.example_structure.input_arity
            num_outputs = len(component_types) - num_inputs
            
            # For functions, keep unquantified inputs and all outputs
            input_types = tuple(
                t for i, t in enumerate(component_types[:num_inputs])
                if i not in indices_to_quantify
            )
            output_types = component_types[-num_outputs:]  # All output types
            new_types = input_types + output_types
            input_arity = len(input_types) + len(output_types)  # Both unquantified inputs and outputs become inputs
        else:
            # For predicates, just remove quantified indices
            new_types = tuple(
                t for i, t in enumerate(component_types) 
                if i not in indices_to_quantify
            )
            input_arity = len(new_types)  # For predicates, all types are inputs

        print(f"Types after removing quantified indices: {new_types}")

        # Always create a predicate concept
        concept_type = ConceptType.PREDICATE

        print(f"Final concept type: {concept_type}")
        print(f"Final input arity: {input_arity}")

        # Get verification capabilities from the rule
        can_add_examples, can_add_nonexamples = self.determine_verification_capabilities(*inputs)

        new_concept = Concept(
            name=f"exists_({concept.name}_indices_{indices_to_quantify})",
            description=f"Existential quantification over {concept.name}",
            symbolic_definition=lambda *args: self._build_exists_expr(
                concept, args, indices_to_quantify, is_function
            ),
            computational_implementation=self._build_computational_impl(
                concept, indices_to_quantify, is_function
            ),
            example_structure=ExampleStructure(
                concept_type=concept_type,
                component_types=new_types,
                input_arity=input_arity,
            ),
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples,
        )

        # Store metadata for use in transform_examples
        new_concept._indices_to_quantify = indices_to_quantify
        new_concept._is_function = is_function

        # Transform examples
        self._transform_examples(new_concept, concept)

        return new_concept

    def _transform_examples(self, new_concept: Entity, concept: Entity):
        """Transform examples from the base concept into examples for the existential concept.
        
        For functions f(x1,...,xn) = (y1,...,ym):
        - When quantifying some inputs: Examples become (unquantified inputs, y1,...,ym)
        - When quantifying all inputs: Examples become (y1,...,ym)
        
        For predicates P(x1,...,xn):
        - Examples become tuples of unquantified inputs
        
        Note: We do not transform nonexamples since their meaning under existential
        quantification is not straightforward.
        """
        indices_to_quantify = new_concept._indices_to_quantify
        is_function = new_concept._is_function
        print(f"\n_transform_examples - Indices to quantify: {indices_to_quantify}")
        print(f"Is function: {is_function}")

        for ex in concept.examples.get_examples():
            print(f"\nProcessing example: {ex.value}")
            if not isinstance(ex.value, tuple):
                print("Skipping non-tuple example")
                continue

            if is_function:
                # For functions, keep unquantified inputs and all outputs
                num_inputs = concept.examples.example_structure.input_arity
                inputs = ex.value[:num_inputs]  # All inputs
                outputs = ex.value[num_inputs:]  # All outputs (could be multiple)
                
                # Keep only unquantified inputs
                unquantified_inputs = tuple(
                    val for i, val in enumerate(inputs)
                    if i not in indices_to_quantify
                )
                
                # Combine with all outputs
                new_value = unquantified_inputs + outputs
            else:
                # For predicates, just keep unquantified inputs
                new_value = tuple(
                    val for i, val in enumerate(ex.value) 
                    if i not in indices_to_quantify
                )

            try:
                new_concept.add_example(new_value)
                print(f"Successfully added example: {new_value}")
            except Exception as e:
                print(f"Failed to add example: {str(e)}")

    def _build_exists_expr(
        self, concept: Concept, args: Tuple[Any, ...], indices_to_quantify: List[int],
        is_function: bool = False
    ) -> Expression:
        """Build symbolic expression with existential quantifiers.
        
        For functions f(x1,...,xn) = (y1,...,ym), we have several cases:
        1. Quantify over some inputs: Creates predicate P(...,y1,...,ym) = ∃xi. f(...,xi,...) = (y1,...,ym)
        2. Quantify over all inputs: Creates predicate P(y1,...,ym) = ∃x1,...,xn. f(x1,...,xn) = (y1,...,ym)
        
        For predicates P(x1,...,xn), we have:
        1. Quantify over some inputs: Creates predicate Q(...) = ∃xi. P(...,xi,...)
        """
        if is_function:
            # For functions, build exists k1,k2,.... f(k1,k2,...) = (y1,...,ym)
            # First create the inner equality expression
            inner_args = []
            arg_idx = 0
            num_inputs = concept.examples.example_structure.input_arity
            num_outputs = len(concept.examples.example_structure.component_types) - num_inputs
            
            # Build argument list, using Vars for quantified indices
            for i in range(num_inputs):
                if i in indices_to_quantify:
                    inner_args.append(Var(f"k{i}"))
                else:
                    inner_args.append(args[arg_idx])
                    arg_idx += 1
                    
            # Get output arguments (last num_outputs arguments from args)
            outputs = args[-num_outputs:]
            
            # Build equality: f(k1,k2,...) = (y1,...,ym)
            inner_expr = Equals(
                ConceptApplication(concept, *inner_args),
                outputs[0] if num_outputs == 1 else outputs
            )
            
            # Wrap with existential quantifiers
            expr = inner_expr
            for i in reversed(indices_to_quantify):
                expr = Exists(f"k{i}", NatDomain(), expr)
            return expr
            
        else:
            # For predicates, use original logic
            arg_map = {}
            arg_idx = 0
            for i in range(concept.examples.example_structure.input_arity):
                if i not in indices_to_quantify:
                    arg_map[i] = args[arg_idx]
                    arg_idx += 1

            inner_args = []
            for i in range(concept.examples.example_structure.input_arity):
                if i in indices_to_quantify:
                    inner_args.append(Var(f"y{i}"))
                else:
                    inner_args.append(arg_map[i])
            inner_expr = ConceptApplication(concept, *inner_args)

            expr = inner_expr
            for i in reversed(indices_to_quantify):
                expr = Exists(f"y{i}", NatDomain(), expr)
            return expr

    def _build_computational_impl(
        self, concept: Concept, indices_to_quantify: List[int],
        is_function: bool = False
    ) -> callable:
        """
        Build computational implementation for the new concept.
        
        This implementation tries MAX_SEARCH_LIMIT randomly chosen
        combinations of variable values, where each variable ranges from 0 to 
        MAX_VALUE_PER_VAR (inclusive).
        
        Args:
            concept: The input concept
            indices_to_quantify: Indices of arguments to quantify over
            is_function: Whether the input concept is a function
            
        Returns:
            A callable implementation for the new concept
        """
        num_vars = len(indices_to_quantify)
        
        if is_function:
            num_inputs = concept.examples.example_structure.input_arity
            output_arity = len(concept.examples.example_structure.component_types) - num_inputs
            
            def impl(*args):
                # Split args into regular inputs and target outputs
                remaining_inputs = len(args) - output_arity
                regular_inputs = args[:remaining_inputs]
                target_outputs = args[remaining_inputs:]
                
                # Prepare arguments for compute call, with placeholders for quantified vars
                full_args = [None] * num_inputs
                arg_idx = 0
                for i in range(num_inputs):
                    if i not in indices_to_quantify:
                        full_args[i] = regular_inputs[arg_idx]
                        arg_idx += 1
                
                # Use random sampling directly
                for _ in range(MAX_SEARCH_LIMIT):
                    # Generate a random combination of values for quantified variables
                    values = tuple(random.randint(0, MAX_VALUE_PER_VAR) for _ in range(num_vars))
                    
                    # Assign values to quantified variables
                    for idx_pos, idx in enumerate(indices_to_quantify):
                        full_args[idx] = values[idx_pos]
                    
                    # Check if this combination satisfies the target outputs
                    try:
                        result = concept.compute(*full_args)
                        
                        # Handle single output (convert to tuple for uniform comparison)
                        if not isinstance(result, tuple):
                            result = (result,)
                        
                        # Convert target_outputs to tuple if it's a single value
                        target = target_outputs if len(target_outputs) > 1 else (target_outputs[0],)
                        
                        if result == target:
                            return True
                    except Exception:
                        # Skip combinations that cause errors
                        continue
                
                return False
            return impl
        else:
            # For predicates
            def impl(*args):
                # Prepare arguments for compute call, with placeholders for quantified vars
                full_args = [None] * concept.examples.example_structure.input_arity
                arg_idx = 0
                for i in range(concept.examples.example_structure.input_arity):
                    if i not in indices_to_quantify:
                        full_args[i] = args[arg_idx]
                        arg_idx += 1
                
                # Use random sampling directly
                for _ in range(MAX_SEARCH_LIMIT):
                    # Generate a random combination of values for quantified variables
                    values = tuple(random.randint(0, MAX_VALUE_PER_VAR) for _ in range(num_vars))
                    
                    # Assign values to quantified variables
                    for idx_pos, idx in enumerate(indices_to_quantify):
                        full_args[idx] = values[idx_pos]
                    
                    # Check if this combination satisfies the predicate
                    try:
                        if concept.compute(*full_args):
                            return True
                    except Exception:
                        # Skip combinations that cause errors
                        continue
                
                return False
            return impl


# ==============================
# TESTING THE PRODUCTION RULE
# ==============================


def create_divides_and_even_concept():
    """Helper to create a concept for numbers with an even divisor"""
    concept = Concept(
        name="divides_and_even",
        description="Tests if b divides a and b is even",
        symbolic_definition=lambda a, b: And(
            ConceptApplication(divides, b, a), ConceptApplication(is_even, b)
        ),
        computational_implementation=lambda a, b: b != 0 and a % b == 0 and b % 2 == 0,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
    )

    # Add examples with just the input values (a,b)
    concept.add_example((4, 2))  # 2 divides 4 and is even -> True
    concept.add_example((6, 2))  # 2 divides 6 and is even -> True
    concept.add_example((8, 4))  # 4 divides 8 and is even -> True
    concept.add_example((12, 6))  # 6 divides 12 and is even -> True

    # Add nonexamples with just the input values (a,b)
    concept.add_nonexample((4, 3))  # 3 divides 4 but isn't even -> False
    concept.add_nonexample((7, 2))  # 2 is even but doesn't divide 7 -> False
    concept.add_nonexample((9, 3))  # 3 isn't even -> False
    concept.add_nonexample((10, 5))  # 5 isn't even -> False

    return concept


def create_multi_output_function():
    """Helper to create a function that returns multiple outputs: f(x,y) = (x+y, x-y)"""
    concept = Concept(
        name="add_subtract",
        description="Function that returns both sum and difference of inputs",
        symbolic_definition=lambda x, y: (
            ConceptApplication(addition, x, y),
            ConceptApplication(multiplication, x, y)
        ),
        computational_implementation=lambda x, y: (x + y, x * y),
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(
                ExampleType.NUMERIC,  # First input
                ExampleType.NUMERIC,  # Second input
                ExampleType.NUMERIC,  # First output (sum)
                ExampleType.NUMERIC   # Second output (product)
            ),
            input_arity=2  # Takes two inputs
        )
    )
    
    # Add examples
    concept.add_example((3, 2, 5, 6))    # 3+2=5, 3*2=6
    concept.add_example((5, 3, 8, 15))   # 5+3=8, 5*3=15
    concept.add_example((2, 2, 4, 4))    # 2+2=4, 2*2=4
    concept.add_example((4, 1, 5, 4))    # 4+1=5, 4*1=4
    
    return concept


def test_exists():
    """Test the Exists production rule"""
    print("\n=== Testing Exists Production Rule ===")
    
    # Test the get_input_types method
    exists = ExistsRule()
    input_types = exists.get_input_types()
    print("\nExpected input types:")
    print(input_types)
    
    # Test 1: Basic function case (square)
    print("\n--- Testing Basic Function Case (square) ---")
    from frame.knowledge_base.demonstrations import multiplication
    
    # Create square concept through matching
    from frame.productions.concepts.match import MatchRule
    match = MatchRule()
    square = match.apply(multiplication, indices_to_match=[0, 1])
    square.name = "square"
    
    # Add examples for square
    square.add_example((2, 4))  # 2^2 = 4
    square.add_example((3, 9))  # 3^2 = 9
    square.add_example((4, 16))  # 4^2 = 16
    
    # Test get_valid_parameterizations for square
    print("\nValid parameterizations for square:")
    valid_params = exists.get_valid_parameterizations(square)
    print(valid_params)
    
    # Create is_square predicate through exists
    print("\nChecking if rule can be applied to square...")
    can_apply = exists.can_apply(square, indices_to_quantify=[0])
    print(f"Can apply: {can_apply}")
    
    if can_apply:
        print("\nApplying rule to create is_square...")
        is_square = exists.apply(square, indices_to_quantify=[0])
        is_square.name = "is_square"
        is_square.set_computational_implementation(lambda n: int(n ** 0.5) ** 2 == n)
        
        # Test computations
        test_cases = [0, 1, 2, 3, 4, 9, 16, 25]
        print("\nTesting computations:")
        for n in test_cases:
            result = is_square.compute(n)
            print(f"is_square({n}) = {result}")
            if result:
                is_square.add_example((n,))
            else:
                is_square.add_nonexample((n,))
    
    # Test 2: Multiple quantification patterns with multiplication
    print("\n--- Testing Multiple Quantification Patterns (multiplication) ---")
    
    # Test get_valid_parameterizations for multiplication
    print("\nValid parameterizations for multiplication:")
    valid_params = exists.get_valid_parameterizations(multiplication)
    print(valid_params)
    
    # Test 2a: Quantify over first input to get has_factor
    print("\nCreating has_factor predicate by quantifying over first input...")
    has_factor = exists.apply(multiplication, indices_to_quantify=[0])
    has_factor.name = "has_factor"
    has_factor.set_computational_implementation(
        lambda y, target: any(
            multiplication.compute(x, y) == target
            for x in range(2, abs(target) + 1)
        )
    )
    
    # Test computations for has_factor
    test_cases = [(2, 4), (3, 6), (2, 5)]
    print("\nTesting has_factor computations:")
    for y, t in test_cases:
        result = has_factor.compute(y, t)
        print(f"has_factor({y}, {t}) = {result}")
        if result:
            has_factor.add_example((y, t))
        else:
            has_factor.add_nonexample((y, t))
    
    # Test 2b: Quantify over second input to get can_multiply_to
    print("\nCreating can_multiply_to predicate by quantifying over second input...")
    can_multiply_to = exists.apply(multiplication, indices_to_quantify=[1])
    can_multiply_to.name = "can_multiply_to"
    can_multiply_to.set_computational_implementation(
        lambda x, target: any(
            multiplication.compute(x, y) == target
            for y in range(2, abs(target) + 1)
        )
    )
    
    # Test computations for can_multiply_to
    test_cases = [(2, 4), (3, 6), (2, 5), (4, 8)]
    print("\nTesting can_multiply_to computations:")
    for x, target in test_cases:
        result = can_multiply_to.compute(x, target)
        print(f"can_multiply_to({x}, {target}) = {result}")
        if result:
            can_multiply_to.add_example((x, target))
        else:
            can_multiply_to.add_nonexample((x, target))
    
    # Test 3: Function with multiple outputs
    print("\n--- Testing Function with Multiple Outputs ---")
    add_subtract = create_multi_output_function()
    
    # Test get_valid_parameterizations for add_subtract
    print("\nValid parameterizations for add_subtract:")
    valid_params = exists.get_valid_parameterizations(add_subtract)
    print(valid_params)
    
    # Test 3a: Quantify over first input to get can_add_subtract_to(y, sum, diff)
    print("\nCreating can_add_subtract_to predicate by quantifying over first input...")
    can_add_subtract_to = exists.apply(add_subtract, indices_to_quantify=[0])
    can_add_subtract_to.name = "can_add_subtract_to"
    can_add_subtract_to.set_computational_implementation(
        lambda y, target_sum, target_diff: any(
            add_subtract.compute(x, y) == (target_sum, target_diff)
            for x in range(abs(target_sum) + abs(target_diff) + 1)
        )
    )
    
    # Test computations for can_add_subtract_to
    test_cases = [(2, 5, 1), (3, 8, 2), (2, 4, 0)]
    print("\nTesting can_add_subtract_to computations:")
    for y, s, d in test_cases:
        result = can_add_subtract_to.compute(y, s, d)
        print(f"can_add_subtract_to({y}, {s}, {d}) = {result}")
        if result:
            can_add_subtract_to.add_example((y, s, d))
        else:
            can_add_subtract_to.add_nonexample((y, s, d))
    
    # Test 3b: Quantify over both inputs to get possible_sums_diffs(sum, diff)
    print("\nCreating possible_sums_diffs predicate by quantifying over both inputs...")
    possible_sums_diffs = exists.apply(add_subtract, indices_to_quantify=[0, 1])
    possible_sums_diffs.name = "possible_sums_diffs"
    possible_sums_diffs.set_computational_implementation(
        lambda s, d: any(
            add_subtract.compute(x, y) == (s, d)
            for x in range(-abs(s) - abs(d), abs(s) + abs(d) + 1)
            for y in range(-abs(s) - abs(d), abs(s) + abs(d) + 1)
        )
    )
    
    # Test computations for possible_sums_diffs
    test_cases = [(5, 1), (8, 2), (4, 0), (7, 3)]
    print("\nTesting possible_sums_diffs computations:")
    for s, d in test_cases:
        result = possible_sums_diffs.compute(s, d)
        print(f"possible_sums_diffs({s}, {d}) = {result}")
        if result:
            possible_sums_diffs.add_example((s, d))
        else:
            possible_sums_diffs.add_nonexample((s, d))
    
    return (is_square, has_factor, can_multiply_to, possible_sums_diffs, 
            can_add_subtract_to)


if __name__ == "__main__":
    test_exists()
