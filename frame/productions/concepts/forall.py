from typing import Optional, Any, Tuple, List, Set, Dict, Type, Union
import itertools
import random
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression,
    Var,
    ConceptApplication,
    Forall,
    Entity,
    Concept,
    ExampleType,
    ExampleStructure,
    ConceptType,
    Implies,
    Equals,
    Apply,
    Group,
)

# Import default domains for each type of concept.
from frame.knowledge_base.entities import (
    NatDomain,
    GroupDomain,
    SetDomain,
    GroupElementDomain,
)

# Maximum limit for searching counterexamples in universal quantification
# TODO(future): Extract this to a configuration file or make it configurable per rule
MAX_SEARCH_LIMIT = 100  # Maximum number of combinations to try
MAX_VALUE_PER_VAR = 5   # Maximum value for each variable


class ForallRule(ProductionRule):
    """
    Production rule that creates a new concept by imposing a forall quantifier.

    Case 1 (two predicates): Given P(x₁,...,xₙ), Q(y₁,...,yₘ), and indices i₁,...,iₘ:
      R(unquantified args) := ∀ xᵢ₁ ∈ D₁, ..., xᵢₘ ∈ Dₘ, P(x₁,...,xₙ) ⇒ Q(xᵢ₁,...,xᵢₘ)

    Case 2 (single predicate): Given P(x₁,...,xₙ) and indices i₁,...,iₘ:
      R(unquantified args) := ∀ xᵢ₁ ∈ D₁, ..., xᵢₘ ∈ Dₘ, P(x₁,...,xₙ)

    If no domain is specified, default domains are inferred from types.
    """

    def __init__(self, verbose=False):
        super().__init__(
            name="forall",
            description=(
                "Creates a new predicate with universal quantification in two modes:\n"
                "1. Two predicates: Given predicates P and Q, creates R where\n"
                "   R(unquantified args) := ∀ quantified args. P(...) ⇒ Q(...)\n"
                "2. Single predicate: Given predicate P, creates R where\n"
                "   R(unquantified args) := ∀ quantified args. P(...)\n"
                "Default domains are inferred from concept types if not provided."
            ),
            type="Concept",
        )
        self.verbose = verbose

    def determine_verification_capabilities(self, *inputs: Entity) -> Tuple[bool, bool]:
        """
        Universal quantification cannot reliably verify positive examples (would require checking 
        all possible values) but can reliably verify negative examples (by finding a counterexample).
        
        This capability is further restricted by the input concept's capabilities:
        - If the input concept cannot reliably verify non-examples, the result also cannot
        - If the input concept cannot reliably verify examples, it doesn't affect 
          this rule's inherent inability to verify positive examples
        
        In the two-predicate case (P => Q):
        - We need both P and Q to be reliable for their respective roles in counterexample verification
        
        Returns:
            Tuple[bool, bool]: (can_add_examples, can_add_nonexamples)
        """
        if not inputs:
            return False, True
        
        # The inherent capabilities of universal quantification
        inherent_can_add_examples = False
        inherent_can_add_nonexamples = True
        
        # For single predicate case (∀x. P(x))
        if len(inputs) == 1:
            input_concept = inputs[0]
            input_can_add_examples = getattr(input_concept, "can_add_examples", True)
            input_can_add_nonexamples = getattr(input_concept, "can_add_nonexamples", True)
            
            # For universal quantification:
            # - We inherently cannot add examples (even if input can)
            # - We can add non-examples only if the input concept can reliably verify non-examples
            can_add_examples = inherent_can_add_examples  # Always False
            can_add_nonexamples = inherent_can_add_nonexamples and input_can_add_nonexamples
            
            return can_add_examples, can_add_nonexamples
        
        # For two predicate case (∀x. P(x) => Q(x))
        elif len(inputs) == 2:
            primary_concept, secondary_concept = inputs
            primary_can_add_examples = getattr(primary_concept, "can_add_examples", True)
            primary_can_add_nonexamples = getattr(primary_concept, "can_add_nonexamples", True)
            secondary_can_add_examples = getattr(secondary_concept, "can_add_examples", True)
            secondary_can_add_nonexamples = getattr(secondary_concept, "can_add_nonexamples", True)
            
            # For a counterexample to ∀x. P(x) => Q(x), we need:
            # - An x where P(x) is true (requires primary concept to verify examples)
            # - And Q(x) is false (requires secondary concept to verify non-examples)
            can_add_examples = inherent_can_add_examples  # Always False
            can_add_nonexamples = (inherent_can_add_nonexamples and 
                                  primary_can_add_examples and 
                                  secondary_can_add_nonexamples)
            
            return can_add_examples, can_add_nonexamples
        
        # Default case
        return inherent_can_add_examples, inherent_can_add_nonexamples

    def get_input_types(
        self,
    ) -> List[
        List[Tuple[Type[Entity], Optional[Union[ConceptType, List[ConceptType]]]]]
    ]:
        """Return the valid input types for this production rule."""
        return [
            [(Concept, ConceptType.PREDICATE)],  # Single predicate case
            [
                (Concept, ConceptType.PREDICATE),
                (Concept, ConceptType.PREDICATE),
            ],  # Two predicates case
        ]

    def get_valid_parameterizations(self, *inputs: Entity) -> List[Dict[str, Any]]:
        """Generate valid parameter combinations for the given inputs."""
        if not inputs:
            return []

        valid_parameterizations = []

        # Case 1: Single predicate
        if len(inputs) == 1:
            concept = inputs[0]
            arity = concept.examples.example_structure.input_arity

            # Generate all possible combinations of indices to quantify
            # We can quantify over any subset of indices except all of them
            for size in range(1, arity):  # Can't quantify over all indices
                for indices in itertools.combinations(range(arity), size):
                    # For each set of indices, we can use default domains or specify them
                    valid_parameterizations.append(
                        {
                            "indices": list(indices),
                            "domains": None,  # Use default domains
                        }
                    )

        # Case 2: Two predicates
        elif len(inputs) == 2:
            primary, secondary = inputs
            primary_arity = primary.examples.example_structure.input_arity
            secondary_arity = secondary.examples.example_structure.input_arity

            # For two predicates, number of indices must match secondary arity
            # and indices must be valid for primary concept
            for indices in itertools.combinations(
                range(primary_arity), secondary_arity
            ):
                valid_parameterizations.append(
                    {"indices": list(indices), "domains": None}  # Use default domains
                )

        return valid_parameterizations

    def can_apply(
        self,
        *inputs: Entity,
        indices: List[int],
        domains: Optional[List[Entity]] = None,
        verbose: bool = True,
    ) -> bool:
        """
        Check if this rule can be applied to the inputs.

        Requirements for both cases:
        1. Indices to quantify must be valid
        2. If domains provided, length must match number of indices

        Case 1 (two predicates):
        1. Primary concept must have arity n ≥ 2
        2. Secondary concept must have arity m ≥ 1
        3. Number of indices must equal m

        Case 2 (single predicate):
        1. Concept must have arity n ≥ 1
        2. At least one index to quantify over
        3. Not all indices can be quantified (must have at least one unquantified)
        """
        if verbose:
            print("\nChecking if ForallRule can be applied:")
            print(f"Number of inputs: {len(inputs)}")
            print(f"Indices to quantify: {indices}")
            print(f"Domains provided: {domains is not None}")

        # Validate input types
        valid_types = self.get_input_types()
        if len(inputs) == 1:
            if (
                not isinstance(inputs[0], Concept)
                or inputs[0].examples.example_structure.concept_type
                != ConceptType.PREDICATE
            ):
                if verbose:
                    print("❌ Single input must be a predicate concept")
                return False
        elif len(inputs) == 2:
            if not all(
                isinstance(inp, Concept)
                and inp.examples.example_structure.concept_type == ConceptType.PREDICATE
                for inp in inputs
            ):
                if verbose:
                    print("❌ Both inputs must be predicate concepts")
                return False
        else:
            if verbose:
                print("❌ ForallRule requires either one or two input concepts")
            return False

        # Rest of the existing can_apply logic...
        if len(inputs) == 1:
            # Case 2: Single predicate
            concept = inputs[0]

            # Concept must be a predicate with arity n ≥ 1
            n = concept.examples.example_structure.input_arity
            if n < 1:
                if verbose:
                    print("❌ Concept must have arity at least 1.")
                return False

            # Need at least one index to quantify
            if not indices:
                if verbose:
                    print("❌ Must specify at least one index to quantify.")
                return False

            # Not all indices can be quantified
            if len(indices) >= n:
                if verbose:
                    print("❌ Cannot quantify over all arguments.")
                return False

            # Check each index is valid
            for idx in indices:
                if idx < 0 or idx >= n:
                    if verbose:
                        print(f"❌ Index {idx} is out of range for concept with arity {n}.")
                    return False

            # If domains provided, length must match number of indices
            if domains is not None and len(domains) != len(indices):
                if verbose:
                    print("❌ Number of domains must equal number of indices.")
                return False

            return True

        elif len(inputs) == 2:
            # Case 1: Two predicates (original case)
            primary, secondary = inputs

            # Primary must be a predicate with arity n ≥ 2
            n = primary.examples.example_structure.input_arity
            if n < 2:
                if verbose:
                    print("❌ Primary concept must have arity at least 2.")
                return False

            # Secondary must be a predicate; let m be its arity
            m = secondary.examples.example_structure.input_arity
            if m < 1:
                if verbose:
                    print("❌ Secondary concept must have arity at least 1.")
                return False

            # Number of indices must equal m
            if len(indices) != m:
                if verbose:
                    print("❌ The number of indices must equal the arity of the secondary concept.")
                return False

            # Check that each index is valid for the primary concept
            for idx in indices:
                if idx < 0 or idx >= n:
                    if verbose:
                        print(f"❌ Index {idx} is out of range for primary concept with arity {n}.")
                    return False

            # If domains provided, length must match number of indices
            if domains is not None and len(domains) != m:
                if verbose:
                    print("❌ Number of domains must equal the number of indices.")
                return False

            return True

        else:
            if verbose:
                print("❌ ForallRule requires either one or two input concepts.")
            return False

    def apply(
        self,
        *inputs: Entity,
        indices: List[int],
        domains: Optional[List[Entity]] = None,
    ) -> Entity:
        """
        Apply the forall rule to create a new concept.

        Case 1 (two predicates):
          R(unquantified args) := ∀ xᵢ₁ ∈ D₁, ..., xᵢₘ ∈ Dₘ, P(x₁,...,xₙ) ⇒ Q(xᵢ₁,...,xᵢₘ)

        Case 2 (single predicate):
          R(unquantified args) := ∀ xᵢ₁ ∈ D₁, ..., xᵢₘ ∈ Dₘ, P(x₁,...,xₙ)
        """
        if not self.can_apply(*inputs, indices=indices, domains=domains):
            raise ValueError("Cannot apply ForallRule to these inputs")

        if len(inputs) == 1:
            # Case 2: Single predicate
            return self._apply_single_predicate(inputs[0], indices, domains)
        else:
            # Case 1: Two predicates
            return self._apply_two_predicates(inputs[0], inputs[1], indices, domains)

    def _apply_single_predicate(
        self,
        concept: Entity,
        indices: List[int],
        domains: Optional[List[Entity]] = None,
    ) -> Entity:
        """Apply the forall rule to a single predicate."""
        concept_arity = concept.examples.example_structure.input_arity

        # Determine which indices to keep (not quantified)
        kept_indices = [i for i in range(concept_arity) if i not in indices]

        # Infer domains if not provided
        if domains is None:
            domains = self._infer_domains(concept, indices)

        # Create a new concept with reduced arity
        concept_types = concept.examples.example_structure.component_types
        new_types = tuple(concept_types[i] for i in kept_indices)

        # Get verification capabilities from the rule
        can_add_examples, can_add_nonexamples = self.determine_verification_capabilities(concept)

        new_concept = Concept(
            name=f"forall_({concept.name}_indices_{indices})",
            description=f"Universal quantification over {concept.name}",
            symbolic_definition=lambda *args: self._build_single_forall_expr(
                concept, args, indices, kept_indices, domains
            ),
            computational_implementation=self._build_computational_impl(
                concept,
                indices=indices,
                kept_indices=kept_indices,
                domains=domains,
            ),
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=new_types,
                input_arity=len(kept_indices),
            ),
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples,
        )

        # Store metadata for use in transform_examples
        new_concept._indices = indices
        new_concept._kept_indices = kept_indices
        new_concept._is_implication = False

        # Transform examples
        self._transform_examples(new_concept, concept, None)

        return new_concept

    def _apply_two_predicates(
        self,
        primary: Entity,
        secondary: Entity,
        indices: List[int],
        domains: Optional[List[Entity]] = None,
    ) -> Entity:
        """Apply the forall rule to two predicates (P => Q)."""
        primary_arity = primary.examples.example_structure.input_arity

        # Determine which indices to keep (not quantified)
        kept_indices = [i for i in range(primary_arity) if i not in indices]

        # Infer domains if not provided
        if domains is None:
            domains = self._infer_domains(primary, indices)

        # Create a new concept with reduced arity
        primary_types = primary.examples.example_structure.component_types
        new_types = tuple(primary_types[i] for i in kept_indices)

        # Get verification capabilities from the rule
        can_add_examples, can_add_nonexamples = self.determine_verification_capabilities(primary, secondary)

        new_concept = Concept(
            name=f"forall_({primary.name}_with_{secondary.name}_indices_{indices})",
            description=f"Universal quantification over {primary.name} implying {secondary.name}",
            symbolic_definition=lambda *args: self._build_impl_forall_expr(
                primary, secondary, args, indices, kept_indices, domains
            ),
            computational_implementation=self._build_computational_impl(
                primary,
                secondary,
                indices=indices,
                kept_indices=kept_indices,
                domains=domains,
            ),
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=new_types,
                input_arity=len(kept_indices),
            ),
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples,
        )

        # Store metadata for use in transform_examples
        new_concept._indices = indices
        new_concept._kept_indices = kept_indices
        new_concept._is_implication = True

        # Transform examples
        self._transform_examples(new_concept, primary, secondary)

        return new_concept

    def _infer_domains(self, concept: Concept, indices: List[int]) -> List[Entity]:
        """Infer domains for the given indices based on the concept's types."""
        component_types = concept.examples.example_structure.component_types

        domains = []
        for idx in indices:
            example_type = component_types[idx]
            if example_type == ExampleType.NUMERIC:
                domains.append(NatDomain())
            elif example_type == ExampleType.GROUPELEMENT:
                domains.append(GroupElementDomain())
            elif example_type == ExampleType.GROUP:
                domains.append(GroupDomain())
            elif example_type == ExampleType.SET:
                domains.append(SetDomain())
            else:
                # Default to NatDomain if type is unknown
                domains.append(NatDomain())

        return domains

    def _build_single_forall_expr(
        self,
        concept: Concept,
        args: Tuple[Any, ...],
        indices: List[int],
        kept_indices: List[int],
        domains: List[Entity],
    ) -> Expression:
        """Build symbolic expression with universal quantifiers for a single predicate."""
        # Map the unquantified (kept) arguments to their positions
        arg_map = {}
        for i, kept_idx in enumerate(kept_indices):
            arg_map[kept_idx] = args[i]

        # Build the predicate arguments
        concept_args = []
        for i in range(concept.examples.example_structure.input_arity):
            if i in indices:
                # Use Var for quantified indices
                concept_args.append(Var(f"x{i}"))
            else:
                # Use the actual argument for unquantified indices
                concept_args.append(arg_map[i])

        # Create the inner expression: P(...)
        expr = ConceptApplication(concept, *concept_args)

        # Wrap with universal quantifiers (starting from the innermost)
        for i, idx in enumerate(reversed(indices)):
            domain_idx = len(indices) - i - 1  # Adjust for reversed order
            expr = Forall(f"x{idx}", domains[domain_idx], expr)

        return expr

    def _build_impl_forall_expr(
        self,
        primary: Concept,
        secondary: Concept,
        args: Tuple[Any, ...],
        indices: List[int],
        kept_indices: List[int],
        domains: List[Entity],
    ) -> Expression:
        """Build symbolic expression with universal quantifiers and implication."""
        # Map the unquantified (kept) arguments to their positions
        arg_map = {}
        for i, kept_idx in enumerate(kept_indices):
            arg_map[kept_idx] = args[i]

        # Build the primary predicate arguments
        primary_args = []
        for i in range(primary.examples.example_structure.input_arity):
            if i in indices:
                # Use Var for quantified indices
                primary_args.append(Var(f"x{i}"))
            else:
                # Use the actual argument for unquantified indices
                primary_args.append(arg_map[i])

        # Build the secondary predicate arguments (all quantified)
        secondary_args = [Var(f"x{idx}") for idx in indices]

        # Create the implication: P(...) ⇒ Q(...)
        antecedent = ConceptApplication(primary, *primary_args)
        consequent = ConceptApplication(secondary, *secondary_args)
        implication = Implies(antecedent, consequent)

        # Wrap with universal quantifiers (starting from the innermost)
        expr = implication
        for i, idx in enumerate(reversed(indices)):
            domain_idx = len(indices) - i - 1  # Adjust for reversed order
            expr = Forall(f"x{idx}", domains[domain_idx], expr)

        return expr

    def _transform_examples(
        self, new_concept: Entity, primary: Entity, secondary: Entity = None
    ):
        """
        Transform examples from the primary concept into examples for the forall concept.
        More robust example transformation with better error handling and logging.
        """
        indices = new_concept._indices
        kept_indices = new_concept._kept_indices
        is_implication = getattr(new_concept, "_is_implication", True)

        if self.verbose:
            print("\nTransforming examples:")
            print(f"Indices to quantify: {indices}")
            print(f"Indices to keep: {kept_indices}")
            print(f"Is implication: {is_implication}")

        for ex in primary.examples.get_examples():
            if not isinstance(ex.value, tuple):
                if self.verbose:
                    print(f"Skipping non-tuple example: {ex.value}")
                continue

            # Keep only unquantified indices
            new_value = tuple(ex.value[i] for i in kept_indices)

            try:
                # For implications, we need to check if the forall condition holds
                # by verifying all possible values for quantified variables
                if is_implication:
                    # Get domain sizes for quantified variables
                    domain_sizes = [10] * len(
                        indices
                    )  # Use reasonable finite domain for testing
                    result = self._check_forall_implication(
                        new_concept,
                        primary,
                        secondary,
                        new_value,
                        indices,
                        domain_sizes,
                    )
                else:
                    # For single predicate case, directly check if condition holds
                    result = self._check_forall_single(
                        new_concept, primary, new_value, indices
                    )

                if result:
                    if self.verbose:
                        print(f"Adding example: {new_value}")
                    new_concept.add_example(new_value)
                else:
                    if self.verbose:
                        print(f"Adding nonexample: {new_value}")
                    new_concept.add_nonexample(new_value)

            except Exception as e:
                if self.verbose:
                    print(f"Failed to transform example {new_value}: {str(e)}")

    def _check_forall_implication(
        self,
        new_concept: Entity,
        primary: Entity,
        secondary: Entity,
        args: Tuple[Any, ...],
        indices: List[int],
        domain_sizes: List[int],
    ) -> bool:
        """Helper method to check if forall implication holds for given arguments."""

        def check_values(idx: int, current_values: Dict[int, int]) -> bool:
            if idx == len(indices):
                # Base case: check implication with current values
                primary_args = list(args)
                for i, val in current_values.items():
                    primary_args[i] = val
                if not primary.compute(*primary_args):
                    return True  # Vacuously true if antecedent is false
                secondary_args = [current_values[i] for i in indices]
                return secondary.compute(*secondary_args)

            # Recursive case: try all values for current index
            for val in range(domain_sizes[idx]):
                current_values[indices[idx]] = val
                if not check_values(idx + 1, current_values):
                    return False
            return True

        return check_values(0, {})

    def _check_forall_single(
        self,
        new_concept: Entity,
        concept: Entity,
        args: Tuple[Any, ...],
        indices: List[int],
    ) -> bool:
        """Helper method to check if forall condition holds for single predicate case."""
        try:
            return new_concept.compute(*args)
        except Exception:
            # Fall back to checking a finite domain if computation fails
            domain_sizes = [10] * len(indices)

            def check_values(idx: int, current_values: Dict[int, int]) -> bool:
                if idx == len(indices):
                    # Base case: check predicate with current values
                    all_args = list(args)
                    for i, val in current_values.items():
                        all_args[i] = val
                    return concept.compute(*all_args)

                # Recursive case: try all values for current index
                for val in range(domain_sizes[idx]):
                    current_values[indices[idx]] = val
                    if not check_values(idx + 1, current_values):
                        return False
                return True

            return check_values(0, {})

    def _build_computational_impl(
        self,
        *inputs: Entity,
        indices: List[int],
        kept_indices: List[int],
        domains: Optional[List[Entity]] = None,
    ) -> callable:
        """
        Build computational implementation for the new concept.
        
        This implementation tries MAX_SEARCH_LIMIT randomly chosen
        combinations of variable values, where each variable ranges from 0 to 
        MAX_VALUE_PER_VAR (inclusive).
        
        Args:
            *inputs: The input concept(s)
            indices: Indices of arguments being quantified over
            kept_indices: Indices of arguments that remain unquantified
            domains: Optional domains for quantified variables
            
        Returns:
            A callable implementation for the new concept
        """
        num_vars = len(indices)
        
        # Single predicate case: ∀x∈D. P(...)
        if len(inputs) == 1:
            concept = inputs[0]
            
            def impl(*args):
                # Prepare arguments for compute call, with placeholders for quantified vars
                full_args = [None] * concept.examples.example_structure.input_arity
                
                # Populate unquantified (kept) arguments
                for i, kept_idx in enumerate(kept_indices):
                    full_args[kept_idx] = args[i]
                
                # Use random sampling directly
                for _ in range(MAX_SEARCH_LIMIT):
                    # Generate a random combination of values for quantified variables
                    values = tuple(random.randint(0, MAX_VALUE_PER_VAR) for _ in range(num_vars))
                    
                    # Assign values to quantified variables
                    for idx_pos, idx in enumerate(indices):
                        full_args[idx] = values[idx_pos]
                    
                    # Check if this combination satisfies the predicate
                    try:
                        if not concept.compute(*full_args):
                            # Found a counterexample
                            return False
                    except Exception:
                        # Skip combinations that cause errors
                        continue
                
                # No counterexample found among the sampled values
                return True
            
            return impl
        
        # Two predicate case: ∀x∈D. P(...) => Q(...)
        elif len(inputs) == 2:
            primary, secondary = inputs
            
            def impl(*args):
                # Prepare arguments for compute call, with placeholders for quantified vars
                primary_args = [None] * primary.examples.example_structure.input_arity
                
                # Populate unquantified (kept) arguments
                for i, kept_idx in enumerate(kept_indices):
                    primary_args[kept_idx] = args[i]
                
                # Use random sampling directly
                for _ in range(MAX_SEARCH_LIMIT):
                    # Generate a random combination of values for quantified variables
                    values = tuple(random.randint(0, MAX_VALUE_PER_VAR) for _ in range(num_vars))
                    
                    # Assign values to quantified variables
                    for idx_pos, idx in enumerate(indices):
                        primary_args[idx] = values[idx_pos]
                    
                    # Check if this combination provides a counterexample
                    try:
                        # For P => Q, a counterexample is where P is true but Q is false
                        if primary.compute(*primary_args):
                            # P is true, now check if Q is true
                            secondary_args = [primary_args[idx] for idx in indices]
                            if not secondary.compute(*secondary_args):
                                # Found a counterexample where P is true but Q is false
                                return False
                    except Exception:
                        # Skip combinations that cause errors
                        continue
                
                # No counterexample found among the sampled values
                return True
            
            return impl
        
        # This should not happen if the rule is applied correctly
        raise ValueError("Invalid number of inputs for ForallRule")


def test_forall_two_predicates():
    """Test the ForallRule with a number theory example."""
    print("\n=== Testing ForallRule ===")

    # Import the concepts we need from the demonstrations module
    from frame.knowledge_base.demonstrations import divides, is_even, greater_than, Nat
    from frame.knowledge_base.entities import And, ConceptApplication

    # 1. Create the is_proper_divisor concept
    print("\n--- Creating is_proper_divisor concept ---")
    is_proper_divisor = Concept(
        name="is_proper_divisor",
        description="Tests if d is a proper divisor of n (d divides n and d > 1)",
        symbolic_definition=lambda n, d: And(
            ConceptApplication(divides, d, n),
            ConceptApplication(greater_than, d, Nat(1)),
        ),
        computational_implementation=lambda n, d: d > 1 and n % d == 0,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
    )

    # Add examples for is_proper_divisor
    is_proper_divisor.add_example((6, 2))  # 2 divides 6 and is > 1 -> True
    is_proper_divisor.add_example((6, 3))  # 3 divides 6 and is > 1 -> True
    is_proper_divisor.add_example((8, 2))  # 2 divides 8 and is > 1 -> True
    is_proper_divisor.add_example((8, 4))  # 4 divides 8 and is > 1 -> True

    # Add nonexamples for is_proper_divisor
    is_proper_divisor.add_nonexample((6, 1))  # 1 divides 6 but is not > 1 -> False
    is_proper_divisor.add_nonexample((6, 4))  # 4 doesn't divide 6 -> False
    is_proper_divisor.add_nonexample((7, 2))  # 2 doesn't divide 7 -> False
    is_proper_divisor.add_nonexample((8, 3))  # 3 doesn't divide 8 -> False

    # Create a ForallRule instance
    forall_rule = ForallRule()

    # Check if the rule can be applied
    print("\n--- Checking if ForallRule can be applied ---")
    can_apply = forall_rule.can_apply(
        is_proper_divisor,
        is_even,
        indices=[1],  # The second argument (d) is the one being quantified over
    )
    print(f"Can apply ForallRule: {can_apply}")

    if can_apply:
        # Apply the ForallRule to create forall_even_is_proper_divisor
        print("\n--- Applying ForallRule to create forall_even_is_proper_divisor ---")
        forall_even_is_proper_divisor = forall_rule.apply(
            is_proper_divisor,
            is_even,
            indices=[1],  # The second argument (d) is the one being quantified over
        )
        forall_even_is_proper_divisor.name = "forall_even_is_proper_divisor"

        # Test various numbers
        test_cases = [1, 2, 3, 4, 6, 8, 10, 12, 15, 16, 24, 32]
        print("\n--- Testing forall_even_is_proper_divisor ---")

        for n in test_cases:
            proper_divisors = [d for d in range(2, n + 1) if n % d == 0]
            even_divisors = [d for d in proper_divisors if d % 2 == 0]
            odd_divisors = [d for d in proper_divisors if d % 2 != 0]
            result = len(odd_divisors) == 0

            print(f"forall_even_is_proper_divisor({n}) = {result}")
            print(f"  Proper divisors of {n}: {proper_divisors}")
            if odd_divisors:
                print(f"  Odd divisors: {odd_divisors}")
            print(f"  All proper divisors are even: {len(odd_divisors) == 0}")

            # Add as example/nonexample
            if result:
                forall_even_is_proper_divisor.add_example((n,))
            else:
                forall_even_is_proper_divisor.add_nonexample((n,))

        # Summary of results
        print("\nExamples (all proper divisors are even):")
        for ex in forall_even_is_proper_divisor.examples.get_examples():
            print(f"  {ex.value}")

        print("\nNonexamples (some proper divisors are odd):")
        for nonex in forall_even_is_proper_divisor.examples.get_nonexamples():
            print(f"  {nonex.value}")

        return forall_even_is_proper_divisor
    else:
        print("Cannot apply ForallRule!")
        return None


def test_forall_single_predicate():
    """Test the ForallRule with a single predicate for number theory."""
    print("\n=== Testing ForallRule with Single Predicate (Number Theory) ===")

    # Import necessary concepts
    from frame.knowledge_base.demonstrations import divides
    from frame.knowledge_base.entities import And, ConceptApplication, Equals, Nat

    # Create a divisor_mod_k_equals_r concept
    # This tests if d divides n and d % k == r
    print("\n--- Creating divisor_mod_k_equals_r concept ---")
    divisor_mod_k_equals_r = Concept(
        name="divisor_mod_k_equals_r",
        description="Tests if d divides n and d % k == r",
        symbolic_definition=lambda n, d, k, r: And(
            ConceptApplication(divides, d, n),
            Equals(ConceptApplication(lambda x, y: x % y, d, k), r),
        ),
        computational_implementation=lambda n, d, k, r: (
            d != 0 and n % d == 0 and d % k == r
        ),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(
                ExampleType.NUMERIC,
                ExampleType.NUMERIC,
                ExampleType.NUMERIC,
                ExampleType.NUMERIC,
            ),
            input_arity=4,
        ),
    )

    # Add examples for divisor_mod_k_equals_r
    # 6 is divisible by 1, 2, 3, 6
    # 1 % 3 = 1, 2 % 3 = 2, 3 % 3 = 0, 6 % 3 = 0
    divisor_mod_k_equals_r.add_example((6, 1, 3, 1))  # 1 divides 6 and 1 % 3 = 1
    divisor_mod_k_equals_r.add_example((6, 2, 3, 2))  # 2 divides 6 and 2 % 3 = 2
    divisor_mod_k_equals_r.add_example((6, 3, 3, 0))  # 3 divides 6 and 3 % 3 = 0
    divisor_mod_k_equals_r.add_example((6, 6, 3, 0))  # 6 divides 6 and 6 % 3 = 0

    # Add nonexamples
    divisor_mod_k_equals_r.add_nonexample((6, 1, 3, 0))  # 1 divides 6 but 1 % 3 != 0
    divisor_mod_k_equals_r.add_nonexample((6, 4, 3, 1))  # 4 doesn't divide 6
    divisor_mod_k_equals_r.add_nonexample((6, 2, 3, 0))  # 2 divides 6 but 2 % 3 != 0

    # Create a ForallRule instance
    forall_rule = ForallRule()

    # Check if the rule can be applied
    print("\n--- Checking if ForallRule can be applied for single predicate ---")
    can_apply = forall_rule.can_apply(
        divisor_mod_k_equals_r,
        indices=[1],  # Quantify over the divisor d
    )
    print(f"Can apply ForallRule to single predicate: {can_apply}")

    if can_apply:
        # Apply the ForallRule to create forall_divisor_mod_k_equals_r
        print("\n--- Applying ForallRule to create forall_divisor_mod_k_equals_r ---")
        forall_divisor_mod_k_equals_r = forall_rule.apply(
            divisor_mod_k_equals_r,
            indices=[1],  # Quantify over the divisor d
        )
        forall_divisor_mod_k_equals_r.name = "forall_divisor_mod_k_equals_r"

        # Test various numbers
        test_cases = [
            (12, 3, 0),  # Are all divisors of 12 divisible by 3?
            (12, 2, 0),  # Are all divisors of 12 divisible by 2?
            (
                15,
                2,
                1,
            ),  # Are all divisors of 15 congruent to 1 mod 2? (Are they all odd?)
            (
                10,
                2,
                0,
            ),  # Are all divisors of 10 congruent to 0 mod 2? (Are they all even?)
            (9, 3, 0),  # Are all divisors of 9 divisible by 3?
            (8, 2, 0),  # Are all divisors of 8 divisible by 2?
        ]

        print("\n--- Testing forall_divisor_mod_k_equals_r ---")

        for n, k, r in test_cases:
            # result = forall_divisor_mod_k_equals_r.compute(n, k, r)

            # Display the divisors and their congruence
            divisors = [d for d in range(1, n + 1) if n % d == 0]
            congruences = [d % k for d in divisors]
            all_match = all(c == r for c in congruences)
            result = all_match

            print(f"forall_divisor_mod_k_equals_r({n}, {k}, {r}) = {result}")
            print(f"  Divisors of {n}: {divisors}")
            print(f"  Congruences modulo {k}: {congruences}")
            print(f"  All divisors ≡ {r} (mod {k}): {all_match}")

            # Add as example/nonexample
            if result:
                forall_divisor_mod_k_equals_r.add_example((n, k, r))
            else:
                forall_divisor_mod_k_equals_r.add_nonexample((n, k, r))

        # Summary of results
        print("\nExamples (all divisors satisfy the modular congruence):")
        for ex in forall_divisor_mod_k_equals_r.examples.get_examples():
            print(f"  {ex.value}")

        print("\nNonexamples (at least one divisor doesn't satisfy the congruence):")
        for nonex in forall_divisor_mod_k_equals_r.examples.get_nonexamples():
            print(f"  {nonex.value}")

        return forall_divisor_mod_k_equals_r
    else:
        print("Cannot apply ForallRule for single predicate!")
        return None


def test_forall_single_predicate_group():
    """Test the ForallRule with a single predicate for defining abelian groups."""
    print("\n=== Testing ForallRule with Single Predicate ===")

    # Create a commutes concept
    print("\n--- Creating commutes concept ---")
    commutes = Concept(
        name="commutes",
        description="Tests if two elements commute under group operation",
        symbolic_definition=lambda G, a, b: Equals(
            Apply(G.op, a, b), Apply(G.op, b, a)
        ),
        computational_implementation=lambda G, a, b: G.op(a, b) == G.op(b, a),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(
                ExampleType.GROUP,
                ExampleType.GROUPELEMENT,
                ExampleType.GROUPELEMENT,
            ),
            input_arity=3,
        ),
    )

    # Create some simple example groups
    from frame.knowledge_base.demonstrations import Z2, Z3, S3

    # Add examples for commutes
    # Z2 is abelian, all elements commute
    commutes.add_example((Z2(), 0, 0))
    commutes.add_example((Z2(), 0, 1))
    commutes.add_example((Z2(), 1, 0))
    commutes.add_example((Z2(), 1, 1))

    # Z3 is abelian, all elements commute
    commutes.add_example((Z3(), 0, 1))
    commutes.add_example((Z3(), 1, 2))

    # S3 is non-abelian, not all elements commute
    s3 = S3()
    id_perm = (0, 1, 2)
    perm12 = (1, 0, 2)
    perm23 = (0, 2, 1)
    commutes.add_example((s3, id_perm, perm12))  # Identity commutes with everything
    commutes.add_example((s3, perm12, perm12))  # Element commutes with itself
    commutes.add_nonexample((s3, perm12, perm23))  # These don't commute

    # Create a ForallRule instance
    forall_rule = ForallRule()

    # Check if the rule can be applied
    print("\n--- Checking if ForallRule can be applied for single predicate ---")
    can_apply = forall_rule.can_apply(
        commutes,
        indices=[1, 2],  # Quantify over the group elements a and b
    )
    print(f"Can apply ForallRule to single predicate: {can_apply}")

    if can_apply:
        # Apply the ForallRule to create is_abelian
        print("\n--- Applying ForallRule to create is_abelian ---")
        is_abelian = forall_rule.apply(
            commutes,
            indices=[1, 2],  # Quantify over the group elements a and b
        )
        is_abelian.name = "is_abelian"

        # Test various groups
        print("\n--- Testing is_abelian ---")

        # Add as example/nonexample
        is_abelian.add_example((Z2(),))
        is_abelian.add_example((Z3(),))
        is_abelian.add_nonexample((s3,))

        return is_abelian
    else:
        print("Cannot apply ForallRule for single predicate!")
        return None


def test_forall():
    print("\n---Test Forall Single Predicate---")
    test_forall_single_predicate()
    print("\n---Test Forall Two Predicates---")
    test_forall_two_predicates()


if __name__ == "__main__":
    test_forall()
