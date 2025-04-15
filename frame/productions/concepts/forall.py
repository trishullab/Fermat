"""
Production rule that creates a new concept by imposing a forall quantifier.
"""

import itertools
from typing import Optional, Any, Tuple, List, Dict, Type, Union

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
MAX_VALUE_PER_VAR = 5  # Maximum value for each variable


class ForallRule(ProductionRule):
    """
    Production rule that creates a new concept by imposing a forall quantifier over arguments of one or two predicates.

    Case 1 (two predicates): Given P(x₁,...,xₙ), Q(y₁,...,yₘ), and indices i₁,...,iₘ:
      R(unquantified args) := ∀ xᵢ₁ ∈ D₁, ..., xᵢₘ ∈ Dₘ, P(x₁,...,xₙ) ⇒ Q(xᵢ₁,...,xᵢₘ)

    Case 2 (single predicate): Given P(x₁,...,xₙ) and indices i₁,...,iₘ:
      R(unquantified args) := ∀ xᵢ₁ ∈ D₁, ..., xᵢₘ ∈ Dₘ, P(x₁,...,xₙ)

    Domains D₁, ..., Dₘ are inferred from the types.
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
                "Domains D₁, ..., Dₘ are inferred from example structure."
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
            input_can_add_examples = input_concept.can_add_examples
            input_can_add_nonexamples = input_concept.can_add_nonexamples

            # For universal quantification:
            # - We inherently cannot add examples (even if input can)
            # - We can add non-examples only if the input concept can reliably verify non-examples
            can_add_examples = inherent_can_add_examples  # Always False
            can_add_nonexamples = (
                inherent_can_add_nonexamples and input_can_add_nonexamples
            )

            return can_add_examples, can_add_nonexamples

        # For two predicate case (∀x. P(x) => Q(x))
        elif len(inputs) == 2:
            primary_concept, secondary_concept = inputs
            primary_can_add_examples = primary_concept.can_add_examples
            primary_can_add_nonexamples = primary_concept.can_add_nonexamples
            secondary_can_add_examples = secondary_concept.can_add_examples
            secondary_can_add_nonexamples = secondary_concept.can_add_nonexamples

            # For a counterexample to ∀x. P(x) => Q(x), we need:
            # - An x where P(x) is true (requires primary concept to verify examples)
            # - And Q(x) is false (requires secondary concept to verify non-examples)
            can_add_examples = inherent_can_add_examples  # Always False
            can_add_nonexamples = (
                inherent_can_add_nonexamples
                and primary_can_add_examples
                and secondary_can_add_nonexamples
            )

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
            arity = concept.get_input_arity()

            # Generate all possible combinations of indices to quantify
            # We can quantify over any subset of indices except all of them
            valid_parameterizations = [
                {"indices": list(indices)}
                for size in range(1, arity)  # Can't quantify over all indices
                for indices in itertools.combinations(range(arity), size)
            ]

        # Case 2: Two predicates
        elif len(inputs) == 2:
            primary, secondary = inputs
            primary_arity = primary.get_input_arity()
            secondary_arity = secondary.get_input_arity()

            # For two predicates, number of indices must match secondary arity
            # and indices must be valid for primary concept
            valid_parameterizations = [
                {"indices": list(indices)}
                for indices in itertools.combinations(
                    range(primary_arity), secondary_arity
                )
            ]

        return valid_parameterizations

    def can_apply(
        self,
        *inputs: Entity,
        indices: List[int],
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

        # Validate input types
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
            n = concept.get_input_arity()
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
                        print(
                            f"❌ Index {idx} is out of range for concept with arity {n}."
                        )
                    return False
            return True

        elif len(inputs) == 2:
            # Case 1: Two predicates (original case)
            primary, secondary = inputs

            # Primary must be a predicate with arity n ≥ 2
            n = primary.get_input_arity()
            if n < 2:
                if verbose:
                    print("❌ Primary concept must have arity at least 2.")
                return False

            # Secondary must be a predicate; let m be its arity
            m = secondary.get_input_arity()
            if m < 1:
                if verbose:
                    print("❌ Secondary concept must have arity at least 1.")
                return False

            # Number of indices must equal m
            if len(indices) != m:
                if verbose:
                    print(
                        "❌ The number of indices must equal the arity of the secondary concept."
                    )
                return False

            # Check that each index is valid for the primary concept
            for idx in indices:
                if idx < 0 or idx >= n:
                    if verbose:
                        print(
                            f"❌ Index {idx} is out of range for primary concept with arity {n}."
                        )
                    return False

            return True

    def apply(
        self,
        *inputs: Entity,
        indices: List[int],
    ) -> Entity:
        """
        Apply the forall rule to create a new concept.

        Case 1 (two predicates):
          R(unquantified args) := ∀ xᵢ₁ ∈ D₁, ..., xᵢₘ ∈ Dₘ, P(x₁,...,xₙ) ⇒ Q(xᵢ₁,...,xᵢₘ)

        Case 2 (single predicate):
          R(unquantified args) := ∀ xᵢ₁ ∈ D₁, ..., xᵢₘ ∈ Dₘ, P(x₁,...,xₙ)
        """
        if not self.can_apply(*inputs, indices=indices):
            raise ValueError("Cannot apply ForallRule to these inputs")

        if len(inputs) == 1:
            # Case 2: Single predicate
            return self._apply_single_predicate(inputs[0], indices)
        else:
            # Case 1: Two predicates
            return self._apply_two_predicates(inputs[0], inputs[1], indices)

    def _apply_single_predicate(
        self,
        concept: Entity,
        indices: List[int],
    ) -> Entity:
        """Apply the forall rule to a single predicate."""
        concept_arity = concept.get_input_arity()

        # Determine which indices to keep (not quantified)
        kept_indices = [i for i in range(concept_arity) if i not in indices]

        # Infer domains
        domains = self._infer_domains(concept, indices)

        # Create a new concept with reduced arity
        concept_types = concept.get_component_types()
        new_types = tuple(concept_types[i] for i in kept_indices)

        # Get verification capabilities from the rule
        can_add_examples, can_add_nonexamples = (
            self.determine_verification_capabilities(concept)
        )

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
    ) -> Entity:
        """Apply the forall rule to two predicates (P => Q)."""
        primary_arity = primary.get_input_arity()

        # Determine which indices to keep (not quantified)
        kept_indices = [i for i in range(primary_arity) if i not in indices]

        # Infer domains if not provided
        domains = self._infer_domains(primary, indices)

        # Create a new concept with reduced arity
        primary_types = primary.get_component_types()
        new_types = tuple(primary_types[i] for i in kept_indices)

        # Get verification capabilities from the rule
        can_add_examples, can_add_nonexamples = (
            self.determine_verification_capabilities(primary, secondary)
        )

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
        component_types = concept.get_component_types()

        domains = []
        # map from component type to domain
        component_to_domain_map = {
            ExampleType.NUMERIC: NatDomain(),
            ExampleType.GROUPELEMENT: GroupElementDomain(),
            ExampleType.GROUP: GroupDomain(),
            ExampleType.SET: SetDomain(),
            ExampleType.FUNCTION: NotImplementedError(
                "Function domains not handled yet"
            ),
        }

        # Infer domains for each index
        for idx in indices:
            example_type = component_types[idx]
            domains.append(component_to_domain_map[example_type])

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
        for i in range(concept.get_input_arity()):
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
        for i in range(primary.get_input_arity()):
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
        """
        indices = new_concept._indices
        kept_indices = new_concept._kept_indices
        is_implication = getattr(new_concept, "_is_implication", True)

        if self.verbose:
            print("\nTransforming examples:")
            print(f"Indices to quantify: {indices}")
            print(f"Indices to keep: {kept_indices}")
            print(f"Is implication: {is_implication}")

        aggregate_examples = {}
        for ex in primary.examples.get_examples():
            assert isinstance(ex.value, tuple)

            # Keep only unquantified indices
            new_value = tuple(ex.value[i] for i in kept_indices)
            if new_value not in aggregate_examples:
                aggregate_examples[new_value] = []
            aggregate_examples[new_value].append(ex.value)

        for new_value, examples in aggregate_examples.items():
            try:
                # For implications, we need to check if the forall condition holds
                # by verifying all possible values for quantified variables
                if is_implication:
                    result = self._check_forall_implication(
                        primary,
                        secondary,
                        new_value,
                        examples,
                        indices,
                    )
                else:
                    # For single predicate case, directly check if condition holds
                    result = self._check_forall_single(
                        primary, new_value, examples, indices
                    )

                # by default forall can add nonexamples since it is a universal quantification
                if not result:
                    if self.verbose:
                        print(f"Adding nonexample: {new_value}")
                    new_concept.add_nonexample(new_value)

            except Exception as e:
                if self.verbose:
                    print(f"Failed to transform example {new_value}: {str(e)}")

    def _check_forall_implication(
        self,
        primary: Entity,
        secondary: Entity,
        new_value: Tuple[Any, ...],
        examples: List[Tuple[Any, ...]],
        indices: List[int],
    ) -> bool:
        """Helper method to check if forall implication holds for given arguments."""
        for example in examples:
            if primary.compute(*example):
                if not secondary.compute(*[example[i] for i in indices]):
                    return False
        return True

    def _check_forall_single(
        self,
        concept: Entity,
        new_value: Tuple[Any, ...],
        examples: List[Tuple[Any, ...]],
        indices: List[int],
    ) -> bool:
        """Helper method to check if forall condition holds for single predicate case."""
        for example in examples:
            if not concept.compute(*example):
                return False
        return True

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
                    values = tuple(
                        random.randint(0, MAX_VALUE_PER_VAR) for _ in range(num_vars)
                    )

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
                    values = tuple(
                        random.randint(0, MAX_VALUE_PER_VAR) for _ in range(num_vars)
                    )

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