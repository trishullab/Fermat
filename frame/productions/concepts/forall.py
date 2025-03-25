"""
Production rule that creates a new concept by imposing a forall quantifier.
"""

import itertools
from typing import Optional, Any, Tuple, List, Dict, Type, Union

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


class ForallRule(ProductionRule):
    """
    Production rule that creates a new concept by imposing a forall quantifier.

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

        new_concept = Concept(
            name=f"forall_({concept.name}_indices_{indices})",
            description=f"Universal quantification over {concept.name}",
            symbolic_definition=lambda *args: self._build_single_forall_expr(
                concept, args, indices, kept_indices, domains
            ),
            computational_implementation=None,
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=new_types,
                input_arity=len(kept_indices),
            ),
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

        new_concept = Concept(
            name=f"forall_({primary.name}_with_{secondary.name}_indices_{indices})",
            description=f"Universal quantification over {primary.name} implying {secondary.name}",
            symbolic_definition=lambda *args: self._build_impl_forall_expr(
                primary, secondary, args, indices, kept_indices, domains
            ),
            computational_implementation=None,
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=new_types,
                input_arity=len(kept_indices),
            ),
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
