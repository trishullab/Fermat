from typing import Optional, Any, Tuple, List
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression,
    PropVar,
    ConceptApplication,
    Forall,
    Entity,
    Concept,
    Example,
    ExampleType,
    ExampleStructure,
    ConceptType,
    Lambda,
    Context,
    Implies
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
    Production rule that creates a new concept by imposing a forall quantifier on a concept.

    It accepts as inputs
        - a predicate  P(x₁, …, xₙ)  of arity n ≥ 2, and indices i₁, …, iₘ and respective domains D₁, …, Dₘ,
        - a predicate Q(y₁, …, yₘ) of arity m,
    let the remaining indices be j₁, …, jₖ where k = n - m.
    then it returns a predicate R(xⱼ₁, …, xⱼₖ) given by
        R(xⱼ₁, …, xⱼₖ) :=  ∀ xᵢ₁ ∈ D₁, …, xᵢₘ ∈ Dₘ, P(x₁, …, xₙ) => Q(xᵢ₁, …, xᵢₘ)
    If no domain is specified then a default domain is inferred:
        - ExampleType.NUMERIC -> NatDomain()
        - ExampleType.GROUPELEMENT -> GroupElementDomain()
        - ExampleType.GROUP -> GroupDomain()
        - ExampleType.SET -> SetDomain()
    """

    def __init__(self):
        super().__init__(
            name="forall",
            description=(
                "Creates a new predicate by conjoining a given predicate P(x₁,…,xₙ) with a "
                "universal condition over selected arguments. That is, given indices i₁,…,iₘ (and domains D₁,…,Dₘ) "
                "and a predicate Q(y₁,…,yₘ), the new predicate R(x₁,…,xₙ) is defined as "
                "P(x₁,…,xₙ) ∧ ∀ xᵢ₁∈D₁ … ∀ xᵢₘ∈Dₘ, Q(xᵢ₁,…,xᵢₘ). If no domains are provided, they are inferred from the "
                "primary concept’s types."
            ),
            type="Concept",
        )

    def can_apply(
        self,
        *inputs: Entity,
        indices: List[int],
        domains: Optional[List[Entity]] = None,
    ) -> bool:
        # We require exactly two input concepts.
        if len(inputs) != 2:
            print(
                "❌ ForallRule requires exactly two input concepts (primary and secondary)."
            )
            return False
        primary, secondary = inputs
        # Primary must be a predicate with arity n ≥ 2.
        n = primary.examples.example_structure.input_arity
        if n < 2:
            print("❌ Primary concept must have arity at least 2.")
            return False
        # Secondary must be a predicate; let m be its arity.
        m = secondary.examples.example_structure.input_arity
        if m < 1:
            print("❌ Secondary concept must have arity at least 1.")
            return False
        # Number of indices must equal m.
        if len(indices) != m:
            print(
                "❌ The number of indices must equal the arity of the secondary concept."
            )
            return False
        # Check that each index is valid for the primary concept.
        for idx in indices:
            if idx < 0 or idx >= n:
                print(
                    f"❌ Index {idx} is out of range for primary concept with arity {n}."
                )
                return False
        # If domains are provided, their length must equal m.
        if domains is not None and len(domains) != m:
            print("❌ Number of domains must equal the number of indices.")
            return False
        return True

    def apply(
        self,
        *inputs: Entity,
        indices: List[int],
        domains: Optional[List[Entity]] = None,
    ) -> Entity:
        """
        Apply the forall rule to create a new concept.
        
        For predicates P(x₁,...,xₙ) and Q(y₁,...,yₘ), creates a new predicate
        R(xⱼ₁,...,xⱼₖ) = ∀ xᵢ₁ ∈ D₁, ..., ∀ xᵢₘ ∈ Dₘ, P(x₁,...,xₙ) ⇒ Q(xᵢ₁,...,xᵢₘ)
        where j₁,...,jₖ are the indices not in i₁,...,iₘ (the quantified indices).
        """
        if not self.can_apply(*inputs, indices=indices, domains=domains):
            raise ValueError("Cannot apply ForallRule to these inputs")
        
        primary, secondary = inputs
        primary_arity = primary.examples.example_structure.input_arity
        
        # Determine which indices to keep (not quantified)
        kept_indices = [i for i in range(primary_arity) if i not in indices]
        
        # Infer domains if not provided
        if domains is None:
            domains = self._infer_domains(primary, indices)
        
        # Create a new concept with reduced arity
        primary_types = primary.examples.example_structure.component_types
        new_types = tuple(primary_types[i] for i in kept_indices)
        
        new_concept = Concept(
            name=f"forall_{primary.name}_{secondary.name}",
            description=f"Universal quantification over {primary.name} implying {secondary.name}",
            symbolic_definition=lambda *args: self._build_forall_expr(
                primary, secondary, args, indices, kept_indices, domains
            ),
            computational_implementation=lambda *args: self._compute_forall(
                primary, secondary, args, indices, kept_indices
            ),
            example_structure=ExampleStructure(
                concept_type=ConceptType.PREDICATE,
                component_types=new_types,
                input_arity=len(kept_indices),
            ),
        )
        
        # Store metadata for use in transform_examples
        new_concept._indices = indices
        new_concept._kept_indices = kept_indices
        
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

    def _build_forall_expr(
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
                # Use PropVar for quantified indices
                primary_args.append(PropVar(f"x{i}"))
            else:
                # Use the actual argument for unquantified indices
                primary_args.append(arg_map[i])
        
        # Build the secondary predicate arguments (all quantified)
        secondary_args = [PropVar(f"x{idx}") for idx in indices]
        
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

    def _compute_forall(
        self,
        primary: Concept,
        secondary: Concept,
        args: Tuple[Any, ...],
        indices: List[int],
        kept_indices: List[int],
    ) -> bool:
        """
        Compute the result of the forall predicate.
        This is a simplified implementation that checks a reasonable number of values.
        
        In practice, a more sophisticated approach would be needed for infinite domains.
        """
        # Map args to their positions in the primary concept
        primary_args = [None] * primary.examples.example_structure.input_arity
        for i, kept_idx in enumerate(kept_indices):
            primary_args[kept_idx] = args[i]
        
        # For simplicity, check values in a reasonable range
        # In practice, this would need to be more sophisticated
        return self._check_forall_in_range(primary, secondary, primary_args, indices)

    def _check_forall_in_range(
        self,
        primary: Concept,
        secondary: Concept,
        primary_args: List[Any],
        indices: List[int],
        max_range: int = 100,
    ) -> bool:
        """
        Check the forall condition for values in a reasonable range.
        This is a simplified approach for demonstration purposes.
        """
        # For simplicity, check values 0 to max_range for each quantified variable
        # This is not a complete check for infinite domains but serves as an approximation
        
        # Generate combinations of values for quantified variables
        def check_values(idx_pos=0, current_args=None):
            if current_args is None:
                current_args = primary_args.copy()
            
            if idx_pos >= len(indices):
                # All indices have values, check the implication
                if primary.compute(*current_args):
                    # Primary is true, check if secondary is also true
                    secondary_args = [current_args[idx] for idx in indices]
                    return secondary.compute(*secondary_args)
                return True  # Primary is false, so implication is vacuously true
            
            # Try values for the current index
            current_idx = indices[idx_pos]
            for val in range(max_range):
                current_args[current_idx] = val
                if not check_values(idx_pos + 1, current_args):
                    return False  # Found a counterexample
            
            return True  # No counterexample found in the range
        
        return check_values()

    def _transform_examples(
        self, new_concept: Entity, primary: Entity, secondary: Entity
    ):
        """
        Transform examples from the primary concept into examples for the forall concept.
        For predicates P(x₁,...,xₙ), examples become tuples of unquantified inputs.
        
        Note: Converting examples for forall is complex because we need to verify the
        universal quantification. This is a simplified implementation.
        """
        indices = new_concept._indices
        kept_indices = new_concept._kept_indices
        
        for ex in primary.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
            
            # Keep only unquantified indices
            new_value = tuple(
                ex.value[i] for i in kept_indices
            )
            
            try:
                # Compute whether the forall condition holds
                if new_concept.compute(*new_value):
                    new_concept.add_example(new_value)
                else:
                    new_concept.add_nonexample(new_value)
            except Exception as e:
                print(f"Failed to transform example: {str(e)}")


def test_forall_rule():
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
            ConceptApplication(greater_than, d, Nat(1))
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
        is_proper_divisor, is_even, 
        indices=[1],  # The second argument (d) is the one being quantified over
    )
    print(f"Can apply ForallRule: {can_apply}")
    
    if can_apply:
        # Apply the ForallRule to create forall_even_is_proper_divisor
        print("\n--- Applying ForallRule to create forall_even_is_proper_divisor ---")
        forall_even_is_proper_divisor = forall_rule.apply(
            is_proper_divisor, is_even, 
            indices=[1],  # The second argument (d) is the one being quantified over
        )
        forall_even_is_proper_divisor.name = "forall_even_is_proper_divisor"
        
        # Test various numbers
        test_cases = [1, 2, 3, 4, 6, 8, 10, 12, 15, 16, 24, 32]
        print("\n--- Testing forall_even_is_proper_divisor ---")
        
        for n in test_cases:
            result = forall_even_is_proper_divisor.compute(n)
            proper_divisors = [d for d in range(2, n) if n % d == 0]
            even_divisors = [d for d in proper_divisors if d % 2 == 0]
            odd_divisors = [d for d in proper_divisors if d % 2 != 0]
            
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
        
        # Verify the symbolic definition
        print("\n--- Symbolic Definition ---")
        ctx = Context()
        symbolic = forall_even_is_proper_divisor.to_lean4(Nat(6), optimize=True, ctx=ctx)
        print(f"Lean4 translation: {symbolic}")
        
        return forall_even_is_proper_divisor
    else:
        print("Cannot apply ForallRule!")
        return None

if __name__ == "__main__":
    test_forall_rule()