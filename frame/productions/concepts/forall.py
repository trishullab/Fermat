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
    then it returns a new predicate R(x₁, …, xₙ) defined as:
        R(x₁, …, xₙ) = P(x₁, …, xₙ) ∧ ∀ xᵢ₁ ∈ D₁, …, xᵢₘ ∈ Dₘ, Q(xᵢ₁, …, xᵢₘ)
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
        if not self.can_apply(*inputs, indices=indices, domains=domains):
            raise ValueError("Cannot apply ForallRule to these inputs.")
        primary, secondary = inputs
        n = primary.examples.example_structure.input_arity
        m = secondary.examples.example_structure.input_arity

        # If no domains are provided, infer them based on the type of x_i in primary.
        if domains is None:
            inferred = []
            for idx in indices:
                t = primary.examples.example_structure.component_types[idx]
                if t == ExampleType.NUMERIC:
                    inferred.append(NatDomain())
                elif t == ExampleType.GROUPELEMENT:
                    inferred.append(GroupElementDomain())
                elif t == ExampleType.GROUP:
                    inferred.append(GroupDomain())
                elif t == ExampleType.SET:
                    inferred.append(SetDomain())
                else:
                    inferred.append(NatDomain())
            domains = inferred

        # Create bound variable names for the m quantified positions.
        bound_vars = [f"y{i}" for i in range(m)]
        # Build the universal condition: Q(x_i1, ..., x_im) is constructed by applying the secondary predicate to the bound variables.
        Q_expr = ConceptApplication(secondary, *bound_vars)
        # Wrap Q_expr with nested universal quantifiers.
        for i in reversed(range(m)):
            Q_expr = Forall(bound_vars[i], domains[i], Q_expr)

        # The new concept's symbolic definition: for x₁,…,xₙ, return P(x₁,…,xₙ) ∧ Q_expr.
        def symbolic_definition(*args):
            P_expr = ConceptApplication(primary, *args)
            # Here we simply combine the Lean4 translations.
            return f"({primary.to_lean4(*args)} ∧ {Q_expr.to_lean4()})"

        # New example structure retains the same free inputs as primary.
        new_ex_struct = ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=primary.examples.example_structure.component_types,
            input_arity=n,
        )
        new_concept = Concept(
            name=f"forall_{primary.name}_over_{secondary.name}",
            description=(
                f"Defined as {primary.name}(x₁,…,xₙ) ∧ ∀({', '.join(bound_vars)} ∈ "
                f"{', '.join([d.to_lean4() for d in domains])}), {secondary.name}({', '.join(bound_vars)})"
            ),
            symbolic_definition=symbolic_definition,
            computational_implementation=None,
            example_structure=new_ex_struct,
            lean4_translation=lambda *args: (
                f"({primary.to_lean4(*args)} ∧ (∀ {', '.join(f'{bound_vars[i]} : {domains[i].to_lean4()}' for i in range(m))}, "
                f"{secondary.to_lean4(*bound_vars)}))"
            ),
            prolog_translation=lambda *args: (
                f"({primary.to_prolog(*args)}, forall([{', '.join(bound_vars)}], {secondary.to_prolog(*bound_vars)}))"
            ),
            z3_translation=lambda *args: (
                f"(and {primary.to_z3(*args)} (forall ("
                f"{' '.join(f'({bound_vars[i]} {domains[i].to_z3()})' for i in range(m))}) {secondary.to_z3(*bound_vars)}))"
            ),
        )
        return new_concept
    
    # --- Example Transformation Methods ---
    def _transform_examples_forall(self, new_concept: Entity, primary: Entity, indices: List[int], secondary: Entity):
        """
        Transform examples from the primary concept for the new universally quantified concept.
        The new concept is defined on the free arguments (i.e. those not quantified).
        
        For each example (a tuple of length n) from the primary concept, we extract:
            - free: values at positions not in indices,
            - quant: values at positions in indices.
        
        We group examples by their free part. For each free assignment, we check whether
        for every distinct quantified assignment (observed in the primary examples) the secondary
        predicate Q holds (using its computational implementation).
        
        If yes, we add the free assignment as a positive example; otherwise, as a nonexample.
        """
        # Determine free indices (those not quantified)
        total = primary.examples.example_structure.input_arity
        free_indices = [i for i in range(total) if i not in indices]
        groups = {}
        for ex in primary.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
            free = tuple(ex.value[i] for i in free_indices)
            quant = tuple(ex.value[i] for i in indices)
            groups.setdefault(free, set()).add(quant)
        for free, quant_set in groups.items():
            universal_holds = True
            for quant in quant_set:
                # If the secondary concept has no computational implementation,
                # we cannot decide—so we skip transformation for that group.
                if secondary.computational_implementation is None:
                    universal_holds = None
                    break
                try:
                    if not secondary.compute(*quant):
                        universal_holds = False
                        break
                except Exception:
                    universal_holds = False
                    break
            if universal_holds is True:
                try:
                    new_concept.add_example(free)
                except Exception:
                    pass
            else:
                try:
                    new_concept.add_nonexample(free)
                except Exception:
                    pass

    def _transform_examples_forall_non(self, new_concept: Entity, primary: Entity, indices: List[int], secondary: Entity):
        """
        Similarly, transform nonexamples from the primary concept.
        For each free assignment observed among the nonexamples, if the universal condition
        fails (i.e. there is at least one quantified assignment for which Q does not hold),
        add that free assignment as a nonexample of the new concept.
        """
        total = primary.examples.example_structure.input_arity
        free_indices = [i for i in range(total) if i not in indices]
        groups_non = {}
        for ex in primary.examples.get_nonexamples():
            if not isinstance(ex.value, tuple):
                continue
            free = tuple(ex.value[i] for i in free_indices)
            quant = tuple(ex.value[i] for i in indices)
            groups_non.setdefault(free, set()).add(quant)
        for free, quant_set in groups_non.items():
            universal_holds = True
            for quant in quant_set:
                if secondary.computational_implementation is None:
                    universal_holds = None
                    break
                try:
                    if not secondary.compute(*quant):
                        universal_holds = False
                        break
                except Exception:
                    universal_holds = False
                    break
            if universal_holds is False:
                try:
                    new_concept.add_nonexample(free)
                except Exception:
                    pass




def test_all_divisors_gt1_even():
    """
    Test the concept "All divisors bigger than 1 are even."
    
    We assume the primary concept 'divides' is defined (a predicate with arity 2).
    We define a secondary predicate 'even_if_gt1' of arity 1 as:
         even_if_gt1(x) = (x <= 1) or (x % 2 == 0)
    We then apply ForallRule with indices=[0] to obtain a new concept that,
    for each dividend y, asserts that for every divisor x (with x > 1) of y,
    x is even.
    
    For example:
      - For y = 8, divisors are 1, 2, 4, 8 → all satisfy (1 passes, 2,4,8 are even) → positive example.
      - For y = 6, divisors are 1, 2, 3, 6 → 3 is odd → nonexample.
    """
    # Import the necessary objects. Adjust the paths if necessary.
    from frame.knowledge_base.demonstrations import divides  # primary concept, arity 2
    from frame.knowledge_base.entities import Concept, ExampleStructure, ExampleType, ConceptType

    # Define the secondary concept even_if_gt1.
    even_if_gt1 = Concept(
        name="even_if_gt1",
        description="Predicate that returns True if x<=1 or if x is even.",
        symbolic_definition=lambda x: f"(({x} <= 1) ∨ (even({x})))",
        computational_implementation=lambda x: (x <= 1) or (x % 2 == 0),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=1,
        ),
        lean4_translation=lambda x: f"(({x} ≤ 1) ∨ (even {x}))",
        prolog_translation=lambda x: f"(({x} =< 1) ; even({x}))",
        z3_translation=lambda x: f"(or (<= {x} 1) (even {x}))",
    )

    # For clarity, clear any existing examples in the primary concept (divides).
    divides.examples.examples = set()
    divides.examples.nonexamples = set()

    # Manually add examples for the primary concept divides.
    # We add examples for two different dividends.
    # For dividend 8:
    divides.add_example((1, 8))
    divides.add_example((2, 8))
    divides.add_example((4, 8))
    divides.add_example((8, 8))
    # For dividend 6:
    divides.add_example((1, 6))
    divides.add_example((2, 6))
    divides.add_example((3, 6))
    divides.add_example((6, 6))

    # Apply ForallRule with indices=[0] (quantifying over the divisor).
    forall_rule = ForallRule()
    # This should yield a new concept that is a predicate on the free argument (dividend y).
    all_divisors_gt1_even = forall_rule.apply(divides, even_if_gt1, indices=[0])
    all_divisors_gt1_even.name = "all_divisors_gt1_even"

    # Invoke the example transformation methods (if implemented) to update the new concept's examples.
    # Here we assume that ForallRule.apply internally calls _transform_examples_forall and _transform_examples_forall_non.
    # If not, you could call them explicitly:
    # forall_rule._transform_examples_forall(all_divisors_gt1_even, divides, [0], even_if_gt1)
    # forall_rule._transform_examples_forall_non(all_divisors_gt1_even, divides, [0], even_if_gt1)

    # Now print out the transformed examples and nonexamples.
    print("\n--- Transformed Examples for 'all_divisors_gt1_even' ---")
    for ex in all_divisors_gt1_even.examples.get_examples():
        print("Example:", ex.value)
    print("\n--- Transformed Nonexamples for 'all_divisors_gt1_even' ---")
    for ex in all_divisors_gt1_even.examples.get_nonexamples():
        print("Nonexample:", ex.value)

if __name__ == "__main__":
    test_all_divisors_gt1_even()
