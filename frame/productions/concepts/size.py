"""
This module implements the Size production rule for sets and predicates.
"""

from typing import Optional, Any, Tuple, List, Set
import itertools
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression,
    Exists,
    PropVar,
    ConceptApplication,
    Nat,
    GroupDomain,
    NatDomain,
    SetDomain,
    GroupElementDomain,
    And,
    Entity,
    Concept,
    Example,
    ExampleType,
    ExampleStructure,
    ConceptType,
    Set,
    SetCardinality,
    Lambda,
)

# --- Helper Classes for Multiple Quantified Variables ---


class TupleLambda(PropVar):
    """
    Represents a lambda abstraction binding a tuple of variables.
    For example, in Lean: (λ (x, y) => body)
    """

    def __init__(self, var_names: Tuple[str, ...], body: "Entity"):
        self.var_names = var_names
        self.body = body

    def to_lean4(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        vars_str = ", ".join(self.var_names)
        return f"(λ ({vars_str}) => {self.body.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return f"tuple_lambda({self.var_names}, {self.body.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        # Simplistic translation; adjust as needed
        return f"(lambda (tuple {self.body.to_z3(optimize, ctx)}) )"


class TupleDomain(SetDomain):
    """
    Represents a product domain for a tuple of quantified variables.
    For example, in Lean: D1 × D2 × ...
    """

    def __init__(self, domains: Tuple["Entity", ...]):
        self.domains = domains

    def to_lean4(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return " × ".join(d.to_lean4(optimize, ctx) for d in self.domains)

    def to_prolog(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return f"tuple_domain({', '.join(d.to_prolog(optimize, ctx) for d in self.domains)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return f"(tuple {' '.join(d.to_z3(optimize, ctx) for d in self.domains)})"


def insert_quantified_placeholders(
    args: Tuple[str, ...],
    indices_to_quantify: List[int],
    input_arity: int,
    bound_vars: List[str],
) -> Tuple[str, ...]:
    """
    Given:
      - args: translations for the free arguments (length = input_arity - len(indices_to_quantify))
      - indices_to_quantify: list of indices where a bound variable should be inserted
      - bound_vars: the list of bound variable names (one for each index in indices_to_quantify)
    Returns a tuple of length input_arity with free arguments and bound variable placeholders inserted.
    """
    full = []
    free_index = 0
    bound_index = 0
    for i in range(input_arity):
        if i in indices_to_quantify:
            full.append(bound_vars[bound_index])
            bound_index += 1
        else:
            full.append(args[free_index])
            free_index += 1
    return tuple(full)


# --- SizeRule Implementation ---


class SizeRule(ProductionRule):
    """
    Production rule that creates a new concept representing the cardinality (size)
    of either:

    1. A set concept – simply returning SetCardinality(ConceptApplication(concept, ...))

    2. A predicate concept – by quantifying over one or more arguments.
       For a predicate P(x₁, …, xₙ) and a chosen list of indices,
       the new concept returns:

         SetCardinality({ (xᵢ₁, …, xᵢₖ) : D | P(..., xᵢ₁, …, xᵢₖ, ...) })

       where the quantified variables (bound by a Lambda or TupleLambda)
       replace the arguments at the specified indices.
    """

    def __init__(self):
        super().__init__(
            name="size",
            description="Creates a concept returning the size (cardinality) of a set or a predicate-defined set by quantifying over specified arguments",
            type="Concept",
        )

    def can_apply(
        self, *inputs: Entity, indices_to_quantify: Optional[List[int]] = None
    ) -> bool:
        # Expect exactly one input concept.
        if len(inputs) != 1 or not isinstance(inputs[0], Concept):
            print("❌ Failed: Must have exactly one input of type Concept")
            return False

        concept = inputs[0]
        comp_types = concept.examples.example_structure.component_types
        input_arity = concept.examples.example_structure.input_arity

        # If the concept's output is a set, then indices_to_quantify should not be provided.
        if comp_types[-1] == ExampleType.SET:
            if indices_to_quantify is not None and len(indices_to_quantify) > 0:
                print(
                    "❌ Failed: For set concepts, do not specify indices to quantify over"
                )
                return False
            return True

        # Otherwise, for predicate concepts, indices_to_quantify must be provided and non-empty.
        if concept.examples.example_structure.concept_type != ConceptType.PREDICATE:
            print(
                "❌ Failed: Concept must be either a set (output type SET) or a predicate"
            )
            return False

        if indices_to_quantify is None or len(indices_to_quantify) == 0:
            print(
                "❌ Failed: Must specify at least one index to quantify over for predicate concepts"
            )
            return False

        for idx in indices_to_quantify:
            if not (0 <= idx < input_arity):
                print(f"❌ Failed: Index {idx} to quantify is out of range")
                return False
        return True

    def apply(
        self, *inputs: Entity, indices_to_quantify: Optional[List[int]] = None
    ) -> Entity:
        if not self.can_apply(*inputs, indices_to_quantify=indices_to_quantify):
            raise ValueError("Cannot apply SizeRule to these inputs")

        concept = inputs[0]
        comp_types = concept.examples.example_structure.component_types
        input_arity = concept.examples.example_structure.input_arity

        # --- Case 1: Set concept (output type is SET) ---
        if comp_types[-1] == ExampleType.SET:

            def size_compute(*args):
                s = concept.compute(*args)
                try:
                    return len(s)
                except Exception:
                    return None

            new_concept = Concept(
                name=f"size_of_{concept.name}",
                description=f"Cardinality of the set returned by {concept.name}",
                symbolic_definition=lambda *args: ConceptApplication(
                    SetCardinality, ConceptApplication(concept, *args)
                ),
                computational_implementation=size_compute,
                example_structure=ExampleStructure(
                    concept_type=ConceptType.FUNCTION,
                    component_types=comp_types[:-1] + (ExampleType.NUMERIC,),
                    input_arity=input_arity,
                ),
                lean4_translation=lambda *args: f"(Finset.card {concept.to_lean4(*args)})",
                prolog_translation=lambda *args: f"length({concept.to_prolog(*args)}, Result)",
                z3_translation=lambda *args: f"(card {concept.to_z3(*args)})",
            )

            self._transform_examples_set(new_concept, concept)
            return new_concept

        # --- Case 2: Predicate concept ---
        # Free arguments are those indices not in indices_to_quantify.
        free_indices = [i for i in range(input_arity) if i not in indices_to_quantify]

        # Generate bound variable names for each quantified index.
        bound_vars = [f"x{i}" for i in range(len(indices_to_quantify))]

        # Determine default domain for each quantified variable based on its type.
        domains = []
        for i in indices_to_quantify:
            if comp_types[i] == ExampleType.NUMERIC:
                domains.append(NatDomain())
            elif comp_types[i] == ExampleType.SET:
                domains.append(SetDomain())
            elif comp_types[i] == ExampleType.GROUP:
                domains.append(GroupDomain())
            elif comp_types[i] == ExampleType.GROUPELEMENT:
                domains.append(GroupElementDomain())
            else:
                domains.append(NatDomain())

        # Overall domain for the quantified variables.
        if len(domains) == 1:
            default_domain = domains[0]
        else:
            default_domain = TupleDomain(tuple(domains))

        def size_compute_predicate(*args):
            # args corresponds to free arguments.
            count = 0
            bound = 101  # default bound for each quantified variable
            import itertools

            ranges = [range(1, bound) for _ in bound_vars]
            for quant_vals in itertools.product(*ranges):
                full_args = []
                free_index = 0
                bound_index = 0
                for i in range(input_arity):
                    if i in indices_to_quantify:
                        full_args.append(quant_vals[bound_index])
                        bound_index += 1
                    else:
                        full_args.append(args[free_index])
                        free_index += 1
                try:
                    if concept.compute(*full_args):
                        count += 1
                except Exception:
                    pass
            return count

        def symbolic_def(*args):
            # args corresponds to free argument translations.
            free_args = list(args)
            full_args = []
            free_index = 0
            for i in range(input_arity):
                if i in indices_to_quantify:
                    # Insert the corresponding bound variable.
                    full_args.append(bound_vars[indices_to_quantify.index(i)])
                else:
                    full_args.append(free_args[free_index])
                    free_index += 1
            pred_expr = ConceptApplication(concept, *full_args)
            # Build lambda over the quantified variables.
            if len(bound_vars) == 1:
                lam = Lambda(bound_vars[0], pred_expr)
            else:
                lam = TupleLambda(tuple(bound_vars), pred_expr)
            set_expr = Set(domain=default_domain, predicate=lam)
            return ConceptApplication(SetCardinality, set_expr)

        # New component types: free argument types plus NUMERIC output.
        new_comp_types = [comp_types[i] for i in free_indices] + [ExampleType.NUMERIC]

        new_concept = Concept(
            name=f"size_of_{concept.name}_quantified_over_{'_'.join(str(i) for i in indices_to_quantify)}",
            description=(
                f"Cardinality of the set of values for arguments {indices_to_quantify} satisfying {concept.name}"
            ),
            symbolic_definition=symbolic_def,
            computational_implementation=size_compute_predicate,
            example_structure=ExampleStructure(
                concept_type=ConceptType.FUNCTION,
                component_types=tuple(new_comp_types),
                input_arity=len(free_indices),
            ),
            lean4_translation=lambda *args: (
                f"(Finset.card {{"
                f"{', '.join(bound_vars) if len(bound_vars) > 1 else bound_vars[0]}"
                f" : {default_domain.to_lean4()} | "
                f"{concept.to_lean4(*insert_quantified_placeholders(args, indices_to_quantify, input_arity, bound_vars))} }})"
            ),
            prolog_translation=lambda *args: (
                f"length({concept.to_prolog(*insert_quantified_placeholders(args, indices_to_quantify, input_arity, bound_vars))}, Result)"
            ),
            z3_translation=lambda *args: (
                f"(card {concept.to_z3(*insert_quantified_placeholders(args, indices_to_quantify, input_arity, bound_vars))})"
            ),
        )

        self._transform_examples_predicate(new_concept, concept, indices_to_quantify)
        return new_concept

    def _transform_examples_set(self, new_concept: Entity, concept: Entity):
        for ex in concept.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
            args = ex.value[:-1]
            set_val = ex.value[-1]
            try:
                size_val = len(set_val)
            except Exception:
                continue
            new_val = args + (size_val,)
            try:
                new_concept.add_example(new_val)
            except Exception:
                continue

        for ex in concept.examples.get_nonexamples():
            if not isinstance(ex.value, tuple):
                continue
            args = ex.value[:-1]
            set_val = ex.value[-1]
            try:
                size_val = len(set_val)
            except Exception:
                continue
            new_val = args + (size_val,)
            try:
                new_concept.add_nonexample(new_val)
            except Exception:
                continue

    def _transform_examples_predicate(
        self, new_concept: Entity, concept: Entity, indices_to_quantify: List[int]
    ):
        groups = {}
        input_arity = concept.examples.example_structure.input_arity
        for ex in concept.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
            key = tuple(
                ex.value[i] for i in range(input_arity) if i not in indices_to_quantify
            )
            quantified_vals = tuple(ex.value[i] for i in indices_to_quantify)
            groups.setdefault(key, set()).add(quantified_vals)

        for key, values in groups.items():
            new_val = key + (len(values),)
            try:
                new_concept.add_example(new_val)
            except Exception:
                continue

        groups_non = {}
        for ex in concept.examples.get_nonexamples():
            if not isinstance(ex.value, tuple):
                continue
            key = tuple(
                ex.value[i] for i in range(input_arity) if i not in indices_to_quantify
            )
            quantified_vals = tuple(ex.value[i] for i in indices_to_quantify)
            groups_non.setdefault(key, set()).add(quantified_vals)

        for key, values in groups_non.items():
            new_val = key + (len(values),)
            try:
                new_concept.add_nonexample(new_val)
            except Exception:
                continue


def test_tau():
    """
    Test the tau function (number of divisors) using the SizeRule.

    The divides concept is a predicate taking two arguments:
      divides(d, n) is true if d divides n.

    We apply SizeRule with indices_to_quantify=[0] to obtain a new concept tau(n)
    which counts the number of d such that divides(d, n) holds.
    """
    from frame.knowledge_base.demonstrations import (
        divides,
    )  # Assuming divides is defined there

    # Apply the SizeRule to the divides concept over the first argument (divisor).
    size_rule = SizeRule()
    tau = size_rule.apply(divides, indices_to_quantify=[0])
    tau.name = "tau"

    print("\n=== Testing tau (number-of-divisors) Function ===")
    # Some test cases: For example, 6 has divisors 1, 2, 3, 6 (so tau(6)=4)
    test_numbers = [1, 2, 3, 4, 6, 10, 12, 16, 18, 28]
    expected_outputs = [1, 2, 2, 3, 4, 4, 6, 5, 6, 6]
    for n, o in zip(test_numbers, expected_outputs):
        result = tau.compute(n)
        print(f"tau({n}) = {result}")
        assert result == o, f"Expected {o} but got {result}"  
    print("=== Test cases passed ===")
      


if __name__ == "__main__":
    test_tau()
