"""
This module implements the Size production rule for sets and predicates.
"""

from typing import Any, Tuple, List, Set

from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Expression,
    Exists,
    PropVar,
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
    Set,
    SetCardinality,
    Lambda,
)

from typing import Optional, Tuple, Any
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import (
    Entity,
    Concept,
    SetCardinality,
    Set,
    Lambda,
    PropVar,
    NatDomain,
    SetDomain,
    GroupElementDomain,
    ExampleType,
    ExampleStructure,
    ConceptType,
)


# A helper function for translations; it inserts a placeholder for the quantified variable.
def insert_arg_placeholder(
    args: Tuple[str, ...], index: int, original_arity: int
) -> Tuple[str, ...]:
    # args is a tuple of translations for the free arguments (length original_arity - 1)
    # We insert "x" (the bound variable) at the specified index to reconstruct the full argument list.
    args = list(args)
    return tuple(args[:index] + ("x",) + args[index:])


class SizeRule(ProductionRule):
    """
    Production rule that creates a new concept representing the cardinality (size)
    of either:

    1. A set concept – simply returning SetCardinality(concept(...))

    2. A predicate concept – by quantifying over one argument.
       For a predicate P(x1,...,xn) and a chosen index i,
       the new concept returns:
         SetCardinality({ x : Domain | P(x1,..., x, ..., xn) })
       where x is inserted in the iᵗʰ position.

    For example:
    - Given divides(b, a) (interpreted as “b divides a”) and index_to_quantify=0,
      the rule produces a concept size_of_divides_quantified_over_0 such that:

        size_of_divides_quantified_over_0(a) = SetCardinality({ b : ℕ | divides(b, a) })
    """

    def __init__(self):
        super().__init__(
            name="size",
            description="Creates a concept returning the size (cardinality) of a set or of a predicate-defined set",
            type="Concept",
        )

    def can_apply(
        self, *inputs: Entity, index_to_quantify: Optional[int] = None
    ) -> bool:
        # Expect exactly one input concept.
        if len(inputs) != 1 or not isinstance(inputs[0], Concept):
            print("❌ Failed: Must have exactly one input of type Concept")
            return False

        concept = inputs[0]
        comp_types = concept.examples.example_structure.component_types
        # If the output is a set, then we consider this a set concept.
        if comp_types[-1] == ExampleType.SET:
            if index_to_quantify is not None:
                print(
                    "❌ Failed: For set concepts, do not specify an index to quantify over"
                )
                return False
            return True

        # Otherwise, require that the concept is a predicate.
        if concept.examples.example_structure.concept_type != ConceptType.PREDICATE:
            print(
                "❌ Failed: Concept must be either a set (output type SET) or a predicate"
            )
            return False

        # For predicate concepts, an index to quantify must be provided and valid.
        if index_to_quantify is None:
            print(
                "❌ Failed: Must specify an index to quantify over for predicate concepts"
            )
            return False

        input_arity = concept.examples.example_structure.input_arity
        if not (0 <= index_to_quantify < input_arity):
            print("❌ Failed: Index to quantify is out of range")
            return False

        return True

    def apply(self, *inputs: Entity, index_to_quantify: Optional[int] = None) -> Entity:
        if not self.can_apply(*inputs, index_to_quantify=index_to_quantify):
            raise ValueError("Cannot apply SizeRule to these inputs")

        concept = inputs[0]
        comp_types = concept.examples.example_structure.component_types
        input_arity = concept.examples.example_structure.input_arity

        # --- Case 1: Input concept is a set concept ---
        if comp_types[-1] == ExampleType.SET:

            def size_compute(*args):
                # Attempt to compute the set and then return its length.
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

        # --- Case 2: Input concept is a predicate concept ---
        # We assume the predicate returns a boolean and we will quantify over the argument at index_to_quantify.
        # The new concept will have arity (input_arity - 1) and output a number.
        # For the domain of the quantified variable, we choose a default based on its type.
        quantified_type = comp_types[index_to_quantify]
        if quantified_type == ExampleType.NUMERIC:
            default_domain = NatDomain()
        elif quantified_type == ExampleType.SET:
            default_domain = SetDomain()
        elif quantified_type == ExampleType.GROUPELEMENT:
            default_domain = GroupElementDomain()
        else:
            default_domain = NatDomain()  # fallback

        def size_compute_predicate(*args):
            # TODO: Implement a domain agnostic version (for nats, groups, sets etc.)
            # Here, args corresponds to the free arguments (all indices except index_to_quantify).
            # We iterate over a default range (say, 1 to 100) and count how many x satisfy the predicate.
            count = 0
            bound = 101  # default bound (1..100)
            for x in range(1, bound):
                full_args = []
                free_index = 0
                for i in range(input_arity):
                    if i == index_to_quantify:
                        full_args.append(x)
                    else:
                        full_args.append(args[free_index])
                        free_index += 1
                try:
                    if concept.compute(*full_args):
                        count += 1
                except Exception:
                    pass
            return count

        # For the predicate concept case:
        def symbolic_def(*args):
            free_args = list(args)
            x = PropVar("x")
            full_args = []
            free_index = 0
            for i in range(input_arity):
                if i == index_to_quantify:
                    full_args.append(x)
                else:
                    full_args.append(free_args[free_index])
                    free_index += 1
            pred_expr = ConceptApplication(concept, *full_args)
            set_expr = Set(domain=default_domain, predicate=Lambda("x", pred_expr))
            return ConceptApplication(SetCardinality, set_expr)

        # New component types: keep free arguments and output becomes numeric.
        new_comp_types = []
        for i in range(input_arity):
            if i != index_to_quantify:
                new_comp_types.append(comp_types[i])
        new_comp_types.append(ExampleType.NUMERIC)

        new_concept = Concept(
            name=f"size_of_{concept.name}_quantified_over_{index_to_quantify}",
            description=(
                f"Cardinality of the set of values for argument {index_to_quantify} satisfying {concept.name}"
            ),
            symbolic_definition=symbolic_def,
            computational_implementation=size_compute_predicate,
            example_structure=ExampleStructure(
                concept_type=ConceptType.FUNCTION,
                component_types=tuple(
                    [
                        comp_types[i]
                        for i in range(input_arity)
                        if i != index_to_quantify
                    ]
                    + [ExampleType.NUMERIC]
                ),
                input_arity=input_arity - 1,
            ),
            lean4_translation=lambda *args: (
                f"(Finset.card {{x : {default_domain.to_lean4()} | "
                f"{concept.to_lean4(*insert_arg_placeholder(args, index_to_quantify, input_arity))} }})"
            ),
            prolog_translation=lambda *args: (
                f"length({concept.to_prolog(*insert_arg_placeholder(args, index_to_quantify, input_arity))}, Result)"
            ),
            z3_translation=lambda *args: (
                f"(card {concept.to_z3(*insert_arg_placeholder(args, index_to_quantify, input_arity))})"
            ),
        )

        self._transform_examples_predicate(new_concept, concept, index_to_quantify)
        return new_concept

    def _transform_examples_set(self, new_concept: Entity, concept: Entity):
        # For each positive example of the set concept, compute its cardinality.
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
        self, new_concept: Entity, concept: Entity, index_to_quantify: int
    ):
        # Group positive examples by the free arguments (all indices except the quantified one).
        groups = {}
        for ex in concept.examples.get_examples():
            if not isinstance(ex.value, tuple):
                continue
            key = tuple(
                ex.value[i] for i in range(len(ex.value)) if i != index_to_quantify
            )
            quantified_value = ex.value[index_to_quantify]
            groups.setdefault(key, set()).add(quantified_value)

        for key, values in groups.items():
            new_val = key + (len(values),)
            try:
                new_concept.add_example(new_val)
            except Exception:
                continue

        # Similarly, transform negative examples.
        groups_non = {}
        for ex in concept.examples.get_nonexamples():
            if not isinstance(ex.value, tuple):
                continue
            key = tuple(
                ex.value[i] for i in range(len(ex.value)) if i != index_to_quantify
            )
            quantified_value = ex.value[index_to_quantify]
            groups_non.setdefault(key, set()).add(quantified_value)

        for key, values in groups_non.items():
            new_val = key + (len(values),)
            try:
                new_concept.add_nonexample(new_val)
            except Exception:
                continue
