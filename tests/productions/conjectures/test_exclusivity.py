import pytest
from frame.knowledge_base.entities import Concept, ConceptType, ExampleType, ExampleStructure, FiniteFieldElement
from frame.productions.conjectures.exclusivity import ExclusivityRule

@pytest.fixture
def is_self_inverse_ff():
    """Predicate p(x) <=> x*x = 1 for finite field elements."""
    concept = Concept(
        name="is_self_inverse_ff",
        description="x*x = 1 in FF",
        computational_implementation=lambda x: x * x == FiniteFieldElement(1),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=1,
        ),
    )
    concept.add_example((FiniteFieldElement(1),))
    concept.add_example((FiniteFieldElement(2),))
    concept.add_nonexample((FiniteFieldElement(26),))
    return concept

def test_exclusivity_ff_correct(is_self_inverse_ff):
    """Test a correct exclusivity: x*x=1 has two solutions in F_27."""
    rule = ExclusivityRule()
    # In F_27, the solutions to x^2=1 are 1 and 26 (which is -1)
    valid_set = {(FiniteFieldElement(1),), (FiniteFieldElement(2),)}
    conjecture = rule.apply(is_self_inverse_ff, valid_set=valid_set)
    assert conjecture.compute()

def test_exclusivity_ff_incorrect(is_self_inverse_ff):
    """Test an incorrect exclusivity: claim only one solution to x*x=1."""
    rule = ExclusivityRule()
    valid_set = {(FiniteFieldElement(1),)}
    conjecture = rule.apply(is_self_inverse_ff, valid_set=valid_set)
    assert not conjecture.compute() 