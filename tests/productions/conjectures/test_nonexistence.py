import pytest
from frame.knowledge_base.entities import Concept, ConceptType, ExampleType, ExampleStructure, FiniteFieldElement
from frame.productions.conjectures.nonexistence import NonexistenceRule

@pytest.fixture
def equals_28_ff():
    """Predicate p(x) <=> x == 28 for finite field elements."""
    concept = Concept(
        name="equals_28_ff",
        description="x == 28 in FF",
        computational_implementation=lambda x: x == FiniteFieldElement(28),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=1,
        ),
    )
    concept.add_nonexample((FiniteFieldElement(0),))
    return concept

@pytest.fixture
def is_zero_divisor_ff():
    """Predicate p(x) <=> exists y != 0 with xy = 0. In a field, this is only true for x=0."""
    return Concept(
        name="is_zero_divisor_ff",
        description="x is a zero divisor in FF",
        computational_implementation=lambda x: x == FiniteFieldElement(0),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=1,
        ),
    )

@pytest.fixture
def char_is_not_one_ff():
    """Predicate p(x) <=> x+x+x == 1. Always false in F_27 (char 3)."""
    one = FiniteFieldElement(1)
    concept = Concept(
        name="char_is_not_one_ff",
        description="x+x+x = 1 in FF",
        computational_implementation=lambda x: x + x + x == one,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=1,
        ),
    )
    concept.add_nonexample((FiniteFieldElement(1),))
    return concept

def test_nonexistence_ff_truly_nonexistent(char_is_not_one_ff):
    """Test a correct nonexistence: there is no x where x+x+x = 1 in F_27."""
    rule = NonexistenceRule()
    conjecture = rule.apply(char_is_not_one_ff)
    assert conjecture.compute()

def test_nonexistence_ff_incorrect(is_zero_divisor_ff):
    """Test an incorrect nonexistence: x=0 is a zero divisor."""
    is_zero_divisor_ff.add_example((FiniteFieldElement(0),))
    rule = NonexistenceRule()
    with pytest.raises(ValueError):
        rule.apply(is_zero_divisor_ff) 