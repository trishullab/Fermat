import pytest
from frame.knowledge_base.entities import Concept, ConceptType, ExampleType, ExampleStructure, FiniteFieldElement
from frame.productions.conjectures.implication import ImplicationRule

@pytest.fixture
def is_even_ff():
    """Predicate for even numbers in a finite field."""
    concept = Concept(
        name="is_even_ff",
        description="Tests if a finite field element is even.",
        computational_implementation=lambda x: int(x.value) % 2 == 0,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=1,
        ),
    )
    concept.add_example((FiniteFieldElement(0),))
    concept.add_nonexample((FiniteFieldElement(1),))
    # for i in range(27):
    #     if i % 2 == 0:
    #         concept.add_example((FiniteFieldElement(i),))
    #     else:
    #         concept.add_nonexample((FiniteFieldElement(i),))
    return concept

@pytest.fixture
def is_divisible_by_4_ff():
    """Predicate for divisibility by 4 in a finite field."""
    concept = Concept(
        name="is_divisible_by_4_ff",
        description="Tests if a finite field element is divisible by 4.",
        computational_implementation=lambda x: int(x.value) % 4 == 0,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=1,
        ),
    )
    concept.add_example((FiniteFieldElement(0),))
    concept.add_nonexample((FiniteFieldElement(1),))
    # for i in range(27):
    #     if i % 4 == 0:
    #         concept.add_example((FiniteFieldElement(i),))
    #     else:
    #         concept.add_nonexample((FiniteFieldElement(i),))
    return concept

def test_implication_ff_correct(is_divisible_by_4_ff, is_even_ff):
    """Test a correct implication: is_divisible_by_4_ff -> is_even_ff."""
    rule = ImplicationRule()
    conjecture = rule.apply(is_divisible_by_4_ff, is_even_ff)
    assert conjecture.compute()

def test_implication_ff_incorrect(is_even_ff, is_divisible_by_4_ff):
    """Test an incorrect implication: is_even_ff -> is_divisible_by_4_ff."""
    rule = ImplicationRule()
    conjecture = rule.apply(is_even_ff, is_divisible_by_4_ff)
    assert not conjecture.compute() 