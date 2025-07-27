import pytest
from frame.knowledge_base.entities import Concept, ConceptType, ExampleType, ExampleStructure, FiniteFieldElement
from frame.productions.conjectures.equivalence import EquivalenceRule

@pytest.fixture
def identity_ff():
    """Identity function f(x) = x for finite field elements."""
    return Concept(
        name="identity_ff",
        description="Identity function for FF",
        computational_implementation=lambda x: x,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT),
            input_arity=1,
        ),
    )

@pytest.fixture
def add_zero_ff():
    """Function f(x) = x + 0 for finite field elements."""
    return Concept(
        name="add_zero_ff",
        description="Adds zero in FF",
        computational_implementation=lambda x: x + FiniteFieldElement(0),
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT),
            input_arity=1,
        ),
    )

@pytest.fixture
def square_ff():
    """Function f(x) = x*x for finite field elements."""
    return Concept(
        name="square_ff",
        description="Squares an element in FF",
        computational_implementation=lambda x: x * x,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT),
            input_arity=1,
        ),
    )

def test_equivalence_ff_correct(identity_ff, add_zero_ff):
    """Test a correct equivalence: identity_ff <=> add_zero_ff."""
    rule = EquivalenceRule()
    conjecture = rule.apply(identity_ff, add_zero_ff)
    assert conjecture.compute()

def test_equivalence_ff_incorrect(identity_ff, square_ff):
    """Test an incorrect equivalence: identity_ff <=> square_ff."""
    rule = EquivalenceRule()
    conjecture = rule.apply(identity_ff, square_ff)
    assert not conjecture.compute() 