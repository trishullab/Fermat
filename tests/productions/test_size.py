import pytest

from frame.productions.concepts.size import SizeRule
from frame.knowledge_base.entities import (
    Concept,
    ConceptType,
    ExampleType,
    ExampleStructure,
    ConceptApplication,
    Set,
    SetCardinality,
    Nat,
    NatDomain,
    Var,
    Equals,
    Lambda,
    Set,
)
from frame.knowledge_base.demonstrations import (
    divides,
    proper_divisors,
    addition,
    multiplication,
    less_than,
)


@pytest.fixture
def size_rule():
    """Create a SizeRule instance for testing."""
    return SizeRule()


@pytest.fixture
def set_concept():
    """Create a concept that returns a set."""
    concept = Concept(
        name="set_of_divisors",
        description="Returns the set of divisors of a number",
        symbolic_definition=lambda n: Set(
            domain=NatDomain(),
            predicate=Lambda("x", ConceptApplication(divides, Var("x"), n)),
        ),
        computational_implementation=lambda n: {
            i for i in range(1, n + 1) if n % i == 0
        },
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.SET),
            input_arity=1,
        ),
    )

    # Add examples
    concept.add_example((1, {1}))
    concept.add_example((2, {1, 2}))
    concept.add_example((3, {1, 3}))
    concept.add_example((4, {1, 2, 4}))
    concept.add_example((6, {1, 2, 3, 6}))
    concept.add_example((8, {1, 2, 4, 8}))
    concept.add_example((12, {1, 2, 3, 4, 6, 12}))

    return concept


@pytest.fixture
def divides_predicate():
    """Create a divides predicate for testing."""
    # We'll use the existing divides concept from demonstrations
    # Add some examples for testing
    for i in range(1, 13):
        for j in range(1, 13):
            if j % i == 0:
                divides.add_example((i, j))
            else:
                divides.add_nonexample((i, j))

    return divides


@pytest.fixture
def equals_predicate():
    """Create a binary equality predicate for testing."""
    concept = Concept(
        name="equals",
        description="Checks if two numbers are equal",
        symbolic_definition=lambda a, b: Equals(a, b),
        computational_implementation=lambda a, b: a == b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
    )

    # Add examples
    for i in range(5):
        concept.add_example((i, i))
        for j in range(5):
            if i != j:
                concept.add_nonexample((i, j))

    return concept


@pytest.fixture
def greater_than_predicate():
    """Create a binary greater than predicate for testing."""
    concept = Concept(
        name="greater_than",
        description="Checks if the first number is greater than the second",
        symbolic_definition=lambda a, b: ConceptApplication(less_than, b, a),
        computational_implementation=lambda a, b: a > b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
    )

    # Add examples
    for i in range(5):
        for j in range(5):
            if i > j:
                concept.add_example((i, j))
            else:
                concept.add_nonexample((i, j))

    return concept


@pytest.fixture
def prime_predicate():
    """Create a unary predicate for prime numbers."""
    concept = Concept(
        name="is_prime",
        description="Checks if a number is prime",
        symbolic_definition=lambda n: Equals(
            SetCardinality(
                Set(
                    domain=NatDomain(),
                    predicate=Lambda("x", ConceptApplication(divides, Var("x"), n)),
                )
            ),
            Nat(2),
        ),
        computational_implementation=lambda n: n > 1
        and all(n % i != 0 for i in range(2, int(n**0.5) + 1)),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=1,
        ),
    )

    # Add examples
    for i in range(2, 20):
        if all(i % j != 0 for j in range(2, int(i**0.5) + 1)):
            concept.add_example((i,))
        else:
            concept.add_nonexample((i,))

    return concept


@pytest.fixture
def multi_arg_predicate():
    """Create a predicate with multiple arguments for testing different quantification patterns."""
    concept = Concept(
        name="sum_equals_product",
        description="Checks if a + b + c = a * b * c",
        symbolic_definition=lambda a, b, c: Equals(
            ConceptApplication(addition, ConceptApplication(addition, a, b), c),
            ConceptApplication(
                multiplication, ConceptApplication(multiplication, a, b), c
            ),
        ),
        computational_implementation=lambda a, b, c: a + b + c == a * b * c,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(
                ExampleType.NUMERIC,
                ExampleType.NUMERIC,
                ExampleType.NUMERIC,
            ),
            input_arity=3,
        ),
    )

    # Add examples
    concept.add_example((1, 2, 3))  # 1 + 2 + 3 = 1 * 2 * 3 = 6
    concept.add_example((2, 2, 0))  # 2 + 2 + 0 = 2 * 2 * 0 = 0
    concept.add_example((0, 0, 0))  # 0 + 0 + 0 = 0 * 0 * 0 = 0
    concept.add_example((1, 1, 2))  # 1 + 1 + 2 = 1 * 1 * 2 = 4

    concept.add_nonexample((2, 3, 4))  # 2 + 3 + 4 = 9 ≠ 2 * 3 * 4 = 24
    concept.add_nonexample((1, 3, 5))  # 1 + 3 + 5 = 9 ≠ 1 * 3 * 5 = 15
    concept.add_nonexample((2, 2, 2))  # 2 + 2 + 2 = 6 ≠ 2 * 2 * 2 = 8

    return concept


class TestSizeRuleBasics:
    """Basic tests for the SizeRule class."""

    def test_get_input_types(self, size_rule):
        """Test that get_input_types returns the expected types."""
        input_types = size_rule.get_input_types()
        assert len(input_types) == 1
        assert input_types[0][0] == Concept
        assert input_types[0][1] == [ConceptType.PREDICATE, ConceptType.FUNCTION]

    def test_can_apply_valid_set_concept(self, size_rule, set_concept):
        """Test that can_apply returns True for valid set concept."""
        assert size_rule.can_apply(set_concept, verbose=False)
        # For set concepts, indices_to_quantify should not be provided
        assert not size_rule.can_apply(
            set_concept, indices_to_quantify=[0], verbose=False
        )

    def test_can_apply_valid_predicate(self, size_rule, divides_predicate):
        """Test that can_apply returns True for valid predicate with indices."""
        assert size_rule.can_apply(
            divides_predicate, indices_to_quantify=[0], verbose=False
        )
        assert size_rule.can_apply(
            divides_predicate, indices_to_quantify=[1], verbose=False
        )
        assert size_rule.can_apply(
            divides_predicate, indices_to_quantify=[0, 1], verbose=False
        )

    def test_basic_rule_application_set(self, size_rule, set_concept):
        """Test basic application of the size rule to a set concept."""
        size_of_divisors = size_rule.apply(set_concept)
        assert size_of_divisors.name == "size_of_(set_of_divisors_indices_None)"
        assert size_of_divisors.examples.example_structure.input_arity == 1
        assert size_of_divisors.compute(6) == 4  # 6 has 4 divisors: 1, 2, 3, 6
        assert size_of_divisors.compute(7) == 2  # 7 has 2 divisors: 1, 7

    def test_basic_rule_application_predicate(self, size_rule, divides_predicate):
        """Test basic application of the size rule to a predicate concept."""
        tau = size_rule.apply(divides_predicate, indices_to_quantify=[0])
        assert tau.name == "size_of_(divides_indices_[0])"
        assert tau.examples.example_structure.input_arity == 1
        # tau(n) counts the number of divisors of n
        assert tau.compute(6) == 4  # 6 has 4 divisors: 1, 2, 3, 6
        assert tau.compute(7) == 2  # 7 has 2 divisors: 1, 7


class TestSizeRuleParameterizations:
    """Tests for parameterization generation."""

    def test_set_concept_parameterizations(self, size_rule, set_concept):
        """Test parameterizations for set concepts."""
        params = size_rule.get_valid_parameterizations(set_concept)
        assert len(params) == 1
        assert params[0] == {}  # Empty dict for set concepts

    def test_predicate_parameterizations(self, size_rule, divides_predicate):
        """Test parameterizations for predicate concepts."""
        params = size_rule.get_valid_parameterizations(divides_predicate)
        assert len(params) == 3
        # Should include all possible combinations of indices
        param_sets = [set(p.get("indices_to_quantify", [])) for p in params]
        assert {0} in param_sets
        assert {1} in param_sets
        assert {0, 1} in param_sets

    def test_multi_arg_parameterizations(self, size_rule, multi_arg_predicate):
        """Test parameterizations for predicates with many arguments."""
        params = size_rule.get_valid_parameterizations(multi_arg_predicate)
        assert len(params) == 7  # 2^3 - 1 = 7 possible non-empty subsets of {0,1,2}

        # Check that all possible combinations are included
        param_sets = [set(p.get("indices_to_quantify", [])) for p in params]
        assert {0} in param_sets
        assert {1} in param_sets
        assert {2} in param_sets
        assert {0, 1} in param_sets
        assert {0, 2} in param_sets
        assert {1, 2} in param_sets
        assert {0, 1, 2} in param_sets

    def test_invalid_parameterizations(self, size_rule):
        """Test parameterizations for invalid concepts."""
        # Create a non-set, non-predicate concept
        invalid_concept = Concept(
            name="invalid",
            description="A function that doesn't return a set",
            symbolic_definition=lambda x: x + 1,
            computational_implementation=lambda x: x + 1,
            example_structure=ExampleStructure(
                concept_type=ConceptType.FUNCTION,
                component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
                input_arity=1,
            ),
        )
        params = size_rule.get_valid_parameterizations(invalid_concept)
        assert len(params) == 0  # No valid parameterizations


class TestSetSizeRule:
    """Tests for applying size rule to set concepts."""

    def test_set_size_computation(self, size_rule, set_concept):
        """Test size computation for set concepts."""
        size_of_divisors = size_rule.apply(set_concept)

        # Test various inputs
        assert size_of_divisors.compute(1) == 1  # 1 has 1 divisor: 1
        assert size_of_divisors.compute(2) == 2  # 2 has 2 divisors: 1, 2
        assert size_of_divisors.compute(3) == 2  # 3 has 2 divisors: 1, 3
        assert size_of_divisors.compute(4) == 3  # 4 has 3 divisors: 1, 2, 4
        assert size_of_divisors.compute(6) == 4  # 6 has 4 divisors: 1, 2, 3, 6
        assert size_of_divisors.compute(8) == 4  # 8 has 4 divisors: 1, 2, 4, 8
        assert size_of_divisors.compute(12) == 6  # 12 has 6 divisors: 1, 2, 3, 4, 6, 12

    def test_set_example_transformation(self, size_rule, set_concept):
        """Test example transformation for set concepts."""
        size_of_divisors = size_rule.apply(set_concept)

        # Check examples
        examples = [ex.value for ex in size_of_divisors.examples.get_examples()]
        assert (1, 1) in examples  # From (1, {1})
        assert (2, 2) in examples  # From (2, {1, 2})
        assert (3, 2) in examples  # From (3, {1, 3})
        assert (4, 3) in examples  # From (4, {1, 2, 4})
        assert (6, 4) in examples  # From (6, {1, 2, 3, 6})
        assert (8, 4) in examples  # From (8, {1, 2, 4, 8})
        assert (12, 6) in examples  # From (12, {1, 2, 3, 4, 6, 12})


class TestPredicateSizeRule:
    """Tests for applying size rule to predicate concepts."""

    def test_single_arg_quantification(self, size_rule, divides_predicate):
        """Test quantifying over a single argument."""
        # Create tau function (counts divisors)
        tau = size_rule.apply(divides_predicate, indices_to_quantify=[0])

        # Test various inputs
        assert tau.compute(1) == 1  # 1 has 1 divisor: 1
        assert tau.compute(2) == 2  # 2 has 2 divisors: 1, 2
        assert tau.compute(3) == 2  # 3 has 2 divisors: 1, 3
        assert tau.compute(4) == 3  # 4 has 3 divisors: 1, 2, 4
        assert tau.compute(6) == 4  # 6 has 4 divisors: 1, 2, 3, 6
        assert tau.compute(8) == 4  # 8 has 4 divisors: 1, 2, 4, 8
        assert tau.compute(12) == 6  # 12 has 6 divisors: 1, 2, 3, 4, 6, 12

        # Create sigma_0 function (counts numbers that divide n)
        sigma_0 = size_rule.apply(divides_predicate, indices_to_quantify=[1])

        # Test various inputs
        assert sigma_0.compute(1) == 1  # Only 1 is divisible by 1
        assert sigma_0.compute(2) == 2  # 2 and 4 are divisible by 2
        assert sigma_0.compute(3) == 2  # 3 and 6 are divisible by 3
        assert sigma_0.compute(4) == 3  # 4, 8, and 12 are divisible by 4

    def test_multi_arg_quantification(self, size_rule, multi_arg_predicate):
        """Test quantifying over multiple arguments."""
        # Quantify over first two arguments
        size_ab = size_rule.apply(multi_arg_predicate, indices_to_quantify=[0, 1])

        # For c=3, there's only one pair (a,b)=(1,2) where a+b+c = a*b*c
        assert size_ab.compute(3) == 1

        # For c=0, there are many pairs (a,b) where a+b+0 = a*b*0 = 0
        # But our test examples only include (2,2,0) and (0,0,0)
        assert size_ab.compute(0) == 2

        # Quantify over all arguments
        size_abc = size_rule.apply(multi_arg_predicate, indices_to_quantify=[0, 1, 2])

        # This should count all examples where a+b+c = a*b*c
        # Our test data has 4 examples
        assert size_abc.compute() == 4

    def test_predicate_example_transformation(self, size_rule, divides_predicate):
        """Test example transformation for predicate concepts."""
        tau = size_rule.apply(divides_predicate, indices_to_quantify=[0])

        # Check examples
        examples = [ex.value for ex in tau.examples.get_examples()]
        assert (1, 1) in examples  # 1 has 1 divisor
        assert (2, 2) in examples  # 2 has 2 divisors
        assert (3, 2) in examples  # 3 has 2 divisors
        assert (4, 3) in examples  # 4 has 3 divisors
        assert (6, 4) in examples  # 6 has 4 divisors
        assert (12, 6) in examples  # 12 has 6 divisors


class TestSizeRuleErrors:
    """Tests for error handling."""

    def test_invalid_concept_types(self, size_rule):
        """Test invalid concept types."""
        # Create a non-set, non-predicate concept
        invalid_concept = Concept(
            name="invalid",
            description="A function that doesn't return a set",
            symbolic_definition=lambda x: x + 1,
            computational_implementation=lambda x: x + 1,
            example_structure=ExampleStructure(
                concept_type=ConceptType.FUNCTION,
                component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
                input_arity=1,
            ),
        )

        # Check that can_apply returns False
        assert not size_rule.can_apply(invalid_concept, verbose=False)

        # Check that apply raises ValueError
        with pytest.raises(ValueError):
            size_rule.apply(invalid_concept)

    def test_invalid_indices_to_quantify(
        self, size_rule, divides_predicate, set_concept
    ):
        """Test invalid indices to quantify."""
        # Index out of range
        assert not size_rule.can_apply(
            divides_predicate, indices_to_quantify=[2], verbose=False
        )
        with pytest.raises(ValueError):
            size_rule.apply(divides_predicate, indices_to_quantify=[2])

        # Empty indices for predicate
        assert not size_rule.can_apply(
            divides_predicate, indices_to_quantify=[], verbose=False
        )
        with pytest.raises(ValueError):
            size_rule.apply(divides_predicate, indices_to_quantify=[])

        # Providing indices for set concept
        assert not size_rule.can_apply(
            set_concept, indices_to_quantify=[0], verbose=False
        )
        with pytest.raises(ValueError):
            size_rule.apply(set_concept, indices_to_quantify=[0])

    def test_insufficient_arity(self, size_rule, prime_predicate):
        """Test insufficient arity."""
        # prime_predicate has arity 1, so we can't quantify over multiple indices
        assert not size_rule.can_apply(
            prime_predicate, indices_to_quantify=[0, 1], verbose=False
        )
        with pytest.raises(ValueError):
            size_rule.apply(prime_predicate, indices_to_quantify=[0, 1])


class TestSizeRuleIntegration:
    """Integration tests."""

    def test_tau_function(self, size_rule, divides_predicate):
        """Test creating the tau function (divisor counting)."""
        tau = size_rule.apply(divides_predicate, indices_to_quantify=[0])
        tau.name = "tau"  # Rename for clarity

        # Test properties of tau
        assert tau.compute(1) == 1
        assert tau.compute(2) == 2
        assert tau.compute(3) == 2
        assert tau.compute(4) == 3
        assert tau.compute(6) == 4
        assert tau.compute(8) == 4
        assert tau.compute(12) == 6

        # Check that tau(p) = 2 for prime p
        assert tau.compute(2) == 2
        assert tau.compute(3) == 2
        assert tau.compute(5) == 2
        assert tau.compute(7) == 2
        assert tau.compute(11) == 2
        assert tau.compute(13) == 2

        # Check that tau(p^k) = k+1 for prime p
        assert tau.compute(2) == 2  # 2^1: 2 divisors
        assert tau.compute(4) == 3  # 2^2: 3 divisors
        assert tau.compute(8) == 4  # 2^3: 4 divisors
        assert tau.compute(16) == 5  # 2^4: 5 divisors
        assert tau.compute(3) == 2  # 3^1: 2 divisors
        assert tau.compute(9) == 3  # 3^2: 3 divisors
        assert tau.compute(27) == 4  # 3^3: 4 divisors

    def test_complex_quantification(self, size_rule, multi_arg_predicate):
        """Test complex quantification patterns."""
        # Count solutions for each value of c
        solutions_for_c = size_rule.apply(
            multi_arg_predicate, indices_to_quantify=[0, 1]
        )

        # For c=3, only (1,2,3) satisfies a+b+c = a*b*c
        assert solutions_for_c.compute(3) == 1

        # For c=2, only (1,1,2) satisfies a+b+c = a*b*c
        assert solutions_for_c.compute(2) == 1

        # For c=0, both (2,2,0) and (0,0,0) satisfy a+b+c = a*b*c
        assert solutions_for_c.compute(0) == 2

        # Count solutions for each value of a
        solutions_for_a = size_rule.apply(
            multi_arg_predicate, indices_to_quantify=[1, 2]
        )

        # For a=1, both (1,2,3) and (1,1,2) satisfy a+b+c = a*b*c
        assert solutions_for_a.compute(1) == 2

        # For a=0, only (0,0,0) satisfies a+b+c = a*b*c
        assert solutions_for_a.compute(0) == 1

        # For a=2, only (2,2,0) satisfies a+b+c = a*b*c
        assert solutions_for_a.compute(2) == 1

    def test_composition_with_other_rules(self, size_rule, equals_predicate):
        """Test composition with other rules."""
        # Create a concept that counts numbers equal to a given value
        count_equals = size_rule.apply(equals_predicate, indices_to_quantify=[1])

        # For any value, there should be exactly one number equal to it
        assert count_equals.compute(0) == 1
        assert count_equals.compute(1) == 1
        assert count_equals.compute(2) == 1
        assert count_equals.compute(3) == 1
        assert count_equals.compute(4) == 1

        # Create a concept that counts values equal to a given number
        count_equals_to = size_rule.apply(equals_predicate, indices_to_quantify=[0])

        # For any value, there should be exactly one number equal to it
        assert count_equals_to.compute(0) == 1
        assert count_equals_to.compute(1) == 1
        assert count_equals_to.compute(2) == 1
        assert count_equals_to.compute(3) == 1
        assert count_equals_to.compute(4) == 1
