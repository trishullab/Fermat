import pytest

from frame.productions.concepts.negate import NegateRule

# ==============================
# Fixtures
# ==============================

@pytest.fixture
def negate_rule():
    """Create a fresh NegateRule instance for each test."""
    return NegateRule()

# ==============================
# Basic Rule Tests
# ==============================

class TestNegateRuleBasics:
    """Test basic functionality of the NegateRule class."""

    def test_get_input_types(self, negate_rule):
        """Test that get_input_types returns the correct types."""
        input_types = negate_rule.get_input_types()
        assert isinstance(input_types, list), "Should return a list"
        assert len(input_types) > 0, "Should return at least one input type combination"

        # Each input type should be a tuple with a Type and ConceptType.PREDICATE
        for type_combo in input_types:
            assert isinstance(type_combo, tuple), "Each combination should be a tuple"
            assert len(type_combo) == 2, "Each type spec should have 2 elements"
            assert isinstance(type_combo[1], ConceptType.PREDICATE), "Second element should be predicate"

    def test_get_valid_parameterizations(self, negate_rule, is_even):
        """Test that get_valid_parameterizations returns valid parameterizations."""
        # Test with unary predicate (is_even)
        params_even = negate_rule.get_valid_parameterizations(is_even)
        assert isinstance(params_even, list), "Should return a list"
        assert len(params_even) == 0, "No parametrizations for negates"

    def test_can_apply_valid_predicate(self, negate_rule, is_even):
        """Test that can_apply returns True for valid predicates."""
        assert negate_rule.can_apply(
            is_even
        ), "Should return True for predicate"

# ==============================
# Predicate Negate Tests
# ==============================
        
class TestNegateRulePredicate:
    """Test negation of predicates."""

    def test_negate_predicate(self, negate_rule, is_even):
        """Test negating a predicate argument"""

        is_odd = negate_rule.apply(is_even)

        # Test examples
        even_examples = is_even.examples.get_examples()
        even_nonexamples = is_even.examples.get_nonexamples()
        odd_examples = is_odd.examples.get_examples()
        odd_nonexamples = is_odd.examples.get_nonexamples()
        assert (
            set(even_examples) == set(odd_nonexamples)
            ), "Predicate examples should be negated predicate nonexamples."
        assert (
            set(even_nonexamples) == set(odd_examples)
            ), "Predicate nonexamples should be negated predicate examples."
        
        # Test computation
        test_cases, target = [1,2,3,4,5], [1,0,1,0,1]
        for n, t in zip(test_cases, target):
            result = is_odd.compute(n)
            assert(result == t), "Computing negated predicate failed"

# ==============================
# Error Case Tests
# ==============================
            
class TestNegateRuleErrors:
    """Test error cases for the NegateRule class."""

    def test_invalid_concept_type(self, negate_rule, square, zero_concept):
        """Test that applying to a invalid concept type is not allowed"""
        assert not negate_rule.can_apply(
            square
        ), "Should not allow application to functions"
        assert not negate_rule.can_apply(
            zero_concept
        ), "Should not allow application to constant concepts"

# ==============================
# Integration Tests
# ==============================
        
class TestNegateRuleIntegration:
    """Test integration of NegateRule with other rules and concepts."""

    def test_integration_with_exists_rule(self, negate_rule, square):
        """Test integrating ExistsRule and MatchRule to create not_is_square"""
        from frame.productions.concepts.exists import ExistsRule

        # Step 1: Use ExistsRule to create is_square from square
        exists_rule = ExistsRule()
        is_square = exists_rule.apply(square, indices_to_quantify=[0])

        # Step 2: Use NegateRule to create not_is_square from square
        not_is_square = negate_rule.apply(is_square)

        # Set computational implementation
        not_is_square.set_computational_implementation(lambda n: int(n**0.5) ** 2 != n)       

        # Test the resulting concept
        assert not not_is_square.compute(0), "0 is a square"
        assert not not_is_square.compute(1), "1 is a square"
        assert not not_is_square.compute(4), "4 is a square"
        assert not not_is_square.compute(9), "9 is a square"
        assert not not_is_square.compute(16), "16 is a square"
        assert not_is_square.compute(2), "2 is not a square"
        assert not_is_square.compute(3), "3 is not a square"

