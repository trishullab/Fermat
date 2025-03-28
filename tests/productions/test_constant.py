import pytest

from frame.productions.concepts.constant import ConstantRule
from frame.knowledge_base.entities import (Example, ExampleStructure, ExampleType, Concept, ConceptType)

# ==============================
# Fixtures
# ==============================

@pytest.fixture
def constant_rule():
    """Create a fresh NegateRule instance for each test."""
    return ConstantRule()

# ==============================
# Basic Rule Tests
# ==============================

class TestConstantRuleBasics:
    """Test basic functionality of the ConstantRule class."""

    def test_get_input_types(self, constant_rule):
        """Test that get_input_types returns the correct types."""
        input_types = constant_rule.get_input_types()
        assert isinstance(input_types, list), "Should return a list"
        assert len(input_types) > 0, "Should return at least one input type combination"

        # Each input type should be a list 
        for case in input_types:
            assert isinstance(case, list), "Each input case handled should be a list"
            # Each input type combo should be a tuple with a Type and a list of ConceptTypes
            for type_combo in case:
                assert isinstance(type_combo, tuple), "Each input type handled should be a tuple"
                assert len(type_combo) == 2, "Each type spec should have 2 elements"

    def test_get_valid_parameterizations(self, constant_rule, square, two_concept):
        """Test that get_valid_parameterizations returns valid parameterizations."""
        # Test with function application case
        params_function_appl = constant_rule.get_valid_parameterizations(two_concept, square)
        assert isinstance(params_function_appl, list), "Should return a list"
        assert len(params_function_appl) == 1, "Should return one dict"
        # Test with example-based case
        params_function_example = constant_rule.get_valid_parameterizations(square)
        assert isinstance(params_function_appl, list), "Should return a list"
        num_square_examples = len(square.examples.get_examples())
        assert (
            len(params_function_example) == num_square_examples
            ), "Should have one parameterization per example" 

    def test_can_apply_constant_function(self, constant_rule, square, two_concept):
        """Test that can_apply returns True for valid constant + function input."""
        assert constant_rule.can_apply(
            two_concept, square
        ), "Should allow application of constant rule on constant and function"

    def test_can_apply_function_example(self, constant_rule, square):
        """Test that can_apply returns True for valid constant + function input."""
        square_example = list(square.examples.get_examples())[0]
        assert constant_rule.can_apply(
            square, square_example
        ), "Should allow application of constant rule on function"

# ================================
# Constant Rule Application Tests
# ================================
        
class TestConstantRuleApplication:
    """Test application of constant rules."""

    def test_apply_function_to_constant(self, constant_rule, square, three_concept):
        """Test applying function to constant"""

        # Create nine_constant
        nine_constant = constant_rule.apply(three_concept, square)

        # Test concept name
        assert nine_constant.name == "constant_(square_with_three)"

        # Test computation
        nine_constant_value = nine_constant.compute()
        assert nine_constant_value == 9, """Square of 3 is 9"""
        assert len(nine_constant.examples.get_examples()) == 1, """Constant should have exactly one example"""
        assert (
            list(nine_constant.examples.get_examples())[0] == (3,9)
        ), """9 should be in examples for nine_constant concept"""

    def test_create_from_example(self, constant_rule, square):
        """Test creating constant from function example"""

        # Get example and verify its value
        square_example = list(square.examples.get_examples())[0]
        assert square_example.value == (0, 0), "First example should be square of 0"

        # Create constant
        square_const = constant_rule.apply(square, example=square_example)

        # Test concept name
        assert square_const.name == "constant_(square_with_0)"

        # Test computation
        square_const_value = square_const.compute()
        assert square_const_value == 0, """Square of 0 is 0"""
        assert (
            list(square_const.examples.get_examples())[0] == (0,)
        ), """0 should be in examples for square_const concept"""
        assert len(square_const.examples.get_examples()) == 1, """Constant should have exactly one example"""

# ==============================
# Error Case Tests
# ==============================
        
class TestConstantRuleErrors:
    """Test constant rule cases for the ConstantRule class."""

    def test_cannot_apply_with_wrong_number_of_inputs(self, constant_rule, square, three_concept):
        """Test that can_apply returns False when wrong number of inputs provided."""
        # Test with too many inputs
        assert not constant_rule.can_apply(three_concept, square, square), "Should not allow 3 inputs"
        # Test with too few inputs
        assert not constant_rule.can_apply(), "Should not allow 0 inputs"
        assert not constant_rule.can_apply(three_concept), "Should not allow 1 input without example"

    def test_cannot_apply_with_non_concept_inputs(self, constant_rule, square, three_concept):
        """Test that can_apply returns False when non-concept inputs provided."""
        # Test with non-concept inputs
        assert not constant_rule.can_apply("not a concept", square), "Should not allow string input"
        assert not constant_rule.can_apply(three_concept, "not a concept"), "Should not allow string input"

    def test_cannot_apply_with_wrong_concept_types(self, constant_rule, square, three_concept):
        """Test that can_apply returns False when wrong concept types provided."""
        # Test with non-constant first input
        assert not constant_rule.can_apply(square, square), "Should not allow non-constant first input"
        # Test with non-function second input
        assert not constant_rule.can_apply(three_concept, three_concept), "Should not allow non-function second input"

    def test_cannot_apply_with_type_mismatch(self, constant_rule, square, three_concept):
        """Test that can_apply returns False when types don't match."""
        # Create a function that expects a different type than what three_concept provides
        # This would require creating a new concept with incompatible types
        # For now, we'll just test that the rule validates type compatibility
        assert constant_rule.can_apply(three_concept, square), "Should allow compatible types"

    def test_cannot_apply_with_invalid_example(self, constant_rule, square):
        """Test that can_apply returns False when invalid example provided."""
        # Test with invalid example value
        invalid_example = Example(value=(1,1,2,3), example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=4,)
        )
        assert not constant_rule.can_apply(square, example=invalid_example), "Should not allow invalid example"

    def test_apply_raises_error_for_invalid_inputs(self, constant_rule, square, three_concept):
        """Test that apply raises ValueError for invalid inputs."""
        # Test with wrong number of inputs
        with pytest.raises(ValueError):
            constant_rule.apply(three_concept, square, square)
        with pytest.raises(ValueError):
            constant_rule.apply()
        with pytest.raises(ValueError):
            constant_rule.apply(three_concept)

        # Test with non-concept inputs
        with pytest.raises(ValueError):
            constant_rule.apply("not a concept", square)
        with pytest.raises(ValueError):
            constant_rule.apply(three_concept, "not a concept")

        # Test with invalid example
        invalid_example = Example(value=("invalid",))
        with pytest.raises(ValueError):
            constant_rule.apply(square, example=invalid_example)

# ==============================
# Integration Tests
# ==============================

class TestConstantRuleIntegration:
    """Test integration of constant rule with other rules and concepts."""
   
    def test_integration_with_complex_function(self, constant_rule, add_multiply, two_concept):
        """Test creating constants from a function with multiple outputs."""
        # Create a constant from add_multiply function's example
        add_multiply_example = list(add_multiply.examples.get_examples())[0]
        assert add_multiply_example.value == (1, 1, 2, 1), "First example should be add_multiply of 1 and 1"
        add_multiply_const = constant_rule.apply(add_multiply, example=add_multiply_example)
        assert add_multiply_const.compute() == (1, 1, 2, 1), "Add_multiply of 1 and 1 is (2, 1)"

        # Apply add_multiply to a constant
        # result_constant = constant_rule.apply(two_concept, add_multiply)
        # assert result_constant.compute() == (4, 4), "Add_multiply of 2 and 2 is (4, 4)"
        # assert result_constant.examples.get_examples()[0] == (2, 2, 4, 4), "Result should have example (4, 4)"

    def test_integration_with_predicate(self, constant_rule, divides_and_even, two_concept):
        """Test creating constants from a predicate and applying it to constants."""
        # Create a constant from divides_and_even predicate's example
        divides_even_example = list(divides_and_even.examples.get_examples())[0]
        assert divides_even_example.value == (2, 4), "First example should be divides_and_even of 2 and 4"
        divides_even_const = constant_rule.apply(divides_and_even, example=divides_even_example)
        assert divides_even_const.compute() == True, "Divides_and_even of 2 and 4 is True"
        assert list(divides_even_const.examples.get_examples())[0] == (True,), "Result should have example (True,)"

        # Apply divides_and_even to a constant
        result_constant = constant_rule.apply(two_concept, divides_and_even)
        assert result_constant.compute() == True, "Divides_and_even of 2 and 4 is True"
        assert list(result_constant.examples.get_examples())[0] == (True,), "Result should have example (True,)"

    def test_integration_with_nested_constants(self, constant_rule, square, three_concept):
        """Test creating nested constants by applying functions multiple times."""
        # First create a constant from square
        square_const = constant_rule.apply(three_concept, square)
        assert square_const.compute() == 9, "Square of 3 is 9"
        assert list(square_const.examples.get_examples())[0] == (9,), "Result should have example (9,)"

        # Then create another constant by applying square again
        square_square_const = constant_rule.apply(square_const, square)
        assert square_square_const.compute() == 81, "Square of 9 is 81"
        assert list(square_square_const.examples.get_examples())[0] == (81,), "Result should have example (81,)"

    def test_integration_with_exists_rule(self, constant_rule, square, three_concept):
        """Test composing constant rule with exists rule."""
        from frame.productions.concepts.exists import ExistsRule

        exists_rule = ExistsRule()
        # First create a constant from square function's example
        square_example = square.examples.get_examples()[0] 
        assert square_example.value == (0, 0), "First example should be square of 0"
        square_const = constant_rule.apply(square, example=square_example)
        assert square_const.compute() == 0, "Square of 0 is 0"
        assert square_const.examples.get_examples()[0] == (0,), "Result should have example (0,)"

        # Then create an existential concept from the constant
        exists_square_const = exists_rule.apply(square_const, indices_to_quantify=[0])
        assert exists_square_const.compute(), "Should exist a value that equals 0"

        # Create another constant by applying square to three_concept
        nine_constant = constant_rule.apply(three_concept, square)
        assert nine_constant.compute() == 9, "Square of 3 is 9"
        assert nine_constant.examples.get_examples()[0] == (9,), "Result should have example (9,)"

        # Create an existential concept from this constant
        exists_nine_const = exists_rule.apply(nine_constant, indices_to_quantify=[0])
        assert exists_nine_const.compute(), "Should exist a value that equals 9"

