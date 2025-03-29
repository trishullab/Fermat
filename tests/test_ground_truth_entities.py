import pytest
from dataclasses import dataclass
from typing import Callable


from frame.environments.ground_truth_entities import (
    normalize_name,
    get_ground_truth_entity,
    is_ground_truth_entity,
    get_canonical_name,
    update_entity_implementation,
    GROUND_TRUTH_ENTITIES,
)


# Test fixture for concept class
@pytest.fixture
def test_concept_class():
    @dataclass
    class TestConcept:
        name: str

        def set_computational_implementation(self, impl: Callable, **kwargs):
            self.computational_implementation = impl

    return TestConcept


# Test classes
class TestBasicFunctionality:
    """Tests for basic functionality."""

    def test_entity_loading(self):
        """Test that entities are loaded correctly."""
        assert len(GROUND_TRUTH_ENTITIES) > 0

    def test_direct_name_lookup(self):
        """Test direct lookup by canonical name."""
        # Test for a known entity that should always be present
        entity = get_ground_truth_entity("add")
        assert entity is not None
        assert entity.canonical_name == "add"

        # Test non-existent entity
        assert get_ground_truth_entity("nonexistent") is None


class TestNormalizeName:
    """Tests for the name normalization function."""

    @pytest.mark.parametrize(
        "input_name,expected",
        [
            # Basic canonical names
            ("add", "add"),
            ("multiply", "multiply"),
            ("power", "power"),
            # Direct discovered names - these work
            ("iterate_(successor)", "add"),
            ("iterate_(add_with_zero)", "multiply"),
            ("iterate_(multiply_with_one)", "power"),
            # Alternative formats - without parentheses
            ("iterate_successor", "add"),
            ("iterate_add_with_zero", "multiply"),
            ("iterate_multiply_with_one", "power"),
            # Recursive substitutions
            ("iterate_(iterate_(successor)_with_zero)", "multiply"),
            ("iterate_(iterate_(iterate_(successor)_with_zero)_with_one)", "power"),
            # Alternative recursive formats
            ("iterate_iterate_successor_with_zero", "multiply"),
            # The following special mappings
            ("specialize_divides", "is_even"),
            ("exists_(multiply)", "divides"),
            ("exists_multiply_with_one", "divides"),
            ("size_of_divides", "tau"),
            ("constant_zero", "zero"),
            ("constant_successor", "one"),
            ("specialize_successor", "one"),
            # Non-existent names should remain unchanged
            ("nonexistent", "nonexistent"),
            ("", ""),
            (" ", " "),
        ],
    )
    def test_normalize_name(self, input_name, expected):
        """Test the name normalization function with recursive concept substitution."""
        assert normalize_name(input_name) == expected


class TestEntityRetrieval:
    """Tests for entity retrieval functions."""

    def test_get_ground_truth_entity(self):
        """Test retrieving ground truth entities."""
        # Test direct canonical names
        assert get_ground_truth_entity("add") is not None
        assert get_ground_truth_entity("multiply") is not None
        assert get_ground_truth_entity("power") is not None

        # Test discovered names with the correct format
        assert get_ground_truth_entity("iterate_(successor)") is not None
        assert get_ground_truth_entity("iterate_(add_with_zero)") is not None
        assert get_ground_truth_entity("iterate_(multiply_with_one)") is not None

        # Test with alternative formats
        assert get_ground_truth_entity("iterate_successor") is not None

        # Test non-existent names
        assert get_ground_truth_entity("nonexistent") is None
        assert get_ground_truth_entity("") is None
        assert get_ground_truth_entity(" ") is None

    def test_is_ground_truth_entity(self):
        """Test checking if a name corresponds to a ground truth entity."""
        # Test canonical names
        assert is_ground_truth_entity("add") is True
        assert is_ground_truth_entity("multiply") is True
        assert is_ground_truth_entity("power") is True

        # Test discovered names with the correct format
        assert is_ground_truth_entity("iterate_(successor)") is True
        assert is_ground_truth_entity("iterate_(add_with_zero)") is True
        assert is_ground_truth_entity("iterate_(multiply_with_one)") is True

        # Test with alternative formats
        assert is_ground_truth_entity("iterate_successor") is True

        # Test non-existent names
        assert is_ground_truth_entity("nonexistent") is False
        assert is_ground_truth_entity("") is False
        assert is_ground_truth_entity(" ") is False

    def test_get_canonical_name(self):
        """Test getting canonical names for entities."""
        # Test canonical names
        assert get_canonical_name("add") == "add"
        assert get_canonical_name("multiply") == "multiply"
        assert get_canonical_name("power") == "power"

        # Test discovered names with the correct format
        assert get_canonical_name("iterate_(successor)") == "add"
        assert get_canonical_name("iterate_(add_with_zero)") == "multiply"
        assert get_canonical_name("iterate_(multiply_with_one)") == "power"

        # Test with alternative formats
        assert get_canonical_name("iterate_successor") == "add"

        # Test non-existent names
        assert get_canonical_name("nonexistent") is None
        assert get_canonical_name("") is None
        assert get_canonical_name(" ") is None


class TestEntityImplementation:
    """Tests for updating entity implementations."""

    def test_update_entity_implementation_with_impl(self, test_concept_class):
        """Test updating with implementation."""
        concept = test_concept_class(name="iterate_(successor)")

        assert (
            update_entity_implementation(
                concept, "iterate_(successor)", update_implementation=True
            )
            is True
        )
        assert concept.name == "add"  # Should be renamed to canonical name
        assert hasattr(
            concept, "computational_implementation"
        )  # Should have implementation

    def test_update_entity_implementation_without_impl(self, test_concept_class):
        """Test updating without implementation."""
        concept = test_concept_class(name="iterate_(successor)")

        assert (
            update_entity_implementation(
                concept, "iterate_(successor)", update_implementation=False
            )
            is True
        )
        assert concept.name == "add"  # Should be renamed to canonical name
        assert not hasattr(
            concept, "computational_implementation"
        )  # Should not have implementation

    def test_update_nonexistent_entity(self, test_concept_class):
        """Test updating a non-existent entity."""
        concept = test_concept_class(name="nonexistent")

        assert (
            update_entity_implementation(
                concept, "nonexistent", update_implementation=True
            )
            is False
        )
        assert concept.name == "nonexistent"  # Should not be renamed
        assert not hasattr(
            concept, "computational_implementation"
        )  # Should not have implementation


class TestRecursiveConcepts:
    """Tests for recursive concept applications."""

    @pytest.mark.parametrize(
        "input_name,expected",
        [
            ("iterate_(add_with_zero)", "multiply"),
            ("iterate_(iterate_(successor)_with_zero)", "multiply"),
            ("iterate_(iterate_successor_with_zero)", "multiply"),
            ("iterate_(iterate_successor)_with_zero", "multiply"),
            ("iterate_iterate_successor_with_zero", "multiply"),
            ("iterate_(iterate_(successor)_with_zero)_with_zero", "multiply"),
        ],
    )
    def test_recursive_concept_application(self, input_name, expected):
        """Test handling of recursive concept applications."""
        assert get_canonical_name(input_name) == expected
