"""
Test suite for production rules and their example transformations.

Each production rule has its own test class that tests both:
1. Core functionality (rule application, translations)
2. Example transformations

The tests for each production rule are in their respective files.
This file serves as a central point to run all tests.
"""

from frame.productions.concepts.map_iterate import test_map_iteration
from frame.productions.concepts.compose import test_compose
from frame.productions.concepts.negate import test_negate
from frame.productions.concepts.exists import test_exists
from frame.productions.concepts.match import test_match
from frame.productions.concepts.specialize import test_specialize
from frame.productions.concepts.size import test_size
from frame.productions.concepts.forall import test_forall
from frame.productions.conjectures.equivalence import test_equivalence
from frame.productions.conjectures.implication import test_implication
from frame.productions.conjectures.nonexistence import test_nonexistence
from frame.productions.conjectures.applicability import test_applicability
from frame.productions.concepts.constant import test_constant


def main():
    """Run all production rule tests"""
    print("\n=== Running All Production Rule Tests ===")

    print("\n=== Testing Concept Production Rules ===")

    # Test MapIteration
    print("\nRunning MapIteration tests...")
    test_map_iteration()

    # Test Compose
    print("\nRunning Compose tests...")
    test_compose()

    # Test Negate
    print("\nRunning Negate tests...")
    test_negate()

    # Test Exists
    print("\nRunning Exists tests...")
    test_exists()

    # Test Match
    print("\nRunning Match tests...")
    test_match()

    # Test Specialize
    print("\nRunning Specialize tests...")
    test_specialize()

    print("\n=== Testing Conjecture Production Rules ===")

    # Test Equivalence
    print("\nRunning Equivalence tests...")
    test_equivalence()

    # Test Implication
    print("\nRunning Implication tests...")
    test_implication()

    # Test Nonexistence
    print("\nRunning Nonexistence tests...")
    test_nonexistence()

    # Test Applicability
    print("\nRunning Applicability tests...")
    test_applicability()

    # Test Constant
    print("\nRunning Constant tests...")
    test_constant()

    print("\nRunning Size tests...")
    test_size()

    print("\nRunning Forall tests...")
    test_forall()

    print("\n=== All Tests Complete ===")


if __name__ == "__main__":
    main()
