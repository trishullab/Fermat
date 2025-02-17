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

def main():
    """Run all production rule tests"""
    print("\n=== Running All Production Rule Tests ===")
    
    # Test MapIteration
    print("\nRunning MapIteration tests...")
    add_by_succ, add2 = test_map_iteration()
    
    # Test Compose
    print("\nRunning Compose tests...")
    add5 = test_compose()
    
    # Test Negate
    print("\nRunning Negate tests...")
    is_odd = test_negate()
    
    # Test Exists
    print("\nRunning Exists tests...")
    has_even_divisor = test_exists()
    
    # Test Match
    print("\nRunning Match tests...")
    square = test_match()
    
    print("\n=== All Tests Complete ===")

if __name__ == "__main__":
    main() 