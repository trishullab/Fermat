"""
Test suite for interestingness measures.

Each interestingness measure has its own test function that tests:
1. Core functionality (scoring entities)
2. Handling of different entity types
3. Error cases

The tests for each interestingness measure are in their respective files.
This file serves as a central point to run all tests.
"""

from frame.interestingness.hr.comprehensibility import test_comprehensibility
from frame.interestingness.hr.parsimony import test_parsimony

# Note(George; 3/13): Not really a test, mostly just run to make sure there's no errors presently.
def main():
    """Run all interestingness measure tests"""
    print("\n=== Running All Interestingness Measure Tests ===")

    # Test Comprehensibility
    print("\nRunning Comprehensibility tests...")
    test_comprehensibility()

    # Test Parsimony
    print("\nRunning Parsimony tests...")
    test_parsimony()

    print("\n=== All Tests Complete ===")


if __name__ == "__main__":
    main() 