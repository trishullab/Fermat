"""
Test suite for HR interestingness measures recreated with DSL primitives.

Each interestingness measure has its own test function that tests:
1. Core functionality (scoring entities)
2. Handling of different entity types
3. Error cases

This file tests the DSL primitive implementations of the HR interestingness measures.
"""

from frame.interestingness.learning.dsl_primitives import (
    recreate_comprehensibility,
    recreate_parsimony,
    HR_INTERESTINGNESS_FUNCTION
)

# Expected values for each test concept
# These represent the current behavior of the interestingness functions
# If the implementation changes, these values should be updated
EXPECTED_COMPREHENSIBILITY = {
    "zero_id": 1.0,
    "successor_id": 1.0,
    "addition_id": 0.5,
    "double_id": 0.3333333333333333,
    "is_negative_id": 1.0,
    "nonexistent_id": 1.0
}

EXPECTED_PARSIMONY = {
    "zero_id": 1.0,
    "successor_id": 1.0,
    "addition_id": 1.0,
    "double_id": 1.0,
    "is_negative_id": 1.0,
    "nonexistent_id": 1.0
}

# Combined scores are 0.5 * comprehensibility + 0.5 * parsimony
EXPECTED_COMBINED = {
    "zero_id": 1.0,
    "successor_id": 1.0,
    "addition_id": 0.75,
    "double_id": 0.6666666666666666,
    "is_negative_id": 1.0,
    "nonexistent_id": 1.0
}

def create_simple_test_graph():
    """Create a simple test knowledge graph with a few basic concepts.
    
    Returns:
        tuple: A tuple containing (graph, concept_ids_dict)
    """
    from frame.knowledge_base.knowledge_graph import KnowledgeGraph, ConstructionStep
    from frame.productions.concepts.map_iterate import MapIterateRule, zero_concept, create_successor_concept
    from frame.productions.concepts.match import MatchRule
    from frame.knowledge_base.entities import (
        Concept, ConceptType, ExampleStructure, ExampleType,
        Exists, Var, NatDomain, Equals, Zero, Nat
    )
    from datetime import datetime
    
    # Initialize knowledge graph
    graph = KnowledgeGraph()
    
    # Initialize rules
    map_iterate = MapIterateRule()
    match = MatchRule()
    
    # Create and add zero concept
    zero_id = graph.add_concept(zero_concept)
    
    # Create and add successor concept
    successor = create_successor_concept()
    successor_id = graph.add_concept(successor)
    
    # Create addition as fold over successor
    addition = map_iterate.apply(successor)
    addition.name = "addition"
    addition_id = graph.add_concept(addition, 
        ConstructionStep(map_iterate, [successor_id], {}, datetime.now()))
    
    # Add examples for addition
    addition.add_example((2, 3, 5))
    addition.add_example((0, 5, 5))
    addition.add_example((1, 0, 1))
    
    # Create double from addition using match
    double = match.apply(addition, indices_to_match=[0, 1])
    double.name = "double"  # x + x = 2x
    double_id = graph.add_concept(double,
        ConstructionStep(match, [addition_id], {"indices_to_match": [0, 1]}, datetime.now()))
    
    # Add examples for double
    double.add_example((2, 4))
    double.add_example((3, 6))
    double.add_example((4, 8))
    
    # Create a simple predicate concept for negative numbers
    is_negative = Concept(
        name="is_negative",
        description="Represents negative numbers",
        # Use a simple lambda for symbolic definition
        symbolic_definition=lambda x: x < 0,
        computational_implementation=lambda x: x < 0,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC,),
            input_arity=1
        )
    )
    # Add examples of negative numbers
    is_negative.add_example((-1,))
    is_negative.add_example((-5,))
    # Add non-examples (non-negative numbers)
    is_negative.add_nonexample((0,))
    is_negative.add_nonexample((5,))
    
    is_negative_id = graph.add_concept(is_negative)
    
    # Return the graph and important node IDs
    return graph, {
        "zero_id": zero_id,
        "successor_id": successor_id,
        "addition_id": addition_id,
        "double_id": double_id,
        "is_negative_id": is_negative_id
    }

def test_recreate_comprehensibility():
    """Test the recreate_comprehensibility function on a simple test knowledge graph."""
    print("\nTesting recreate_comprehensibility function...")
    
    # Create a simple test graph
    graph, entity_ids = create_simple_test_graph()
    
    # Verification flag to track test success
    all_tests_passed = True
    
    # Test all concepts and check against expected values
    for entity_name, entity_id in entity_ids.items():
        actual_score = recreate_comprehensibility(entity_id, graph)
        expected_score = EXPECTED_COMPREHENSIBILITY[entity_name]
        
        # Check if scores match (use approximation for floating point)
        is_match = abs(actual_score - expected_score) < 0.0001
        
        # Print results
        print(f"Comprehensibility of {entity_name}: expected={expected_score}, actual={actual_score}, match={is_match}")
        
        # Record test failure
        if not is_match:
            all_tests_passed = False
            print(f"× FAILED: Value mismatch for {entity_name}")
    
    # Test for nonexistent entity
    nonexistent_score = recreate_comprehensibility("nonexistent_id", graph)
    expected_score = EXPECTED_COMPREHENSIBILITY["nonexistent_id"]
    is_match = abs(nonexistent_score - expected_score) < 0.0001
    
    print(f"Comprehensibility of nonexistent entity: expected={expected_score}, actual={nonexistent_score}, match={is_match}")
    
    if not is_match:
        all_tests_passed = False
        print(f"× FAILED: Value mismatch for nonexistent entity")
    
    # Final test result
    if all_tests_passed:
        print("✓ All comprehensibility tests passed")
    else:
        print("× Some comprehensibility tests failed")
        
    # This assertion will fail if any test failed
    assert all_tests_passed, "One or more comprehensibility tests failed"
    
    return all_tests_passed

def test_recreate_parsimony():
    """Test the recreate_parsimony function on a simple test knowledge graph."""
    print("\nTesting recreate_parsimony function...")
    
    # Create a simple test graph
    graph, entity_ids = create_simple_test_graph()
    
    # Verification flag to track test success
    all_tests_passed = True
    
    # Test all concepts and check against expected values
    for entity_name, entity_id in entity_ids.items():
        actual_score = recreate_parsimony(entity_id, graph)
        expected_score = EXPECTED_PARSIMONY[entity_name]
        
        # Check if scores match (use approximation for floating point)
        is_match = abs(actual_score - expected_score) < 0.0001
        
        # Print results
        print(f"Parsimony of {entity_name}: expected={expected_score}, actual={actual_score}, match={is_match}")
        
        # Record test failure
        if not is_match:
            all_tests_passed = False
            print(f"× FAILED: Value mismatch for {entity_name}")
    
    # Test for nonexistent entity
    nonexistent_score = recreate_parsimony("nonexistent_id", graph)
    expected_score = EXPECTED_PARSIMONY["nonexistent_id"]
    is_match = abs(nonexistent_score - expected_score) < 0.0001
    
    print(f"Parsimony of nonexistent entity: expected={expected_score}, actual={nonexistent_score}, match={is_match}")
    
    if not is_match:
        all_tests_passed = False
        print(f"× FAILED: Value mismatch for nonexistent entity")
    
    # Final test result
    if all_tests_passed:
        print("✓ All parsimony tests passed")
    else:
        print("× Some parsimony tests failed")
        
    # This assertion will fail if any test failed
    assert all_tests_passed, "One or more parsimony tests failed"
    
    return all_tests_passed

def test_hr_function():
    """Test the combined HR_INTERESTINGNESS_FUNCTION on a simple test knowledge graph."""
    print("\nTesting HR_INTERESTINGNESS_FUNCTIONE...")
    
    # Create a simple test graph
    graph, entity_ids = create_simple_test_graph()
    
    # Verification flag to track test success
    all_tests_passed = True
    
    # Test all concepts and check against expected values
    for entity_name, entity_id in entity_ids.items():
        actual_score = HR_INTERESTINGNESS_FUNCTION(entity_id, graph)
        expected_score = EXPECTED_COMBINED[entity_name]
        
        # Check if scores match (use approximation for floating point)
        is_match = abs(actual_score - expected_score) < 0.0001
        
        # Calculate components for debugging
        comprehensibility = recreate_comprehensibility(entity_id, graph)
        parsimony = recreate_parsimony(entity_id, graph)
        applicability = recreate_applicability(entity_id, graph)
        novelty = recreate_novelty(entity_id, graph)
        productivity = recreate_productivity(entity_id, graph)
        num_conjectures_appearing = recreate_num_conjectures_appearing(entity_id, graph)
        manual_combined = 0.5 * comprehensibility + 0.5 * parsimony
        
        # Print results
        print(f"{entity_name}: expected={expected_score}, actual={actual_score}, match={is_match}")
        print(f"  Components: Comprehensibility={comprehensibility}, Parsimony={parsimony}")
        print(f"  Manual calculation: {manual_combined}")
        
        # Record test failure
        if not is_match:
            all_tests_passed = False
            print(f"× FAILED: Value mismatch for {entity_name}")
    
    # Test with invalid entity ID
    nonexistent_score = HR_INTERESTINGNESS_FUNCTION("nonexistent_id", graph)
    expected_score = EXPECTED_COMBINED["nonexistent_id"]
    is_match = abs(nonexistent_score - expected_score) < 0.0001
    
    print(f"Combined score for nonexistent entity: expected={expected_score}, actual={nonexistent_score}, match={is_match}")
    
    if not is_match:
        all_tests_passed = False
        print(f"× FAILED: Value mismatch for nonexistent entity")
    
    # Final test result
    if all_tests_passed:
        print("✓ All combined function tests passed")
    else:
        print("× Some combined function tests failed")
        
    # This assertion will fail if any test failed
    assert all_tests_passed, "One or more combined function tests failed"
    
    return all_tests_passed

def main():
    """Run all interestingness measure tests"""
    print("\n=== Running All HR Interestingness Tests (DSL Primitives) ===")

    # Test Comprehensibility
    print("\nRunning Comprehensibility tests...")
    comprehensibility_passed = test_recreate_comprehensibility()

    # Test Parsimony
    print("\nRunning Parsimony tests...")
    parsimony_passed = test_recreate_parsimony()
    
    # Test Combined Function
    print("\nRunning Combined Function tests...")
    combined_passed = test_hr_function()

    # Overall result
    all_passed = comprehensibility_passed and parsimony_passed and combined_passed
    print("\n=== Test Results Summary ===")
    print(f"Comprehensibility tests: {'PASSED' if comprehensibility_passed else 'FAILED'}")
    print(f"Parsimony tests: {'PASSED' if parsimony_passed else 'FAILED'}")
    print(f"Combined function tests: {'PASSED' if combined_passed else 'FAILED'}")
    print(f"Overall result: {'PASSED' if all_passed else 'FAILED'}")
    
    # This will raise an AssertionError if any test failed
    assert all_passed, "One or more test types failed"
    
    print("\n=== All Tests Complete ===")


if __name__ == "__main__":
    main() 