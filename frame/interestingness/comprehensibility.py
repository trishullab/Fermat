"""Comprehensibility measure for mathematical concepts."""

import networkx as nx
from typing import Set, Dict, Any
import os

from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.interestingness.base import Interestingness, InterestingnessScore

class Comprehensibility(Interestingness):
    """Measures how comprehensible a concept or conjecture is based on its construction complexity.
    
    A concept is more comprehensible if it has fewer construction steps and uses simpler concepts.
    The comprehensibility score is calculated as 1/(1 + number of concepts in construction path).
    """
    
    def _get_construction_concepts(self, node_id: str) -> Set[str]:
        """Get all concepts used in the construction of an entity.
        
        Args:
            node_id: The ID of the node to get construction concepts for
            
        Returns:
            Set[str]: A set of concept IDs used in the construction
        """
        # Use NetworkX to find all predecessors (ancestors) in the graph
        # This will include all nodes that have a directed path to the given node
        try:
            # Get all predecessors
            all_predecessors = nx.ancestors(self.knowledge_graph, node_id)
            
            # Filter to only include concept nodes
            concept_predecessors = {
                pred for pred in all_predecessors 
                if self.knowledge_graph.nodes[pred].get('node_type') == NodeType.CONCEPT
            }
            
            return concept_predecessors
        except nx.NetworkXError:
            # Handle case where node doesn't exist or has no predecessors
            return set()
    
    def score_entity(self, entity_id: str) -> InterestingnessScore:
        """Score an entity (concept or conjecture) based on its comprehensibility.
        
        The comprehensibility score is calculated as 1/(1 + number of concepts in construction path).
        
        Args:
            entity_id: The ID of the entity to score
            
        Returns:
            InterestingnessScore: The comprehensibility score
            
        Raises:
            ValueError: If the entity ID is not found in the graph
        """
        if entity_id not in self.knowledge_graph.nodes:
            raise ValueError(f"Entity ID {entity_id} not found in graph")
        
        # Get all concepts used in the construction
        construction_concepts = self._get_construction_concepts(entity_id)
        num_construction_concepts = len(construction_concepts)
        
        # Calculate comprehensibility score
        # For atomic concepts (no construction concepts), score is 1.0
        # Otherwise, score decreases with the number of construction concepts
        score = 1.0 / (1.0 + num_construction_concepts)
        
        # Get the entity name for the explanation
        entity_name = self.knowledge_graph.nodes[entity_id]["entity"].name
        
        # Create explanation
        if num_construction_concepts == 0:
            explanation = f"{entity_name} is an atomic entity with no construction steps."
        else:
            explanation = f"{entity_name} is constructed using {num_construction_concepts} other concepts."
        
        # Return the score with metadata
        return InterestingnessScore(
            score=score,
            explanation=explanation,
            metadata={
                "num_construction_concepts": num_construction_concepts,
                "construction_concepts": list(construction_concepts)
            }
        )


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


def test_comprehensibility():
    """Test the comprehensibility measure on a simple test knowledge graph."""
    print("\nTesting Comprehensibility measure...")
    
    # Create a simple test graph
    graph, entity_ids = create_simple_test_graph()
    
    # Create the comprehensibility measure
    measure = Comprehensibility(graph)
    
    # Test comprehensibility measure on atomic concepts
    zero_id = entity_ids["zero_id"]
    zero_score = measure.score_entity(zero_id)
    print(f"Comprehensibility of zero: {zero_score.score}")
    print(f"Explanation: {zero_score.explanation}")
    
    # Test comprehensibility measure on constructed concepts
    addition_id = entity_ids["addition_id"]
    addition_score = measure.score_entity(addition_id)
    print(f"Comprehensibility of addition: {addition_score.score}")
    print(f"Explanation: {addition_score.explanation}")
    
    # Test comprehensibility measure on more complex concepts
    double_id = entity_ids["double_id"]
    double_score = measure.score_entity(double_id)
    print(f"Comprehensibility of double: {double_score.score}")
    print(f"Explanation: {double_score.explanation}")
    
    # Test comprehensibility measure on atomic predicate
    is_negative_id = entity_ids["is_negative_id"]
    is_negative_score = measure.score_entity(is_negative_id)
    print(f"Comprehensibility of is_negative: {is_negative_score.score}")
    print(f"Explanation: {is_negative_score.explanation}")
    
    # Test invalid inputs
    try:
        measure.score_entity("nonexistent_id")
        print("Error: Should have raised ValueError for invalid entity ID")
    except ValueError:
        print("Successfully caught ValueError for invalid entity ID")
    
    return True


if __name__ == "__main__":
    print("Testing Comprehensibility measure...")
    test_comprehensibility() 