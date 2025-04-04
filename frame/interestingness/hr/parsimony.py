"""Parsimony measure for mathematical concepts.

This module implements a parsimony measure that evaluates concepts based on
the length of their component types. Simpler concepts with fewer component types
are considered more parsimonious.
"""

from typing import Set
import networkx as nx

from frame.interestingness.base import Interestingness, InterestingnessScore
from frame.knowledge_base.knowledge_graph import NodeType, KnowledgeGraph
from frame.knowledge_base.entities import ConceptType

# Note(George; 3/11): This does not exactly reflect how it is done in HR, because the # of examples matters too. But I think in our case this won't be useful
class Parsimony(Interestingness):
    """Measures how parsimonious a concept is based on the length of its component types.
    
    A concept is more parsimonious if it has fewer component types.
    The parsimony score is calculated as 1/(1 + number of component types).
    """
    
    def score_entity(self, entity_id: str) -> InterestingnessScore:
        """Score an entity (concept only) based on its parsimony.
        
        The parsimony score is calculated as 1/(1 + number of component types).
        
        Args:
            entity_id: The ID of the entity to score
            
        Returns:
            InterestingnessScore: The parsimony score
            
        Raises:
            ValueError: If the entity ID is not found in the graph or is not a concept
        """
        if entity_id not in self.knowledge_graph.nodes:
            raise ValueError(f"Entity ID {entity_id} not found in graph")
        
        # Get the node type and entity
        node_data = self.knowledge_graph.nodes[entity_id]
        node_type = node_data.get("node_type")
        entity = node_data.get("entity")
        
        # Check if the entity is a concept
        if node_type != NodeType.CONCEPT:
            if node_type == NodeType.CONJECTURE:
                raise ValueError("Parsimony measure is only applicable to concepts, not conjectures")
            else:
                raise ValueError(f"Entity {entity_id} is not a concept (type: {node_type})")
        
        # Get the component types from the concept's example structure
        component_types = entity.examples.example_structure.component_types
        num_component_types = len(component_types)
        
        # Calculate parsimony score
        # For concepts with fewer component types, score is higher
        score = 1.0 / (1.0 + num_component_types)
        
        # Get the entity name for the explanation
        entity_name = entity.name
        
        # Create explanation
        if num_component_types == 0:
            explanation = f"{entity_name} has no component types, making it maximally parsimonious."
        elif num_component_types == 1:
            explanation = f"{entity_name} has 1 component type, making it very parsimonious."
        else:
            explanation = f"{entity_name} has {num_component_types} component types."
        
        # Return the score with metadata
        return InterestingnessScore(
            score=score,
            explanation=explanation,
            metadata={
                "num_component_types": num_component_types,
                "component_types": [str(ct) for ct in component_types]
            }
        )


# Import the create_simple_test_graph function from comprehensibility.py
from frame.interestingness.hr.comprehensibility import create_simple_test_graph


def test_parsimony():
    """Test the parsimony measure on a simple test knowledge graph."""
    print("\nTesting Parsimony measure...")
    
    # Create a simple test graph
    graph, entity_ids = create_simple_test_graph()
    
    # Create the parsimony measure
    measure = Parsimony(graph)
    
    # Test parsimony measure on atomic concepts
    zero_id = entity_ids["zero_id"]
    zero_score = measure.score_entity(zero_id)
    print(f"Parsimony of zero: {zero_score.score}")
    print(f"Explanation: {zero_score.explanation}")
    
    # Test parsimony measure on constructed concepts
    addition_id = entity_ids["addition_id"]
    addition_score = measure.score_entity(addition_id)
    print(f"Parsimony of addition: {addition_score.score}")
    print(f"Explanation: {addition_score.explanation}")
    
    # Test parsimony measure on more complex concepts
    double_id = entity_ids["double_id"]
    double_score = measure.score_entity(double_id)
    print(f"Parsimony of double: {double_score.score}")
    print(f"Explanation: {double_score.explanation}")
    
    # Test parsimony measure on predicate
    is_negative_id = entity_ids["is_negative_id"]
    is_negative_score = measure.score_entity(is_negative_id)
    print(f"Parsimony of is_negative: {is_negative_score.score}")
    print(f"Explanation: {is_negative_score.explanation}")
    
    # Test invalid inputs
    try:
        measure.score_entity("nonexistent_id")
        print("Error: Should have raised ValueError for invalid entity ID")
    except ValueError as e:
        print(f"Successfully caught ValueError for invalid entity ID: {e}")
    
    # Test with a conjecture (create a mock conjecture node)
    from frame.knowledge_base.entities import Conjecture
    from frame.knowledge_base.knowledge_graph import NodeType
    
    # Create a mock conjecture
    mock_conjecture = Conjecture(
        name="mock_conjecture",
        description="A mock conjecture for testing",
        symbolic_definition=lambda: None
    )
    
    # Add the mock conjecture to the graph
    conjecture_id = "mock_conjecture_id"
    graph.add_node(
        conjecture_id,
        entity=mock_conjecture,
        node_type=NodeType.CONJECTURE
    )
    
    # Test parsimony measure on the conjecture (should raise ValueError)
    try:
        measure.score_entity(conjecture_id)
        print("Error: Should have raised ValueError for conjecture")
    except ValueError as e:
        print(f"Successfully caught ValueError for conjecture: {e}")
    
    return True


if __name__ == "__main__":
    print("Testing Parsimony measure...")
    test_parsimony() 