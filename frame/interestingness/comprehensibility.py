"""Comprehensibility measure for mathematical concepts."""

import networkx as nx
from typing import Set
import os

from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.interestingness.base import Interestingness, InterestingnessScore

class Comprehensibility(Interestingness):
    """
    Measures how comprehensible a concept is based on its construction path.
    The score is the reciprocal of the number of concepts in the construction path.
    A lower number of concepts in the construction path means the concept is more comprehensible.
    """
    
    def _get_construction_concepts(self, node_id: str) -> Set[str]:
        """Get all concept nodes in the construction path of a node."""
        # Get all ancestors (nodes this node depends on)
        ancestors = nx.ancestors(self.knowledge_graph, node_id)
        
        # Filter to only concept nodes
        return {n for n in ancestors 
                if self.knowledge_graph.nodes[n]['node_type'] == NodeType.CONCEPT}
    
    def score_concept(self, concept_id: str) -> InterestingnessScore:
        """
        Score a concept's comprehensibility as 1/(number of concepts in construction path).
        
        Args:
            concept_id: The ID of the concept node to score
            
        Returns:
            InterestingnessScore with score and explanation
        """
        # Validate the node is a concept
        self._validate_node_type(concept_id, NodeType.CONCEPT)
        
        # Get all concepts in the construction path
        construction_concepts = self._get_construction_concepts(concept_id)
        num_concepts = len(construction_concepts)
        
        # Score is reciprocal of number of concepts (or 1 if no construction path)
        score = 1.0 if num_concepts == 0 else 1.0 / (num_concepts + 1)  # +1 to include self
        
        # Build explanation
        concept_name = self.knowledge_graph.nodes[concept_id]['entity'].name
        if num_concepts == 0:
            explanation = f"Concept '{concept_name}' is atomic (no construction path)"
        else:
            explanation = (f"Concept '{concept_name}' depends on {num_concepts} other concepts "
                         f"in its construction path")
            
        return InterestingnessScore(
            score=score,
            explanation=explanation,
            metadata={
                'num_construction_concepts': num_concepts,
                'construction_concepts': list(construction_concepts)
            }
        )
    
    def score_conjecture(self, conjecture_id: str) -> InterestingnessScore:
        """
        Score a conjecture's comprehensibility.
        Currently not implemented as the focus is on concept comprehensibility.
        
        Args:
            conjecture_id: The ID of the conjecture node to score
            
        Raises:
            NotImplementedError: This method is not implemented
        """
        raise NotImplementedError("Conjecture comprehensibility scoring not implemented")


def test_comprehensibility():
    """Test the comprehensibility measure."""
    # Use the specific graph file
    graph_path = '/home/gtsoukal/Projects/FRAME/data/graphs/test_graph_20250220_174536.dill'
    
    # Load graph and create measure
    graph = KnowledgeGraph.load(graph_path)
    measure = Comprehensibility(graph)
    
    # Test atomic concept
    concepts = graph.get_all_concepts()
    if not concepts:
        print("No concepts in graph")
        return
        
    atomic_concepts = [c for c in concepts if graph.in_degree(c) == 0]
    if atomic_concepts:
        score = measure.score_concept(atomic_concepts[0])
        print(f"\nTesting atomic concept:")
        print(f"Score: {score.score}")
        print(f"Explanation: {score.explanation}")
        assert score.score == 1.0, "Atomic concept should have score 1.0"
        assert score.metadata['num_construction_concepts'] == 0
        
    # Test constructed concept
    constructed_concepts = [c for c in concepts if graph.in_degree(c) > 0]
    if constructed_concepts:
        concept_id = constructed_concepts[0]
        score = measure.score_concept(concept_id)
        
        # Calculate expected score
        construction_concepts = {n for n in graph.ancestors(concept_id)
                               if graph.nodes[n]['node_type'] == NodeType.CONCEPT}
        expected_score = 1.0 / (len(construction_concepts) + 1)
        
        print(f"\nTesting constructed concept:")
        print(f"Score: {score.score}")
        print(f"Explanation: {score.explanation}")
        print(f"Construction concepts: {[graph.nodes[n]['entity'].name for n in construction_concepts]}")
        
        assert score.score == expected_score, "Score should be 1/(num_concepts + 1)"
        assert score.metadata['num_construction_concepts'] == len(construction_concepts)
        
    # Test invalid inputs
    try:
        measure.score_concept("nonexistent_concept")
        assert False, "Should raise ValueError for nonexistent concept"
    except ValueError:
        pass
        
    conjectures = graph.get_all_conjectures()
    if conjectures:
        try:
            measure.score_concept(conjectures[0])
            assert False, "Should raise ValueError for non-concept node"
        except ValueError:
            pass


if __name__ == '__main__':
    print("Testing Comprehensibility measure...")
    test_comprehensibility()
    print("All tests passed!") 