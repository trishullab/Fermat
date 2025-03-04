"""Base classes for interestingness measures."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Union
from dataclasses import dataclass

from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType

@dataclass
class InterestingnessScore:
    """Score and explanation for an interestingness measure."""
    score: float  # 0 to 1
    explanation: str
    metadata: Dict[str, Any]

class Interestingness(ABC):
    """Abstract base class for interestingness measures."""
    
    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.knowledge_graph = knowledge_graph
    
    @abstractmethod
    def score_concept(self, concept_id: str) -> InterestingnessScore:
        """
        Score how interesting a concept is.
        
        Args:
            concept_id: The ID of the concept node to score
            
        Returns:
            InterestingnessScore with score and explanation
        
        Raises:
            ValueError: If the node is not found or is not a concept
        """
        pass
    
    @abstractmethod
    def score_conjecture(self, conjecture_id: str) -> InterestingnessScore:
        """
        Score how interesting a conjecture is.
        
        Args:
            conjecture_id: The ID of the conjecture node to score
            
        Returns:
            InterestingnessScore with score and explanation
            
        Raises:
            ValueError: If the node is not found or is not a conjecture
        """
        pass
    
    def _validate_node_type(self, node_id: str, expected_type: NodeType) -> None:
        """Helper to validate a node exists and has the expected type."""
        if node_id not in self.knowledge_graph:
            raise ValueError(f"Node {node_id} not found in graph")
            
        node_data = self.knowledge_graph.nodes[node_id]
        if node_data['node_type'] != expected_type:
            raise ValueError(f"Node {node_id} is not a {expected_type.value}")