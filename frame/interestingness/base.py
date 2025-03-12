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
    def score_entity(self, entity_id: str) -> InterestingnessScore:
        """
        Score an entity (concept or conjecture) based on the interestingness measure.
        
        Args:
            entity_id: The ID of the entity node to score
            
        Returns:
            InterestingnessScore with score, explanation, and metadata
            
        Raises:
            ValueError: If the entity ID is not found in the graph
        """
        pass
    
    def _validate_node_type(self, node_id: str, expected_type: NodeType) -> None:
        """
        Validate that a node exists and has the expected type.
        
        Args:
            node_id: The ID of the node to validate
            expected_type: The expected node type
            
        Raises:
            ValueError: If the node does not exist or has the wrong type
        """
        if node_id not in self.knowledge_graph.nodes:
            raise ValueError(f"Node ID {node_id} not found in knowledge graph")
        
        node_type = self.knowledge_graph.nodes[node_id]['node_type']
        if node_type != expected_type:
            raise ValueError(f"Node {node_id} has type {node_type}, expected {expected_type}")