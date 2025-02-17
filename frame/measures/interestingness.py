from abc import ABC, abstractmethod
from typing import Any, Dict, List, Union
from dataclasses import dataclass
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, ConceptNode, ConjectureNode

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
    def score_concept(self, concept: ConceptNode) -> InterestingnessScore:
        """
        Score how interesting a concept is.
        
        Args:
            concept: The concept to score
            
        Returns:
            InterestingnessScore with score and explanation
        """
        pass
    
    @abstractmethod
    def score_conjecture(self, conjecture: ConjectureNode) -> InterestingnessScore:
        """
        Score how interesting a conjecture is.
        
        Args:
            conjecture: The conjecture to score
            
        Returns:
            InterestingnessScore with score and explanation
        """
        pass

class Utility(Interestingness):
    """
    Measures interestingness based on utility/usefulness.
    For concepts:
    - How many theorems use this concept?
    - How central is it in the knowledge graph?
    - How many other concepts build on it?
    
    For conjectures:
    - How many concepts does it connect?
    - How fundamental are the concepts it relates?
    - How useful would it be if proven?
    """
    
    def score_concept(self, concept: ConceptNode) -> InterestingnessScore:
        # TODO: Implement utility scoring for concepts
        # This should consider:
        # - Number of theorems using the concept
        # - Centrality in knowledge graph
        # - Number of derived concepts
        raise NotImplementedError()
    
    def score_conjecture(self, conjecture: ConjectureNode) -> InterestingnessScore:
        # TODO: Implement utility scoring for conjectures
        # This should consider:
        # - Number of concepts connected
        # - Importance of related concepts
        # - Potential applications if proven
        raise NotImplementedError()

class Novelty(Interestingness):
    """
    Measures interestingness based on novelty/uniqueness.
    For concepts:
    - How different is it from existing concepts?
    - Does it represent a new type of mathematical object?
    - Does it combine ideas in a new way?
    
    For conjectures:
    - Does it relate previously unconnected areas?
    - Does it suggest a new type of relationship?
    - Is the statement surprising?
    """
    
    def score_concept(self, concept: ConceptNode) -> InterestingnessScore:
        # TODO: Implement novelty scoring for concepts
        # This should consider:
        # - Similarity to existing concepts
        # - Uniqueness of structure
        # - Innovation in combination
        raise NotImplementedError()
    
    def score_conjecture(self, conjecture: ConjectureNode) -> InterestingnessScore:
        # TODO: Implement novelty scoring for conjectures
        # This should consider:
        # - Unexpectedness of relationship
        # - Distance between concepts in knowledge graph
        # - Structural novelty
        raise NotImplementedError()

class Difficulty(Interestingness):
    """
    Measures interestingness based on difficulty/complexity.
    For concepts:
    - How complex is the definition?
    - How hard is it to understand?
    - How sophisticated are the examples?
    
    For conjectures:
    - How hard is it to prove?
    - How many failed proof attempts?
    - What techniques might be needed?
    """
    
    def score_concept(self, concept: ConceptNode) -> InterestingnessScore:
        # TODO: Implement difficulty scoring for concepts
        # This should consider:
        # - Complexity of logical formula
        # - Number of variables/quantifiers
        # - Sophistication of examples
        raise NotImplementedError()
    
    def score_conjecture(self, conjecture: ConjectureNode) -> InterestingnessScore:
        # TODO: Implement difficulty scoring for conjectures
        # This should consider:
        # - Proof attempt history
        # - Complexity of statement
        # - Required mathematical machinery
        raise NotImplementedError()