"""Base policy interface for the FRAME system.

All policies should inherit from the Policy class and implement the required methods.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union, Tuple
import numpy as np

from frame.knowledge_base.knowledge_graph import KnowledgeGraph
from frame.environments.math_env import ValidAction


class Policy(ABC):
    """Abstract base class for policies that guide the mathematical discovery process."""
    
    def __init__(self, requires_enumeration: bool = True, **kwargs):
        """
        Initialize the policy with optional parameters.
        
        Args:
            requires_enumeration: Whether this policy requires enumerated valid actions
                                 or can generate actions directly from the graph
            **kwargs: Additional parameters
        """
        self.rng = np.random.RandomState()
        self.requires_enumeration = requires_enumeration
    
    def set_rng(self, rng: np.random.RandomState) -> None:
        """Set the random number generator for reproducibility."""
        self.rng = rng
    
    def set_rules(self, rules: List) -> None:
        """
        Set the production rules available to the policy.
        
        This method should be implemented by subclasses that need to know
        about the available production rules.
        
        Args:
            rules: List of production rules
        """
        pass
    
    @abstractmethod
    def select_action(self, 
                     graph: KnowledgeGraph, 
                     valid_actions: Optional[List[ValidAction]] = None) -> Union[int, ValidAction, None]:
        """
        Select an action based on the current state and optionally valid actions.
        
        Args:
            graph: Current knowledge graph state
            valid_actions: List of valid actions that can be taken (may be None for non-enumerated policies)
            
        Returns:
            - If requires_enumeration=True: Index of the selected action or None
            - If requires_enumeration=False: A ValidAction object or None
        """
        pass
    
    def update(self, 
              graph: KnowledgeGraph, 
              action: Union[int, ValidAction], 
              reward: float, 
              next_graph: KnowledgeGraph, 
              done: bool) -> None:
        """
        Update the policy based on the observed transition.
        
        Args:
            graph: Previous knowledge graph state
            action: Action that was taken (index or ValidAction object)
            reward: Reward received
            next_graph: Resulting knowledge graph state
            done: Whether the episode is done
        """
        # Default implementation does nothing
        pass
        
    def can_generate_actions(self) -> bool:
        """
        Return whether this policy can generate actions without enumeration.
        
        Returns:
            True if the policy can generate actions directly from the graph,
            False if it requires enumerated valid actions
        """
        return not self.requires_enumeration 