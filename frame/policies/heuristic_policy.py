"""Heuristic policy implementation for the FRAME system.

This policy uses domain-specific heuristics to generate actions directly
from the knowledge graph without requiring enumeration of all valid actions.
"""

from typing import List, Dict, Any, Optional, Union, Tuple
import numpy as np

from frame.policies.base import Policy
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.environments.math_env import ValidAction
from frame.productions.base import ProductionRule
from frame.interestingness.base import Interestingness


class HeuristicPolicy(Policy):
    """
    Policy that uses domain-specific heuristics to generate actions.
    
    This policy demonstrates how to implement a policy that doesn't require
    enumeration of all valid actions, which is useful when the action space
    is too large to enumerate completely.
    """
    
    def __init__(self, 
                rules: List[ProductionRule] = None, 
                interestingness_measures: List[Interestingness] = None,
                exploration_rate: float = 0.1,
                **kwargs):
        """
        Initialize the heuristic policy.
        
        Args:
            rules: List of available production rules
            interestingness_measures: List of interestingness measures to evaluate concepts
            exploration_rate: Probability of selecting random concepts instead of most interesting
            **kwargs: Additional parameters
        """
        # This policy does not require enumeration of all valid actions
        super().__init__(requires_enumeration=False, **kwargs)
        self.rules = rules or []
        self.interestingness_measures = interestingness_measures or []
        self.exploration_rate = exploration_rate
        
        # Action history for learning
        self.action_history = []
        
    def set_rules(self, rules: List[ProductionRule]) -> None:
        """Set the available production rules."""
        self.rules = rules
        
    def set_interestingness_measures(self, measures: List[Interestingness]) -> None:
        """Set the interestingness measures."""
        self.interestingness_measures = measures
    
    def select_action(self, 
                     graph: KnowledgeGraph, 
                     valid_actions: Optional[List[ValidAction]] = None) -> Optional[ValidAction]:
        """
        Generate an action directly from the graph using heuristics.
        
        Args:
            graph: Current knowledge graph state
            valid_actions: Ignored for this policy
            
        Returns:
            A ValidAction object or None
        """
        # If we have no rules, we can't generate actions
        if not self.rules:
            return None
            
        # Use heuristics to select a rule and inputs
        return self._generate_action(graph)
    
    def _generate_action(self, graph: KnowledgeGraph) -> Optional[ValidAction]:
        """
        Generate an action directly from the graph using heuristics.
        
        Args:
            graph: Current knowledge graph state
            
        Returns:
            A ValidAction object or None
        """
        # Select a rule first (randomly for now)
        rule_idx = self.rng.randint(0, len(self.rules))
        rule = self.rules[rule_idx]
        
        # Get the required input types for this rule
        required_input_types = rule.get_required_input_types()
        
        # If no input types are required, we can't generate an action
        if not required_input_types:
            return None
        
        # Get the most interesting concepts based on the required types
        selected_entities = self._select_interesting_entities(graph, required_input_types)
        
        # If we don't have enough entities, we can't generate an action
        if len(selected_entities) < len(required_input_types):
            return None
        
        # Get valid parameterizations for these inputs
        valid_params_list = rule.get_valid_parameterizations(*selected_entities)
        
        # If no valid parameterizations, we can't generate an action
        if not valid_params_list:
            return None
        
        # Select a random parameterization
        params = valid_params_list[self.rng.randint(0, len(valid_params_list))]
        
        # Create a ValidAction
        return ValidAction(
            rule_idx=rule_idx,
            input_nodes=[entity.id for entity in selected_entities],
            params=params
        )
    
    def _select_interesting_entities(self, graph: KnowledgeGraph, required_types: List[str]) -> List[Any]:
        """
        Select the most interesting entities from the graph based on required types.
        
        Args:
            graph: Current knowledge graph state
            required_types: List of required entity types
            
        Returns:
            List of entity objects, ordered by interestingness
        """
        selected_entities = []
        
        for entity_type in required_types:
            # Get all entities of this type
            if entity_type == "Concept":
                entities = graph.get_all_concepts()
            elif entity_type == "Conjecture":
                entities = graph.get_all_conjectures()
            else:
                entities = []
                
            # If we don't have any entities of this type, return what we have so far
            if not entities:
                return selected_entities
                
            # Random exploration: sometimes select random entities
            if self.rng.random() < self.exploration_rate:
                # Select a random entity
                entity = entities[self.rng.randint(0, len(entities))]
                selected_entities.append(entity)
                continue
            
            # Score entities based on interestingness measures
            entity_scores = self._score_entities(graph, entities, entity_type)
            
            # If we have no scores, select randomly
            if not entity_scores:
                entity = entities[self.rng.randint(0, len(entities))]
                selected_entities.append(entity)
                continue
                
            # Select the most interesting entity
            max_score_idx = np.argmax(entity_scores)
            selected_entities.append(entities[max_score_idx])
            
        return selected_entities
    
    def _score_entities(self, graph: KnowledgeGraph, entities: List[Any], entity_type: str) -> List[float]:
        """
        Score entities based on interestingness measures.
        
        Args:
            graph: Current knowledge graph state
            entities: List of entities to score
            entity_type: Type of entities ("Concept" or "Conjecture")
            
        Returns:
            List of scores for each entity
        """
        # If we have no interestingness measures, return random scores
        if not self.interestingness_measures:
            return self.rng.random(size=len(entities))
            
        # Calculate scores for each entity using all measures
        scores = np.zeros(len(entities))
        
        for i, entity in enumerate(entities):
            entity_score = 0.0
            
            # Apply each interestingness measure
            for measure in self.interestingness_measures:
                try:
                    if entity_type == "Concept":
                        score = measure.score_concept(entity.id)
                    elif entity_type == "Conjecture":
                        score = measure.score_conjecture(entity.id)
                    else:
                        continue
                        
                    entity_score += score.score
                except (NotImplementedError, Exception):
                    continue
                    
            scores[i] = entity_score
            
        # If all scores are zero, use random scores
        if np.all(scores == 0):
            return self.rng.random(size=len(entities))
            
        return scores
    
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
            action: Action that was taken
            reward: Reward received
            next_graph: Resulting knowledge graph state
            done: Whether the episode is done
        """
        # Record the action and its outcome for learning
        self.action_history.append({
            'action': action,
            'reward': reward,
            'done': done
        }) 