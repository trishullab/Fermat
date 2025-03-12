"""Heuristic policy implementation for the FRAME system.

This policy uses domain-specific heuristics to generate actions directly
from the knowledge graph without requiring enumeration of all valid actions.
"""

from typing import List, Dict, Any, Optional, Union, Tuple, Set
import numpy as np
from collections import defaultdict

from frame.policies.base import Policy
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.environments.math_env import ValidAction, MathEnv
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
                interestingness_weights: List[float] = None,
                top_k_concepts: int = 5,
                temperature: float = 1.0,
                **kwargs):
        """
        Initialize the heuristic policy.
        
        Args:
            rules: List of available production rules
            interestingness_measures: List of interestingness measures to evaluate concepts
            interestingness_weights: Weights for each interestingness measure (must match number of measures)
            top_k_concepts: Number of top concepts to consider for production rules
            temperature: Temperature for sampling (higher = more uniform)
            **kwargs: Additional parameters
        """
        # This policy does not require enumeration of all valid actions
        super().__init__(requires_enumeration=False, **kwargs)
        self.rules = rules or []
        assert interestingness_measures is not None, "interestingness_measures must be provided"
        self.interestingness_measures = interestingness_measures
        
        # Set weights for interestingness measures
        if interestingness_weights:
            self.interestingness_weights = interestingness_weights
            assert len(self.interestingness_weights) == len(self.interestingness_measures), "interestingness_weights must match number of measures"
        else:
            # Default to equal weights if not provided or length mismatch
            self.interestingness_weights = [1.0 / len(self.interestingness_measures)] * len(self.interestingness_measures) if self.interestingness_measures else []
        
        assert top_k_concepts > 0, "top_k_concepts must be greater than 0"
        self.top_k_concepts = top_k_concepts
        self.temperature = temperature
        
        # Action history for learning
        self.action_history = []
        
    def set_rules(self, rules: List[ProductionRule]) -> None:
        """Set the available production rules."""
        self.rules = rules
        
    def select_action(self, env: MathEnv) -> Optional[ValidAction]:
        """
        Generate an action directly from the graph using heuristics.
        
        The approach:
        1. Sample k concepts according to interestingness
        2. Find valid rule applications among those concepts
        3. Sample a rule name randomly from the valid options
        4. Sample a valid action randomly for the selected rule
        
        Args:
            env: The math environment containing the current state
            
        Returns:
            A ValidAction object or None
        """
        # Extract the knowledge graph from the environment
        graph = env.graph
        
        # If we have no rules, we can't generate actions
        if not self.rules:
            return None
            
        # Initialize interestingness measures with the current graph if needed
        for i, measure in enumerate(self.interestingness_measures):
            if not hasattr(measure, 'knowledge_graph') or measure.knowledge_graph is None:
                measure.knowledge_graph = graph
            elif measure.knowledge_graph != graph:
                # Update the graph if it has changed
                measure.knowledge_graph = graph
        
        # Get all concepts and conjectures from the graph
        all_concepts = graph.get_all_concepts()
        all_conjectures = graph.get_all_conjectures()
        
        # If we don't have any concepts, we can't generate actions
        if not all_concepts:
            return None
        
        # 1. Sample k concepts according to interestingness
        sampled_concepts = self._sample_interesting_concepts(graph, all_concepts, self.top_k_concepts)
        
        # If we couldn't sample any concepts, we can't generate actions
        if not sampled_concepts:
            return None
        
        # 2. Find valid rule applications among those concepts
        valid_actions_by_rule = self._find_valid_actions(env, graph, sampled_concepts, all_conjectures)
        
        # If we don't have any valid actions, we can't generate an action
        if not valid_actions_by_rule:
            return None
        
        # 3. Sample a rule name randomly from the valid options
        rule_names = list(valid_actions_by_rule.keys())
        selected_rule_name = rule_names[self.rng.randint(0, len(rule_names))]
        valid_actions = valid_actions_by_rule[selected_rule_name]
        
        # 4. Sample an action randomly from the valid actions for this rule
        selected_action = valid_actions[self.rng.randint(0, len(valid_actions))]
        
        return selected_action
    
    def _sample_interesting_concepts(self, graph: KnowledgeGraph, concepts: List[str], k: int) -> List[str]:
        """
        Sample k concepts from the graph according to their interestingness scores.
        
        Args:
            graph: Current knowledge graph state
            concepts: List of all concept IDs in the graph
            k: Number of concepts to sample
            
        Returns:
            List of sampled concept IDs (may contain duplicates)
        """
        # If we don't have any concepts, return empty list
        if not concepts:
            return []
        
        # If we have fewer concepts than k, just return all concepts
        if len(concepts) <= k:
            return concepts
        
        # Score all concepts based on interestingness
        concept_scores = self._score_entities(graph, concepts, "Concept")
        
        # If we have no scores, select randomly
        if len(concept_scores) == 0 or np.all(concept_scores == 0):
            indices = self.rng.choice(len(concepts), size=k, replace=True)
            return [concepts[i] for i in indices]
        
        # Apply temperature to scores
        scores_temp = np.array(concept_scores) / self.temperature
        # Subtract max for numerical stability
        scores_temp = scores_temp - np.max(scores_temp)
        # Convert to probabilities with softmax
        probs = np.exp(scores_temp) / np.sum(np.exp(scores_temp))
        
        # Sample k concepts according to their probabilities (with replacement)
        indices = self.rng.choice(len(concepts), size=k, replace=True, p=probs)
        sampled_concepts = [concepts[i] for i in indices]
        
        return sampled_concepts
    
    def _find_valid_actions(self, env: MathEnv, graph: KnowledgeGraph, sampled_concepts: List[Any], conjectures: List[Any]) -> Dict[str, List[ValidAction]]:
        """
        Find valid rule applications among the sampled concepts.
        
        Args:
            env: The math environment
            graph: Current knowledge graph state
            sampled_concepts: List of sampled concept IDs
            conjectures: List of all conjecture IDs
            
        Returns:
            Dictionary mapping rule names to lists of valid actions
        """
        valid_actions_by_rule = defaultdict(list)
        
        # Process each rule
        for rule_idx, rule in enumerate(self.rules):
            # Get input types for this rule
            input_types = rule.get_input_types()
            
            # Handle both formats of input_types (single list or list of alternatives)
            if input_types and isinstance(input_types[0], list):
                # New format: list of alternative input specifications
                for alternative in input_types:
                    self._find_valid_actions_for_input_types(
                        env, graph, rule_idx, rule, alternative, 
                        sampled_concepts, conjectures, valid_actions_by_rule
                    )
            else:
                # Original format: single list of tuples
                self._find_valid_actions_for_input_types(
                    env, graph, rule_idx, rule, input_types, 
                    sampled_concepts, conjectures, valid_actions_by_rule
                )
        
        return valid_actions_by_rule
    
    def _find_valid_actions_for_input_types(
        self, env: MathEnv, graph: KnowledgeGraph, rule_idx: int, rule: ProductionRule, 
        input_types: List[Tuple], sampled_concepts: List[str], 
        conjectures: List[Any], valid_actions_by_rule: Dict[str, List[ValidAction]]
    ) -> None:
        """
        Find valid actions for a rule with the given input types.
        
        Args:
            env: The math environment
            graph: Current knowledge graph state
            rule_idx: Index of the rule
            rule: The rule object
            input_types: Input types specification for the rule
            sampled_concepts: List of sampled concept IDs
            conjectures: List of all conjecture IDs
            valid_actions_by_rule: Dictionary to update with valid actions
        """
        # Create a temporary list to collect valid actions
        temp_valid_actions = []
        
        # Use the environment's method to generate actions
        env._generate_actions_for_input_types(
            rule_idx, rule, input_types, 
            sampled_concepts, conjectures, temp_valid_actions
        )
        
        # Add the valid actions to our rule-specific dictionary
        for action in temp_valid_actions:
            valid_actions_by_rule[rule.name].append(action)
    
    def _score_entities(self, graph: KnowledgeGraph, entities: List[str], entity_type: str) -> List[float]:
        """
        Score entities based on interestingness measures.
        
        Args:
            graph: Current knowledge graph state
            entities: List of entity IDs to score
            entity_type: Type of entities ("Concept" or "Conjecture")
            
        Returns:
            List of scores for each entity
        """
        # If we have no interestingness measures, return random scores
        if not self.interestingness_measures:
            return self.rng.random(size=len(entities))
            
        # Calculate scores for each entity using all measures
        scores = np.zeros(len(entities))
        
        for i, entity_id in enumerate(entities):
            entity_score = 0.0
            
            # Apply each interestingness measure with its weight
            for j, measure in enumerate(self.interestingness_measures):
                try:
                    # Get the weight for this measure
                    weight = self.interestingness_weights[j] if j < len(self.interestingness_weights) else 1.0
                    
                    # Score the entity
                    score = measure.score_entity(entity_id)
                    entity_score += weight * score.score
                except Exception as e:
                    # If there's an error, just skip this measure
                    print(f"Error scoring entity {entity_id} with measure {measure.__class__.__name__}: {e}")
                    continue
                    
            scores[i] = entity_score
            
        # If all scores are zero, use random scores
        if np.all(scores == 0):
            return self.rng.random(size=len(entities))
            
        return scores
    
    def update(self, 
              env: MathEnv,
              action: Union[int, ValidAction], 
              reward: float, 
              done: bool) -> None:
        """
        Update the policy based on the observed transition.
        
        Args:
            env: The math environment after taking the action
            action: Action that was taken
            reward: Reward received
            done: Whether the episode is done
        """
        # Record the action and its outcome for learning
        self.action_history.append({
            'action': action,
            'reward': reward,
            'done': done
        }) 