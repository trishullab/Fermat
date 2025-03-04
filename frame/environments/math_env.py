"""Mathematical Discovery Environment based on Gymnasium.

This environment allows an agent to explore mathematical concepts by:
1. Observing the current knowledge graph state
2. Selecting production rules and their inputs
3. Receiving rewards based on interestingness measures
"""

from typing import List, Dict, Any, Tuple, Optional, Union, Set
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from dataclasses import dataclass
from datetime import datetime

from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType, ConstructionStep
from frame.productions.base import ProductionRule
from frame.interestingness.base import Interestingness
from frame.knowledge_base.entities import Concept, Conjecture, Theorem, ConceptType
from frame.productions.concepts.compose import ComposeRule
from frame.interestingness.base import InterestingnessScore

@dataclass
class ValidAction:
    """Represents a valid action in the environment."""
    rule_idx: int
    input_nodes: List[str]
    params: Dict[str, Any]

class MathEnv(gym.Env):
    """
    Gymnasium environment for mathematical discovery.
    
    State Space (Observation):
        - Raw KnowledgeGraph object
        
    Action Space:
        - For enumerated policies: Discrete space indexing into valid_actions list
        - For non-enumerated policies: Direct ValidAction objects
    """
    
    def __init__(
        self,
        initial_graph: KnowledgeGraph,
        production_rules: List[ProductionRule],
        interestingness_measures: List[Interestingness],
        max_steps: int = 1000,
        enumerate_actions: bool = True
    ):
        super().__init__()
        
        self.initial_graph = initial_graph
        self.graph = initial_graph.copy()
        self.rules = production_rules
        self.measures = interestingness_measures
        self.max_steps = max_steps
        self.current_step = 0
        self.enumerate_actions = enumerate_actions
        
        # Initialize valid actions if enumeration is enabled
        self.valid_actions = self._compute_valid_actions() if enumerate_actions else []
        
        # Action space is choosing which valid action to take if enumeration is enabled
        # Otherwise, it's a custom space for direct ValidAction objects
        if enumerate_actions:
            self.action_space = spaces.Discrete(len(self.valid_actions))
        else:
            self.action_space = spaces.Space()  # Custom space for direct ValidAction objects
        
        # Observation space is custom - will be handled by custom methods
        self.observation_space = spaces.Space()  # Custom space for knowledge graph
        
    def reset(self, seed=None, options=None) -> Tuple[KnowledgeGraph, Dict]:
        """Reset environment to initial state."""
        super().reset(seed=seed)
        
        self.graph = self.initial_graph.copy()
        self.current_step = 0
        
        # Recompute valid actions for initial state if enumeration is enabled
        if self.enumerate_actions:
            self.valid_actions = self._compute_valid_actions()
            self.action_space = spaces.Discrete(len(self.valid_actions))
        else:
            self.valid_actions = []
        
        return self.graph, {}
        
    def step(self, action: Union[int, ValidAction]) -> Tuple[KnowledgeGraph, float, bool, bool, Dict]:
        """
        Take a step in the environment by applying a production rule.
        
        Args:
            action: Either an index into valid_actions list or a ValidAction object
                
        Returns:
            observation: New knowledge graph state
            reward: Reward for this step
            done: Whether the episode is done
            truncated: Whether the episode was truncated
            info: Additional information
        """
        # Initialize info dictionary with default values
        info = {
            'new_entities': [],  # Always include this key, even if empty
        }
        
        # Convert index to ValidAction if needed
        if isinstance(action, int):
            if action < 0 or action >= len(self.valid_actions):
                info['error'] = f"Invalid action index: {action}"
                return self.graph, 0.0, False, False, info
            action_obj = self.valid_actions[action]
        else:
            action_obj = action
            
        # Get the rule and inputs
        rule = self.rules[action_obj.rule_idx]
        
        # Get the actual entity objects for the input nodes
        input_entities = []
        input_entity_names = []
        for node_id in action_obj.input_nodes:
            entity, _, _ = self.graph.get_node(node_id)
            input_entities.append(entity)
            input_entity_names.append(entity.name if hasattr(entity, 'name') else str(entity))
            
        # Update info with rule and input entities
        info['rule_attempted'] = rule.name
        info['input_entities'] = action_obj.input_nodes
            
        # Print debugging information
        print(f"\nTrying rule: {rule.name}")
        print(f"  Input entities: {input_entity_names}")
        print(f"  Parameters: {action_obj.params}")
        
        # Apply the rule
        try:
            # Apply the rule without verbose parameter
            new_entity = rule.apply(*input_entities, **action_obj.params)
            
            # Print success information
            print(f"  ✓ Rule application successful!")
            print(f"  New entity: {new_entity.name if hasattr(new_entity, 'name') else str(new_entity)}")
            
            # Add the new entity to the graph with construction information
            construction_step = ConstructionStep(
                rule=rule,
                input_node_ids=action_obj.input_nodes,
                parameters=action_obj.params,
                timestamp=datetime.now()
            )
            
            if isinstance(new_entity, Concept):
                new_entity_id = self.graph.add_concept(new_entity, construction_step)
            elif isinstance(new_entity, Conjecture):
                new_entity_id = self.graph.add_conjecture(new_entity, construction_step)
            elif isinstance(new_entity, Theorem):
                new_entity_id = self.graph.add_theorem(new_entity, construction_step)
            else:
                raise ValueError(f"Unknown entity type: {type(new_entity)}")
                
            # Add construction edges
            for input_id in action_obj.input_nodes:
                self.graph.add_construction_edge(input_id, new_entity_id)
                
            # Update valid actions based on the new entity
            try:
                self._update_valid_actions([new_entity_id])
            except AttributeError as e:
                import traceback
                error_traceback = traceback.format_exc()
                print(f" ❌ Error updating actions: {e}") # TODO(George; 3/4): Remove this.
                raise e
            
            # Remove the action from valid_actions to prevent applying it again
            if isinstance(action, int):
                self.valid_actions.pop(action)
            else:
                # Find and remove the action by comparing rule_idx, input_nodes, and params
                for i, valid_action in enumerate(self.valid_actions):
                    if (valid_action.rule_idx == action_obj.rule_idx and
                        valid_action.input_nodes == action_obj.input_nodes and
                        valid_action.params == action_obj.params):
                        self.valid_actions.pop(i)
                        break
            
            # Compute reward
            reward = self._compute_reward([new_entity_id])
            
            # Update step counter
            self.current_step += 1
            
            # Check if done
            done = self.current_step >= self.max_steps
            
            # Update info with success data
            info['new_entities'] = [new_entity_id]
            info['rule_applied'] = rule.name
            
            # Return observation, reward, done, truncated, info
            return self.graph, reward, done, False, info
            
        except Exception as e:
            # If rule application fails, return the current state with zero reward
            import traceback
            error_traceback = traceback.format_exc()            
            # Return the unchanged graph with error information
            info['error'] = str(error_traceback)
            
            return self.graph, 0.0, False, False, info
    
    def _compute_valid_actions(self) -> List[ValidAction]:
        """
        Compute all valid actions for current state.
        
        This method computes all possible valid actions by:
        1. Iterating through all production rules
        2. For each rule, finding all valid combinations of input entities
        3. For each combination, checking if the rule can be applied with valid parameterizations
        
        Returns:
            List[ValidAction]: All valid actions in the current state
        """
        valid_actions = []
        
        # Get all entities from the graph
        all_concepts = self.graph.get_all_concepts()
        all_conjectures = self.graph.get_all_conjectures()
        
        # Process each rule
        for rule_idx, rule in enumerate(self.rules):
            # Get input types for this rule
            input_types = rule.get_input_types()
            
            # Handle both formats of input_types (single list or list of alternatives)
            if input_types and isinstance(input_types[0], list):
                # New format: list of alternative input specifications
                for alternative in input_types:
                    self._generate_actions_for_input_types(rule_idx, rule, alternative, 
                                                  all_concepts, all_conjectures, valid_actions)
            else:
                # Original format: single list of tuples
                self._generate_actions_for_input_types(rule_idx, rule, input_types, 
                                              all_concepts, all_conjectures, valid_actions)
        
        return valid_actions
    
    def _generate_actions_for_input_types(self, rule_idx, rule, input_types, 
                                  all_concepts, all_conjectures, valid_actions):
        """
        Generate valid actions for a specific input type specification of a rule.
        
        Args:
            rule_idx: Index of the rule in the production_rules list
            rule: The production rule
            input_types: A specific input type specification from the rule
            all_concepts: List of all concept IDs in the graph
            all_conjectures: List of all conjecture IDs in the graph
            valid_actions: List to append valid actions to
            
        Returns:
            None (modifies valid_actions in place)
        """
        # Create a list of lists, where each inner list contains tuples of (entity, entity_id)
        input_entities_by_type = []
        
        for i, (entity_type, concept_type) in enumerate(input_types):
            entities = []
            
            if entity_type == Concept:
                # Filter concepts based on their type
                for concept_id in all_concepts:
                    entity, node_type, _ = self.graph.get_node(concept_id)
                    if not isinstance(entity, Concept):
                        continue
                        
                    actual_type = entity.examples.example_structure.concept_type
                    
                    # Check if the concept matches the required type
                    if concept_type is None or actual_type == concept_type or (
                        isinstance(concept_type, list) and actual_type in concept_type
                    ):
                        entities.append((entity, concept_id))
            
            elif entity_type == Conjecture:
                # Add all conjectures (no filtering by type)
                for conjecture_id in all_conjectures:
                    entity, node_type, _ = self.graph.get_node(conjecture_id)
                    if isinstance(entity, Conjecture):
                        entities.append((entity, conjecture_id))
            
            input_entities_by_type.append(entities)
        
        # Generate all combinations of input entities
        for input_entity_pairs in self._generate_input_combinations(input_entities_by_type):
            # Extract entities and their IDs
            input_entities = [pair[0] for pair in input_entity_pairs]
            input_ids = [pair[1] for pair in input_entity_pairs]
            
            # Get valid parameterizations for this combination
            parameterizations = rule.get_valid_parameterizations(*input_entities)
            
            for params in parameterizations:
                # Check if the rule can be applied with these inputs and parameters
                can_apply_params = params.copy()
                
                # Pass verbose=False to can_apply to suppress debug prints during action enumeration
                if rule.can_apply(*input_entities, **can_apply_params, verbose=False):
                    # Create a valid action
                    valid_actions.append(
                        ValidAction(
                            rule_idx=rule_idx,
                            input_nodes=input_ids,
                            params=params
                        )
                    )
    
    def _generate_input_combinations(self, input_entities_by_type):
        """
        Generate all combinations of input entities.
        
        Args:
            input_entities_by_type: List of lists of entities, one list per required type
            
        Returns:
            List of input entity combinations
        """
        # If no input types, return empty list
        if not input_entities_by_type:
            return []
            
        # If any input type has no entities, return empty list
        if any(len(entities) == 0 for entities in input_entities_by_type):
            return []
            
        # If only one input type, return each entity as a single-element list
        if len(input_entities_by_type) == 1:
            return [[entity] for entity in input_entities_by_type[0]]
            
        # Generate all combinations (original logic)
        combinations = [[entity] for entity in input_entities_by_type[0]]
        
        # Add each additional input type
        for entities in input_entities_by_type[1:]:
            new_combinations = []
            for combo in combinations:
                for entity in entities:
                    new_combinations.append(combo + [entity])
            combinations = new_combinations
            
        return combinations
    
    def _update_valid_actions(self, new_entities: List[str]) -> None:
        """
        Update valid actions based on newly created entities.
        
        This method checks all possible rule applications that involve at least
        one of the new entities and adds them to the valid actions list.
        
        Args:
            new_entities: List of newly created entity IDs
        """
        if not new_entities:
            return
            
        # Get all entities from the graph
        all_concepts = self.graph.get_all_concepts()
        all_conjectures = self.graph.get_all_conjectures()
        
        # Process each new entity separately
        for new_entity_id in new_entities:
            # Process each rule
            for rule_idx, rule in enumerate(self.rules):
                # Get input types for this rule
                input_types = rule.get_input_types()
                
                # Handle both formats of input_types (single list or list of alternatives)
                if input_types and isinstance(input_types[0], list):
                    # New format: list of alternative input specifications
                    for alternative in input_types:
                        self._check_rule_with_new_entity(
                            rule_idx, rule, alternative, new_entity_id, all_concepts, all_conjectures
                        )
                else:
                    # Original format: single list of tuples
                    self._check_rule_with_new_entity(
                        rule_idx, rule, input_types, new_entity_id, all_concepts, all_conjectures
                    )
    
    def _check_rule_with_new_entity(self, rule_idx, rule, input_types, new_entity_id, all_concepts, all_conjectures):
        """
        Check all possible applications of a rule that involve the new entity.
        
        Args:
            rule_idx: Index of the rule
            rule: The rule object
            input_types: Input types specification for the rule
            new_entity_id: ID of the new entity
            all_concepts: List of all concept IDs
            all_conjectures: List of all conjecture IDs
        """
        # Get the entity object for the new entity
        new_entity, new_node_type, _ = self.graph.get_node(new_entity_id)
        
        # Create a list of lists, where each inner list contains tuples of (entity, entity_id)
        input_entities_by_type = []
        
        # Flag to check if the new entity is compatible with any input type
        new_entity_is_compatible = False
        
        # Collect all entities matching each input type
        for entity_type, concept_type in input_types:
            entities = []
            
            if entity_type == Concept and new_node_type == NodeType.CONCEPT:
                # Get all concepts of the required type
                for concept_id in all_concepts:
                    entity, node_type, _ = self.graph.get_node(concept_id)
                    if not isinstance(entity, Concept):
                        continue
                        
                    # Check if concept matches required type
                    actual_type = entity.examples.example_structure.concept_type
                    if concept_type is None or actual_type == concept_type or (
                        isinstance(concept_type, list) and actual_type in concept_type
                    ):
                        entities.append((entity, concept_id))
                        
                        # Check if new entity is compatible with this position
                        if concept_id == new_entity_id:
                            new_entity_is_compatible = True
            
            elif entity_type == Conjecture and new_node_type == NodeType.CONJECTURE:
                # Get all conjectures
                for conjecture_id in all_conjectures:
                    entity, node_type, _ = self.graph.get_node(conjecture_id)
                    if isinstance(entity, Conjecture):
                        entities.append((entity, conjecture_id))
                        
                        # Check if new entity is compatible with this position
                        if conjecture_id == new_entity_id:
                            new_entity_is_compatible = True
            
            input_entities_by_type.append(entities)
        
        # If the new entity isn't compatible with any input type, we can skip this rule
        if not new_entity_is_compatible:
            return
            
        # Generate all combinations of inputs
        combinations = self._generate_input_combinations(input_entities_by_type)
        
        # Check each combination to see if it involves the new entity and is valid
        for combo in combinations:
            # Extract entities and their IDs
            input_entities = [pair[0] for pair in combo]
            input_ids = [pair[1] for pair in combo]
            
            # Skip combinations that don't include the new entity
            if new_entity_id not in input_ids:
                continue
                
            # Get valid parameterizations for this combination
            parameterizations = rule.get_valid_parameterizations(*input_entities)
            
            for params in parameterizations:
                # Check if the rule can be applied with these inputs and parameters
                can_apply_params = params.copy()
                
                # Pass verbose=False to can_apply to suppress debug prints during action enumeration
                if rule.can_apply(*input_entities, **can_apply_params, verbose=False):
                    # Create a new valid action
                    new_action = ValidAction(rule_idx, input_ids, params)
                    
                    # Check for duplicates before adding
                    is_duplicate = False
                    for existing_action in self.valid_actions:
                        if (existing_action.rule_idx == new_action.rule_idx and
                            existing_action.input_nodes == new_action.input_nodes and
                            existing_action.params == new_action.params):
                            is_duplicate = True
                            break
                            
                    if not is_duplicate:
                        self.valid_actions.append(new_action)
    
    def _compute_reward(self, new_entities: List[str]) -> float:
        """Compute reward based on interestingness of new entities."""
        total_reward = 0.0
        
        for entity_id in new_entities:
            node_data = self.graph.nodes[entity_id]
            
            # Apply each interestingness measure
            for measure in self.measures:
                try:
                    if node_data['node_type'] == NodeType.CONCEPT:
                        score = measure.score_concept(entity_id)
                    elif node_data['node_type'] == NodeType.CONJECTURE:
                        score = measure.score_conjecture(entity_id)
                    else:  # Theorem
                        continue
                        
                    total_reward += score.score
                        
                except NotImplementedError:
                    continue
                    
        return total_reward
    
    def render(self, mode='human'):
        """Render the current state."""
        print(f"\nCurrent State (Step {self.current_step}):")
        print(f"Number of valid actions: {len(self.valid_actions)}")
        print(f"Number of concepts: {len(self.graph.get_all_concepts())}")
        print(f"Number of conjectures: {len(self.graph.get_all_conjectures())}")
        print(f"Number of theorems: {len(self.graph.get_all_theorems())}")
    
    def close(self):
        """Clean up environment resources."""
        pass 