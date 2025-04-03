"""Theory builder for mathematical discovery.

This module coordinates the process of mathematical discovery by:
1. Setting up the environment with an initial knowledge graph
2. Using a policy to guide the discovery process
3. Tracking and logging discoveries and their interestingness
"""

import os
import logging
import importlib
from typing import Dict, Any, Optional, List, Tuple, Union
from dataclasses import dataclass
import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np
import copy

from frame.environments.math_env import MathEnv
from frame.policies.base import Policy
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.interestingness.base import Interestingness
from frame.knowledge_base.entities import Entity
from frame.productions.base import ProductionRule

# Dictionary mapping rule names to their import paths
RULE_PATHS = {
    # Concept rules
    'MapIterateRule': 'frame.productions.concepts.MapIterateRule',
    'ComposeRule': 'frame.productions.concepts.ComposeRule',
    'NegateRule': 'frame.productions.concepts.NegateRule',
    'ExistsRule': 'frame.productions.concepts.ExistsRule',
    'MatchRule': 'frame.productions.concepts.MatchRule',
    'SpecializeRule': 'frame.productions.concepts.SpecializeRule',
    'SizeRule': 'frame.productions.concepts.SizeRule',
    'ConstantRule': 'frame.productions.concepts.ConstantRule',
    'ForallRule': 'frame.productions.concepts.ForallRule',
    
    # Conjecture rules
    'EquivalenceRule': 'frame.productions.conjectures.EquivalenceRule',
    'ImplicationRule': 'frame.productions.conjectures.ImplicationRule',
    'NonexistenceRule': 'frame.productions.conjectures.NonexistenceRule'
}

@dataclass
class TheoryBuilderConfig:
    """Configuration for theory building experiments."""
    policy_type: str
    policy_params: Dict[str, Any]
    max_steps: int
    num_episodes: int
    seed: int
    checkpoint_frequency: int

class TheoryBuilder:
    """Coordinates the process of mathematical discovery."""
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize the theory builder.
        
        Args:
            cfg: Hydra configuration
        """
        self.config = self._process_config(cfg)
        
        # Initialize components in the correct order
        # 1. Create the initial knowledge graph
        self.initial_graph = self._create_initial_graph(cfg)
        
        # 2. Create interestingness measures with the knowledge graph
        interestingness_measures = self._get_interestingness_measures(cfg)
        
        # 3. Initialize production rules
        production_rules = self._get_production_rules(cfg)
        
        # 4. Initialize the policy
        self.policy = self._create_policy(cfg, interestingness_measures)
        
        # 5. Initialize the environment
        self.env = MathEnv(
            initial_graph=self.initial_graph,
            production_rules=production_rules,
            interestingness_measures=[measure for measure, _ in interestingness_measures],
            max_steps=self.config.max_steps,
            enumerate_actions=self.policy.requires_enumeration  # Set based on policy requirement
        )

        # 6. Set rules for the policy if it requires them
        if hasattr(self.policy, 'set_rules'):
            self.policy.set_rules(self.env.rules)
        
        # 7. Set random seeds
        np.random.seed(self.config.seed)
        self.policy.set_rng(np.random.RandomState(self.config.seed))
    
    #
    # Factory methods for creating components
    #
    
    def _get_object_from_path(self, full_path: str) -> Any:
        """
        Import an object (function, class, variable) from its import path.
        
        Args:
            full_path: The full import path (e.g., 'module.submodule.function_name')
            
        Returns:
            The imported object
            
        Raises:
            ImportError: If the module cannot be imported
            AttributeError: If the object cannot be found in the module
        """
        try:
            # Split the path into module path and object name
            module_path, object_name = full_path.rsplit('.', 1)
            
            # Import the module
            module = importlib.import_module(module_path)
            
            # Get the object
            return getattr(module, object_name)
            
        except (ImportError, AttributeError) as e:
            logging.error(f"Failed to import {full_path}: {e}")
            raise
    
    def _get_full_rule_path(self, rule_name: str) -> str:
        """
        Convert a simple rule name to its full import path.
        
        Args:
            rule_name: The simple rule name (e.g., 'MapIterateRule')
            
        Returns:
            The full import path (e.g., 'frame.productions.concepts.MapIterateRule')
        """
        if rule_name in RULE_PATHS:
            return RULE_PATHS[rule_name]
        else:
            # Assume it's already a full path
            return rule_name
    
    def _create_rule_from_target(self, target: str, **kwargs) -> ProductionRule:
        """
        Create a production rule instance from its target path.
        
        Args:
            target: The import path in format 'module.submodule.ClassName'
            **kwargs: Additional parameters to pass to the constructor
            
        Returns:
            An instantiated production rule
        """
        try:
            rule_class = self._get_object_from_path(target)
            
            # Ensure it's a production rule or subclass
            if not issubclass(rule_class, ProductionRule):
                raise TypeError(f"{target} is not a ProductionRule subclass")
                
            # Create an instance with the provided kwargs
            return rule_class(**kwargs)
            
        except Exception as e:
            logging.error(f"Failed to create rule from {target}: {e}")
            raise
    
    def _create_measure_from_config(
        self, 
        measure_config: Dict[str, Any]
    ) -> Tuple[Interestingness, float]:
        """
        Create an interestingness measure from a configuration dict.
        
        Args:
            measure_config: The configuration for the measure
            
        Returns:
            A tuple of (measure_instance, weight)
            
        Raises:
            ValueError: If the configuration is invalid
        """
        if '_target_' not in measure_config:
            raise ValueError("Measure configuration must include '_target_' key")
            
        # Get the target class path
        target = measure_config.pop('_target_', None)
        
        # Extract the weight if specified, default to 1.0
        weight = float(measure_config.pop('weight', 1.0))
        
        try:
            measure_class = self._get_object_from_path(target)
            
            # Create an instance with the graph and any remaining kwargs
            measure = measure_class(self.initial_graph, **measure_config)
            
            return measure, weight
            
        except Exception as e:
            logging.error(f"Failed to create measure from {target}: {e}")
            raise
            
    def _create_policy(self, cfg: DictConfig, interestingness_measures: List[Tuple[Interestingness, float]]) -> Policy:
        """
        Create the policy based on configuration.
        
        Args:
            cfg: The configuration
            interestingness_measures: List of (measure, weight) tuples
            
        Returns:
            The initialized policy
        """
        try:
            # Extract measures and weights
            measures = [m for m, _ in interestingness_measures]
            weights = [w for _, w in interestingness_measures]
            
            # Special handling for HeuristicPolicy which requires interestingness_measures in constructor
            if cfg.policy._target_.endswith('HeuristicPolicy'):
                # Import the class
                from frame.policies.heuristic_policy import HeuristicPolicy
                
                # Convert the config to a dict, excluding _target_
                policy_dict = OmegaConf.to_container(cfg.policy, resolve=True)
                target = policy_dict.pop('_target_', None)  # Now it's a regular dict, so pop works
                
                # Create the policy directly
                policy = HeuristicPolicy(
                    interestingness_measures=measures,
                    interestingness_weights=weights,
                    **policy_dict
                )
            else:
                # For other policies, use Hydra's instantiate
                policy = hydra.utils.instantiate(cfg.policy)
                
                # If the policy needs interestingness measures, set them
                if hasattr(policy, 'set_interestingness_measures'):
                    policy.set_interestingness_measures(measures, weights)
                    
            return policy
        except Exception as e:
            logging.error(f"Failed to create policy: {e}")
            raise
        
    def _get_production_rules(self, cfg: DictConfig) -> List[ProductionRule]:
        """
        Get production rules based on configuration.
        
        Args:
            cfg: Configuration containing production rules specification
            
        Returns:
            List of instantiated production rule objects
        """
        # Check consistent location for production_rules
        if hasattr(cfg, 'production_rules'):
            production_rules_cfg = cfg.production_rules
        elif hasattr(cfg, 'theory_building') and hasattr(cfg.theory_building, 'production_rules'):
            production_rules_cfg = cfg.theory_building.production_rules
        else:
            logging.warning("No production rules found in configuration")
            return []
            
        rules = []
        
        # Process concept rules
        if hasattr(production_rules_cfg, 'concepts'):
            for rule_spec in production_rules_cfg.concepts:
                # If rule_spec is a string, assume it's a rule name to convert to path
                if isinstance(rule_spec, str):
                    target = self._get_full_rule_path(rule_spec)
                    rules.append(self._create_rule_from_target(target))
                # If it's a dictionary with '_target_' key, use that path directly
                elif isinstance(rule_spec, dict) and '_target_' in rule_spec:
                    target = rule_spec.pop('_target_')
                    rules.append(self._create_rule_from_target(target, **rule_spec))
        
        # Process conjecture rules
        if hasattr(production_rules_cfg, 'conjectures'):
            for rule_spec in production_rules_cfg.conjectures:
                # If rule_spec is a string, assume it's a rule name to convert to path
                if isinstance(rule_spec, str):
                    target = self._get_full_rule_path(rule_spec)
                    rules.append(self._create_rule_from_target(target))
                # If it's a dictionary with '_target_' key, use that path directly
                elif isinstance(rule_spec, dict) and '_target_' in rule_spec:
                    target = rule_spec.pop('_target_')
                    rules.append(self._create_rule_from_target(target, **rule_spec))
        
        return rules
    
    def _get_interestingness_measures(self, cfg: DictConfig) -> List[Tuple[Interestingness, float]]:
        """
        Get interestingness measures initialized with the knowledge graph.
        
        Args:
            cfg: The configuration containing interestingness measures specification
            
        Returns:
            List of (measure, weight) tuples
        """
        measures_with_weights = []
        
        # Check consistent location for interestingness configuration
        if hasattr(cfg, 'interestingness'):
            interestingness_cfg = cfg.interestingness
        elif hasattr(cfg, 'theory_building') and hasattr(cfg.theory_building, 'interestingness'):
            interestingness_cfg = cfg.theory_building.interestingness
        else:
            logging.warning("No interestingness measures found in configuration")
            interestingness_cfg = OmegaConf.create({})
        
        # Convert config to container to make it easier to work with
        config_dict = OmegaConf.to_container(interestingness_cfg, resolve=True)
        
        # Check if we have a 'measures' key
        if 'measures' in config_dict:
            for measure_config in config_dict['measures']:
                if isinstance(measure_config, dict):
                    # Create the measure and get the weight
                    measure, weight = self._create_measure_from_config(measure_config.copy())
                    measures_with_weights.append((measure, weight))
                elif isinstance(measure_config, str):
                    # String format assumed to be just the target
                    measure, weight = self._create_measure_from_config({'_target_': measure_config})
                    measures_with_weights.append((measure, weight))
        
        # If no measures were found or created, fall back to defaults
        if not measures_with_weights:
            logging.warning("No interestingness measures found in config, using defaults")
            try:
                from frame.interestingness.hr.comprehensibility import Comprehensibility
                from frame.interestingness.hr.parsimony import Parsimony
                
                measures_with_weights = [
                    (Comprehensibility(self.initial_graph), 0.5),
                    (Parsimony(self.initial_graph), 0.5)
                ]
            except ImportError as e:
                logging.warning(f"Failed to import default measures: {e}")
        
        return measures_with_weights
        
    def _create_initial_graph(self, cfg: DictConfig) -> KnowledgeGraph:
        """
        Create the initial knowledge graph based on configuration.
        
        Args:
            cfg: Configuration containing initial state definition
            
        Returns:
            The initialized knowledge graph
        """
        # Check consistent location for initial state configuration
        if hasattr(cfg, 'initial_state'):
            initial_state_cfg = cfg.initial_state
        elif hasattr(cfg, 'theory_building') and hasattr(cfg.theory_building, 'initial_state'):
            initial_state_cfg = cfg.theory_building.initial_state
        else:
            logging.warning("No initial state found in configuration, using empty graph")
            return KnowledgeGraph()
            
        # Create the knowledge graph
        graph = KnowledgeGraph()
        
        # If there's no import_from specified, return the empty graph
        if not hasattr(initial_state_cfg, 'import_from'):
            return graph
            
        # Get the module to import from
        module_path = initial_state_cfg.import_from
        
        # Add concepts to the graph
        if hasattr(initial_state_cfg, 'concepts'):
            for concept_path in initial_state_cfg.concepts:
                # Check if it's a full path or needs to be combined with module_path
                if '.' in concept_path:
                    full_path = concept_path
                else:
                    full_path = f"{module_path}.{concept_path}"
                    
                try:
                    # Get the concept or concept factory function
                    concept_obj = self._get_object_from_path(full_path)
                    
                    # Check if it's a callable (factory function) or a direct entity
                    if callable(concept_obj) and not isinstance(concept_obj, Entity):
                        # Call the factory function to get the concept
                        concept = concept_obj()
                    else:
                        # Direct entity reference
                        concept = concept_obj
                        
                    # Add to the graph
                    graph.add_concept(concept)
                    logging.info(f"Added concept: {concept.name}")
                    
                except Exception as e:
                    logging.error(f"Failed to add concept from {full_path}: {e}")
                    
        return graph
        
    def run(self) -> float:
        """Run the theory building process for specified number of episodes."""
        total_reward = 0
        try:
            for episode in range(self.config.num_episodes):
                logging.info(f"Starting episode {episode}")
                episode_reward = self._run_episode()
                total_reward += episode_reward
            return total_reward
        finally:
            # Ensure the environment is properly closed to clean up resources
            if hasattr(self, 'env'):
                logging.info("Closing environment and cleaning up resources")
                self.env.close()
            
    def _run_episode(self) -> float:
        """Run a single episode of theory building."""
        graph, _ = self.env.reset()
        done = False
        truncated = False
        episode_reward = 0
        step = 0
        
        # Counters for statistics
        successful_steps = 0
        failed_steps = 0
        no_new_entity_steps = 0
        
        # Log initial valid actions count
        if self.env.enumerate_actions:
            logging.info(f"Initial valid actions count: {len(self.env.valid_actions)}")
            print(f"Initial valid actions count: {len(self.env.valid_actions)}")
        
        while not (done or truncated):
            # Select action
            action = self.policy.select_action(self.env)
            
            if action is None:
                logging.info("No valid actions available")
                print("No valid actions available")
                break
            
            # Take action
            next_graph, reward, done, truncated, info = self.env.step(action)
            episode_reward += reward
            
            # Update policy
            self.policy.update(self.env, action, reward, done)
            
            # Update graph
            graph = next_graph
            
            # Log step information
            step += 1
            if 'error' in info:
                logging.warning(f"Step {step} failed: {info['error']}")
                print(f"Step {step} failed: {info['error']}")
                failed_steps += 1
            elif 'new_entities' in info and info['new_entities']:
                entity_ids = info['new_entities']
                entity_names = []
                for entity_id in entity_ids:
                    entity, _, _ = graph.get_node(entity_id)
                    name = entity.name if hasattr(entity, 'name') else str(entity)
                    entity_names.append(name)
                
                logging.info(f"Step {step}: Created {len(entity_ids)} new entities: {entity_names}")
                print(f"Step {step}: Created {len(entity_ids)} new entities: {entity_names}")
                successful_steps += 1
            else:
                logging.info(f"Step {step}: No new entities created")
                print(f"Step {step}: No new entities created")
                no_new_entity_steps += 1
            
            # Check if we've reached the maximum number of steps
            if step >= self.config.max_steps:
                logging.info(f"Reached maximum number of steps ({self.config.max_steps})")
                print(f"Reached maximum number of steps ({self.config.max_steps})")
                break
            
        # Log episode statistics
        logging.info(f"Episode finished with reward: {episode_reward}")
        logging.info(f"Successful steps: {successful_steps}")
        logging.info(f"Failed steps: {failed_steps}")
        logging.info(f"No new entity steps: {no_new_entity_steps}")
        
        print(f"Episode finished with reward: {episode_reward}")
        print(f"Successful steps: {successful_steps}")
        print(f"Failed steps: {failed_steps}")
        print(f"No new entity steps: {no_new_entity_steps}")
        
        return episode_reward
        
    def _process_config(self, cfg: DictConfig) -> TheoryBuilderConfig:
        """Process Hydra config into internal config."""
        return TheoryBuilderConfig(
            policy_type=cfg.policy.type,
            policy_params=cfg.policy.params,
            max_steps=cfg.experiment.max_steps,
            num_episodes=cfg.experiment.num_episodes,
            seed=cfg.experiment.seed,
            checkpoint_frequency=cfg.logging.checkpoint_frequency
        )
        
    def _log_discoveries(self, new_entities: list, step: int) -> None:
        """Log information about new discoveries."""
        for entity in new_entities:
            logging.info(f"Step {step}: Discovered new entity: {entity}")
            
    def _save_checkpoint(self, step: int) -> None:
        """Save current state as checkpoint."""
        # Get Hydra's output directory
        output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        
        # Create checkpoints directory if it doesn't exist
        checkpoints_dir = os.path.join(output_dir, "data", "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)
        
        # Save the current graph
        timestamp = self._get_timestamp()
        checkpoint_path = os.path.join(
            checkpoints_dir,
            f"checkpoint_step_{step}_{timestamp}.pkl"
        )
        
        try:
            self.env.graph.save(checkpoint_path)
            logging.info(f"Checkpoint saved to {checkpoint_path}")
        except Exception as e:
            logging.error(f"Failed to save checkpoint: {e}")
            
    def _get_timestamp(self) -> str:
        """Get current timestamp string."""
        from datetime import datetime
        return datetime.now().strftime("%Y%m%d_%H%M%S")

@hydra.main(version_base=None, config_path="configs", config_name="theory_discovery")
def main(cfg: DictConfig) -> None:
    """Run theory building process."""
    builder = TheoryBuilder(cfg)
    builder.run()