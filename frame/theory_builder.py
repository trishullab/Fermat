"""Theory builder for mathematical discovery.

This module coordinates the process of mathematical discovery by:
1. Setting up the environment with an initial knowledge graph
2. Using a policy to guide the discovery process
3. Tracking and logging discoveries and their interestingness
"""

import os
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np

from frame.environments.math_env import MathEnv
from frame.policies.base import Policy
from frame.knowledge_base.knowledge_graph import KnowledgeGraph
from frame.interestingness.base import Interestingness
from frame.knowledge_base.demonstrations import Zero, Succ

# Import production rules
from frame.productions.concepts import (
    MapIterateRule, ComposeRule, NegateRule, ExistsRule,
    MatchRule, SpecializeRule, SizeRule, ConstantRule, ForallRule
)
from frame.productions.conjectures import (
    EquivalenceRule, ImplicationRule, NonexistenceRule
)

# Map rule names to their classes
CONCEPT_RULES = {
    'MapIterateRule': MapIterateRule,
    'ComposeRule': ComposeRule,
    'NegateRule': NegateRule,
    'ExistsRule': ExistsRule,
    'MatchRule': MatchRule,
    'SpecializeRule': SpecializeRule,
    'SizeRule': SizeRule,
    'ConstantRule': ConstantRule,
    'ForallRule': ForallRule,
}

CONJECTURE_RULES = {
    'EquivalenceRule': EquivalenceRule,
    'ImplicationRule': ImplicationRule,
    'NonexistenceRule': NonexistenceRule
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
        self.initial_graph = self._create_initial_graph()
        
        # 2. Create interestingness measures with the knowledge graph
        interestingness_measures = self._get_interestingness_measures()
        
        # 3. Initialize the policy based on its type
        if cfg.policy._target_ == 'frame.policies.heuristic_policy.HeuristicPolicy':
            # For HeuristicPolicy, we need to instantiate it directly with interestingness_measures
            from frame.policies.heuristic_policy import HeuristicPolicy
            
            # Get other parameters from the config
            params = {}
            if hasattr(cfg.policy, 'params'):
                params = OmegaConf.to_container(cfg.policy.params, resolve=True)
            
            # Remove interestingness_measures from params if it exists
            params.pop('interestingness_measures', None)
            
            # Create the policy with our interestingness measures
            self.policy = HeuristicPolicy(
                interestingness_measures=interestingness_measures,
                **params
            )
        else:
            # For other policies, use Hydra's instantiate
            self.policy = hydra.utils.instantiate(cfg.policy)
        
        # 4. Initialize the environment
        self.env = MathEnv(
            initial_graph=self.initial_graph,
            production_rules=self._get_production_rules(cfg),
            interestingness_measures=interestingness_measures,
            max_steps=self.config.max_steps,
            enumerate_actions=self.policy.requires_enumeration  # Set based on policy requirement
        )

        # 5. Set rules for the policy
        if hasattr(self.policy, 'set_rules'):
            self.policy.set_rules(self.env.rules)
        
        # 6. Set random seeds
        np.random.seed(self.config.seed)
        self.policy.set_rng(np.random.RandomState(self.config.seed))
        
    def _get_production_rules(self, cfg: DictConfig):
        """
        Get production rules based on configuration.
        
        Args:
            cfg: Configuration containing production rules specification
            
        Returns:
            List of instantiated production rule objects
        """
        rules = []
        
        # Check if production_rules is directly in cfg or in cfg.theory_building
        if hasattr(cfg, 'production_rules'):
            production_rules_cfg = cfg.production_rules
        elif hasattr(cfg, 'theory_building') and hasattr(cfg.theory_building, 'production_rules'):
            production_rules_cfg = cfg.theory_building.production_rules
        else:
            logging.warning("No production rules found in configuration")
            return rules
        
        # Add concept rules
        for rule_name in production_rules_cfg.concepts:
            if rule_name in CONCEPT_RULES:
                rules.append(CONCEPT_RULES[rule_name]())
            else:
                logging.warning(f"Unknown concept rule: {rule_name}")
                
        # Add conjecture rules
        for rule_name in production_rules_cfg.conjectures:
            if rule_name in CONJECTURE_RULES:
                rules.append(CONJECTURE_RULES[rule_name]())
            else:
                logging.warning(f"Unknown conjecture rule: {rule_name}")
                
        return rules
    
    # TODO(George; 3/13): Make this depend on the configuration files.
    def _get_interestingness_measures(self):
        """
        Get interestingness measures initialized with the knowledge graph.
        
        Returns:
            List of initialized interestingness measure objects
        """
        measures = []
        try:
            from frame.interestingness.comprehensibility import Comprehensibility
            from frame.interestingness.parsimony import Parsimony
            
            # Initialize with the knowledge graph
            measures = [
                Comprehensibility(self.initial_graph),
                Parsimony(self.initial_graph)
            ]
            logging.info(f"Created {len(measures)} interestingness measures")
        except ImportError as e:
            logging.warning(f"Could not import interestingness measures: {e}")
        
        return measures
        
    def run(self) -> float:
        """Run the theory building process for specified number of episodes."""
        total_reward = 0
        for episode in range(self.config.num_episodes):
            logging.info(f"Starting episode {episode}")
            episode_reward = self._run_episode()
            total_reward += episode_reward
        return total_reward
            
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
        
    # TODO(George; 3/4): Make this depend on the configuration files.
    def _create_initial_graph(self) -> KnowledgeGraph:
        """Create the initial knowledge graph with Zero and Succ."""
        graph = KnowledgeGraph()
        
        # Import the concept creation functions
        from frame.productions.concepts.map_iterate import create_successor_concept, zero_concept
        
        # Add Zero and Succ concepts properly
        zero = zero_concept
        successor = create_successor_concept()
        
        # Ensure the concepts have the required node_type attribute
        graph.add_concept(zero)
        graph.add_concept(successor)
        
        # Log debug information about the concepts
        logging.info(f"Added Zero concept: {zero.name}, type: {zero.examples.example_structure.concept_type}, arity: {zero.examples.example_structure.input_arity}")
        logging.info(f"Added Successor concept: {successor.name}, type: {successor.examples.example_structure.concept_type}, arity: {successor.examples.example_structure.input_arity}")
        
        return graph
        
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