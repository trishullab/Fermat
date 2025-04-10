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
import secrets
import time
import asyncio
import sys
import signal
import atexit
from datetime import datetime

from frame.environments.math_env import MathEnv
from frame.policies.base import Policy
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.knowledge_base.entities import Entity
from frame.productions.base import ProductionRule
from frame.utils.experiment_utils import (
    print_discovered_entities, 
    check_for_duplicates, 
    generate_visualizations,
    cleanup_resources
)

def generate_unique_dir():
    """Generate a unique directory name with timestamp and random hash."""
    # Get timestamp with milliseconds
    timestamp = datetime.now().strftime("%Y-%m-%d/%H-%M-%S-%f")[:23]  # Truncate to milliseconds
    # Generate a random 16-char hex string
    random_hash = secrets.token_hex(8)
    return f"{timestamp}-{random_hash}"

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
    print_concepts: bool = False
    print_graph: bool = False
    check_duplicates: bool = False
    save_visualizations: bool = True

class TheoryBuilder:
    """Coordinates the process of mathematical discovery."""
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize the theory builder.
        
        Args:
            cfg: Hydra configuration
        """
        # Check if we need to generate a random seed (if seed=0 or not provided)
        self._maybe_set_random_seed(cfg)
        
        # Set up output directories
        self._setup_output_directories()
        
        # Check if we need to generate an interestingness function
        self._maybe_generate_interestingness_function(cfg)
        
        # Store the interestingness function path if provided
        self.interestingness_function_path = None
        if hasattr(cfg.policy, 'params') and hasattr(cfg.policy.params, 'interestingness_function_path'):
            self.interestingness_function_path = cfg.policy.params.interestingness_function_path
        elif hasattr(cfg.policy, 'interestingness_function_path'):
            self.interestingness_function_path = cfg.policy.interestingness_function_path
        
        # Process configuration
        self.config = self._process_config(cfg)
        
        # Initialize components in the correct order
        # 1. Create the initial knowledge graph
        self.initial_graph = self._create_initial_graph(cfg)
        
        # 2. Initialize production rules
        production_rules = self._get_production_rules(cfg)
        
        # 3. Initialize the policy
        self.policy = self._create_policy(cfg)
        
        # 4. Initialize the environment
        self.env = MathEnv(
            initial_graph=self.initial_graph,
            production_rules=production_rules,
            max_steps=self.config.max_steps,
            enumerate_actions=self.policy.requires_enumeration  # Set based on policy requirement
        )

        # 5. Set rules for the policy if it requires them
        if hasattr(self.policy, 'set_rules'):
            self.policy.set_rules(self.env.rules)
        
        # 6. Set random seeds
        np.random.seed(self.config.seed)
        self.policy.set_rng(np.random.RandomState(self.config.seed))
        
        # Log the interestingness function being used if available
        if self.interestingness_function_path:
            logging.info(f"Using interestingness function: {self.interestingness_function_path}")
            print(f"Using interestingness function: {self.interestingness_function_path}")
    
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
    
            
    def _create_policy(self, cfg: DictConfig) -> Policy:
        """
        Create the policy based on configuration.
        
        Args:
            cfg: The configuration
            
        Returns:
            The initialized policy
        """
        try:
            # For all other policies, use Hydra's instantiate
            policy = hydra.utils.instantiate(cfg.policy)
            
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
        start_time = time.time()
        
        # Track best episode information
        best_episode_reward = float('-inf')
        best_episode_num = -1
        best_episode_graph_path = None
        best_episode_graph = None
        
        try:
            for episode in range(self.config.num_episodes):
                logging.info(f"Starting episode {episode}")
                episode_reward = self._run_episode(episode)
                total_reward += episode_reward
                
                # Check if this is the best episode so far
                if episode_reward > best_episode_reward:
                    best_episode_reward = episode_reward
                    best_episode_num = episode
                    best_episode_graph = copy.deepcopy(self.env.graph)  # Store a copy of the best graph
                    
                    # Save the best episode's graph if output directories are available
                    if hasattr(self, 'graphs_dir') and self.graphs_dir:
                        timestamp = self._get_timestamp()
                        best_graph_path = os.path.join(self.graphs_dir, f"best_episode_{episode}_{timestamp}.pkl")
                        
                        try:
                            self.env.graph.save(best_graph_path)
                            best_episode_graph_path = best_graph_path
                            logging.info(f"Best episode {episode} graph saved to {best_graph_path}")
                        except Exception as e:
                            logging.error(f"Failed to save best episode graph: {e}")
                
            # Log experiment results
            end_time = time.time()
            duration = end_time - start_time
            
            # Get final knowledge graph
            final_graph = self.env.graph
            
            # Log basic results
            logging.info(f"Experiment completed in {duration:.2f} seconds")
            logging.info(f"Total reward: {total_reward}")
            logging.info(f"Entities discovered: {len(final_graph.nodes)}")
            
            # Add detailed reward logging
            logging.info("=== Detailed Reward Information ===")
            concept_count = len([n for n in final_graph.nodes if final_graph.nodes[n].get('node_type') and final_graph.nodes[n]['node_type'].value == 'concept'])
            conjecture_count = len([n for n in final_graph.nodes if final_graph.nodes[n].get('node_type') and final_graph.nodes[n]['node_type'].value == 'conjecture'])
            theorem_count = len([n for n in final_graph.nodes if final_graph.nodes[n].get('node_type') and final_graph.nodes[n]['node_type'].value == 'theorem'])
            
            # Calculate total steps potentially taken (can refine if needed)
            total_steps_taken = self.config.max_steps * self.config.num_episodes 
            average_reward_per_step = total_reward / total_steps_taken if total_steps_taken > 0 else 0

            logging.info(f"Final concepts count: {concept_count}")
            logging.info(f"Final conjectures count: {conjecture_count}")
            logging.info(f"Final theorems count: {theorem_count}")
            logging.info(f"Average reward per step: {average_reward_per_step:.4f}") # Use calculated average
            
            # Log best episode information if running multiple episodes
            if self.config.num_episodes > 1:
                logging.info(f"Best episode: {best_episode_num} with reward {best_episode_reward:.4f}")
                if best_episode_graph_path:
                    logging.info(f"Best episode graph saved at: {best_episode_graph_path}")
            logging.info("=== End of Detailed Reward Information ===")
            
            # Print detailed results summary
            print("\n" + "="*80)
            print(f"EXPERIMENT RESULTS SUMMARY")
            print("="*80)
            print(f"Duration: {duration:.2f} seconds")
            print(f"Total reward: {total_reward:.4f}")
            print(f"Average reward per step: {average_reward_per_step:.4f}") # Use calculated average
            print(f"Entities discovered: {len(final_graph.nodes)}")
            print(f"  - Concepts: {concept_count}")
            print(f"  - Conjectures: {conjecture_count}")
            print(f"  - Theorems: {theorem_count}")
            
            # Print best episode information if running multiple episodes
            if self.config.num_episodes > 1:
                print(f"\nBest episode: {best_episode_num} with reward {best_episode_reward:.4f}")
                if best_episode_graph_path:
                    print(f"Best episode graph saved at: {best_episode_graph_path}")
            print("="*80 + "\n")
            
            # Save the final graph if output directories are available
            if hasattr(self, 'graphs_dir') and self.graphs_dir:
                timestamp = self._get_timestamp()
                graph_path = os.path.join(self.graphs_dir, f"final_graph_{timestamp}.pkl")
                
                try:
                    final_graph.save(graph_path)
                    logging.info(f"Knowledge graph saved to {graph_path}")
                    print(f"Knowledge graph saved to {graph_path}")
                except Exception as e:
                    logging.error(f"Failed to save knowledge graph: {e}")
            
            # Generate visualizations for the best episode if we ran multiple episodes
            best_viz_dir = None
            if self.config.num_episodes > 1 and best_episode_graph is not None:
                best_viz_dir = self._save_best_episode_visualizations(
                    best_episode_graph, 
                    best_episode_num, 
                    best_episode_reward
                )
            
            # Generate visualizations for the final graph
            if hasattr(self, 'viz_dir') and self.viz_dir and (
                self.config.save_visualizations or 
                (hasattr(self.config, 'num_episodes') and self.config.num_episodes == 1)
            ):
                try:
                    timestamp = self._get_timestamp()
                    print("\nGenerating visualizations for final graph...")
                    
                    # Define the path to the construction tree visualization
                    viz_path = os.path.join(self.viz_dir, f"construction_tree_{timestamp}")
                    
                    # Generate the visualizations
                    generate_visualizations(final_graph, self.viz_dir, timestamp, logging.getLogger())
                    
                    # List all generated visualization files for the user
                    print(f"\nVisualization files:")
                    print(f"  - Visualization directory: {self.viz_dir}")
                    print(f"  - Construction tree: {viz_path}.png")
                    
                    # If we generated best episode visualizations, mention those too
                    if best_viz_dir:
                        print(f"  - Best episode visualizations: {best_viz_dir}")
                    
                    # Show additional visualization files if they exist
                    for viz_file in os.listdir(self.viz_dir):
                        if viz_file.startswith(f"visualization_") and timestamp in viz_file:
                            full_path = os.path.join(self.viz_dir, viz_file)
                            print(f"  - {viz_file}: {full_path}")
                    
                except Exception as e:
                    logging.warning(f"Error generating visualizations: {e}")
                    print(f"Error generating visualizations: {e}")
            
            # Print discovered entities if requested in config or running a single episode
            if hasattr(self.config, 'print_concepts') and self.config.print_concepts:
                # Check if we have an interestingness function to pass
                interestingness_function = None
                
                # Try to get the interestingness function from the policy if available
                if hasattr(self.policy, 'interestingness_scorer'):
                    interestingness_function = self.policy.interestingness_scorer
                elif hasattr(self.policy, 'get_interestingness_function'):
                    interestingness_function = self.policy.get_interestingness_function()
                elif hasattr(self, 'interestingness_function_path') and self.interestingness_function_path:
                    try:
                        from frame.interestingness.learning.base import BaseInterestingnessGenerator
                        interestingness_function = BaseInterestingnessGenerator.load_function_from_file(
                            self.interestingness_function_path
                        )
                        logging.info(f"Loaded interestingness function from {self.interestingness_function_path} for entity display")
                    except Exception as e:
                        logging.warning(f"Failed to load interestingness function for entity display: {e}")
                
                # Now call print_discovered_entities with the interestingness function if available
                print_discovered_entities(final_graph, interestingness_function)
                
            # Check for duplicates if requested in config
            if hasattr(self.config, 'check_duplicates') and self.config.check_duplicates:
                check_for_duplicates(final_graph)
                
            return total_reward
        except Exception as e:
            logging.error(f"Error in experiment run: {e}")
            import traceback
            logging.error(traceback.format_exc())
            raise
        finally:
            # Ensure the environment is properly closed to clean up resources
            if hasattr(self, 'env'):
                logging.info("Closing environment and cleaning up resources")
                self.env.close()
            
            # Call cleanup_resources from experiment_utils
            cleanup_resources()
    
    def _run_episode(self, episode_num: int = 0) -> float:
        """Run a single episode of theory building.
        
        Args:
            episode_num: The episode number (used for logging)
            
        Returns:
            The total reward for this episode
        """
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
            logging.info(f"Episode {episode_num}, Initial valid actions count: {len(self.env.valid_actions)}")
            print(f"Episode {episode_num}, Initial valid actions count: {len(self.env.valid_actions)}")
        
        while not (done or truncated):
            # Select action
            action = self.policy.select_action(self.env)
            
            if action is None:
                logging.info(f"Episode {episode_num}, No valid actions available")
                print(f"Episode {episode_num}, No valid actions available")
                break
            
            # Take action
            next_graph, reward, done, truncated, info = self.env.step(action)
            episode_reward += reward
            
            # Log reward for this step
            logging.info(f"Episode {episode_num}, Step {step} reward: {reward}")
            
            # Update policy
            self.policy.update(self.env, action, reward, done)
            
            # Update graph
            graph = next_graph
            
            # Log step information
            step += 1
            if 'error' in info:
                logging.warning(f"Episode {episode_num}, Step {step} failed: {info['error']}")
                print(f"Episode {episode_num}, Step {step} failed: {info['error']}")
                failed_steps += 1
            elif 'new_entities' in info and info['new_entities']:
                entity_ids = info['new_entities']
                entity_names = []
                for entity_id in entity_ids:
                    entity, _, _ = graph.get_node(entity_id)
                    name = entity.name if hasattr(entity, 'name') else str(entity)
                    entity_names.append(name)
                
                logging.info(f"Episode {episode_num}, Step {step}: Created {len(entity_ids)} new entities: {entity_names}")
                print(f"Episode {episode_num}, Step {step}: Created {len(entity_ids)} new entities: {entity_names}")
                successful_steps += 1
            else:
                logging.info(f"Episode {episode_num}, Step {step}: No new entities created")
                print(f"Episode {episode_num}, Step {step}: No new entities created")
                no_new_entity_steps += 1
            
            # Check if we've reached the maximum number of steps
            if step >= self.config.max_steps:
                logging.info(f"Episode {episode_num}, Reached maximum number of steps ({self.config.max_steps})")
                print(f"Episode {episode_num}, Reached maximum number of steps ({self.config.max_steps})")
                break
            
        # Save episode checkpoint if we have multiple episodes
        if self.config.num_episodes > 1 and hasattr(self, 'checkpoints_dir') and self.checkpoints_dir:
            timestamp = self._get_timestamp()
            episode_checkpoint_path = os.path.join(
                self.checkpoints_dir,
                f"episode_{episode_num}_reward_{episode_reward:.2f}_{timestamp}.pkl"
            )
            
            try:
                self.env.graph.save(episode_checkpoint_path)
                logging.info(f"Episode {episode_num} graph saved to {episode_checkpoint_path}")
            except Exception as e:
                logging.error(f"Failed to save episode graph: {e}")
        
        # Log episode statistics
        logging.info(f"Episode {episode_num} finished with reward: {episode_reward}")
        logging.info(f"Episode {episode_num} Successful steps: {successful_steps}")
        logging.info(f"Episode {episode_num} Failed steps: {failed_steps}")
        logging.info(f"Episode {episode_num} No new entity steps: {no_new_entity_steps}")
        
        print(f"Episode {episode_num} finished with reward: {episode_reward}")
        print(f"Episode {episode_num} Successful steps: {successful_steps}")
        print(f"Episode {episode_num} Failed steps: {failed_steps}")
        print(f"Episode {episode_num} No new entity steps: {no_new_entity_steps}")
        
        return episode_reward
        
    def _process_config(self, cfg: DictConfig) -> TheoryBuilderConfig:
        """Process Hydra config into internal config."""
        # Set defaults for optional parameters
        num_episodes = 1
        checkpoint_frequency = 10
        print_concepts = False
        print_graph = False
        check_duplicates = False
        save_visualizations = True
        
        # Extract values from configuration if available
        if hasattr(cfg, 'experiment'):
            if hasattr(cfg.experiment, 'num_episodes'):
                num_episodes = cfg.experiment.num_episodes
                
        if hasattr(cfg, 'logging'):
            if hasattr(cfg.logging, 'checkpoint_frequency'):
                checkpoint_frequency = cfg.logging.checkpoint_frequency
                
        if hasattr(cfg, 'output'):
            if hasattr(cfg.output, 'print_concepts'):
                print_concepts = cfg.output.print_concepts
            if hasattr(cfg.output, 'print_graph'):
                print_graph = cfg.output.print_graph
            if hasattr(cfg.output, 'save_visualizations'):
                save_visualizations = cfg.output.save_visualizations
                
        return TheoryBuilderConfig(
            policy_type=cfg.policy.type,
            policy_params=cfg.policy.params,
            max_steps=cfg.experiment.max_steps,
            num_episodes=num_episodes,
            seed=cfg.experiment.seed,
            checkpoint_frequency=checkpoint_frequency,
            print_concepts=print_concepts,
            print_graph=print_graph,
            check_duplicates=check_duplicates,
            save_visualizations=save_visualizations
        )
        
    def _log_discoveries(self, new_entities: list, step: int) -> None:
        """Log information about new discoveries."""
        for entity in new_entities:
            logging.info(f"Step {step}: Discovered new entity: {entity}")
            
    def _save_checkpoint(self, step: int) -> None:
        """Save current state as checkpoint."""
        if not hasattr(self, 'checkpoints_dir') or not self.checkpoints_dir:
            logging.warning("Cannot save checkpoint: checkpoints directory not available")
            return
            
        # Save the current graph
        timestamp = self._get_timestamp()
        checkpoint_path = os.path.join(
            self.checkpoints_dir,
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

    def _maybe_set_random_seed(self, cfg: DictConfig) -> None:
        """
        Set a random seed in the configuration if needed.
        
        If the seed is 0 or not provided, generate a random seed based on time
        and set it in the configuration.
        
        Args:
            cfg: Hydra configuration
        """
        # Check if we need to generate a random seed
        need_random_seed = False
        
        if not hasattr(cfg, 'experiment'):
            cfg.experiment = {}
            need_random_seed = True
        elif not hasattr(cfg.experiment, 'seed'):
            need_random_seed = True
        elif cfg.experiment.seed == 0:
            need_random_seed = True
            
        if need_random_seed:
            import time
            import random
            # Use current time (milliseconds) to generate a random seed
            random_seed = int(time.time() * 1000) % 1000000
            cfg.experiment.seed = random_seed
            logging.info(f"Generated random seed: {random_seed}")
            print(f"Using randomly generated seed: {random_seed}")
        else:
            logging.info(f"Using seed from config: {cfg.experiment.seed}")
            print(f"Using seed from config: {cfg.experiment.seed}")
            
    def _generate_interestingness_function(self) -> Optional[str]:
        """
        Generate an interestingness function using the one-shot LLM approach.
        
        Returns:
            The path to the generated function file, or None if generation failed
        """
        try:
            from frame.interestingness.learning.algorithms.one_shot_llm import (
                OneShotLLMGenerator,
                prepare_prompt,
                get_standard_primitive_categories
            )
            from frame.interestingness.learning.dsl_primitives import ALL_PRIMITIVES
            
            logger = logging.getLogger(__name__)
            
            # Generate a unique identifier for this function with timestamp and random hash
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            random_hash = secrets.token_hex(4)  # 8-character hex string
            conversation_id = f"interestingness_{timestamp}_{random_hash}"
            
            # Get project root directory - the FRAME directory
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            
            # Define explicit paths using environment variables if provided
            model_config_path = os.environ.get("MODEL_CONFIG_DIR", None)
            if model_config_path:
                model_config_path = os.path.join(model_config_path, "gpt4o.yaml")
            else:
                model_config_path = os.path.join(project_root, "frame", "configs", "models", "gpt4o.yaml")
            
            prompt_template_path = os.environ.get("PROMPT_TEMPLATE_DIR", None)
            if prompt_template_path:
                prompt_template_path = os.path.join(prompt_template_path, "interestingness_prompt.yaml")
            else:
                prompt_template_path = os.path.join(project_root, "frame", "configs", "prompts", "interestingness_prompt.yaml")
            
            output_dir = os.path.join(project_root, "frame", "interestingness", "learning", "generated_programs")
            
            # Ensure output directory exists
            os.makedirs(output_dir, exist_ok=True)
            
            logger.info(f"Using model config at: {model_config_path}")
            logger.info(f"Using prompt template at: {prompt_template_path}")
            logger.info(f"Will save generated function to directory: {output_dir}")
            
            # Initialize the LLM generator
            generator = OneShotLLMGenerator(
                model_config_path=model_config_path,
                prompt_template_path=prompt_template_path,
                output_dir=output_dir,
                logger=logger
            )
            
            # Generate the function
            logger.info(f"Generating interestingness function with ID: {conversation_id}")
            _, function_path = asyncio.run(generator.generate(conversation_id=conversation_id))
            
            logger.info(f"Saved interestingness function to {function_path}")
            return function_path
            
        except Exception as e:
            logger.error(f"Error generating interestingness function: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None

    def _maybe_generate_interestingness_function(self, cfg: DictConfig) -> None:
        """
        Generate an interestingness function if requested in the configuration.
        
        Args:
            cfg: The configuration object that may contain generate_interestingness flag
        """
        # Check if we need to generate an interestingness function
        need_to_generate = False
        
        if hasattr(cfg.policy, 'generate_interestingness') and cfg.policy.generate_interestingness:
            need_to_generate = True
        elif hasattr(cfg.policy, 'params') and hasattr(cfg.policy.params, 'generate_interestingness') and cfg.policy.params.generate_interestingness:
            need_to_generate = True
            
        # Generate a new interestingness function if requested
        if need_to_generate:
            logging.info("Generating interestingness function...")
            print("\n" + "="*80)
            print("GENERATING INTERESTINGNESS FUNCTION")
            print("="*80)
            
            interestingness_path = self._generate_interestingness_function()
            
            if interestingness_path:
                # Update the configuration to use the generated function
                if hasattr(cfg.policy, 'params'):
                    cfg.policy.params.interestingness_function_path = interestingness_path
                    cfg.policy.params.concept_selection = "INTERESTINGNESS"
                else:
                    cfg.policy.interestingness_function_path = interestingness_path
                    cfg.policy.concept_selection = "INTERESTINGNESS"
                    
                logging.info(f"Using generated interestingness function: {interestingness_path}")
                print(f"Generated interestingness function saved to: {interestingness_path}")
                print("="*80 + "\n")
            else:
                logging.warning("Failed to generate interestingness function, continuing without it")
                print("Failed to generate interestingness function, continuing without it")
                print("="*80 + "\n")

    def _setup_output_directories(self) -> None:
        """Set up output directories for the experiment."""
        try:
            # Get Hydra's output directory
            output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
            self.output_dir = output_dir

            # Create necessary directories
            os.makedirs(output_dir, exist_ok=True)
            
            # Data directory
            data_dir = os.path.join(output_dir, "data")
            os.makedirs(data_dir, exist_ok=True)
            self.data_dir = data_dir
            
            # Graphs directory
            graphs_dir = os.path.join(data_dir, "graphs")
            os.makedirs(graphs_dir, exist_ok=True)
            self.graphs_dir = graphs_dir
            
            # Visualizations directory
            viz_dir = os.path.join(data_dir, "visualizations")
            os.makedirs(viz_dir, exist_ok=True)
            self.viz_dir = viz_dir
            
            # Checkpoints directory
            checkpoints_dir = os.path.join(data_dir, "checkpoints")
            os.makedirs(checkpoints_dir, exist_ok=True)
            self.checkpoints_dir = checkpoints_dir
            
            logging.info(f"Created output directories in {output_dir}")
        
        except Exception as e:
            logging.error(f"Error setting up output directories: {e}")
            # Continue without output directories
            self.output_dir = None
            self.data_dir = None
            self.graphs_dir = None
            self.viz_dir = None
            self.checkpoints_dir = None

    def _save_best_episode_visualizations(self, graph, episode_num, reward):
        """
        Generate and save visualizations for the best episode.
        
        Args:
            graph: The knowledge graph from the best episode
            episode_num: The episode number
            reward: The reward achieved in this episode
        """
        if not (hasattr(self, 'viz_dir') and self.viz_dir):
            logging.warning("Cannot save best episode visualizations: visualization directory not available")
            return
            
        try:
            timestamp = self._get_timestamp()
            best_viz_dir = os.path.join(self.viz_dir, f"best_episode_{episode_num}")
            os.makedirs(best_viz_dir, exist_ok=True)
            
            logging.info(f"Generating visualizations for best episode {episode_num} (reward: {reward:.4f})")
            print(f"Generating visualizations for best episode {episode_num} (reward: {reward:.4f})")
            
            # Generate the visualizations
            generate_visualizations(graph, best_viz_dir, timestamp, logging.getLogger())
            
            # Log path to best visualizations
            logging.info(f"Best episode visualizations saved to {best_viz_dir}")
            print(f"Best episode visualizations saved to {best_viz_dir}")
            
            return best_viz_dir
        except Exception as e:
            logging.warning(f"Error generating best episode visualizations: {e}")
            print(f"Error generating best episode visualizations: {e}")
            return None

@hydra.main(version_base=None, config_path="configs", config_name="theory_discovery")
def main(cfg: DictConfig) -> None:
    """Run theory building process."""
    print("Starting TheoryBuilder with configuration:")
    print(f"- Experiment: {cfg.experiment.name if hasattr(cfg.experiment, 'name') else 'unnamed'}")
    print(f"- Policy: {cfg.policy._target_ if hasattr(cfg.policy, '_target_') else cfg.policy.type}")
    print(f"- Max steps: {cfg.experiment.max_steps}")
    
    # Initialize and run the theory builder
    try:
        builder = TheoryBuilder(cfg)
        
        # Log basic policy info
        logger = logging.getLogger()
        logger.info(f"Using policy: {builder.policy.__class__.__name__}")
        if hasattr(builder.policy, 'concept_selection'):
            logger.info(f"Concept selection strategy: {builder.policy.concept_selection}")
        if hasattr(builder.policy, 'action_selection'):
            logger.info(f"Action selection strategy: {builder.policy.action_selection}")
        
        # Run the builder
        total_reward = builder.run()
        
        # Final completion message - only print this once at the very end
        # Note(George; 4/9): This returned the aggregated reward across all episodes
        print(f"\nExperiment completed successfully with total reward: {total_reward}")
        return total_reward
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user")
        return None
    except Exception as e:
        print(f"Error running experiment: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        # Ensure resources are cleaned up
        cleanup_resources()

# Add this if name == main block to handle signal interrupts and set up environment
if __name__ == "__main__":
    # Set Hydra environment variables
    os.environ["HYDRA_FULL_ERROR"] = "1"
    
    # Generate unique directory name first
    unique_dir = generate_unique_dir()
    output_dir = os.path.join(os.getcwd(), "outputs/theory_discovery", unique_dir)
    
    # Set Hydra's output directory to our custom one
    os.environ["HYDRA_RUN_DIR"] = output_dir
    os.environ["HYDRA_OUTPUT_SUBDIR"] = "."
    
    # Global flag to track interruption
    interrupted = False
    cleanup_done = False
    
    # Define signal handler
    def signal_handler(sig, frame):
        global interrupted, cleanup_done
        print("\nInterrupt received, cleaning up resources...")
        
        if not cleanup_done:
            try:
                cleanup_resources()
                cleanup_done = True
                print("Cleanup complete, exiting.")
            except Exception as e:
                print(f"Error during cleanup: {e}")
            finally:
                # Directly exit without returning to the signal handler
                os._exit(1)  # Use os._exit to force immediate termination
    
    # Register signal handlers for clean shutdown
    signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # Termination signal
    
    # Register cleanup at exit - this avoids redundant cleanup calls
    def cleanup_at_exit():
        global cleanup_done
        if not cleanup_done:
            cleanup_resources()
            cleanup_done = True
    
    atexit.register(cleanup_at_exit)
    
    try:
        # Run with Hydra
        main()
    except KeyboardInterrupt:
        if not cleanup_done:
            print("\nInterrupt received, cleaning up resources...")
            cleanup_resources()
            cleanup_done = True
            print("Cleanup complete, exiting.")
        sys.exit(0)
    except Exception as e:
        if not cleanup_done:
            print(f"Error occurred: {e}")
            cleanup_resources()
            cleanup_done = True
        sys.exit(1)