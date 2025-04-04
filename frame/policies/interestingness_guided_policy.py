"""Enhanced Interestingness-Guided Policy implementation for the FRAME system.

This policy can be configured to use different strategies for selecting concepts
and actions, with the ability to mimic various selection approaches including
the original HeuristicPolicy.

Key Features:
- Flexible concept selection strategies: direct scoring, measure-based, or random
- Flexible action selection strategies: simulation-based, rule-based, or pure random
- Ability to configure each stage independently to create different policy behaviors
- Can fully mimic the behavior of the HeuristicPolicy with appropriate configuration
- Support for custom interestingness functions that operate on the knowledge graph

Examples of use:
```python
# Example 1: Create a policy that mimics the original HeuristicPolicy
heuristic_like = InterestingnessGuidedPolicy.create_like_heuristic_policy(
    interestingness_measures=[comprehensibility, parsimony],
    interestingness_weights=[0.5, 0.5],
    top_k_concepts=8,
    temperature=1.5
)

# Example 2: Create a policy that uses direct interestingness scoring
def my_interestingness_scorer(entity_id, graph):
    # Your custom logic to score an entity's interestingness
    return score

direct_policy = InterestingnessGuidedPolicy(
    concept_selection=ConceptSelectionStrategy.DIRECT_INTERESTINGNESS,
    action_selection=ActionSelectionStrategy.SIMULATE_AND_SCORE,
    interestingness_scorer=my_interestingness_scorer,
    top_k_concepts=5,
    simulation_limit=20,
    temperature=1.2
)

# Example 3: Create a policy that loads the interestingness function from a file
file_policy = InterestingnessGuidedPolicy(
    concept_selection=ConceptSelectionStrategy.DIRECT_INTERESTINGNESS,
    action_selection=ActionSelectionStrategy.SIMULATE_AND_SCORE,
    interestingness_function_path="path/to/function.py",
    top_k_concepts=5,
    temperature=1.0
)
```

See the main function at the bottom of this file for more detailed usage examples.
"""

from typing import List, Dict, Any, Optional, Union, Callable, Tuple, Literal
import numpy as np
from collections import defaultdict
import logging
from enum import Enum, auto
import os
import importlib.util
import sys

from frame.policies.base import Policy
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.environments.math_env import ValidAction, MathEnv
from frame.productions.base import ProductionRule
from frame.interestingness.base import Interestingness

# Initialize logger
logger = logging.getLogger(__name__)

# Define strategy types as enums
class ConceptSelectionStrategy(Enum):
    """Strategies for selecting interesting concepts."""
    DIRECT_INTERESTINGNESS = auto()  # Score concepts directly using interestingness function
    MEASURE_BASED = auto()           # Use list of Interestingness measures (like HeuristicPolicy)
    RANDOM = auto()                  # Random selection

class ActionSelectionStrategy(Enum):
    """Strategies for selecting actions."""
    SIMULATE_AND_SCORE = auto()      # Simulate actions and score resulting entities
    RULE_BASED_RANDOM = auto()       # Select rules randomly, then actions within rules (like HeuristicPolicy)
    PURE_RANDOM = auto()             # Completely random selection

class InterestingnessGuidedPolicy(Policy):
    """
    A flexible policy that uses interestingness in various ways to guide action selection.
    
    This policy can be configured to use different strategies for selecting
    concepts and actions, allowing it to mimic various approaches including
    the original HeuristicPolicy. The policy operates in two main stages:
    
    1. Concept Selection: Identifies the most interesting concepts to use as inputs
       for possible actions. This stage uses one of three strategies:
       - DIRECT_INTERESTINGNESS: Uses a single scoring function to evaluate concepts
       - MEASURE_BASED: Uses multiple interestingness measures (like HeuristicPolicy)
       - RANDOM: Selects concepts randomly
       
    2. Action Selection: Chooses the most promising action from valid candidates.
       This stage uses one of three strategies:
       - SIMULATE_AND_SCORE: Simulates each action's outcome and scores the result
       - RULE_BASED_RANDOM: First selects a rule randomly, then an action within that rule
       - PURE_RANDOM: Selects an action completely randomly
       
    By combining different strategies for each stage, this policy can be configured
    to behave in various ways - from completely random exploration to sophisticated
    simulation-based approaches or anything in between.
    
    Implementation Note:
    This policy is a generalization of the HeuristicPolicy. To replicate the 
    HeuristicPolicy behavior exactly, use:
    - concept_selection=MEASURE_BASED with interestingness measures
    - action_selection=RULE_BASED_RANDOM
    The convenience method create_like_heuristic_policy() automates this configuration.
    """
    
    def __init__(self, 
                 rules: List[ProductionRule] = None,
                 # Concept selection parameters 
                 concept_selection: ConceptSelectionStrategy = ConceptSelectionStrategy.DIRECT_INTERESTINGNESS,
                 interestingness_scorer: Optional[Callable[[str, KnowledgeGraph], float]] = None,
                 interestingness_function_path: Optional[str] = None,
                 interestingness_measures: List[Interestingness] = None,
                 interestingness_weights: List[float] = None,
                 top_k_concepts: int = 5,
                 # Action selection parameters
                 action_selection: ActionSelectionStrategy = ActionSelectionStrategy.SIMULATE_AND_SCORE,
                 action_selection_params: Optional[Dict[str, Any]] = None,
                 # Common parameters
                 temperature: float = 1.0,
                 **kwargs):
        """
        Initialize the interestingness-guided policy.
        
        Args:
            rules: List of available production rules.
            
            # Concept selection parameters
            concept_selection: Strategy to use for sampling interesting concepts.
            interestingness_scorer: A function that takes (entity_id, graph) and returns a score.
                                    Used when concept_selection=DIRECT_INTERESTINGNESS.
            interestingness_function_path: Path to a Python file containing an interestingness 
                                           function. If provided, will load the function from 
                                           this file and use it as the interestingness scorer.
            interestingness_measures: List of Interestingness objects. Used when 
                                     concept_selection=MEASURE_BASED.
            interestingness_weights: Weights for each measure. Used when 
                                    concept_selection=MEASURE_BASED.
            top_k_concepts: Number of top concepts to consider as inputs.
            
            # Action selection parameters
            action_selection: Strategy for selecting actions.
            action_selection_params: Dictionary of parameters specific to the action selection
                                    strategy. Supported parameters include:
                                    - 'simulation_limit': Maximum actions to simulate 
                                      (for SIMULATE_AND_SCORE)
            
            # Common parameters
            temperature: Temperature for sampling (higher = more uniform).
            **kwargs: Additional parameters.
        """
        # This policy does not require full action enumeration
        super().__init__(requires_enumeration=False, **kwargs)
        self.rules = rules or []
        
        # Set concept selection strategy
        self.concept_selection = concept_selection
        
        # Initialize storage for loaded interestingness function
        self._loaded_interestingness_fn = None
        
        # Load interestingness function from file if path is provided
        if interestingness_function_path:
            try:
                # Check if the file exists
                if os.path.exists(interestingness_function_path):
                    logger.info(f"Loading interestingness function from: {interestingness_function_path}")
                    self._loaded_interestingness_fn = self._load_function_from_file(interestingness_function_path)
                    logger.info(f"Successfully loaded interestingness function from file")
                else:
                    # Log a warning if the file doesn't exist
                    logger.warning(f"Interestingness function file not found: {interestingness_function_path}")
            except Exception as e:
                # Log error during loading
                logger.error(f"Error loading interestingness function from {interestingness_function_path}: {e}")
        
        # Configure interestingness measures/scorer based on concept selection strategy
        if concept_selection == ConceptSelectionStrategy.DIRECT_INTERESTINGNESS:
            # If a function was loaded from file, use that
            if self._loaded_interestingness_fn:
                self.interestingness_scorer = self._loaded_interestingness_fn
                logger.info("Using interestingness function loaded from file")
            # Otherwise check for direct interestingness_scorer parameter
            elif interestingness_scorer is None:
                logger.warning("No interestingness_scorer provided. Will use random scoring.")
                self.interestingness_scorer = lambda entity_id, graph: 0.0
            else:
                self.interestingness_scorer = interestingness_scorer
                
        elif concept_selection == ConceptSelectionStrategy.MEASURE_BASED:
            if interestingness_measures is None or len(interestingness_measures) == 0:
                logger.warning("No interestingness_measures provided. Will use random scoring.")
                self.interestingness_measures = []
            else:
                self.interestingness_measures = interestingness_measures
                
            # Set weights for measures
            if interestingness_weights and len(interestingness_measures or []) > 0:
                self.interestingness_weights = interestingness_weights
                if len(self.interestingness_weights) != len(self.interestingness_measures):
                    logger.warning("interestingness_weights length doesn't match measures. Using equal weights.")
                    self.interestingness_weights = [1.0 / len(self.interestingness_measures)] * len(self.interestingness_measures)
            elif len(interestingness_measures or []) > 0:
                # Default to equal weights
                self.interestingness_weights = [1.0 / len(self.interestingness_measures)] * len(self.interestingness_measures)
            else:
                self.interestingness_weights = []
                
        # Set action selection strategy
        self.action_selection = action_selection
        
        # Process action selection parameters
        self.action_selection_params = action_selection_params or {}
        
        # Extract and validate simulation limit if using SIMULATE_AND_SCORE
        self.simulation_limit = self.action_selection_params.get('simulation_limit', 20)
        if action_selection == ActionSelectionStrategy.SIMULATE_AND_SCORE:
            if self.simulation_limit <= 0:
                logger.warning("Invalid simulation_limit provided. Using default value of 20.")
                self.simulation_limit = 20
        
        # Other parameters
        assert top_k_concepts > 0, "top_k_concepts must be greater than 0"
        self.top_k_concepts = top_k_concepts
        
        self.temperature = max(temperature, 1e-6)  # Ensure temperature is positive
        
        # Action history
        self.action_history = []
    
    def _load_function_from_file(self, file_path: str) -> Callable[[str, KnowledgeGraph], float]:
        """
        Load an interestingness function from a Python file.
        
        Args:
            file_path: Path to the Python file containing the function
            
        Returns:
            The loaded function that takes (entity_id, graph) and returns a float
            
        Raises:
            ImportError: If the file cannot be imported
            AttributeError: If the expected function is not found in the module
        """
        try:
            # Get the module name from the file path
            module_name = os.path.basename(file_path).replace('.py', '')
            
            # Create a spec from the file path
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            if spec is None:
                raise ImportError(f"Could not create spec from {file_path}")
                
            # Create a module from the spec
            module = importlib.util.module_from_spec(spec)
            
            # Add the module to sys.modules
            sys.modules[module_name] = module
            
            # Execute the module in its own namespace
            spec.loader.exec_module(module)
            
            # Look for calculate_interestingness function
            if hasattr(module, 'calculate_interestingness'):
                return getattr(module, 'calculate_interestingness')
            else:
                # If we get here, we couldn't find a suitable function
                raise AttributeError(f"Could not find calculate_interestingness function in {file_path}")
            
        except Exception as e:
            logger.error(f"Error loading interestingness function from {file_path}: {e}")
            # Return a default function that always returns 0
            return lambda entity_id, graph: 0.0

    def set_rules(self, rules: List[ProductionRule]) -> None:
        """Set the available production rules."""
        self.rules = rules

    def set_interestingness_scorer(self, scorer: Callable[[str, KnowledgeGraph], float]) -> None:
        """Update the interestingness scorer function used with DIRECT_INTERESTINGNESS strategy."""
        if self.concept_selection == ConceptSelectionStrategy.DIRECT_INTERESTINGNESS:
            self.interestingness_scorer = scorer
        else:
            logger.warning("Ignoring interestingness_scorer as concept_selection strategy is not DIRECT_INTERESTINGNESS")
    
    def set_interestingness_measures(self, measures: List[Interestingness], weights: Optional[List[float]] = None) -> None:
        """Update the interestingness measures used with MEASURE_BASED strategy."""
        if self.concept_selection == ConceptSelectionStrategy.MEASURE_BASED:
            self.interestingness_measures = measures
            if weights:
                self.interestingness_weights = weights
            else:
                # Default to equal weights
                self.interestingness_weights = [1.0 / len(self.interestingness_measures)] * len(self.interestingness_measures)
                logger.info(f"Using equal weights for interestingness measures: {self.interestingness_weights}")
        else:
            logger.warning("Ignoring interestingness_measures as concept_selection strategy is not MEASURE_BASED")
            
    def select_action(self, env: MathEnv) -> Optional[ValidAction]:
        """
        Generate an action using the configured strategies.
        
        Different concept and action selection strategies can be combined
        to create various behaviors:
        
        1. Using DIRECT_INTERESTINGNESS + SIMULATE_AND_SCORE: 
           - Score concepts directly with the scorer
           - Simulate actions and score resulting entities
        
        2. Using MEASURE_BASED + RULE_BASED_RANDOM (behaves like HeuristicPolicy):
           - Sample concepts using interestingness measures
           - Select rules randomly, then actions within rules
           
        Args:
            env: The math environment containing the current state.
            
        Returns:
            A ValidAction object or None if no valid action is found.
        """
        graph = env.graph
        
        if not self.rules:
            logger.warning("No rules available.")
            return None
            
        # 1. Sample interesting concepts based on the selected strategy
        all_concepts = graph.get_all_concepts()
        if not all_concepts:
            logger.info("No concepts in the graph.")
            return None
        
        # Initialize measures with current graph if using MEASURE_BASED
        if self.concept_selection == ConceptSelectionStrategy.MEASURE_BASED:
            for measure in self.interestingness_measures:
                if not hasattr(measure, 'knowledge_graph') or measure.knowledge_graph is None:
                    measure.knowledge_graph = graph
                elif measure.knowledge_graph != graph:
                    measure.knowledge_graph = graph
            
        # Sample concepts using the selected strategy
        sampled_concepts = self._sample_concepts(graph, all_concepts)
        if not sampled_concepts:
            logger.info("Could not sample any interesting concepts.")
            return None

        # 2. Generate candidate actions involving these concepts
        try:
            # Only consider actions derived from the sampled interesting concepts
            candidate_actions = env._compute_valid_actions(
                concepts=sampled_concepts, conjectures=[]
            ) 
        except Exception as e:
            logger.error(f"Error computing valid actions: {e}")
            return None

        # 3. Filter out actions already applied
        candidate_actions = [action for action in candidate_actions 
                             if action not in env.applied_actions]
        
        if not candidate_actions:
            logger.info("No new valid actions found from sampled concepts.")
            return None
            
        # 4. Select an action based on the configured strategy
        if self.action_selection == ActionSelectionStrategy.SIMULATE_AND_SCORE:
            return self._select_action_by_simulation(env, candidate_actions)
            
        elif self.action_selection == ActionSelectionStrategy.RULE_BASED_RANDOM:
            return self._select_action_by_rule_random(env, candidate_actions)
            
        else:  # ActionSelectionStrategy.PURE_RANDOM
            return candidate_actions[self.rng.randint(0, len(candidate_actions))]
    
    def _sample_concepts(self, graph: KnowledgeGraph, concepts: List[str]) -> List[str]:
        """
        Sample interesting concepts using the configured strategy.
        
        Args:
            graph: The knowledge graph.
            concepts: List of concept IDs to sample from.
            
        Returns:
            A list of sampled concept IDs.
        """
        if not concepts:
            return []
            
        # If we have fewer concepts than k, just return all concepts
        if len(concepts) <= self.top_k_concepts:
            return concepts
            
        # Use different sampling strategies based on configuration
        if self.concept_selection == ConceptSelectionStrategy.DIRECT_INTERESTINGNESS:
            return self._sample_concepts_direct(graph, concepts, self.top_k_concepts)
            
        elif self.concept_selection == ConceptSelectionStrategy.MEASURE_BASED:
            return self._sample_concepts_measure_based(graph, concepts, self.top_k_concepts)
            
        else:  # ConceptSelectionStrategy.RANDOM
            indices = self.rng.choice(len(concepts), size=self.top_k_concepts, replace=False)
            return [concepts[i] for i in indices]
    
    def _sample_concepts_direct(self, graph: KnowledgeGraph, concepts: List[str], k: int) -> List[str]:
        """
        Sample concepts directly using the interestingness_scorer.
        
        Args:
            graph: The knowledge graph.
            concepts: List of concept IDs to sample from.
            k: Number of concepts to sample.
            
        Returns:
            A list of sampled concept IDs.
        """
        # Calculate interestingness scores
        try:
            scores = [self.interestingness_scorer(c_id, graph) for c_id in concepts]
        except Exception as e:
            logger.error(f"Error calculating interestingness scores: {e}")
            # Fallback to random sampling
            indices = self.rng.choice(len(concepts), size=k, replace=False)
            return [concepts[i] for i in indices]
            
        scores = np.array(scores)
        
        # If all scores are identical, sample randomly
        if np.all(scores == scores[0]):
            indices = self.rng.choice(len(concepts), size=k, replace=False)
            return [concepts[i] for i in indices]
            
        # Make scores non-negative for softmax
        scores = scores - np.min(scores)
        
        # If all adjusted scores are zero, sample randomly
        if np.sum(scores) == 0:
            indices = self.rng.choice(len(concepts), size=k, replace=False)
            return [concepts[i] for i in indices]
            
        # Apply softmax with temperature
        scores_temp = scores / self.temperature
        exp_scores = np.exp(scores_temp - np.max(scores_temp))  # Numerical stability
        probs = exp_scores / np.sum(exp_scores)
        
        # Handle potential numerical issues
        if np.isnan(probs).any() or not np.isclose(np.sum(probs), 1.0):
            logger.warning("Invalid probability distribution for concept sampling.")
            indices = self.rng.choice(len(concepts), size=k, replace=False)
            return [concepts[i] for i in indices]
            
        # Sample using the probability distribution
        indices = self.rng.choice(len(concepts), size=k, replace=False, p=probs)
        return [concepts[i] for i in indices]
        
    def _sample_concepts_measure_based(self, graph: KnowledgeGraph, concepts: List[str], k: int) -> List[str]:
        """
        Sample concepts using multiple interestingness measures (like HeuristicPolicy).
        
        Args:
            graph: The knowledge graph.
            concepts: List of concept IDs to sample from.
            k: Number of concepts to sample.
            
        Returns:
            List of sampled concept IDs.
        """
        # Calculate combined scores for each concept using measures with weights
        scores = np.zeros(len(concepts))
        
        # If no measures, use random sampling
        if not self.interestingness_measures:
            indices = self.rng.choice(len(concepts), size=k, replace=True)
            sampled_concepts = [concepts[i] for i in indices]
            return list(set(sampled_concepts))  # Deduplicate
            
        # Calculate scores using measures and weights
        for i, entity_id in enumerate(concepts):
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
                    logger.warning(f"Error scoring entity {entity_id} with measure {measure.__class__.__name__}: {e}")
                    continue
                    
            scores[i] = entity_score
            
        # If no valid scores, use random sampling
        if np.all(scores == 0):
            indices = self.rng.choice(len(concepts), size=k, replace=True)
            sampled_concepts = [concepts[i] for i in indices]
            return list(set(sampled_concepts))  # Deduplicate
        
        # Apply temperature to scores
        scores_temp = scores / self.temperature
        # Subtract max for numerical stability
        scores_temp = scores_temp - np.max(scores_temp)
        # Convert to probabilities with softmax
        exp_scores = np.exp(scores_temp)
        probs = exp_scores / np.sum(exp_scores)
        
        # Sample concepts with replacement (like original HeuristicPolicy)
        indices = self.rng.choice(len(concepts), size=k, replace=True, p=probs)
        sampled_concepts = [concepts[i] for i in indices]
        
        # Deduplicate concepts (like original HeuristicPolicy)
        return list(set(sampled_concepts))

    def _select_action_by_simulation(self, env: MathEnv, candidate_actions: List[ValidAction]) -> Optional[ValidAction]:
        """
        Select an action by simulating outcomes and scoring resulting entities.
        
        This strategy:
        1. Subsamples candidate actions if there are too many (based on simulation_limit)
        2. Simulates each action by temporarily applying the rule to get a hypothetical entity
        3. Scores each hypothetical entity using the configured interestingness approach
        4. Samples an action probabilistically based on the scores
        
        Args:
            env: The math environment.
            candidate_actions: List of valid actions to consider.
            
        Returns:
            Selected action or None if no action could be selected.
        """
        graph = env.graph
        
        # Randomly subsample candidates to keep computation manageable
        if len(candidate_actions) > self.simulation_limit:
            indices = self.rng.choice(
                len(candidate_actions), 
                size=self.simulation_limit, 
                replace=False
            )
            actions_to_simulate = [candidate_actions[i] for i in indices]
            logger.debug(f"Randomly subsampled {self.simulation_limit} actions from {len(candidate_actions)} candidates.")
        else:
            actions_to_simulate = candidate_actions
            logger.debug(f"Using all {len(candidate_actions)} candidate actions.")

        # Simulate actions and score hypothetical outcomes
        simulated_results = []  # List of (action, score)
        for action in actions_to_simulate:
            try:
                rule = self.rules[action.rule_idx]
                
                # Skip if any input node no longer exists
                if not all(node_id in graph.nodes for node_id in action.input_nodes):
                    continue  
                
                # Get input entities
                input_entities = [graph.nodes[node_id]['entity'] for node_id in action.input_nodes]
                
                # Simulate rule application (no changes to the environment)
                hypothetical_entity = rule.apply(*input_entities, **action.params)
                
                if hypothetical_entity is None:
                    continue
                
                # Score the hypothetical entity 
                try:
                    # Create a temporary ID for the hypothetical entity
                    fake_entity_id = f"hyp_{hypothetical_entity.name}_{id(hypothetical_entity)}"
                    
                    # Score based on the concept selection strategy
                    if self.concept_selection == ConceptSelectionStrategy.DIRECT_INTERESTINGNESS:
                        # Use the direct interestingness scorer
                        predicted_score = self.interestingness_scorer(fake_entity_id, graph)
                    elif self.concept_selection == ConceptSelectionStrategy.MEASURE_BASED:
                        # Compute score using measures and weights
                        predicted_score = 0.0
                        for j, measure in enumerate(self.interestingness_measures):
                            try:
                                weight = self.interestingness_weights[j] if j < len(self.interestingness_weights) else 1.0
                                score = measure.score_entity(fake_entity_id)
                                predicted_score += weight * score.score
                            except Exception:
                                continue
                    else:
                        # Random strategy - assign random score
                        predicted_score = self.rng.random()
                        
                    simulated_results.append((action, predicted_score))
                except Exception as e:
                    logger.warning(f"Error scoring hypothetical entity: {e}")
                    continue
                    
            except Exception as e:
                logger.warning(f"Error simulating action: {e}")
                continue

        if not simulated_results:
            logger.info("No actions could be successfully simulated and scored.")
            # Fallback to random selection if simulation failed for all
            if candidate_actions:
                return candidate_actions[self.rng.randint(0, len(candidate_actions))]
            return None

        # Sample an action probabilistically based on scores
        actions, scores = zip(*simulated_results)
        scores = np.array(scores)
        
        # Handle case where all scores are identical (including all zeros)
        if np.all(scores == scores[0]):
            return actions[self.rng.randint(0, len(actions))]  # Uniform random choice
            
        # Apply temperature and convert to probabilities
        scores = scores - np.min(scores)  # Make all scores non-negative
        if np.sum(scores) == 0:
            probs = np.ones(len(scores)) / len(scores)  # Uniform if all scores are 0
        else:
            # Apply softmax with temperature
            scores_temp = scores / self.temperature
            exp_scores = np.exp(scores_temp - np.max(scores_temp))  # Numerical stability
            probs = exp_scores / np.sum(exp_scores)
        
        # Ensure valid probability distribution
        if np.isnan(probs).any() or not np.isclose(np.sum(probs), 1.0):
            logger.warning("Invalid probability distribution. Using uniform.")
            probs = np.ones(len(actions)) / len(actions)
            
        # Sample an action based on probabilities
        chosen_index = self.rng.choice(len(actions), p=probs)
        selected_action = actions[chosen_index]
        
        rule_name = self.rules[selected_action.rule_idx].name
        logger.info(f"Selected action with rule '{rule_name}' (score: {scores[chosen_index]:.4f})")
        return selected_action
    
    def _select_action_by_rule_random(self, env: MathEnv, candidate_actions: List[ValidAction]) -> Optional[ValidAction]:
        """
        Select an action by first choosing a rule randomly, then an action within that rule.
        This mimics the original HeuristicPolicy's approach.
        
        Args:
            env: The math environment.
            candidate_actions: List of valid actions to consider.
            
        Returns:
            Selected action or None if no action could be selected.
        """
        # Group actions by rule
        valid_actions_by_rule = defaultdict(list)
        for action in candidate_actions:
            rule_name = self.rules[action.rule_idx].name
            valid_actions_by_rule[rule_name].append(action)
        
        # Get all rule names
        rule_names = list(valid_actions_by_rule.keys())
        
        # Sample a random rule and then a random action from that rule
        selected_rule_name = rule_names[self.rng.randint(0, len(rule_names))]
        rule_actions = valid_actions_by_rule[selected_rule_name]
        selected_action = rule_actions[self.rng.randint(0, len(rule_actions))]
        
        logger.info(f"Selected action with rule '{selected_rule_name}'")
        return selected_action

    def update(self, 
              env: MathEnv,
              action: Union[int, ValidAction], 
              reward: float, 
              done: bool) -> None:
        """Record the action and observed reward."""
        self.action_history.append({
            'action': action,
            'reward': reward,
            'done': done
        })
        
    @classmethod
    def create_like_heuristic_policy(cls, 
                                    rules: List[ProductionRule] = None,
                                    interestingness_measures: List[Interestingness] = None,
                                    interestingness_weights: List[float] = None,
                                    top_k_concepts: int = 5,
                                    temperature: float = 1.0,
                                    action_selection_params: Optional[Dict[str, Any]] = None,
                                    **kwargs) -> 'InterestingnessGuidedPolicy':
        """
        Create an instance configured to behave like the original HeuristicPolicy.
        
        This factory method provides a convenient way to create a policy instance
        that mimics the behavior of the original HeuristicPolicy. It sets the
        concept selection strategy to MEASURE_BASED and the action selection
        strategy to RULE_BASED_RANDOM, which together replicate the HeuristicPolicy's
        approach to selecting actions.
        
        Args:
            rules: List of available production rules.
            interestingness_measures: List of interestingness measures.
            interestingness_weights: Weights for each measure.
            top_k_concepts: Number of top concepts to consider.
            temperature: Temperature for sampling.
            action_selection_params: Additional parameters for action selection.
            **kwargs: Additional parameters passed to the constructor.
            
        Returns:
            An InterestingnessGuidedPolicy instance configured to mimic HeuristicPolicy.
        """
        return cls(
            rules=rules,
            concept_selection=ConceptSelectionStrategy.MEASURE_BASED,
            interestingness_measures=interestingness_measures,
            interestingness_weights=interestingness_weights,
            top_k_concepts=top_k_concepts,
            action_selection=ActionSelectionStrategy.RULE_BASED_RANDOM,
            action_selection_params=action_selection_params,
            temperature=temperature,
            **kwargs
        ) 

def main():
    """
    Demonstrate usage of the InterestingnessGuidedPolicy with different configurations.
    
    This function shows examples of:
    1. Creating a policy that mimics the original HeuristicPolicy
    2. Creating a policy using direct interestingness scoring
    3. Creating a hybrid policy with different selection strategies
    4. Creating a completely random policy
    
    These examples are intended to illustrate the flexibility of the
    InterestingnessGuidedPolicy and show how it can be configured for
    different exploration strategies.
    """
    import logging
    from frame.interestingness.hr.comprehensibility import Comprehensibility
    from frame.interestingness.hr.parsimony import Parsimony
    from frame.knowledge_base.knowledge_graph import KnowledgeGraph
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Create an empty knowledge graph for demonstration purposes
    # In a real application, this would contain actual mathematical concepts
    graph = KnowledgeGraph()
    
    # For demonstration purposes, we'll create some interestingness measures
    # Initialize them with the knowledge graph
    comprehensibility = Comprehensibility(knowledge_graph=graph)
    parsimony = Parsimony(knowledge_graph=graph)
    
    logger.info("Created interestingness measures with an empty knowledge graph")
    logger.info("This is for demonstration only - no actual scoring will occur")
    
    # Example 1: Policy that mimics the original HeuristicPolicy
    # ----------------------------------------------------------
    # This shows how to use the convenience factory method
    heuristic_mimic = InterestingnessGuidedPolicy.create_like_heuristic_policy(
        interestingness_measures=[comprehensibility, parsimony],
        interestingness_weights=[0.6, 0.4],
        top_k_concepts=8,
        temperature=1.5
    )
    
    logger.info("\nExample 1: Policy that mimics HeuristicPolicy")
    logger.info(f"  Concept selection: {heuristic_mimic.concept_selection}")
    logger.info(f"  Action selection: {heuristic_mimic.action_selection}")
    logger.info(f"  Using {len(heuristic_mimic.interestingness_measures)} interestingness measures")
    
    # Example 2: Policy with direct interestingness scoring
    # ----------------------------------------------------
    # This example uses a custom interestingness scorer function
    
    def custom_interestingness_scorer(entity_id, graph):
        """A simple example interestingness scorer."""
        # In a real application, this would analyze properties of the entity
        # For this example, we'll just use a simple heuristic based on the entity_id
        return len(entity_id) / 10.0  # Simple normalization
    
    direct_policy = InterestingnessGuidedPolicy(
        concept_selection=ConceptSelectionStrategy.DIRECT_INTERESTINGNESS,
        action_selection=ActionSelectionStrategy.SIMULATE_AND_SCORE,
        interestingness_scorer=custom_interestingness_scorer,
        top_k_concepts=5,
        action_selection_params={'simulation_limit': 25},  # More simulations
        temperature=1.2
    )
    
    logger.info("\nExample 2: Policy with direct interestingness scoring")
    logger.info(f"  Concept selection: {direct_policy.concept_selection}")
    logger.info(f"  Action selection: {direct_policy.action_selection}")
    logger.info(f"  Simulation limit: {direct_policy.simulation_limit}")

    # Example 3: Hybrid policy
    # -----------------------
    # This example uses measure-based concept selection but simulation-based action selection
    
    hybrid_policy = InterestingnessGuidedPolicy(
        concept_selection=ConceptSelectionStrategy.MEASURE_BASED,
        action_selection=ActionSelectionStrategy.SIMULATE_AND_SCORE,
        interestingness_measures=[comprehensibility, parsimony],
        interestingness_weights=[0.5, 0.5],
        top_k_concepts=6,
        action_selection_params={'simulation_limit': 15},
        temperature=1.0
    )
    
    logger.info("\nExample 3: Hybrid policy")
    logger.info(f"  Concept selection: {hybrid_policy.concept_selection}")
    logger.info(f"  Action selection: {hybrid_policy.action_selection}")
    logger.info(f"  This policy uses measures to select concepts")
    logger.info(f"  but simulates action outcomes for better action selection.")
    
    # Example 4: Random policy
    # -----------------------
    # This example uses random selection for both concepts and actions
    
    random_policy = InterestingnessGuidedPolicy(
        concept_selection=ConceptSelectionStrategy.RANDOM,
        action_selection=ActionSelectionStrategy.PURE_RANDOM,
        top_k_concepts=10
    )
    
    logger.info("\nExample 4: Random policy")
    logger.info(f"  Concept selection: {random_policy.concept_selection}")
    logger.info(f"  Action selection: {random_policy.action_selection}")
    logger.info(f"  This policy performs pure random exploration.")
    
    # Summary
    logger.info("\nSummary:")
    logger.info("The InterestingnessGuidedPolicy is a flexible policy framework that can:")
    logger.info("1. Mimic the original HeuristicPolicy")
    logger.info("2. Use direct interestingness scoring of entities")
    logger.info("3. Create hybrid approaches with different selection strategies")
    logger.info("4. Perform pure random exploration")
    logger.info("\nBy configuring concept selection and action selection independently,")
    logger.info("this policy can be adapted to many different exploration strategies.")


if __name__ == "__main__":
    main() 