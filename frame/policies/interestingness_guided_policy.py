"""Enhanced Interestingness-Guided Policy implementation for the FRAME system.

This policy can be configured to use different strategies for selecting concepts
and actions, allowing flexible exploration strategies for mathematical discovery.

Key Features:
- Flexible concept selection strategies: interestingness scoring or random
- Flexible action selection strategies: simulation-based, rule-based, or pure random
- Ability to configure each stage independently to create different policy behaviors
- Support for custom interestingness functions that operate on the knowledge graph

Examples of use:
```python
# Example 1: Create a policy using HR interestingness functions directly
hr_policy = InterestingnessGuidedPolicy(
    concept_selection=ConceptSelectionStrategy.INTERESTINGNESS,
    action_selection=ActionSelectionStrategy.SIMULATE_AND_SCORE,
    interestingness_scorer=HR_INTERESTINGNESS_FUNCTION,
    top_k_concepts=8,
    temperature=1.5
)

# Example 2: Create a policy that uses custom interestingness scoring
def my_interestingness_scorer(entity_id, graph):
    # Your custom logic to score an entity's interestingness
    return score

direct_policy = InterestingnessGuidedPolicy(
    concept_selection=ConceptSelectionStrategy.INTERESTINGNESS,
    action_selection=ActionSelectionStrategy.SIMULATE_AND_SCORE,
    interestingness_scorer=my_interestingness_scorer,
    top_k_concepts=5,
    simulation_limit=20,
    temperature=1.2
)

# Example 3: Create a policy that loads the interestingness function from a file
file_policy = InterestingnessGuidedPolicy(
    concept_selection=ConceptSelectionStrategy.INTERESTINGNESS,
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
import functools  # Added import for functools
import traceback
import copy  # Add import for deepcopy

from frame.policies.base import Policy
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.environments.math_env import ValidAction, MathEnv
from frame.productions.base import ProductionRule
from frame.knowledge_base.entities import Concept, Conjecture, Theorem
from frame.knowledge_base.knowledge_graph import ConstructionStep
from frame.interestingness.learning.dsl_primitives import (
    HR_INTERESTINGNESS_FUNCTION,
)

# Initialize logger
logger = logging.getLogger(__name__)

# Define strategy types as enums
class ConceptSelectionStrategy(Enum):
    """Strategies for selecting interesting concepts."""
    INTERESTINGNESS = auto()  # Score concepts directly using interestingness function
    RANDOM = auto()           # Random selection

class ActionSelectionStrategy(Enum):
    """Strategies for selecting actions."""
    SIMULATE_AND_SCORE = auto()      # Simulate actions and score resulting entities
    RULE_BASED_RANDOM = auto()       # Select rules randomly, then actions within rules randomly
    PURE_RANDOM = auto()             # Completely random selection

class InterestingnessGuidedPolicy(Policy):
    """
    A flexible policy that uses interestingness in various ways to guide action selection.
    
    This policy can be configured to use different strategies for selecting
    concepts and actions. The policy operates in two main stages:
    
    1. Concept Selection: Identifies the most interesting concepts to use as inputs
       for possible actions. This stage uses one of two strategies:
       - INTERESTINGNESS: Uses a single scoring function to evaluate concepts
       - RANDOM: Selects concepts randomly
       
    2. Action Selection: Chooses the most promising action from valid candidates.
       This stage uses one of three strategies:
       - SIMULATE_AND_SCORE: Simulates each action's outcome and scores the result
       - RULE_BASED_RANDOM: First selects a rule randomly, then an action within that rule
       - PURE_RANDOM: Selects an action completely randomly
       
    By combining different strategies for each stage, this policy can be configured
    to behave in various ways - from completely random exploration to sophisticated
    simulation-based approaches or anything in between.
    """
    
    def __init__(self, 
                 rules: List[ProductionRule] = None,
                 # Concept selection parameters 
                 concept_selection: ConceptSelectionStrategy = ConceptSelectionStrategy.INTERESTINGNESS,
                 interestingness_scorer: Optional[Callable[[str, KnowledgeGraph], float]] = None,
                 interestingness_function_path: Optional[str] = None,
                 top_k_concepts: int = 5,
                 # Action selection parameters
                 action_selection: ActionSelectionStrategy = ActionSelectionStrategy.SIMULATE_AND_SCORE,
                 action_selection_params: Optional[Dict[str, Any]] = None,
                 # Common parameters
                 temperature: float = 1.0,
                 # Compatible with Hydra's nested params structure
                 params: Optional[Dict[str, Any]] = None,
                 **kwargs):
        """
        Initialize the interestingness-guided policy.
        
        Args:
            rules: List of available production rules.
            
            # Concept selection parameters
            concept_selection: Strategy to use for sampling interesting concepts.
            interestingness_scorer: A function that takes (entity_id, graph) and returns a score.
                                    Used when concept_selection=INTERESTINGNESS.
            interestingness_function_path: Path to a Python file containing an interestingness 
                                           function. If provided, will load the function from 
                                           this file and use it as the interestingness scorer.
                                           If relative, it's resolved relative to the project root.
            top_k_concepts: Number of top concepts to consider as inputs.
            
            # Action selection parameters
            action_selection: Strategy for selecting actions.
            action_selection_params: Dictionary of parameters specific to the action selection
                                    strategy. Supported parameters include:
                                    - 'simulation_limit': Maximum actions to simulate 
                                      (for SIMULATE_AND_SCORE)
            
            # Common parameters
            temperature: Temperature for sampling (higher = more uniform).
            params: Optional dictionary of parameters used with Hydra configs.
                    If provided, parameters from this dict will override direct parameters.
            **kwargs: Additional parameters.
            
        Raises:
            ValueError: If required parameters for the chosen strategies are missing or invalid
        """
        # Determine project root based on the location of this file
        policy_file_path = os.path.abspath(__file__)
        # Assumes structure: PROJECT_ROOT/frame/policies/interestingness_guided_policy.py
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(policy_file_path)))
        logger.debug(f"Determined project root for resolving paths: {project_root}")

        # Handle params from Hydra config if provided
        if params is not None:
            # Override with values from params dict if provided
            if 'concept_selection' in params:
                concept_selection = params['concept_selection']
            if 'interestingness_scorer' in params:
                interestingness_scorer = params['interestingness_scorer']
            if 'interestingness_function_path' in params:
                interestingness_function_path = params['interestingness_function_path']
            if 'top_k_concepts' in params:
                top_k_concepts = params['top_k_concepts']
            if 'action_selection' in params:
                action_selection = params['action_selection']
            if 'action_selection_params' in params:
                action_selection_params = params['action_selection_params']
            if 'temperature' in params:
                temperature = params['temperature']
                
            # Merge any additional params into kwargs
            for k, v in params.items():
                if k not in ('concept_selection', 'interestingness_scorer', 'interestingness_function_path',
                             'top_k_concepts', 'action_selection', 'action_selection_params', 
                             'temperature'):
                    kwargs[k] = v
        
        # Convert string enum values to Enum members if needed
        if isinstance(concept_selection, str):
            concept_selection = ConceptSelectionStrategy[concept_selection]
        if isinstance(action_selection, str):
            action_selection = ActionSelectionStrategy[action_selection]
        
        # This policy does not require full action enumeration
        super().__init__(requires_enumeration=False, **kwargs)
        self.rules = rules or []
        
        # Set concept selection strategy
        self.concept_selection = concept_selection
        
        # Common parameter validation
        assert top_k_concepts > 0, "top_k_concepts must be greater than 0"
        self.top_k_concepts = top_k_concepts
        
        # Set temperature
        self.temperature = temperature
        
        # Set action selection strategy
        self.action_selection = action_selection
        
        # Set simulation limit for SIMULATE_AND_SCORE strategy
        # (default used if not provided)
        action_selection_params = action_selection_params or {}
        self.simulation_limit = action_selection_params.get('simulation_limit', 10)
        self.action_selection_params = action_selection_params
        
        # We'll store the current graph for interestingness scoring
        self._current_graph = None
        
        # Configure internal scoring function based on concept selection strategy
        if concept_selection == ConceptSelectionStrategy.INTERESTINGNESS:
            # Load interestingness function from file if path is provided
            if interestingness_function_path:
                # Check if the provided path is already absolute
                if os.path.isabs(interestingness_function_path):
                    absolute_function_path = interestingness_function_path
                    logger.info(f"Loading interestingness function from provided absolute path: {absolute_function_path}")
                else:
                    # Resolve the relative path based on the project root
                    absolute_function_path = os.path.join(project_root, interestingness_function_path)
                    # Normalize the path (e.g., handle .. components, ensures consistent format)
                    absolute_function_path = os.path.normpath(absolute_function_path)
                    logger.info(f"Resolved relative path '{interestingness_function_path}' to absolute path: {absolute_function_path} (relative to project root: {project_root})")

                # Ensure the resolved path exists before loading
                if not os.path.exists(absolute_function_path):
                    raise FileNotFoundError(f"Resolved interestingness function file not found: {absolute_function_path} (original path: {interestingness_function_path}, project root: {project_root})")

                self._score_function = self._load_function_from_file(absolute_function_path)
            # Otherwise check for direct interestingness_scorer parameter
            elif interestingness_scorer is None:
                raise ValueError("For INTERESTINGNESS strategy, either interestingness_scorer or interestingness_function_path must be provided")
            else:
                self._score_function = interestingness_scorer
        else:
            # For RANDOM concept selection, still need a default function
            self._score_function = lambda entity_id, graph: 0.0  # Default to zero
        
        # This is the public scoring function that our internal code will call
        # It checks the graph and handles different argument patterns
        self.interestingness_scorer = self._score_function
        
        # Initialize action history
        self.action_history = []
    
    def _load_function_from_file(self, file_path: str) -> Callable[[str, KnowledgeGraph], float]:
        """
        Load an interestingness function from a Python file.
        
        The file should contain a function named 'calculate_interestingness' that 
        takes two parameters:
        - entity_id: str (the ID of the entity to score)
        - graph: KnowledgeGraph (the knowledge graph)
        
        and returns a float value representing the interestingness score.
        
        Args:
            file_path: Path to the Python file containing the function
            
        Returns:
            A callable function that takes entity_id and graph parameters
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            ImportError: If the module couldn't be imported
            AttributeError: If the function isn't found in the module
            ValueError: If the function has an invalid signature
        """
        # Make sure the file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Interestingness function file not found: {file_path}")
        
        try:
            # Get the directory and filename
            directory, filename = os.path.split(file_path)
            module_name = os.path.splitext(filename)[0]
            
            # Set up the spec
            spec = importlib.util.spec_from_file_location(module_name, file_path)
            if spec is None:
                raise ImportError(f"Failed to create module spec from {file_path}")
                
            # Load the module
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            
            # Check for calculate_interestingness function
            if not hasattr(module, 'calculate_interestingness'):
                raise AttributeError(
                    f"Module {module_name} doesn't contain a 'calculate_interestingness' function. "
                    f"Available functions: {[f for f in dir(module) if callable(getattr(module, f)) and not f.startswith('__')]}"
                )
            
            function = module.calculate_interestingness
            
            # Test that the function has the right signature (entity_id, graph)
            import inspect
            sig = inspect.signature(function)
            param_count = len(sig.parameters)
            
            if param_count < 2:
                raise ValueError(
                    f"The calculate_interestingness function should accept at least 2 parameters: "
                    f"entity_id and graph. Found {param_count} parameters: {list(sig.parameters.keys())}"
                )
            
            # Verify the function works by testing it
            test_graph = KnowledgeGraph()  # Create an empty test graph
            test_entity_id = "concept_999999"  # A dummy entity ID that follows the expected pattern
            
            try:
                # Add a dummy node to the graph for testing
                test_graph.add_node(test_entity_id, entity=None, node_type=NodeType.CONCEPT)
                
                # Try calling the function with the test parameters
                result = function(test_entity_id, test_graph)
                
                # Check that the result is a number
                if not isinstance(result, (int, float)):
                    raise TypeError(f"Function returned {type(result).__name__}, expected a number")
                    
                # Verify that the result is finite
                if not np.isfinite(result):
                    raise ValueError(f"Function returned {result}, which is not a finite number")
                    
                logger.info(f"Successfully loaded and validated interestingness function from {file_path}")
                
                # Return the function
                return function
            finally:
                # Clean up the test graph
                if test_entity_id in test_graph.nodes:
                    test_graph.remove_node(test_entity_id)
                
        except Exception as e:
            logger.error(f"Error loading interestingness function from {file_path}: {e}")
            
            # For debugging, show the traceback
            logger.debug(traceback.format_exc())
            
            # Log a more helpful message
            logger.error(
                "Make sure the file contains a function named 'calculate_interestingness' that takes "
                "entity_id and graph parameters and returns a number."
            )
            
            # Re-raise the exception
            raise

    def set_rules(self, rules: List[ProductionRule]) -> None:
        """Set the production rules for this policy."""
        self.rules = rules
        logger.info(f"Set {len(rules)} production rules")
    
    def set_interestingness_scorer(self, scorer: Callable[[str, KnowledgeGraph], float]) -> None:
        """Update the interestingness scorer function used with INTERESTINGNESS strategy."""
        if self.concept_selection == ConceptSelectionStrategy.INTERESTINGNESS:
            self._score_function = scorer
            # No need to redefine interestingness_scorer, as it already points to _score_entity_public
            logger.info("Updated direct interestingness scorer")
        else:
            logger.warning("Ignoring interestingness_scorer as concept_selection strategy is not INTERESTINGNESS")
    
    def select_action(self, env: MathEnv) -> Optional[ValidAction]:
        """
        Generate an action using the configured strategies.
        
        Different concept and action selection strategies can be combined
        to create various behaviors:
        
        1. Using INTERESTINGNESS + SIMULATE_AND_SCORE: 
           - Score concepts directly with the scorer
           - Simulate actions and score resulting entities
           
        2. Using RANDOM + RULE_BASED_RANDOM:
           - Sample concepts randomly
           - Select rules randomly, then actions within rules
           
        Args:
            env: The math environment containing the current state.
            
        Returns:
            A ValidAction object or None if no valid action is found.
            
        Raises:
            TypeError: If the interestingness function returns non-numeric values
            ValueError: If required components are missing or concept scoring fails
        """
        graph = env.graph
        
        # Store current graph for interestingness scoring during printing
        self._current_graph = graph
        
        if not self.rules:
            logger.warning("No rules available.")
            return None
        
        # 1. Sample interesting concepts based on the selected strategy
        all_concepts = graph.get_all_concepts()
        if not all_concepts:
            logger.info("No concepts in the graph.")
            return None
        
        # Sample concepts using the selected strategy
        try:
            sampled_concepts = self._sample_concepts(graph, all_concepts)
            if not sampled_concepts:
                logger.info("Could not sample any interesting concepts.")
                return None
        except TypeError as te:
            # If we get type errors from the interestingness function, log and reraise
            logger.error(f"Type error in interestingness function: {te}")
            raise
        except Exception as e:
            logger.error(f"Error sampling concepts: {e}")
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
        try:
            if self.action_selection == ActionSelectionStrategy.SIMULATE_AND_SCORE:
                return self._select_action_by_simulation(env, candidate_actions)
            
            elif self.action_selection == ActionSelectionStrategy.RULE_BASED_RANDOM:
                return self._select_action_by_rule_random(env, candidate_actions)
            
            else:  # ActionSelectionStrategy.PURE_RANDOM
                return candidate_actions[self.rng.randint(0, len(candidate_actions))]
        except TypeError as te:
            # If we get type errors from the interestingness function, log and reraise
            logger.error(f"Type error in interestingness function during action selection: {te}")
            raise
    
    def _sample_concepts(self, graph: KnowledgeGraph, concepts: List[str]) -> List[str]:
        """
        Sample concepts based on the selected strategy.
        
        Args:
            graph: The knowledge graph.
            concepts: List of concept IDs to sample from.
            
        Returns:
            A list of sampled concept IDs.
        """
        if not concepts:
            raise ValueError("No concepts to sample from.")
            
        # Store the graph for scoring
        self._current_graph = graph
        
        # Use sampling strategy based on configuration
        if self.concept_selection == ConceptSelectionStrategy.INTERESTINGNESS:
            return self._sample_concepts_interesting(graph, concepts, self.top_k_concepts)
        else:  # ConceptSelectionStrategy.RANDOM
            return self._sample_concepts_random(concepts, self.top_k_concepts)
    
    def _sample_concepts_random(self, concepts: List[str], k: int) -> List[str]:
        """
        Sample k concepts randomly.
        
        Args:
            concepts: List of concept IDs to choose from
            k: Number of concepts to sample
            
        Returns:
            List of sampled concept IDs
        """
        # Limit k to the number of available concepts
        k = min(k, len(concepts))
        
        # Return random sample using self.rng instead of np.random
        return self.rng.choice(concepts, size=k, replace=False).tolist()
    
    def _sample_concepts_interesting(self, graph: KnowledgeGraph, concepts: List[str], k: int) -> List[str]:
        """
        Sample concepts directly using the interestingness score function.
        
        This method calculates interestingness scores for each concept using the
        provided scorer function, and samples probabilistically based on these scores.
        
        Args:
            graph: The current knowledge graph
            concepts: List of concept IDs to choose from
            k: Number of concepts to sample
            
        Returns:
            List of sampled concept IDs
            
        Raises:
            TypeError: If the scoring function returns a non-numeric value
            ValueError: If scores are all identical or all zero
        """
        # Limit k to the number of available concepts
        k = min(k, len(concepts))
        
        # Score all concepts
        scores = {}
        for concept_id in concepts:
            try:
                score = self._score_function(concept_id, graph)
                
                # Validate score type
                if not isinstance(score, (int, float)):
                    raise TypeError(f"Interestingness scorer returned non-numeric score: {score}")
                
                scores[concept_id] = max(0.0, float(score))  # Ensure score is non-negative
            except Exception as e:
                logger.warning(f"Error scoring concept {concept_id}: {e}")
                scores[concept_id] = 0.0  # Use 0.0 for failed scores
        
        # Apply softmax with temperature to get sampling probabilities
        def softmax(values, temp):
            exp_values = [np.exp(val / temp) for val in values]
            sum_exp = sum(exp_values)
            if sum_exp == 0:  # Handle all-zero case
                return [1.0 / len(values)] * len(values)
            return [val / sum_exp for val in exp_values]
        
        # Get concepts and scores as lists
        concept_list = list(scores.keys())
        score_list = [scores[c] for c in concept_list]
        
        # Calculate probabilities with softmax
        probs = softmax(score_list, self.temperature)
        
        # Sample concepts based on probabilities - use self.rng instead of np.random
        sampled_indices = self.rng.choice(
            range(len(concept_list)), 
            size=k, 
            replace=False, 
            p=probs
        )
        
        # Get the sampled concepts
        sampled_concepts = [concept_list[i] for i in sampled_indices]
        
        return sampled_concepts
        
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
            
        Raises:
            TypeError: If the interestingness function returns non-numeric values
        """

        raise NotImplementedError("Simulation not implemented yet.") # TODO(George; 4/7): Let's keep this unused for now.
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
        has_type_error = False  # Keep track of type errors during scoring
        type_error_message = ""

        for action in actions_to_simulate:
            try:
                # Create a deep copy of the graph for this simulation
                hypothetical_graph = copy.deepcopy(graph)
                rule = self.rules[action.rule_idx]

                # Skip if any input node no longer exists *in the copied graph*
                # (Should be same as original graph at this point, but good practice)
                if not all(node_id in hypothetical_graph.nodes for node_id in action.input_nodes):
                    logger.debug(f"Skipping action due to missing input node(s) {action.input_nodes} in hypothetical graph.")
                    continue

                # Get input entities from the *copied* graph
                input_entities = [hypothetical_graph.nodes[node_id]['entity'] for node_id in action.input_nodes]

                # Simulate rule application (creates the entity object)
                hypothetical_entity_object = rule.apply(*input_entities, **action.params)

                if hypothetical_entity_object is None:
                    logger.debug(f"Rule {rule.name} returned None for inputs {action.input_nodes}, skipping.")
                    continue

                # --- Add the hypothetical entity to the copied graph ---
                # First, create the ConstructionStep data
                construction_step_data = ConstructionStep(
                    rule=rule,
                    input_node_ids=list(action.input_nodes),
                    parameters=action.params, # Field name is 'parameters'
                    timestamp=None # Simulation doesn't need precise timestamp
                )

                # Add the entity to the graph using the appropriate method, which returns the ID
                actual_entity_id = None
                if isinstance(hypothetical_entity_object, Concept):
                    actual_entity_id = hypothetical_graph.add_concept(
                        concept=hypothetical_entity_object,
                        construction_step=construction_step_data
                    )
                elif isinstance(hypothetical_entity_object, Conjecture):
                    actual_entity_id = hypothetical_graph.add_conjecture(
                        conjecture=hypothetical_entity_object,
                        construction_step=construction_step_data
                    )
                elif isinstance(hypothetical_entity_object, Theorem):
                    actual_entity_id = hypothetical_graph.add_theorem(
                        theorem=hypothetical_entity_object,
                        construction_step=construction_step_data
                    )
                else:
                    logger.error(f"Unknown entity type returned by rule {rule.name}: {type(hypothetical_entity_object)}")
                    continue # Skip this action if entity type is unknown
                
                # Check if ID generation failed (e.g., duplicate entity)
                if actual_entity_id is None or actual_entity_id not in hypothetical_graph:
                    # The add_* methods in KG already log warnings for duplicates.
                    # We might get None or the ID of the existing duplicate.
                    # If the entity wasn't actually added *newly*, we might skip scoring it 
                    # depending on desired behavior. For now, let's try scoring anyway if ID exists.
                    if actual_entity_id is None:
                        logger.warning(f"Failed to add hypothetical entity from rule {rule.name} to graph, possibly duplicate.")
                        continue
                
                # No need to manually add node or edges here, add_concept/conjecture/theorem handles it.
                # --- End graph modification ---

                # Score the hypothetical entity using its actual ID and the modified graph copy
                try:
                    # Use the actual entity ID and the *hypothetical* graph
                    predicted_score = self._score_function(actual_entity_id, hypothetical_graph)

                    # Verify the score is a number
                    if not isinstance(predicted_score, (int, float)):
                         # Use the actual ID in the error message
                        raise TypeError(f"Interestingness function returned non-numeric value for entity '{actual_entity_id}': {type(predicted_score).__name__}")

                    simulated_results.append((action, predicted_score))
                    logger.debug(f"Simulated action {action} -> entity '{actual_entity_id}', score: {predicted_score}")

                except TypeError as te:
                    has_type_error = True
                    type_error_message = str(te)
                    logger.warning(f"Type error scoring hypothetical entity '{actual_entity_id}' (from action {action}): {te}")
                    # Continue simulating other actions even if one fails scoring
                    continue
                except Exception as e:
                    logger.warning(f"Error scoring hypothetical entity '{actual_entity_id}' (from action {action}): {e}")
                    # Continue simulating other actions
                    continue

            except Exception as e:
                # Catch errors during graph copying, rule application, or graph modification
                logger.warning(f"Error simulating action {action}: {e}", exc_info=True) # Add stack trace for debugging
                continue

        # If we've seen a type error and have no results, fail with the type error
        if has_type_error and not simulated_results:
            raise TypeError(f"Interestingness function failed consistently with type errors: {type_error_message}")
        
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
        Select an action by first randomly choosing a rule, then an action using that rule.
        
        This approach first groups actions by rule, then:
        1. Randomly selects a rule with available actions
        2. Randomly selects an action that uses that rule
        
        This ensures a more balanced exploration across different rule types.
        
        Args:
            env: The MathEnv environment
            candidate_actions: List of valid actions to choose from
            
        Returns:
            A selected ValidAction or None if no valid actions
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
        """Update the policy based on observed reward.
        
        Currently a no-op as this is not a learning policy.
        
        Args:
            env: The environment
            action: The action that was taken
            reward: The reward received
            done: Whether the episode is done
        """
        # Currently a no-op - for future reinforcement learning extensions
        pass

    def _score_entity_public(self, entity_id: str, graph: Optional[KnowledgeGraph] = None) -> float:
        """
        Public method for scoring entities, handling graph reference automatically.
        
        Args:
            entity_id: The ID of the entity to score
            graph: Optional knowledge graph (uses current graph if None)
            
        Returns:
            Interestingness score
            
        Raises:
            ValueError: If no graph is provided and no current graph is set
        """
        # Use provided graph or current graph
        graph_to_use = graph if graph is not None else self._current_graph
        
        if graph_to_use is None:
            raise ValueError("No graph provided for scoring and no current graph set")
            
        # Call the internal scoring function
        return self._score_function(entity_id, graph_to_use)

def main():
    """Demonstrate different configurations of the InterestingnessGuidedPolicy."""
    # Import interestingness functions from DSL primitives
    from frame.interestingness.learning.dsl_primitives import (
        HR_INTERESTINGNESS_FUNCTION,
        recreate_comprehensibility,
        recreate_parsimony
    )
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Create an empty knowledge graph for demonstration purposes
    # In a real application, this would contain actual mathematical concepts
    graph = KnowledgeGraph()
    
    # Example 1: Policy with HR interestingness function
    # --------------------------------------------------
    hr_policy = InterestingnessGuidedPolicy(
        concept_selection=ConceptSelectionStrategy.INTERESTINGNESS,
        action_selection=ActionSelectionStrategy.SIMULATE_AND_SCORE,
        interestingness_scorer=HR_INTERESTINGNESS_FUNCTION,
        top_k_concepts=8,
        temperature=1.5
    )
    
    logger.info("\nExample 1: Policy with HR interestingness functions")
    logger.info(f"  Concept selection: {hr_policy.concept_selection}")
    logger.info(f"  Action selection: {hr_policy.action_selection}")
    logger.info(f"  Using combined comprehensibility and parsimony measures")
    
    # Example 2: Policy using a function path
    # -----------------------------------------------
    function_path_policy = InterestingnessGuidedPolicy(
        concept_selection=ConceptSelectionStrategy.INTERESTINGNESS,
        action_selection=ActionSelectionStrategy.RULE_BASED_RANDOM,
        interestingness_function_path="frame/interestingness/learning/generated_programs/hr_weighted.py",
        top_k_concepts=5,
        temperature=1.2
    )
    
    logger.info("\nExample 2: Policy with function loaded from path")
    logger.info(f"  Concept selection: {function_path_policy.concept_selection}")
    logger.info(f"  Action selection: {function_path_policy.action_selection}")
    logger.info(f"  Function path: frame/interestingness/learning/generated_programs/hr_weighted.py")
    
    # Example 3: Policy with direct interestingness scoring (custom function)
    # ----------------------------------------------------
    def custom_interestingness_scorer(entity_id, graph):
        """A simple example interestingness scorer."""
        # In a real application, this would analyze properties of the entity
        # For this example, we'll just use a simple heuristic based on the entity_id
        return len(entity_id) / 10.0  # Simple normalization
    
    direct_policy = InterestingnessGuidedPolicy(
        concept_selection=ConceptSelectionStrategy.INTERESTINGNESS,
        action_selection=ActionSelectionStrategy.SIMULATE_AND_SCORE,
        interestingness_scorer=custom_interestingness_scorer,
        top_k_concepts=5,
        action_selection_params={'simulation_limit': 25},  # More simulations
        temperature=1.2
    )
    
    logger.info("\nExample 3: Policy with direct interestingness scoring")
    logger.info(f"  Concept selection: {direct_policy.concept_selection}")
    logger.info(f"  Action selection: {direct_policy.action_selection}")
    logger.info(f"  Simulation limit: {direct_policy.simulation_limit}")

    # Example 4: Policy using just one HR function (comprehensibility)
    # ---------------------------------------------------------------
    comprehensibility_policy = InterestingnessGuidedPolicy(
        concept_selection=ConceptSelectionStrategy.INTERESTINGNESS,
        action_selection=ActionSelectionStrategy.RULE_BASED_RANDOM,
        interestingness_scorer=recreate_comprehensibility,
        top_k_concepts=6,
        temperature=1.0
    )
    
    logger.info("\nExample 4: Policy using just comprehensibility")
    logger.info(f"  Concept selection: {comprehensibility_policy.concept_selection}")
    logger.info(f"  Action selection: {comprehensibility_policy.action_selection}")
    logger.info(f"  Using only the comprehensibility measure")
    
    # Example 5: Random policy
    # -----------------------
    # This example uses random selection for both concepts and actions
    
    random_policy = InterestingnessGuidedPolicy(
        concept_selection=ConceptSelectionStrategy.RANDOM,
        action_selection=ActionSelectionStrategy.PURE_RANDOM,
        top_k_concepts=10
    )
    
    logger.info("\nExample 5: Random policy")
    logger.info(f"  Concept selection: {random_policy.concept_selection}")
    logger.info(f"  Action selection: {random_policy.action_selection}")
    logger.info(f"  This policy performs pure random exploration.")
    
    # Summary
    logger.info("\nSummary:")
    logger.info("The InterestingnessGuidedPolicy is a flexible policy framework that can:")
    logger.info("1. Use interestingness functions directly from code")
    logger.info("2. Load interestingness functions from Python files")
    logger.info("3. Perform pure random exploration")
    logger.info("\nBy configuring concept selection and action selection independently,")
    logger.info("this policy can be adapted to many different exploration strategies.")


if __name__ == "__main__":
    main() 