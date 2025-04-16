"""TheoryBuilder sandbox for evaluating generated interestingness functions."""

import os
import sys
import logging
import tempfile
import importlib.util
from pathlib import Path
import textwrap
from typing import Tuple, Optional, Dict, Any, List, Union
import omegaconf
from omegaconf import OmegaConf, DictConfig
import traceback
import time
import numpy as np
import copy
import yaml

# Import from FRAME
from frame.theory_builder import TheoryBuilder
from frame.knowledge_base.knowledge_graph import KnowledgeGraph

logger = logging.getLogger(__name__)

def _simple_normalize_indentation(code: str) -> str:
    """
    Normalize indentation in code using Python's built-in textwrap.
    
    This simpler approach:
    1. Identifies the function signature
    2. Extracts the function body
    3. Dedents the body (removes common leading whitespace)
    4. Re-indents with a consistent 4-space indentation
    
    Args:
        code: The Python code string to normalize
        
    Returns:
        Code with normalized indentation
    """
    try:
        # Split the code into lines
        lines = code.splitlines()
        
        # Find the function definition line
        func_def_idx = -1
        for i, line in enumerate(lines):
            if line.strip().startswith("def ") and ":" in line:
                func_def_idx = i
                break
        
        if func_def_idx == -1:
            logger.warning("No function definition found, returning original code")
            return code
            
        # Extract function signature and body separately
        func_signature = lines[func_def_idx]
        func_body = "\n".join(lines[func_def_idx + 1:])
        
        # Dedent the body to remove inconsistent indentation
        dedented_body = textwrap.dedent(func_body)
        
        # Re-indent with a consistent 4-space indentation
        indented_body = textwrap.indent(dedented_body, "    ")
        
        # Combine signature and normalized body
        normalized_code = func_signature + "\n" + indented_body
        
        return normalized_code
    except Exception as e:
        logger.warning(f"Error normalizing indentation: {e}")
        return code

class TheoryBuilderSandbox:
    """Sandbox for evaluating interestingness functions with TheoryBuilder."""
    
    def __init__(
        self,
        base_cfg_fragment: Union[DictConfig, Dict],
        episodes: int = 10,
        evals_base_dir: Optional[Union[str, Path]] = None,
        main_run_output_dir: Optional[Union[str, Path]] = None,
        prompt_yaml_path: Optional[str] = None,
    ):
        """
        Initialize the TheoryBuilder sandbox.
        
        Args:
            base_cfg_fragment: A DictConfig or dict containing the relevant base configuration for TheoryBuilder.
            episodes: Number of episodes to run for each evaluation
            evals_base_dir: Base directory to store evaluation results
            main_run_output_dir: The output directory of the main FunSearch run.
            prompt_yaml_path: Path to the interestingness prompt YAML file.
        """
        # Store the received config fragment directly
        # Ensure we store a DictConfig
        if isinstance(base_cfg_fragment, dict) and not isinstance(base_cfg_fragment, DictConfig):
            self.base_cfg = OmegaConf.create(base_cfg_fragment)
        else:
            self.base_cfg = base_cfg_fragment
        self.episodes = episodes
        self.main_run_output_dir = Path(main_run_output_dir) if main_run_output_dir else None
        
        # Set up evaluations directory
        if evals_base_dir is None:
            self.evals_dir = Path("./evaluations")
        else:
            self.evals_dir = Path(evals_base_dir)
        
        os.makedirs(self.evals_dir, exist_ok=True)
        logger.info(f"Evaluations will be stored in {self.evals_dir}")
        
        # Store the prompt YAML path
        if not prompt_yaml_path:
            # Attempt to construct a default relative path if not provided
            # This might be fragile, relying on the execution directory
            self.prompt_yaml_path = os.path.join(os.getcwd(), 'frame', 'configs', 'prompts', 'interestingness_prompt.yaml')
            logger.warning(f"prompt_yaml_path not provided to sandbox, defaulting to: {self.prompt_yaml_path}")
        else:
            self.prompt_yaml_path = prompt_yaml_path
    
    def load_function_from_code(self, code: str) -> Optional[callable]:
        """
        Load a function from code string. DEPRECATED: Use file path instead.
        
        Args:
            code: Python code containing a calculate_interestingness function
            
        Returns:
            The loaded function or None if loading failed
        """
        logger.warning("load_function_from_code is deprecated. Use file path mechanism.")
        try:
            # Create a temporary module
            module_name = f"interestingness_temp_{id(code)}"
            spec = importlib.util.spec_from_loader(module_name, loader=None)
            module = importlib.util.module_from_spec(spec)
            
            # Execute the code in the module context
            exec(code, module.__dict__)
            
            # Check if the calculate_interestingness function exists
            if not hasattr(module, "calculate_interestingness"):
                logger.error("No calculate_interestingness function found in the code")
                return None
            
            # Return the function
            return module.calculate_interestingness
        
        except Exception as e:
            logger.error(f"Error loading function from code: {e}")
            return None
    
    def create_theory_builder(self, function_path: str, eval_output_dir: Optional[Union[str, Path]] = None) -> TheoryBuilder:
        """
        Create a TheoryBuilder instance configured to use the interestingness function
        at the specified path.
        
        Args:
            function_path: Path to the Python file containing the interestingness function
            eval_output_dir: The output directory for this specific TheoryBuilder evaluation run
            
        Returns:
            A configured TheoryBuilder instance
            
        Raises:
            ValueError: If the function_path does not exist, eval_output_dir is None, or configuration fails.
        """
        if not os.path.exists(function_path):
            raise ValueError(f"Interestingness function path does not exist: {function_path}")
        if eval_output_dir is None:
            raise ValueError("Evaluation output directory must be provided.")
            
        try:
            # Start with a deep copy of the base configuration fragment
            cfg = copy.deepcopy(self.base_cfg)

            # Ensure it's a DictConfig and allow modifications
            if not isinstance(cfg, DictConfig):
                cfg = OmegaConf.create(cfg) # Convert if it was a dict
            OmegaConf.set_struct(cfg, False)

            # Ensure necessary top-level keys exist
            if 'experiment' not in cfg: cfg.experiment = {}
            if 'policy' not in cfg: cfg.policy = {}
            if 'hydra' not in cfg: cfg.hydra = {'run': {}}
            elif 'run' not in cfg.hydra: cfg.hydra.run = {}
            # Ensure initial_state and production_rules are present if needed by TheoryBuilder,
            # even if empty, to avoid errors in _process_config. Let TB handle defaults.
            if 'initial_state' not in cfg: cfg.initial_state = {}
            if 'production_rules' not in cfg: cfg.production_rules = {}

            # Ensure nested dicts are modifiable DictConfigs if they exist
            if isinstance(cfg.experiment, dict): cfg.experiment = OmegaConf.create(cfg.experiment)
            if isinstance(cfg.policy, dict): cfg.policy = OmegaConf.create(cfg.policy)
            if isinstance(cfg.hydra, dict): cfg.hydra = OmegaConf.create(cfg.hydra)
            if 'run' in cfg.hydra and isinstance(cfg.hydra.run, dict): cfg.hydra.run = OmegaConf.create(cfg.hydra.run)
            if isinstance(cfg.initial_state, dict): cfg.initial_state = OmegaConf.create(cfg.initial_state)
            if isinstance(cfg.production_rules, dict): cfg.production_rules = OmegaConf.create(cfg.production_rules)
            
            # Set struct to False for modifications
            OmegaConf.set_struct(cfg.experiment, False)
            OmegaConf.set_struct(cfg.policy, False)
            if 'run' in cfg.hydra: OmegaConf.set_struct(cfg.hydra.run, False)
            OmegaConf.set_struct(cfg.initial_state, False)
            OmegaConf.set_struct(cfg.production_rules, False)

            # 1. Update experiment settings for this evaluation run
            cfg.experiment.num_episodes = self.episodes
            # Use a unique seed for each evaluation run based on time
            cfg.experiment.seed = int(time.time() * 1000) % 1000000 
            # Explicitly set flags needed by TheoryBuilder init/processing
            cfg.experiment.evaluate_multiple_interestingness = False
            cfg.experiment.num_interestingness_to_generate = 1
            # Override max_steps if desired, or keep from base_cfg
            # cfg.experiment.max_steps = 100 # Example override


            # 2. Update policy config to use the specific function path
            # Ensure the policy has a _target_ if it's expected by instantiate_policy
            if '_target_' not in cfg.policy:
                 # Attempt to infer from base config or set a default if absolutely necessary
                 # This might indicate an issue with how base_cfg_fragment is created/passed
                 logger.warning("Policy config in base_cfg_fragment is missing '_target_'. Attempting to use a default.")
                 # You might need a more robust way to determine the target here
                 cfg.policy._target_ = "frame.policies.interestingness_guided_policy.InterestingnessGuidedPolicy" 
                 
            # Update the function path. Check if 'params' structure is used.
            if OmegaConf.select(cfg.policy, 'params', default=None) is not None:
                 if isinstance(cfg.policy.params, dict): cfg.policy.params = OmegaConf.create(cfg.policy.params)
                 OmegaConf.set_struct(cfg.policy.params, False)
                 cfg.policy.params.interestingness_function_path = function_path
                 cfg.policy.params.generate_interestingness = False
                 cfg.policy.params.concept_selection = "INTERESTINGNESS" # Force use of the provided function
                 OmegaConf.set_struct(cfg.policy.params, True)
            else:
                 cfg.policy.interestingness_function_path = function_path
                 cfg.policy.generate_interestingness = False
                 cfg.policy.concept_selection = "INTERESTINGNESS"

            # 3. Update Hydra config for output directory
            cfg.hydra.run.dir = str(eval_output_dir)

            # 4. Set FunSearch-specific evaluation settings
            if 'output' not in cfg: cfg.output = {}
            if isinstance(cfg.output, dict): cfg.output = OmegaConf.create(cfg.output)
            OmegaConf.set_struct(cfg.output, False)
            cfg.output.mark_best_episode = False # Disable marking for FunSearch runs
            OmegaConf.set_struct(cfg.output, True)

            # Re-enable struct mode
            OmegaConf.set_struct(cfg.experiment, True)
            OmegaConf.set_struct(cfg.policy, True)
            if 'run' in cfg.hydra: OmegaConf.set_struct(cfg.hydra.run, True)
            OmegaConf.set_struct(cfg.initial_state, True)
            OmegaConf.set_struct(cfg.production_rules, True)
            OmegaConf.set_struct(cfg, True)

            # Log the final config being passed
            logger.info(f"Creating TheoryBuilder with final configuration:")
            logger.info(f"Function path: {function_path}")
            logger.info(f"Episodes: {self.episodes}")
            logger.info(f"Output directory: {eval_output_dir}")
            logger.debug(f"Type of cfg passed to TheoryBuilder: {type(cfg)}")
            try:
                 cfg_content_str = OmegaConf.to_yaml(cfg)
                 logger.debug(f"Content of cfg passed to TheoryBuilder:\n{cfg_content_str}")
            except Exception as log_e:
                 logger.error(f"Could not serialize cfg for logging: {log_e}")

            # Create the TheoryBuilder with the modified config
            theory_builder = TheoryBuilder(cfg=cfg)
            logger.info("TheoryBuilder instance created successfully")
            return theory_builder

        except Exception as e:
            logger.error(f"Failed to configure TheoryBuilder: {e}")
            logger.debug(traceback.format_exc())
            raise ValueError(f"Configuration error for TheoryBuilder: {e}")

    def run(self, function_code: str, iteration: Optional[int] = None) -> Tuple[float, bool]:
        """
        Run an evaluation of a function code.
        
        Args:
            function_code: The Python code containing the calculate_interestingness function
            iteration: Optional FunSearch iteration number for directory organization.
                     If provided, output is placed in `evals_dir/iteration_N/eval_id`.
                     Otherwise, output is placed in `evals_dir/eval_id`.
            
        Returns:
            Tuple of (reward, success_flag)
        """
        # Create an evaluation-specific directory using a more robust unique ID
        eval_id = f"eval_{abs(hash(function_code))}_{os.getpid()}_{int(time.time()*1000)}"
        
        # Determine the base directory for this evaluation based on iteration
        if iteration is not None:
            iteration_dir = self.evals_dir / f"iteration_{iteration}"
            # Ensure the iteration directory exists
            os.makedirs(iteration_dir, exist_ok=True) 
            eval_dir = iteration_dir / eval_id
            logger.info(f"Evaluation output directory (iteration {iteration}): {eval_dir}")
        else:
            # Fallback to old behavior if iteration is not provided
            eval_dir = self.evals_dir / eval_id
            logger.info(f"Evaluation output directory (no iteration specified): {eval_dir}")
            
        # Ensure the final evaluation directory exists
        os.makedirs(eval_dir, exist_ok=True)
        
        # Define the path for the candidate function within the evaluation directory
        candidate_function_path = eval_dir / "candidate_function.py"
        
        # --- Load required imports dynamically --- #
        # Use the stored path
        yaml_path = self.prompt_yaml_path
        imports_str = "" # Default to empty
        try:
            with open(yaml_path, 'r') as f:
                prompt_config = yaml.safe_load(f)
            imports_str = prompt_config['required_imports'].strip() + '\n\n' # Add extra newline
        except FileNotFoundError:
             logger.error(f"Prompt config file not found at {yaml_path} for sandbox.")
             raise # Re-raise
        except KeyError:
             logger.error(f"Key 'required_imports' not found in {yaml_path} for sandbox.")
             raise # Re-raise
        except yaml.YAMLError as e:
             logger.error(f"Failed to parse prompt YAML {yaml_path}: {e}")
             raise RuntimeError(f"Failed to parse YAML config: {yaml_path}") from e
        except Exception as e:
             logger.error(f"Failed to load imports from {yaml_path} for sandbox: {e}")
             raise RuntimeError(f"Unexpected error loading imports from {yaml_path}") from e
        # --- End loading imports --- #
             
        # Save the function code to the temporary file
        try:
            # Prepend necessary imports to the function code before writing
            # TODO(George; 4/15)): There is also a lot of hard-coding happening for these imports, figure out a certalized place to put them.
            # imports = (
            #     "from typing import Dict, Any, List, Set, Optional, Union\n"
            #     "import math\n"
            #     "from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType\n\n"
            #     """
            # Import necessary DSL primitives
            # from frame.interestingness.learning.dsl_primitives import (
            #     get_ancestors, get_descendants, get_construction_depth,
            #     get_in_degree, get_out_degree, get_construction_history_rule_names,
            #     get_entity_step_age, get_num_concepts, get_num_conjectures,
            #     get_entity_node_type, get_concept_category, get_input_arity, get_num_component_types,
            #     get_examples, get_nonexamples,
            #     get_num_construction_inputs, is_proven, create_weighted_interestingness_function
            # )
            # """
            # )

# TODO(George; 4/15): Please figure out how to add abstraction imports later.         
            # Explicitly replace literal \n sequences with actual newlines
            # This fixes the "unexpected character after line continuation character" syntax errors
            if '\\n' in function_code:  # Check for backslash followed by 'n'
                logger.info("Detected literal \\n sequences in function code, replacing with actual newlines")
                function_code = function_code.replace('\\n', '\n')
            
            # Apply simple indentation normalization
            logger.info("Normalizing function indentation")
            normalized_code = _simple_normalize_indentation(function_code)
            
            # Write the cleaned and normalized code to the file
            full_code_to_write = imports_str + normalized_code
            with open(candidate_function_path, "w") as f:
                f.write(full_code_to_write)
            logger.info(f"Saved candidate function to {candidate_function_path}")
        except Exception as e:
            logger.error(f"Failed to save candidate function code: {e}")
            return float('-inf'), False
        
        # Create a TheoryBuilder instance configured with the saved function path
        try:
            theory_builder = self.create_theory_builder(
                 function_path=str(candidate_function_path),
                 eval_output_dir=eval_dir # Pass the specific dir for this eval
            )
        except ValueError as ve:
            logger.error(f"Failed to create TheoryBuilder instance: {ve}")
            return float('-inf'), False
        except Exception as e:
            logger.error(f"Unexpected error creating TheoryBuilder: {e}")
            return float('-inf'), False

        # Run the evaluation (TheoryBuilder's run method handles episodes)
        try:
            logger.info(f"Starting TheoryBuilder run for evaluation {eval_id}")
            # TheoryBuilder's run method returns the average reward across episodes
            average_reward = theory_builder.run() 
            logger.info(f"TheoryBuilder run completed for {eval_id}. Average reward: {average_reward:.4f}")

            # Consider the run successful if it completed without errors and reward is finite
            success = np.isfinite(average_reward)
            if not success:
                 logger.warning(f"Evaluation {eval_id} resulted in non-finite reward: {average_reward}")
                 average_reward = float('-inf') # Ensure non-finite rewards are treated as failures

            # Save aggregate metrics if needed (TheoryBuilder now logs internally)
            # Optional: Could parse the theory_builder.log file in eval_dir if more detail needed here

            return average_reward, success
            
        except Exception as e:
            logger.error(f"Error during TheoryBuilder run for evaluation {eval_id}: {e}")
            logger.debug(traceback.format_exc()) # Log traceback for debugging
            return float('-inf'), False
    
    def calculate_aggregate_metrics(self, metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate aggregate metrics from a list of episode metrics. DEPRECATED.
        TheoryBuilder now handles aggregation internally.
        
        Args:
            metrics_list: List of metrics dictionaries from episodes
            
        Returns:
            Aggregated metrics
        """
        logger.warning("calculate_aggregate_metrics is deprecated. TheoryBuilder aggregates internally.")
        if not metrics_list:
            return {}
        
        agg_metrics = {}
        
        # Aggregate metrics by averaging
        num_episodes = len(metrics_list)
        keys = set(k for m in metrics_list for k in m.keys())
        
        for key in keys:
            values = [m.get(key, 0) for m in metrics_list if isinstance(m.get(key), (int, float))]
            if values:
                agg_metrics[key] = sum(values) / len(values)
            else:
                # Handle non-numeric or missing keys if necessary
                # For now, just skip aggregation if no numeric values found
                 agg_metrics[key] = "N/A" # Or some other placeholder
        
        return agg_metrics
    
    def calculate_reward(self, metrics: Dict[str, Any]) -> float:
        """
        Calculate a reward value from the aggregated metrics. DEPRECATED.
        The reward is now directly the average reward returned by TheoryBuilder.run().
        
        Args:
            metrics: Aggregated metrics dictionary
            
        Returns:
            A scalar reward value
        """
        logger.warning("calculate_reward is deprecated. Using average reward from TheoryBuilder.run().")
        # The reward is now simply the average reward returned by TheoryBuilder.run()
        # This function can be removed or kept for potential future custom reward logic.
        # For now, just return a default value if called.
        return metrics.get('avg_reward', 0.0) # Example fallback, shouldn't be needed 