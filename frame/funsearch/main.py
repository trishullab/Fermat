#!/usr/bin/env python3
"""FunSearch integration with FRAME's TheoryBuilder."""

import os
import sys
import time
import logging
import hydra
import omegaconf
from omegaconf import DictConfig
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import asyncio

# Import funsearch components
try:
    # Updated imports for the new structure
    from frame.funsearch.implementation import code_manipulation
    from frame.funsearch.implementation.programs_database import ProgramsDatabase, ScoresPerTest
    from frame.funsearch.implementation.config import Config as FunSearchConfig
    from frame.funsearch.implementation.config import ProgramsDatabaseConfig
    from frame.funsearch.implementation.sampler import Sampler
    from frame.funsearch.implementation.evaluator import Evaluator
    
    # Create local aliases for missing classes
    class FunctionSignature:
        def __init__(self, name, args, returns):
            self.name = name
            self.args = args
            self.returns = returns
            
    class EntryPoint:
        def __init__(self, signature):
            self.signature = signature
            
    FUNSEARCH_AVAILABLE = True
except ImportError:
    raise ImportError("FunSearch implementation not found. Please install funsearch or use the mock implementation.")

# Import FRAME components
from frame.tools.llm_caller import LLMCaller

# Local imports - using absolute paths
from frame.funsearch.theory_builder_sandbox import TheoryBuilderSandbox
from frame.funsearch.db_persister import save_database, load_database

logger = logging.getLogger(__name__)

class FunSearchManager:
    """Manages the FunSearch evolutionary process with FRAME."""
    
    def __init__(self, cfg: DictConfig):
        """
        Initialize the FunSearch manager.
        
        Args:
            cfg: Configuration object
        """
        self.cfg = cfg
        
        # Store the path to the TheoryBuilder base configuration
        if not hasattr(self.cfg, 'tb_config_path') or not self.cfg.tb_config_path:
            raise ValueError("Missing required configuration key: 'tb_config_path' must be provided.")
        self.tb_config_path = self.cfg.tb_config_path
        
        # Set up output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(self.cfg.output_directory) / f"run_{timestamp}"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set up logging
        log_file = self.output_dir / "funsearch.log"
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        # Load the function specification
        self.spec_path = self.cfg.spec_path
        logger.info(f"Using specification from {self.spec_path}")
        
        # Load the specification code once to get the initial function
        # This also ensures the spec file is valid early on
        initial_function_code_str, self.template = self._load_spec_and_template()
        
        # Set up LLM caller with model config from the Hydra config
        model_config = omegaconf.OmegaConf.create({
            "name": self.cfg.llm.model_name,
            "temperature": self.cfg.llm.temperature,
            "top_p": self.cfg.llm.top_p,
            "max_tokens": self.cfg.llm.max_tokens
        })
        self.llm_caller = LLMCaller(model_config=model_config, logger=logger)
        
        # Load or create ProgramsDatabase
        db_created, initial_function_obj = self.load_or_create_database()
        
        # Set up the sandbox
        self.setup_sandbox()
        
        # Evaluate the initial function if the database was just created
        if db_created and initial_function_obj and initial_function_code_str:
            logger.info("Evaluating initial program...")
            self.evaluate_initial_program(initial_function_obj, initial_function_code_str)
        elif db_created:
            logger.error("Database created, but failed to get initial function object or code string for evaluation.")
            
        # Initialize Samplers and Evaluators
        self.evaluators = []
        for _ in range(self.cfg.num_evaluators):
            # Note: Inputs are not directly used by TheoryBuilderSandbox, but kept for potential future evaluator types
            self.evaluators.append(Evaluator(
                database=self.programs_db,
                template=self.template, # Use the template loaded earlier
                function_to_evolve="calculate_interestingness",
                function_to_run="calculate_interestingness", # The sandbox runs the target function
                inputs=[], # Inputs not needed for TheoryBuilderSandbox
                timeout_seconds=self.cfg.frame.evaluation_timeout_seconds, # Use timeout from frame config
                sandbox=self.sandbox # Pass the actual sandbox
            ))
            
        self.sampler = Sampler(
            database=self.programs_db,
            evaluators=self.evaluators,
            llm_caller=self.llm_caller, # Pass the pre-configured LLM caller
            samples_per_prompt=self.cfg.samples_per_prompt,
            prompt_yaml_path=self.cfg.prompt_yaml_path # Pass the path from config
        )
        logger.info(f"Initialized {len(self.evaluators)} evaluators and 1 sampler.")
        
    def _load_spec_and_template(self) -> Tuple[Optional[str], Optional[code_manipulation.Program]]:
        """Loads the specification file and creates the initial template."""
        spec_globals = {}
        try:
            with open(self.spec_path, 'r') as f:
                spec_code = f.read()
                # Inject the prompt yaml path into the execution context
                if hasattr(self.cfg, 'prompt_yaml_path') and self.cfg.prompt_yaml_path:
                     spec_globals['prompt_yaml_path'] = self.cfg.prompt_yaml_path
                     logger.info(f"Injecting prompt_yaml_path: {self.cfg.prompt_yaml_path}")
                else:
                     logger.error("Configuration missing 'prompt_yaml_path'. 'get_imports' might fail.")
                     # Optionally raise an error here if it's critical
                     # raise ValueError("Configuration missing required key: prompt_yaml_path")
                     
                exec(spec_code, spec_globals)
                
            calculate_interestingness_str = None
            if 'InterestingnessSpec' in spec_globals:
                spec_class = spec_globals['InterestingnessSpec']
                if hasattr(spec_class, 'get_default_function'):
                    calculate_interestingness_str = spec_class.get_default_function()
                else:
                    logger.error("InterestingnessSpec found but has no 'get_default_function' method.")
                    raise ValueError("Could not get function code from InterestingnessSpec.")
                    # Attempt to get from imports as fallback
                    if hasattr(spec_class, 'get_imports'):
                        imports = spec_class.get_imports()
                        calculate_interestingness_str = imports # Placeholder, needs actual function body
                        logger.warning("Using only imports as function string - this is likely incorrect.")
                    else:
                        raise ValueError("Could not get function code from InterestingnessSpec.")
                    
            elif 'calculate_interestingness' in spec_globals:
                # Fallback: try getting source from function object if spec class not found
                import inspect
                calculate_interestingness_fn = spec_globals['calculate_interestingness']
                calculate_interestingness_str = inspect.getsource(calculate_interestingness_fn)
            else:
                raise ValueError("'InterestingnessSpec' class or 'calculate_interestingness' function not found in spec file")

            if not calculate_interestingness_str:
                raise ValueError("Could not extract initial function code string from spec file")

            initial_function_obj = code_manipulation.text_to_function(calculate_interestingness_str)
            template = code_manipulation.Program(
                # Assuming preface includes necessary imports from the spec
                # Extract imports using the spec class method if available
                preface=spec_globals['InterestingnessSpec'].get_imports() if 'InterestingnessSpec' in spec_globals and hasattr(spec_globals['InterestingnessSpec'], 'get_imports') else "from typing import Dict, Any, List, Set, Optional, Union\nimport math", # Provide default imports if spec method missing
                functions=[initial_function_obj]
            )
            logger.info("Successfully loaded spec and created template.")
            return calculate_interestingness_str, template
            
        except FileNotFoundError:
            logger.error(f"Specification file not found: {self.spec_path}")
        except ValueError as ve:
            logger.error(f"Error processing spec file {self.spec_path}: {ve}")
        except Exception as e:
            logger.error(f"Unexpected error loading spec file {self.spec_path}: {e}", exc_info=True)
            
        return None, None # Return None if loading failed

    def load_or_create_database(self) -> Tuple[bool, Optional[code_manipulation.Function]]:
        """Load an existing database from disk or create a new one.
        
        Returns:
            Tuple (db_created: bool, initial_function_obj: Optional[Function])
        """
        db_created = False
        initial_function_obj = None
        
        if self.cfg.database_backup_path and os.path.exists(self.cfg.database_backup_path):
            raise NotImplementedError("Loading database from backup not implemented yet, we should not be using this setting presently.")
            logger.info(f"Loading database from {self.cfg.database_backup_path}")
            self.programs_db = load_database(self.cfg.database_backup_path)
            if self.programs_db is None:
                logger.warning("Failed to load database, creating a new one")
                self.programs_db, initial_function_obj = self.create_new_database()
                db_created = True if self.programs_db else False
            else:
                # DB loaded, get initial function from its template if needed later (e.g., for reset)
                # For now, we don't need to return it as it won't be evaluated again.
                pass
        else:
            logger.info("Creating new ProgramsDatabase")
            self.programs_db, initial_function_obj = self.create_new_database()
            db_created = True if self.programs_db else False
            
        return db_created, initial_function_obj

    def create_new_database(self) -> Tuple[Optional[ProgramsDatabase], Optional[code_manipulation.Function]]:
        """Create a new ProgramsDatabase with configuration parameters.
        
        Returns:
            Tuple (ProgramsDatabase | None, initial_function_obj | None)
        """
        if not FUNSEARCH_AVAILABLE:
            programs_db = ProgramsDatabase()
            logger.warning("Created mock ProgramsDatabase")
            return programs_db, None # No initial function for mock DB

        # The template and initial function code are now loaded in _load_spec_and_template
        if not self.template or not self.template.functions:
             logger.error("Template not loaded correctly, cannot create database.")
             return None, None
        
        initial_function_obj = self.template.functions[0]

        # Create a config for the database
        # Use ProgramsDatabaseConfig directly if available
        db_config_dict = {
            "functions_per_prompt": self.cfg.programs_database.functions_per_prompt,
            "num_islands": self.cfg.programs_database.num_islands,
            "reset_period": self.cfg.programs_database.reset_period,
            "cluster_sampling_temperature_init": self.cfg.programs_database.cluster_sampling_temperature_init,
            "cluster_sampling_temperature_period": self.cfg.programs_database.cluster_sampling_temperature_period
        }
        db_config = ProgramsDatabaseConfig(**db_config_dict)
        
        # Initialize the ProgramsDatabase
        programs_db = ProgramsDatabase(
            config=db_config,
            template=self.template,
            function_to_evolve="calculate_interestingness"
        )
        
        # Initialize with the base function
        fn_code = initial_function_obj  # We've already created this
        programs_db.register_program(fn_code, None, {"default": 0.0})
        logger.info("Created new ProgramsDatabase with initial function")
        # Return the new DB and the initial function object for evaluation
        return programs_db, initial_function_obj
    
    def setup_sandbox(self):
        """Set up the TheoryBuilder sandbox for evaluation, loading the base TB config."""
        try:
            # Use the path provided via configuration (and command-line override)
            base_config_path = self.tb_config_path 
            logger.info(f"Loading base TheoryBuilder config from: {base_config_path}")
            # Ensure the path exists relative to the original execution directory if needed
            # Hydra might resolve it automatically, but manual check can help debugging
            if not os.path.isabs(base_config_path):
                 # Assuming the path in funsearch_low.yaml is relative to the project root 
                 # or where the script was launched from. Hydra usually handles this.
                 pass # Rely on Hydra/OmegaConf path resolution for now.
                 
            if not os.path.exists(base_config_path):
                 logger.error(f"Base TheoryBuilder config file not found at resolved path: {base_config_path}")
                 raise FileNotFoundError(f"Base TheoryBuilder config not found: {base_config_path}")

            loaded_base_cfg = omegaconf.OmegaConf.load(base_config_path)
            logger.info("Successfully loaded base TheoryBuilder config.")

            # Instantiate the sandbox with the LOADED base config
            self.sandbox = TheoryBuilderSandbox(
                base_cfg_fragment=loaded_base_cfg, 
                episodes=self.cfg.frame.evaluation_episodes_M,
                evals_base_dir=self.output_dir / "evaluations",
                main_run_output_dir=self.output_dir, # Pass the main output dir
                prompt_yaml_path=self.cfg.prompt_yaml_path # Pass the path from config
            )
            logger.info("TheoryBuilder sandbox initialized using loaded base config.")
        except FileNotFoundError as fnf:
            logger.error(f"Fatal error setting up sandbox: {fnf}")
            # Decide how to handle this - exit? raise? For now, log and maybe raise
            raise # Re-raise the exception to halt execution
        except Exception as e:
            logger.error(f"Unexpected error setting up sandbox: {e}", exc_info=True)
            raise # Re-raise to halt execution
    
    def evaluate_initial_program(self, initial_function_obj: code_manipulation.Function, initial_code_str: str):
        """Evaluates the initial program loaded from the spec file."""
        logger.info("Evaluating initial program from spec file...")
        try:
            score, success = self.sandbox.run(initial_code_str)
            if success:
                logger.info(f"Initial program evaluation successful. Score: {score}")
                # Register the initial program in all islands (island_id=None)
                self.programs_db.register_program(
                    program=initial_function_obj,
                    island_id=None, 
                    scores_per_test={'eval_score': score} # Use a dict format
                )
            else:
                logger.error("Initial program evaluation failed. FunSearch might not work correctly.")
        except Exception as e:
             logger.error(f"Exception during initial program evaluation: {e}", exc_info=True)
    
    def save_database(self):
        """Save the database to disk."""
        if not self.cfg.database_backup_path:
            logger.warning("No database backup path provided, skipping backup")
            return
        
        backup_path = self.cfg.database_backup_path
        save_database(self.programs_db, backup_path)
        
        # Also save a timestamped copy in the output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        timestamped_path = self.output_dir / f"programs_db_{timestamp}.pkl"
        save_database(self.programs_db, timestamped_path)
    
    def run(self, iterations: int = 10):
        """
        Run the FunSearch process for a specified number of iterations.
        
        Args:
            iterations: Number of iterations to run
        """
        logger.info(f"Starting FunSearch with {iterations} iterations")
        
        try:
            for i in range(iterations):
                logger.info(f"Iteration {i+1}/{iterations}")
                
                # Run one round of sampling and evaluation
                # The sampler now processes a single prompt and returns
                logger.info("Running Sampler...")
                self.sampler.sample(iteration=i)
                
                # Save the database periodically
                self.save_database()
                
                # Print the best program so far
                self.show_best_program()
                
                # Save checkpoint information
                self.save_checkpoint_info(i + 1)
                
                # Add a small delay between iterations
                time.sleep(1)
                
        except KeyboardInterrupt:
            logger.info("FunSearch process interrupted by user")
        except Exception as e:
            logger.error(f"Error in FunSearch process: {e}")
        finally:
            # Final save of the database
            self.save_database()
            logger.info("FunSearch process completed")
            # Show the best program found overall
            logger.info("Displaying best program found during the FunSearch Experiment:")
            self.show_best_program()
    
    def show_best_program(self):
        """Print the best program found so far."""
        best_reward = float('-inf')
        best_code = None
        
        # This is a mock if funsearch is not available
        if not FUNSEARCH_AVAILABLE or not hasattr(self.programs_db, '_best_program_per_island'):
            logger.info("Cannot show best program: funsearch not available or DB structure mismatch")
            return
            
        # Get best program across all islands
        for island_id in range(len(self.programs_db._best_score_per_island)):
             score = self.programs_db._best_score_per_island[island_id]
             program_obj = self.programs_db._best_program_per_island[island_id]
             if program_obj and score > best_reward:
                 best_reward = score
                 best_code = str(program_obj) # Convert Function object to string
        
        if best_code:
            logger.info(f"Best program so far (reward={best_reward}):")
            logger.info("-" * 40)
            logger.info(best_code)
            logger.info("-" * 40)
        else:
            logger.info("No evaluated programs available yet")
    
    def save_checkpoint_info(self, iteration: int):
        """
        Save checkpoint information about the current state.
        
        Args:
            iteration: Current iteration number
        """
        checkpoint_file = self.output_dir / f"checkpoint_{iteration}.txt"
        with open(checkpoint_file, 'w') as f:
            f.write(f"FunSearch checkpoint at iteration {iteration}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            
            # Get stats from ProgramsDatabase
            num_programs_in_db = 0
            best_overall_reward = float('-inf')
            if hasattr(self.programs_db, '_islands'):
                 num_programs_in_db = sum(island._num_programs for island in self.programs_db._islands)
                 # Best reward is tracked per island, find the max
                 if self.programs_db._best_score_per_island:
                     best_overall_reward = max(self.programs_db._best_score_per_island)
            
            f.write(f"Number of programs in database: {num_programs_in_db}\n")
            
            if best_overall_reward > float('-inf'):
                f.write(f"Best reward so far: {best_overall_reward}\n")
            else:
                f.write("No evaluated programs recorded yet\n")

@hydra.main(config_path="../configs/funsearch", config_name="funsearch_low")
def main(cfg: DictConfig):
    """
    Main entry point for the FunSearch process.
    
    Args:
        cfg: Hydra configuration object
    """
    # Print the configuration
    print("--- FunSearch main() started ---", flush=True) # Add immediate print
    print(omegaconf.OmegaConf.to_yaml(cfg))
    
    # Initialize the FunSearch manager
    manager = FunSearchManager(cfg)
    
    # Run the FunSearch process
    manager.run(iterations=cfg.get("iterations", 10))

if __name__ == "__main__":
    main() 