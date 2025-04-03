"""
Run the succ_zero_experiment configuration for mathematical discovery using TheoryBuilder.

This script runs an experiment starting with just the Zero and Successor concepts,
using a random policy to select actions for a specified number of steps, and saves 
the resulting knowledge graph along with the discovered concepts and conjectures.

This version uses the TheoryBuilder class, which is the recommended way to run
mathematical discovery experiments in the FRAME framework.

Usage:
    # Run with default configuration:
    python -m frame.run_succ_zero_with_theory_builder
    
    # Run with a custom interestingness function:
    python -m frame.run_succ_zero_with_theory_builder policy.interestingness_function_path=/path/to/function.py
    
    # Generate a new interestingness function and run with it:
    python -m frame.run_succ_zero_with_theory_builder policy.generate_interestingness=True
"""

import os
import sys
import logging
from datetime import datetime
import time
import secrets  # For generating random hash
import atexit
import asyncio
import traceback

print("Starting run_succ_zero_with_theory_builder.py")
print(f"Python version: {sys.version}")
print(f"Current directory: {os.getcwd()}")

try:
    import hydra
    from omegaconf import OmegaConf
    from frame.theory_builder import TheoryBuilder
    from frame.knowledge_base.knowledge_graph import KnowledgeGraph
    from frame.utils.experiment_utils import (
        print_discovered_entities, 
        check_for_duplicates, 
        generate_visualizations,
        cleanup_resources
    )
    from frame.interestingness.learning.algorithms.one_shot_llm import (
        OneShotLLMGenerator,
        prepare_prompt,
        get_standard_primitive_categories
    )
    
    print("All imports successful")
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

def generate_unique_dir():
    """Generate a unique directory name with timestamp and random hash."""
    # Get timestamp with milliseconds
    timestamp = datetime.now().strftime("%Y-%m-%d/%H-%M-%S-%f")[:23]  # Truncate to milliseconds
    # Generate a random 16-char hex string
    random_hash = secrets.token_hex(8)
    return f"{timestamp}-{random_hash}"

def generate_interestingness_function():
    """
    Generate an interestingness function using the one-shot LLM approach.
    
    Returns:
        The path to the generated function file
    """
    from frame.interestingness.learning.algorithms.one_shot_llm import (
        OneShotLLMGenerator,
        prepare_prompt,
        get_standard_primitive_categories
    )
    from frame.interestingness.learning.dsl_primitives import ALL_PRIMITIVES
    from frame.tools.llm_caller import LLMCaller
    import yaml
    import asyncio
    import time
    import secrets
    import os
    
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
    
    try:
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

@hydra.main(version_base=None, config_path="configs", config_name="succ_zero_experiment")
def main(cfg):
    """Run the succ_zero experiment using TheoryBuilder."""
    print("Starting main function")
    
    # Check if we need to generate an interestingness function
    if hasattr(cfg.policy, 'generate_interestingness') and cfg.policy.generate_interestingness:
        print("Generating interestingness function as specified in config...")
        interestingness_path = generate_interestingness_function()
        
        if interestingness_path:
            # Update the config with the generated function path
            cfg.policy.interestingness_function_path = interestingness_path
            print(f"Updated config to use generated interestingness function: {interestingness_path}")
    
    # Get the output directory from environment variables
    output_dir = os.environ["HYDRA_RUN_DIR"]
    
    # Create all necessary directories
    os.makedirs(output_dir, exist_ok=True)
    data_dir = os.path.join(output_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    graphs_dir = os.path.join(data_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    viz_dir = os.path.join(data_dir, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)
    
    # Set up logging to both console and file
    log_file = os.path.join(output_dir, "run_succ_zero_with_theory_builder.log")
    
    # Check for different config structures
    # Some configs might have experiment structure directly, others might have it
    # nested inside experiments.succ_zero
    if not hasattr(cfg, 'experiment') and hasattr(cfg, 'experiments') and hasattr(cfg.experiments, 'succ_zero'):
        # Extract the experiment config from the nested structure
        print("Using nested experiment configuration")
        experiment_cfg = cfg.experiments.succ_zero
    else:
        # Use the config directly
        experiment_cfg = cfg
    
    # Configure root logger with safe access to attributes
    logging_level = (logging.INFO if not hasattr(experiment_cfg, 'logging') 
                     else getattr(experiment_cfg.logging, 'level', logging.INFO))
    
    logging.basicConfig(
        level=logging_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()  # Add console handler
        ]
    )
    
    # Get the root logger
    logger = logging.getLogger()
    
    logger.info(f"Starting succ_zero_experiment with TheoryBuilder")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Log file: {log_file}")
    
    # Log info about interestingness function if available - moved to after logger initialization
    if hasattr(cfg.policy, 'interestingness_function_path') and cfg.policy.interestingness_function_path:
        function_path = cfg.policy.interestingness_function_path
        logger.info(f"Using interestingness function: {function_path}")
        print(f"Using interestingness function: {function_path}")
        
        # Log the contents of the interestingness function file
        try:
            with open(function_path, 'r') as f:
                function_content = f.read()
            
            logger.info("="*80)
            logger.info("INTERESTINGNESS FUNCTION CONTENTS:")
            logger.info("="*80)
            logger.info(function_content)
            logger.info("="*80)
        except Exception as e:
            logger.warning(f"Could not read interestingness function file: {e}")
    
    print(f"Output directory: {output_dir}")
    print(f"Log file: {log_file}")
    
    try:
        # Create TheoryBuilder instance with the appropriate config
        builder = TheoryBuilder(experiment_cfg)
        
        # Log policy information
        logger.info(f"Using policy {builder.policy.__class__.__name__} (requires_enumeration={builder.policy.requires_enumeration})")
        
        # Log initial entity count
        initial_entity_count = len(builder.initial_graph.nodes)
        logger.info(f"Initial entity count: {initial_entity_count}")
        print(f"Initial entity count: {initial_entity_count}")
        
        # Run the experiment
        logger.info("Starting experiment")
        start_time = time.time()
        total_reward = builder.run()  # Capture the total reward from run()
        
        # Get final knowledge graph
        final_graph = builder.env.graph
        
        # Log final entity count and new entities created
        final_entity_count = len(final_graph.nodes)
        new_entities_created = final_entity_count - initial_entity_count
        logger.info(f"Final entity count: {final_entity_count}")
        logger.info(f"New entities created: {new_entities_created}")
        logger.info(f"Total reward: {total_reward}")
        print(f"Final entity count: {final_entity_count}")
        print(f"New entities created: {new_entities_created}")
        print(f"Total reward: {total_reward}")
        
        # Log detailed reward information
        logger.info("="*80)
        logger.info("REWARD SUMMARY")
        logger.info("="*80)
        logger.info(f"Total reward for this run: {total_reward}")
        logger.info(f"Output directory: {output_dir}")
        logger.info("="*80)
        print("\n" + "="*80)
        print("REWARD SUMMARY")
        print("="*80)
        print(f"Total reward for this run: {total_reward}")
        print(f"Output directory: {output_dir}")
        print("="*80 + "\n")
        
        # Check for duplicate concepts
        logger.info("Checking for duplicate concepts")
        check_for_duplicates(final_graph)
        
        # Print discovered entities with interestingness scores if available
        logger.info("Printing discovered entities")
        
        # Get interestingness scorer if available
        interestingness_scorer = None
        if hasattr(builder.policy, 'interestingness_scorer') and builder.policy.interestingness_scorer:
            interestingness_scorer = builder.policy.interestingness_scorer
            logger.info("Will display interestingness scores for each entity")
        
        # Use modified print function with scorer
        print_discovered_entities(final_graph, interestingness_scorer)
        
        # Save the knowledge graph
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        graph_path = os.path.join(graphs_dir, f"final_knowledge_graph_{timestamp}.pkl")
        final_graph.save(graph_path)
        logger.info(f"Knowledge graph saved to {graph_path}")
        print(f"Knowledge graph saved to {graph_path}")

        # Calculate and log total duration
        end_time = time.time()
        duration = end_time - start_time
        hours = int(duration // 3600)
        minutes = int((duration % 3600) // 60)
        seconds = duration % 60
        duration_str = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"
        
        logger.info(f"Total experiment duration: {duration_str}")
        print(f"\nTotal experiment duration: {duration_str}")
        
        # Log interestingness function path again at the end for easier reference
        if hasattr(cfg.policy, 'interestingness_function_path') and cfg.policy.interestingness_function_path:
            logger.info(f"Experiment used interestingness function: {cfg.policy.interestingness_function_path}")
            print(f"Experiment used interestingness function: {cfg.policy.interestingness_function_path}")
        
        # Generate and save visualizations
        try:
            # Use utility function for visualization
            generate_visualizations(final_graph, viz_dir, timestamp, logger)
        except Exception as viz_error:
            logger.warning(f"Error generating visualizations: {viz_error}")
            print(f"Error generating visualizations: {viz_error}")
        
        logger.info("Experiment completed successfully!")
        logger.info(f"Total entities discovered: {len(final_graph.nodes)}")
        logger.info(f"Results saved to: {output_dir}")
        print(f"Total entities discovered: {len(final_graph.nodes)}")
        print(f"Results saved to: {output_dir}")
        
        # Ensure all resources are cleaned up
        cleanup_resources()
        
    except Exception as e:
        import traceback
        error_traceback = traceback.format_exc()
        logger.error(f"Error running experiment: {e}")
        logger.error(error_traceback)
        print(f"Error running experiment: {e}")
        print(error_traceback)
        
        # Make sure to clean up resources even in case of error
        cleanup_resources()
        sys.exit(1)

if __name__ == "__main__":
    # Set Hydra environment variables before importing hydra
    os.environ["HYDRA_FULL_ERROR"] = "1"
    
    # Generate unique directory name first
    unique_dir = generate_unique_dir()
    output_dir = os.path.join(os.getcwd(), "outputs/succ_zero_experiment", unique_dir)
    
    # Set Hydra's output directory to our custom one
    os.environ["HYDRA_RUN_DIR"] = output_dir
    os.environ["HYDRA_OUTPUT_SUBDIR"] = "."
    
    # Register cleanup at exit
    atexit.register(cleanup_resources)
    
    try:
        # Now import and run with Hydra
        main()
    finally:
        # Ensure cleanup happens even if there's an exception during main
        cleanup_resources() 