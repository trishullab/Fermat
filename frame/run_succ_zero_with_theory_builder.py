"""
Run the succ_zero_experiment configuration for mathematical discovery using TheoryBuilder.

This script runs an experiment starting with just the Zero and Successor concepts,
using a random policy to select actions for a specified number of steps, and saves 
the resulting knowledge graph along with the discovered concepts and conjectures.

This version uses the TheoryBuilder class, which is the recommended way to run
mathematical discovery experiments in the FRAME framework.
"""

import os
import sys
import logging
from datetime import datetime
import time
import secrets  # For generating random hash

print("Starting run_succ_zero_with_theory_builder.py")
print(f"Python version: {sys.version}")
print(f"Current directory: {os.getcwd()}")

try:
    import hydra
    from omegaconf import OmegaConf
    from frame.theory_builder import TheoryBuilder
    from frame.knowledge_base.knowledge_graph import KnowledgeGraph
    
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

def print_discovered_entities(graph):
    """Print all discovered concepts and conjectures."""
    concepts = graph.get_all_concepts()
    conjectures = graph.get_all_conjectures()
    
    print("\n================================================================================")
    print(f"DISCOVERED CONCEPTS ({len(concepts)}):")
    print("================================================================================")
    for i, concept_id in enumerate(concepts):
        concept, _, _ = graph.get_node(concept_id)
        print(f"{i+1}. {concept.name}: {concept.description}")
        
        # Handle both list and set types for examples
        examples = concept.examples.get_examples() if hasattr(concept.examples, 'get_examples') else concept.examples
        if examples:
            # Convert to list if it's a set
            examples_list = list(examples)[:5] if isinstance(examples, set) else examples[:5]
            if hasattr(examples_list[0], 'value'):
                print(f"   Examples: {[ex.value for ex in examples_list]}")
            else:
                print(f"   Examples: {examples_list}")
        else:
            print("   No examples available")
            
        # Print nonexamples if available
        nonexamples = concept.examples.get_nonexamples() if hasattr(concept.examples, 'get_nonexamples') else None
        if nonexamples and len(nonexamples) > 0:
            # Convert to list if it's a set
            nonexamples_list = list(nonexamples)[:5] if isinstance(nonexamples, set) else nonexamples[:5]
            if hasattr(nonexamples_list[0], 'value'):
                print(f"   Nonexamples: {[ex.value for ex in nonexamples_list]}")
            else:
                print(f"   Nonexamples: {nonexamples_list}")
        else:
            print("   No nonexamples available")
        print()
    
    print("\n================================================================================")
    print(f"DISCOVERED CONJECTURES ({len(conjectures)}):")
    print("================================================================================")
    for i, conjecture_id in enumerate(conjectures):
        conjecture, _, _ = graph.get_node(conjecture_id)
        print(f"{i+1}. {conjecture.name}: {conjecture.description}")

def check_for_duplicates(graph: KnowledgeGraph) -> None:
    """
    Check for duplicate concepts in the knowledge graph based on their examples.
    
    Args:
        graph: The knowledge graph to check
    """
    concepts = graph.get_all_concepts()
    concept_examples = {}
    duplicate_count = 0
    
    print("\n" + "="*80)
    print("CHECKING FOR DUPLICATE CONCEPTS:")
    print("="*80)
    
    for concept_id in concepts:
        concept, _, _ = graph.get_node(concept_id)
        examples = concept.examples.get_examples()
        
        # Convert examples to a hashable representation
        if examples:
            examples_list = list(examples) if isinstance(examples, set) else examples
            examples_tuple = tuple(sorted(str(ex.value) for ex in examples_list))
            
            if examples_tuple in concept_examples:
                duplicate_count += 1
                duplicate_concept, duplicate_id = concept_examples[examples_tuple]
                print(f"Duplicate #{duplicate_count}: {concept.name} (ID: {concept_id}) has same examples as {duplicate_concept.name} (ID: {duplicate_id})")
                print(f"  Examples: {[ex.value for ex in examples_list[:5]]}")
                print(f"  Concept type: {concept.examples.example_structure.concept_type}")
                print(f"  Input arity: {concept.examples.example_structure.input_arity}")
                
                # Print construction information if available
                if hasattr(graph, 'nodes') and 'construction_step' in graph.nodes[concept_id]:
                    construction = graph.nodes[concept_id]['construction_step']
                    if construction:
                        print(f"  Created by rule: {construction.rule.name}")
                        print(f"  Input nodes: {construction.input_node_ids}")
                        print(f"  Parameters: {construction.parameters}")
                print()
            else:
                concept_examples[examples_tuple] = (concept, concept_id)
    
    print(f"Total unique example sets: {len(concept_examples)}")
    print(f"Total concepts: {len(concepts)}")
    print(f"Total duplicates found: {duplicate_count}")
    print("="*80)

@hydra.main(version_base=None, config_path="configs", config_name="succ_zero_experiment")
def main(cfg):
    """Run the succ_zero experiment using TheoryBuilder."""
    print("Starting main function")
    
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
    
    # Configure root logger
    logging.basicConfig(
        level=cfg.logging.level,  # Use level from config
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
    
    print(f"Output directory: {output_dir}")
    print(f"Log file: {log_file}")
    
    try:
        # Create TheoryBuilder instance
        builder = TheoryBuilder(cfg)
        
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
        
        # Print discovered entities
        logger.info("Printing discovered entities")
        print_discovered_entities(final_graph)
        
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
        
        # Generate and save visualizations
        try:
            # Construction tree visualization
            construction_tree_path = os.path.join(viz_dir, f"construction_tree_{timestamp}.png")
            final_graph.visualize_construction_tree(output_file=construction_tree_path)
            logger.info(f"Construction tree visualization saved to {construction_tree_path}")
            print(f"Construction tree visualization saved to {construction_tree_path}")
        except Exception as viz_error:
            logger.warning(f"Error generating visualizations: {viz_error}")
            print(f"Error generating visualizations: {viz_error}")
        
        logger.info("Experiment completed successfully!")
        logger.info(f"Total entities discovered: {len(final_graph.nodes)}")
        logger.info(f"Results saved to: {output_dir}")
        print(f"Total entities discovered: {len(final_graph.nodes)}")
        print(f"Results saved to: {output_dir}")
        
    except Exception as e:
        import traceback
        error_traceback = traceback.format_exc()
        logger.error(f"Error running experiment: {e}")
        logger.error(error_traceback)
        print(f"Error running experiment: {e}")
        print(error_traceback)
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
    
    # Now import and run with Hydra
    main() 