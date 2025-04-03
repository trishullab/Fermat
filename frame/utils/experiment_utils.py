"""
Utility functions for FRAME experiments.

This module contains reusable utilities for running mathematical discovery experiments,
such as reporting discovered entities, checking for duplicates, and generating visualizations.
"""

import logging
import os
import sys
import concurrent.futures
from pathlib import Path
from typing import Optional, List, Dict, Any, TYPE_CHECKING
from datetime import datetime

# Import the logger from logging.py instead of creating a duplicate
from frame.utils.logging import logger

# Global tracking of thread pools for cleanup
thread_pools = []

def cleanup_resources():
    """Ensure all thread pools are shut down properly."""
    for pool in thread_pools:
        try:
            pool.shutdown(wait=False)
            logging.info("Thread pool shut down")
        except Exception as e:
            logging.error(f"Error shutting down thread pool: {e}")

def print_discovered_entities(graph, interestingness_scorer=None):  # type: (Any, Optional[Any]) -> None
    """
    Print all discovered concepts and conjectures.
    
    Args:
        graph: The knowledge graph containing the entities
        interestingness_scorer: Optional function to compute interestingness scores for entities
    """
    # Get all concepts and conjectures
    concepts = []
    conjectures = []
    for node_id in graph.nodes:
        try:
            entity, node_type, _ = graph.get_node(node_id)
            if node_type.value == "concept":
                concepts.append(node_id)
            elif node_type.value == "conjecture":
                conjectures.append(node_id)
        except Exception as e:
            logging.error(f"Error getting node {node_id}: {e}")
    
    # Sort by name for a consistent display
    concepts.sort(key=lambda node_id: graph.nodes[node_id]['entity'].name if 'entity' in graph.nodes[node_id] else "")
    conjectures.sort(key=lambda node_id: graph.nodes[node_id]['entity'].name if 'entity' in graph.nodes[node_id] else "")
    
    print("\n" + "="*80)
    print(f"DISCOVERED CONCEPTS ({len(concepts)}):")
    print("="*80)
    for i, concept_id in enumerate(concepts):
        concept, _, _ = graph.get_node(concept_id)
        print(f"{i+1}. {concept.name}: {concept.description}")
        
        # Calculate and print interestingness score if scorer is available
        if interestingness_scorer:
            try:
                score = interestingness_scorer(concept_id)
                print(f"   Interestingness score: {score:.4f}")
            except Exception as e:
                print(f"   Error calculating interestingness: {e}")
        
        # Print examples and nonexamples if available
        if hasattr(concept, "examples"):
            examples = list(concept.examples.get_examples())[:5]  # Limit to 5 for display
            nonexamples = list(concept.examples.get_nonexamples())[:5]  # Limit to 5 for display
            
            if examples:
                ex_values = [ex.value for ex in examples]
                print(f"   Examples: {ex_values}")
            else:
                print(f"   No examples available")
                
            if nonexamples:
                nonex_values = [ex.value for ex in nonexamples]
                print(f"   Nonexamples: {nonex_values}")
            else:
                print(f"   No nonexamples available")
        
        print()  # Add a blank line between concepts
    
    print("\n" + "="*80)
    print(f"DISCOVERED CONJECTURES ({len(conjectures)}):")
    print("="*80)
    for i, conjecture_id in enumerate(conjectures):
        conjecture, _, _ = graph.get_node(conjecture_id)
        print(f"{i+1}. {conjecture.name}: {conjecture.description}")
        
        # Calculate and print interestingness score if scorer is available
        if interestingness_scorer:
            try:
                score = interestingness_scorer(conjecture_id)
                print(f"   Interestingness score: {score:.4f}")
            except Exception as e:
                print(f"   Error calculating interestingness: {e}")
        
        print()  # Add a blank line between conjectures

def check_for_duplicates(graph):  # type: (Any) -> None
    """
    Check for duplicate concepts in the knowledge graph.
    
    This is useful for debugging and evaluating the effectiveness of the
    concept generation process. Duplicate concepts represent redundancy in
    the concept discovery process.
    
    Args:
        graph: The knowledge graph to check for duplicates
    """
    print("\n" + "="*80)
    print("CHECKING FOR DUPLICATE CONCEPTS:")
    print("="*80)
    
    # Get all concepts
    concepts = []
    for node_id in graph.nodes:
        try:
            entity, node_type, _ = graph.get_node(node_id)
            if node_type.value == "concept":
                concepts.append(node_id)
        except:
            continue
    
    # Group concepts by their examples
    concept_examples = {}
    duplicate_count = 0
    
    for concept_id in concepts:
        concept = graph.nodes[concept_id]['entity']
        if not hasattr(concept, 'examples'):
            continue
            
        # Get examples and convert to a hashable representation
        examples = concept.examples.get_examples()
        nonexamples = concept.examples.get_nonexamples()
        
        example_values = tuple(sorted([(ex.value if not isinstance(ex.value, dict) else str(ex.value)) 
                                      for ex in examples]))
        nonexample_values = tuple(sorted([(ex.value if not isinstance(ex.value, dict) else str(ex.value)) 
                                         for ex in nonexamples]))
        
        example_key = (example_values, nonexample_values)
        
        if example_key in concept_examples:
            concept_examples[example_key].append(concept_id)
            duplicate_count += 1
        else:
            concept_examples[example_key] = [concept_id]
    
    # Print the results
    for example_key, concept_ids in concept_examples.items():
        if len(concept_ids) > 1:
            example_values, nonexample_values = example_key
            print(f"Found {len(concept_ids)} concepts with identical examples:")
            for concept_id in concept_ids:
                concept = graph.nodes[concept_id]['entity']
                print(f"  - {concept.name}: {concept.description}")
            print()
    
    print(f"Total unique example sets: {len(concept_examples)}")
    print(f"Total concepts: {len(concepts)}")
    print(f"Total duplicates found: {duplicate_count}")
    print("="*80)

def generate_visualizations(
    graph,  # type: Any
    viz_dir,  # type: str
    timestamp,  # type: str
    logger=None,  # type: Optional[logging.Logger]
) -> None:
    """
    Generate and save visualizations of the knowledge graph.
    
    This function handles the creation of visualizations like construction trees,
    ensuring proper thread management and graceful timeout handling.
    
    Args:
        graph: The knowledge graph to visualize
        viz_dir: Output directory for visualization files
        timestamp: Timestamp string to use in filenames
        logger: Optional logger for messages (will use print if None)
    """
    # Use print if no logger is provided
    log = logger.info if logger else print
    log_warning = logger.warning if logger else print
    
    try:
        # Create a thread pool for visualization to avoid hanging
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            thread_pools.append(executor)  # Track the pool for cleanup
            
            log(f"Generating construction tree visualization...")
            
            # Use the executor to run the visualization with a timeout
            viz_future = executor.submit(
                graph.visualize_construction_tree, 
                output_file=os.path.join(viz_dir, f"construction_tree_{timestamp}")
            )
            
            # Wait for the visualization to complete with a timeout
            try:
                viz_future.result(timeout=30)  # 30 second timeout
                log("Construction tree visualization complete")
                log(f"Construction tree visualization saved to {os.path.join(viz_dir, f'construction_tree_{timestamp}.png')}")
            except concurrent.futures.TimeoutError:
                log_warning("Visualization timed out after 30 seconds, continuing...")
                
            # Force cleanup the thread pool
            executor.shutdown(wait=False)
            thread_pools.remove(executor)
    except Exception as viz_error:
        log_warning(f"Error generating visualizations: {viz_error}") 