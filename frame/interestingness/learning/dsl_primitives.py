"""DSL primitives for learning interestingness functions.

This module defines the basic functions (primitives) that can be combined to 
create more complex interestingness functions. These primitives operate on 
the knowledge graph and specific entity_ids.
"""

from typing import Any, List, Dict, Tuple, Set, Optional, Union
import numpy as np

from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.knowledge_base.entities import ConceptType, ExampleType, Entity, Theorem

# --- Graph Structure Primitives ---

def get_num_ancestors(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the total number of ancestor nodes."""
    try:
        return len(graph.get_dependencies(entity_id))
    except Exception:
        return 0

def get_num_descendants(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the total number of descendant nodes."""
    try:
        return len(graph.get_dependents(entity_id))
    except Exception:
        return 0

def get_construction_depth(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the longest path from a root node."""
    try:
        return graph.construction_depth(entity_id)
    except Exception:
        return 0

def get_in_degree(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the number of direct parent nodes."""
    try:
        return graph.in_degree(entity_id)
    except Exception:
        return 0

def get_out_degree(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the number of direct child nodes."""
    try:
        return graph.out_degree(entity_id)
    except Exception:
        return 0

def get_construction_history_rule_names(entity_id: str, graph: KnowledgeGraph) -> List[str]:
    """
    Returns a list of rule names used in the construction history of this entity.
    The list goes from the earliest ancestor rule to the rule that created this entity.
    Note: This assumes an acyclic construction graph. Complex histories or cycles
          might require more sophisticated handling.
    Potential usability issue: FunSearch typically prefers numerical/boolean features.
    Consider returning numerical summaries (e.g., rule counts) in the future.
    """
    history = []
    nodes_to_visit = [(entity_id, [])] # (node_id, path_to_node)
    visited_paths = set()

    # Store paths found ending at each node to reconstruct later
    paths_found = {entity_id: []}

    # BFS from target node upwards
    queue = [(entity_id, [entity_id])]
    visited_bfs = {entity_id}
    final_paths = []

    while queue:
        current_id, path = queue.pop(0)

        try:
            node_data = graph.nodes[current_id]
            step = node_data.get('construction_step')

            is_root = True
            if step and step.input_node_ids:
                is_root = False
                for parent_id in step.input_node_ids:
                    if parent_id not in visited_bfs:
                         visited_bfs.add(parent_id)
                         new_path = [parent_id] + path
                         queue.append((parent_id, new_path))
                    elif parent_id in graph: # Check if parent exists to avoid errors
                         # If visited, still add path possibility if shorter path exists? No, BFS ensures shortest.
                         pass # Avoid re-adding visited nodes

            if is_root:
                # Found a path from a root to the target
                final_paths.append(path)

        except KeyError:
            continue # Node not found, path terminates here
        except Exception as e:
            # print(f"Error processing node {current_id} in history search: {e}") # Optional debug
            continue

    if not final_paths:
        return []

    # Find the longest path (more steps = potentially more complete history)
    longest_path_nodes = max(final_paths, key=len)

    # Extract rule names from the longest path
    rule_names = []
    for node_id in longest_path_nodes:
        try:
             step = graph.nodes[node_id].get('construction_step')
             if step:
                 rule_names.append(step.rule.name)
        except KeyError:
            continue

    return rule_names # Return names in order from root to entity

# --- Entity Attribute Primitives ---

# Note(George; 3/31): This is semi-placeholder for now, unclear that we want a method for this at present.
def get_entity_node_type(entity_id: str, graph: KnowledgeGraph) -> float:
    """Returns a numeric representation of the node type (e.g., Concept=1, Conj=2, Thm=3)."""
    try:
        node_type = graph.nodes[entity_id]['node_type']
        if node_type == NodeType.CONCEPT: return 1.0
        if node_type == NodeType.CONJECTURE: return 2.0
        if node_type == NodeType.THEOREM: return 3.0
        return 0.0
    except Exception:
        return 0.0

def get_concept_category(entity_id: str, graph: KnowledgeGraph) -> float:
    """Returns a numeric representation of the concept type (e.g., Predicate=1, Function=2) if applicable."""
    try:
        entity = graph.nodes[entity_id]['entity']
        if hasattr(entity, 'example_structure') and entity.example_structure:
            concept_type = entity.example_structure.concept_type
            if concept_type == ConceptType.PREDICATE: return 1.0
            if concept_type == ConceptType.FUNCTION: return 2.0
            if concept_type == ConceptType.RELATION: return 3.0
            if concept_type == ConceptType.CONSTANT: return 4.0
        return 0.0
    except Exception:
        return 0.0

def get_input_arity(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the input arity of the concept, if applicable."""
    try:
        entity = graph.nodes[entity_id]['entity']
        if hasattr(entity, 'example_structure') and entity.example_structure and entity.example_structure.input_arity is not None:
            return entity.example_structure.input_arity
        return 0
    except Exception:
        return 0

def get_num_component_types(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the number of component types in the entity's example structure."""
    try:
        entity = graph.nodes[entity_id]['entity']
        if hasattr(entity, 'example_structure') and entity.example_structure:
            return len(entity.example_structure.component_types)
        return 0
    except Exception:
        return 0

# --- Example/Non-Example Primitives ---

def get_num_examples(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the number of positive examples."""
    try:
        entity = graph.nodes[entity_id]['entity']
        if hasattr(entity, 'examples'):
            return len(entity.examples.get_examples())
        return 0
    except Exception:
        return 0

def get_num_nonexamples(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the number of negative examples."""
    try:
        entity = graph.nodes[entity_id]['entity']
        if hasattr(entity, 'examples'):
            return len(entity.examples.get_nonexamples())
        return 0
    except Exception:
        return 0

def get_example_ratio(entity_id: str, graph: KnowledgeGraph) -> float:
    """Returns num_examples / (num_examples + num_nonexamples + epsilon)."""
    try:
        n_ex = get_num_examples(entity_id, graph)
        n_nonex = get_num_nonexamples(entity_id, graph)
        epsilon = 1e-6  # Avoid division by zero
        return float(n_ex) / (n_ex + n_nonex + epsilon)
    except Exception:
        return 0.0

def get_entity_example_density(entity_id: str, graph: KnowledgeGraph) -> float:
    """
    Returns the density of the entity's examples.
    
    Calculated as num_examples / (max_possible_examples + epsilon) 
    where max_possible_examples is estimated from the domain structure.
    Currently returns a simple proxy: example ratio.
    """
    # This is a placeholder implementation
    # In a real implementation, you'd estimate the size of the domain
    return get_example_ratio(entity_id, graph)

# --- Construction Step Primitives ---

def get_num_construction_inputs(entity_id: str, graph: KnowledgeGraph) -> int:
    """Returns the number of direct inputs used in construction, if applicable."""
    try:
        step = graph.nodes[entity_id].get('construction_step')
        return len(step.input_node_ids) if step else 0
    except Exception:
        return 0

# --- Conjecture/Theorem Primitives ---

def is_proven(entity_id: str, graph: KnowledgeGraph) -> float:
    """Returns 1.0 if the entity is a proven theorem, 0.0 otherwise."""
    try:
        node_data = graph.nodes[entity_id]
        return 1.0 if node_data['node_type'] == NodeType.THEOREM else 0.0
    except Exception:
        return 0.0

# Define the list of all primitives that can be used in learned programs
ALL_PRIMITIVES = [
    # Graph Structure Primitives
    get_num_ancestors, get_num_descendants, get_construction_depth,
    get_in_degree, get_out_degree, get_construction_history_rule_names, 
    
    # Entity Attribute Primitives
    get_entity_node_type, get_concept_category, get_input_arity,
    get_num_component_types,
    
    # Example/Non-Example Primitives
    get_num_examples, get_num_nonexamples, get_example_ratio,
    get_entity_example_density,
    
    # Construction Step Primitives
    get_num_construction_inputs,

    # Conjecture/Theorem Primitives
    is_proven
]

# Constants that can be used in learned programs
CONSTANTS = [0.0, 1.0, -1.0, 0.5, 2.0, 10.0]

def recreate_comprehensibility(entity_id: str, graph: KnowledgeGraph) -> float:
    """Recreate the Comprehensibility measure using DSL primitives."""
    # Comprehensibility is inversely proportional to construction depth
    depth = get_construction_depth(entity_id, graph)
    # Add 1 to avoid division by zero
    return 1.0 / (1.0 + depth)  # Using standard Python division

def recreate_parsimony(entity_id: str, graph: KnowledgeGraph) -> float:
    """Recreate the Parsimony measure using DSL primitives."""
    # Parsimony is inversely proportional to number of component types
    num_comp_types = get_num_component_types(entity_id, graph)
    # Add 1 to avoid division by zero
    return 1.0 / (1.0 + num_comp_types)  # Using standard Python division

# Example of a more complex interestingness function that could be learned
def example_complex_interestingness(entity_id: str, graph: KnowledgeGraph) -> float:
    """
    Example of a more complex interestingness function that combines multiple factors:
    - Comprehensibility (construction depth)
    - Parsimony (number of component types)
    - Example density
    - Concept utility (measured by descendants)
    - Proven status (for conjectures/theorems)
    
    This is just an example of what a learned function might look like.
    """
    # Recreate basic measures
    comprehensibility = recreate_comprehensibility(entity_id, graph)
    parsimony = recreate_parsimony(entity_id, graph)
    
    # Add entity-specific factors
    example_density = get_entity_example_density(entity_id, graph)
    proven_status = is_proven(entity_id, graph)
    
    # Compute utility as logarithm of 1 + number of descendants
    # (concepts with more descendants are more useful building blocks)
    num_descendants = get_num_descendants(entity_id, graph)
    # Using standard Python math instead of protected_log
    import math
    try:
        utility = math.log(1.0 + num_descendants)
    except (ValueError, OverflowError):
        utility = 0.0  # Handle errors gracefully
    
    # Combine the factors with weights
    # Give higher weight to proven theorems
    return (0.2 * comprehensibility + 
            0.1 * parsimony + 
            0.2 * example_density + 
            0.3 * utility + 
            0.2 * proven_status)

# Examples of how the DSL can be used to create interestingness functions
EXAMPLE_LEARNED_FUNCTIONS = {
    "comprehensibility": recreate_comprehensibility,
    "parsimony": recreate_parsimony,
    "complex_example": example_complex_interestingness,
}
