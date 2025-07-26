import math
import numpy as np
from typing import Dict, Any, List, Set, Optional, Union
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType

from frame.interestingness.learning.dsl_primitives import (
    get_ancestors, get_descendants, get_construction_depth,
    get_in_degree, get_out_degree, get_construction_history_rule_names,
    get_entity_step_age, get_num_concepts, get_num_conjectures,
    get_entity_node_type, get_concept_category, get_input_arity, get_num_component_types,
    get_examples, get_nonexamples,
    get_num_construction_inputs, is_proven, create_weighted_interestingness_function
)


def calculate_interestingness(entity_id: str, graph: KnowledgeGraph) -> float:
  """Calculate the interestingness score for a given entity.
    
    Args:
        entity_id: The ID of the entity to score.
        graph: The knowledge graph containing the entity.
        
    Returns:
        A float value representing the interestingness score (higher is more interesting).
    """
  try:
      node_type = get_entity_node_type(entity_id, graph)
      num_descendants = len(get_descendants(entity_id, graph))
      depth = get_construction_depth(entity_id, graph)
      in_degree = get_in_degree(entity_id, graph)
      out_degree = get_out_degree(entity_id, graph)
      step_age = get_entity_step_age(entity_id, graph)
      is_proven_value = is_proven(entity_id, graph)

      # Calculate base scores based on node type
      base_score = 0.0
      if node_type == 'Theorem':
          base_score = 2.0
      elif node_type == 'Conjecture':
          base_score = 1.0
      elif node_type == 'Concept':
          base_score = 0.5

      # Calculate derived features
      connectivity_score = (in_degree + out_degree) / (depth + 1)
      temporal_score = math.exp(-step_age) * 5

      print(f"temporal_score:, step_age: {step_age}, temporal_score: {temporal_score}")

      # Aggregate score
      score = base_score + 0.5 * num_descendants + connectivity_score + temporal_score + 3 * is_proven_value
      return score

  except Exception:
      return 0.0
