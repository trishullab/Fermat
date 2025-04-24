"""
Generated interestingness function: interestingness_20250403_191545_844ad2a8
Generation time: 2025-04-03T19:15:58.832252
"""

# TODO(George; 4/1): figure out how to keep a better database of these programs.

from frame.knowledge_base.knowledge_graph import KnowledgeGraph
import math
import numpy as np

# Import necessary DSL primitives
from frame.interestingness.learning.dsl_primitives import (
    get_ancestors, get_descendants, get_construction_depth,
    get_in_degree, get_out_degree, get_construction_history_rule_names,
    get_entity_node_type, get_concept_category, get_input_arity, get_num_component_types,
    get_examples, get_nonexamples,
    get_num_construction_inputs, is_proven
)

from frame.interestingness.learning.dsl_primitives import (
    HR_INTERESTINGNESS_FUNCTION, recreate_comprehensibility, recreate_parsimony, recreate_applicability, recreate_novelty, recreate_productivity, recreate_conjectural_applicability
)

def calculate_interestingness(entity_id: str, graph: KnowledgeGraph) -> float:
    try:
        # print(f"Calculating interestingness for entity: {entity_id}")
        return recreate_applicability(entity_id, graph) + recreate_conjectural_applicability(entity_id, graph)
    except Exception as e:
        print(f"Error calculating interestingness for entity {entity_id}: {e}")
        return 0.0
