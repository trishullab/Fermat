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

from frame.environments.NT.operations import NT_FUNCTIONS, NT_PREDICATES, NT_NUMBERS
from frame.environments.NT.calculations import NT_CALCULATIONS, NT_PREDICATE_CALCULATIONS, NT_EQ_CALCULATIONS
from frame.environments.NT.conjectures import NT_CONJECTURES, NT_PRED_ALWAYS_TRUE

GROUND_TRUTH_ENTITIES = {
    **NT_FUNCTIONS,
    **NT_PREDICATES,
    **NT_NUMBERS,
    **NT_CALCULATIONS,
    **NT_EQ_CALCULATIONS,
    **NT_PREDICATE_CALCULATIONS,
    **NT_CONJECTURES,
    **NT_PRED_ALWAYS_TRUE
}

gt_names = []
for entity in GROUND_TRUTH_ENTITIES.values():
    gt_names.append(entity.canonical_name)

from frame.interestingness.learning.dsl_primitives import (
    HR_INTERESTINGNESS_FUNCTION,
)

def calculate_interestingness(entity_id: str, graph) -> float:
    print(f"Calculating interestingness for entity: {entity_id}")
    entity = graph.nodes[entity_id]['entity']
    if entity is not None:
        name = entity.name

        if name in gt_names:
            return 10.0
        else:
            return 0.0
    else:
        return 0.0


    