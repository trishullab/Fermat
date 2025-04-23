from typing import Dict, Set, Optional, Callable, Any, Tuple, List
from dataclasses import dataclass
from enum import Enum
import re

from frame.environments.ground_truth_types import GroundTruthEntity, EntityType

NT_CONJECTURES = {
    # Note(George; 3/24): geq_than and lt_than are just order swapped of args from leq_than and gt_than.
    "equiv_geq_one_gt_zero": GroundTruthEntity(
        canonical_name="equiv_geq_one_gt_zero",
        entity_type=EntityType.CONJECTURE,
        description="Equivalence conjecture between greater than or equal to one and greater than zero predicate",
        discovered_names={"equiv_geq_one_gt_zero"}
    ),
    "sum_of_evens_is_even": GroundTruthEntity(
        canonical_name='sum_of_evens_is_even',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of evens is even',
        discovered_names={"equiv_is_sum_of_evens_is_even"}
    ),
    "sum_of_odds_is_even": GroundTruthEntity(
        canonical_name='sum_of_odds_is_even',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of odds is even',
        discovered_names={"equiv_is_sum_of_odds_is_even"}
    ),
    "sum_of_even_odd_is_odd": GroundTruthEntity(
        canonical_name='sum_of_even_odd_is_odd',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of even and odd is odd',
        discovered_names={"equiv_is_sum_of_even_odd_is_odd"}
    )
}