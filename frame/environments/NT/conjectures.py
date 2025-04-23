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
        discovered_names={"equiv_(geq_one_gt_zero)"}
    ),
    "sum_of_evens_is_even": GroundTruthEntity(
        canonical_name='sum_of_evens_is_even',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of evens is even',
        discovered_names={"equiv_(is_sum_of_evens_is_even)"}
    ),
    "sum_of_odds_is_even": GroundTruthEntity(
        canonical_name='sum_of_odds_is_even',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of odds is even',
        discovered_names={"equiv_(is_sum_of_odds_is_even)"}
    ),
    "sum_of_even_odd_is_odd": GroundTruthEntity(
        canonical_name='sum_of_even_odd_is_odd',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of even and odd is odd',
        discovered_names={"equiv_(is_sum_of_even_odd_is_odd)"}
    ),
    "divisor_leq_multiple": GroundTruthEntity(
        canonical_name="divisor_leq_multiple",
        entity_type=EntityType.CONJECTURE,
        description='If x|y and y != 0, then x <= y',
        discovered_names={"implies_(divides_and_multiple_ne_zero_leq)"}
    )
}

NT_PRED_ALWAYS_TRUE={
    "is_divisor_of_0": GroundTruthEntity(
        canonical_name="is_divisor_of_0",
        entity_type=EntityType.CONCEPT,
        description="n | 0",
        computational_implementation=lambda a: 0 % a == 0,
        discovered_names={"specialized_(divides_at_1_to_zero)"}
    ),
    "divides_reflexivity": GroundTruthEntity(
        canonical_name='divides_reflexivity',
        entity_type=EntityType.CONCEPT,
        description='n | n',
        computational_implementation=lambda a: a != 0,
        discovered_names={"matched_(divides_indices_[0, 1])"}
    )
}