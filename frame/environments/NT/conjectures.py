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
    "forall_divides_reflexivity": GroundTruthEntity(
        canonical_name='forall_divides_reflexivity',
        entity_type=EntityType.CONJECTURE,
        description='Divides is reflexive for all n!=0',
        discovered_names={"forall_(divides_reflexivity_indices_to_quantify_[0])"}
    ),
    "divisor_leq_multiple": GroundTruthEntity(
        canonical_name="divisor_leq_multiple",
        entity_type=EntityType.CONJECTURE,
        description='If x|y and y != 0, then x <= y',
        discovered_names={"implies_(divides_and_multiple_ne_zero_leq)"}
    ),
    "common_divisor_two_numbers": GroundTruthEntity(
        canonical_name="common_divisor_two_numbers",
        entity_type=EntityType.CONJECTURE,
        description='if x | y and x | z then x | ay + bz for all ints a and b',
        discovered_names={"forall_(divides_both_numbers_then_divides_sum_two_products_indices_to_map_{0: 4, 1: 1, 2: 3}_indices_to_quantify_[0, 2])"}
    ),
    "no_prime_square": GroundTruthEntity(
        canonical_name="no_prime_square",
        entity_type=EntityType.CONJECTURE,
        description='There is no prime square',
        discovered_names={"no_(is_prime_square)"}
    ),
    "divides_each_other_equals": GroundTruthEntity(
        canonical_name="divides_each_other_equals",
        entity_type=EntityType.CONJECTURE,
        description='If two numbers divide each other then they are equal',
        discovered_names={"implies_(divides_each_other_eq)"}
    ),
    "fermats_last_thm": GroundTruthEntity(
        canonical_name="fermats_last_thm",
        entity_type=EntityType.CONJECTURE,
        description='No three pos ints a, b, c satisfy a^n + b^n = c^n for n > 2',
        discovered_names={"no_(fermats_last_thm_pred)"}
    ),
    "twin_primes_conjecture": GroundTruthEntity(
        canonical_name="twin_primes_conjecture",
        entity_type=EntityType.CONJECTURE,
        description='There exist infinitely many twin primes',
        discovered_names={"forall_(exists_(gt_is_twin_prime_indices_[0])_indices_to_quantify_[0])"}
    ),    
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