from typing import Dict, Set, Optional, Callable, Any, Tuple, List
from dataclasses import dataclass
from enum import Enum
import re

from frame.environments.ground_truth_types import GroundTruthEntity, EntityType

#TODO(Sabrina; 5/6): add implication patterns for equivalences
NT_CONJECTURES = {
    "sum_of_evens_is_even": GroundTruthEntity(
        canonical_name='sum_of_evens_is_even',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of evens is even',
        discovered_names={"equiv_(is_sum_of_evens_is_even)",
                          "equiv_(is_even_is_sum_of_evens)"}
    ),
    "sum_of_odds_is_even": GroundTruthEntity(
        canonical_name='sum_of_odds_is_even',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of odds is even',
        discovered_names={"equiv_(is_sum_of_odds_is_even)",
                          "equiv_(is_even_is_sum_of_odds)"}
    ),
    "sum_of_even_odd_is_odd": GroundTruthEntity(
        canonical_name='sum_of_even_odd_is_odd',
        entity_type=EntityType.CONJECTURE,
        description='Equivalence conjecture that sum of even and odd is odd',
        discovered_names={"equiv_(is_sum_of_even_odd_is_odd)",
                          "equiv_(is_odd_is_sum_of_even_odd)"}
    ),
    "forall_divides_reflexivity": GroundTruthEntity(
        canonical_name='forall_divides_reflexivity',
        entity_type=EntityType.CONJECTURE,
        description='Divides is reflexive for all n!=0',
        discovered_names={"forall_(gt_zero_with_divides_reflexivity_indices_to_map_{0: 0}_indices_to_quantify_[0])",
                          "implies_(gt_zero_divides_reflexivity)"}
    ),
    "divisor_leq_multiple": GroundTruthEntity(
        canonical_name="divisor_leq_multiple",
        entity_type=EntityType.CONJECTURE,
        description='If x|y and y != 0, then x <= y',
        discovered_names={"implies_(divides_and_multiple_gt_zero_leq)",
                          "implies_(multiple_gt_zero_and_divides_geq)"}
    ),
    "common_divisor_two_numbers": GroundTruthEntity(
        canonical_name="common_divisor_two_numbers",
        entity_type=EntityType.CONJECTURE,
        description='if x | y and x | z then x | ay + bz for all ints a and b',
        discovered_names={"forall_(divides_both_numbers_with_divides_sum_two_products_indices_to_map_{0: 4, 1: 1, 2: 3}_indices_to_quantify_[0, 1, 2, 3, 4])",
                          "forall_(divides_both_numbers_with_divides_sum_two_products_indices_to_map_{0: 4, 1: 0, 2: 3}_indices_to_quantify_[0, 1, 2, 3, 4])",
                          "forall_(divides_both_numbers_with_divides_sum_two_products_indices_to_map_{0: 4, 1: 1, 2: 2}_indices_to_quantify_[0, 1, 2, 3, 4])",
                          "forall_(divides_both_numbers_with_divides_sum_two_products_indices_to_map_{0: 4, 1: 0, 2: 2}_indices_to_quantify_[0, 1, 2, 3, 4])",}
    ),
    "no_prime_square": GroundTruthEntity(
        canonical_name="no_prime_square",
        entity_type=EntityType.CONJECTURE,
        description='There is no prime square',
        discovered_names={"no_(is_prime_square)",
                          "forall_(is_not_prime_square)"}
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
        discovered_names={"no_(fermats_last_thm_pred_false)",
                          "forall_(gt_two_with_not_sum_two_powers_eq_power_match_exp_indices_to_map_{0: 1}_indices_to_quantify_[0, 1, 2, 3])",
                          "forall_(gt_two_with_not_power_eq_sum_two_powers_match_exp_indices_to_map_{0: 1}_indices_to_quantify_[0, 1, 2, 3])"}
    ),
    "infinitely_many_primes": GroundTruthEntity(
        canonical_name="infinitely_many_primes",
        entity_type=EntityType.CONJECTURE,
        description='There exist infinitely many primes',
        discovered_names={"forall_(exists_gt_is_prime_indices_to_quantify_[0])"}
    ),  
    "twin_primes_conjecture": GroundTruthEntity(
        canonical_name="twin_primes_conjecture",
        entity_type=EntityType.CONJECTURE,
        description='There exist infinitely many twin primes',
        discovered_names={"forall_(exists_gt_is_twin_prime_indices_to_quantify_[0])"}
    ),  
    "bertrand_postulate": GroundTruthEntity(
        canonical_name="bertrand_postulate",
        entity_type=EntityType.CONJECTURE,
        description='there exists prime p for all n > 1 s.t. n < p < 2n',
        discovered_names={"forall_(gt_one_with_bertrand_postulate_q_indices_to_map_{0: 0}_indices_to_quantify_[0])",
                          "forall_(bertrand_postulate_q_and_gt_one_indices_to_quantify_[0])"}
    ),
    "goldbach_strong": GroundTruthEntity(
        canonical_name="goldbach_strong",
        entity_type=EntityType.CONJECTURE,
        description='every even natural > 2 is sum of two primes',
        discovered_names={"forall_(gt_two_even_with_goldbach_strong_q_indices_to_map_{0: 0}_indices_to_quantify_[0])",
                          "forall_(goldbach_strong_q_and_gt_two_even_indices_to_quantify_[0])"}
    ),
    "legendre_conjecture": GroundTruthEntity(
        canonical_name="legendre_conjecture",
        entity_type=EntityType.CONJECTURE,
        description='there is a prime number p between n^2 and (n+1)^2 for all n',
        discovered_names={"forall_(gt_zero_with_legendre_conjecture_q_indices_to_map_{0: 0}_indices_to_quantify_[0])"}
    )
}

#TODO(Sabrina; 5/6): review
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
    ),
    "is_not_prime_square": GroundTruthEntity(
        canonical_name="is_not_prime_square",
        entity_type=EntityType.CONCEPT,
        description='Is not prime and square',
        computational_implementation=lambda n: True,
        discovered_names={"not_(is_prime_square)"}
    ),
    "exists_gt_is_prime": GroundTruthEntity(
        canonical_name="exists_gt_is_prime",
        entity_type=EntityType.CONCEPT,
        description='there exists a s.t. a > b and a is prime',
        computational_implementation=lambda m: True,
        discovered_names={"exists_(gt_is_prime_indices_[0])"}
    ),  
    "exists_gt_is_twin_prime": GroundTruthEntity(
        canonical_name="exists_gt_is_twin_prime",
        entity_type=EntityType.CONCEPT,
        description='exists n > arg s.t. n and n+2 is prime composed with gt',
        computational_implementation=lambda m:True,
        discovered_names={"exists_(gt_is_twin_prime_indices_[0])"}
    ),
    # "goldbach_strong_q_and_gt_two_even": GroundTruthEntity(
    #     canonical_name="goldbach_strong_q_and_gt_two",
    #     entity_type=EntityType.CONCEPT,
    #     description='for a given number > 2 there exist two primes that sum to it',
    #     computational_implementation=lambda a: True,
    #     discovered_names={"compose_(goldbach_strong_q_with_gt_two_even_shared_vars={0: 0})",
    #                       "compose_(gt_two_even_with_goldbach_strong_q_shared_vars={0: 0})"}
    # ),
    # "bertrand_postulate_q_and_gt_one": GroundTruthEntity(
    #     canonical_name="bertrand_postulate_q_and_gt_one",
    #     entity_type=EntityType.CONCEPT,
    #     description='exists prime s.t. gt num and lt 2*num and num > 1',
    #     computational_implementation=lambda a: True,
    #     discovered_names={"compose_(bertrand_postulate_q_and_gt_one_shared_vars={0: 0})",
    #                       "compose_(gt_one_and_bertrand_postulate_q_shared_vars={0: 0})"}
    # ),
    # "legendre_conjecture_q_and_gt_zero": GroundTruthEntity(
    #     canonical_name="legendre_conjecture_q_and_gt_zero",
    #     entity_type=EntityType.CONCEPT,
    #     description='exists p is prime, greater than square of arg and less than square of arg + 1 and arg > 0',
    #     computational_implementation=lambda a: True,
    #     discovered_names={}
    # )     
}