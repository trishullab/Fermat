from typing import Dict, Set, Optional, Callable, Any, Tuple, List
from dataclasses import dataclass
from enum import Enum
import re

from frame.environments.ground_truth_types import GroundTruthEntity, EntityType

NT_CALCULATIONS = {
    "add_zero": GroundTruthEntity(
        canonical_name="add_zero",
        entity_type=EntityType.CONCEPT,
        description="Addition of zero",
        computational_implementation=lambda a: a + 0,
        discovered_names={"specialized_(add_at_0_to_zero)", "specialized_(add_at_1_to_zero)"}
    ),
    "add_one": GroundTruthEntity(
        canonical_name="add_one",
        entity_type=EntityType.CONCEPT,
        description="Addition of one",
        computational_implementation=lambda a: a + 1,
        discovered_names={"specialized_(add_at_0_to_one)", "specialized_(add_at_1_to_one)"}
    ),
    "add_two": GroundTruthEntity(
        canonical_name="add_two",
        entity_type=EntityType.CONCEPT,
        description="Addition of two",
        computational_implementation=lambda a: a + 2,
        discovered_names={"specialized_(add_at_0_to_two)", "specialized_(add_at_1_to_two)"}
    ),
    "multiply_zero": GroundTruthEntity(
        canonical_name="multiply_zero",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of zero",
        computational_implementation=lambda a: a * 0,
        discovered_names={"specialized_(multiply_at_0_to_zero)", "specialized_(multiply_at_1_to_zero)"}
    ),
    "multiply_one": GroundTruthEntity(
        canonical_name="multiply_one",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of one",
        computational_implementation=lambda a: a * 1,
        discovered_names={"specialized_(multiply_at_0_to_one)", "specialized_(multiply_at_1_to_one)"}
    ),
    "double_add_one": GroundTruthEntity(
        canonical_name="double_add_one",
        entity_type=EntityType.CONCEPT,
        description="Double and add one",
        computational_implementation=lambda a: 2*a + 1,
        discovered_names={"compose_(double_with_add_one_output_to_input_map={0: 0})"}
    ),
    "power_zero": GroundTruthEntity(
        canonical_name="power_zero",
        entity_type=EntityType.CONCEPT,
        description="Power of zero",
        computational_implementation=lambda a: a ** 0,
        discovered_names={"specialized_(power_at_1_to_zero)"}
    ),
    "power_one": GroundTruthEntity(
        canonical_name="power_one",
        entity_type=EntityType.CONCEPT,
        description="Power of one",
        computational_implementation=lambda a: a ** 1,
        discovered_names={"specialized_(power_at_1_to_one)"}
    ),
    "add_with_doubled_summand": GroundTruthEntity(
        canonical_name='add_with_doubled_summand',
        entity_type=EntityType.CONCEPT,
        description='Add with first summand doubled',
        computational_implementation=lambda a, b: a*2 + b,
        discovered_names={'compose_(double_with_add_output_to_input_map={0: 0})',
                          'compose_(double_with_add_output_to_input_map={0: 1})'}
    ),
    "sum_of_doubles": GroundTruthEntity(
        canonical_name='sum_of_doubles',
        entity_type=EntityType.CONCEPT,
        description='Add with both summands doubled',
        computational_implementation=lambda a, b: a*2 + b*2,
        discovered_names={'compose_(double_with_add_with_doubled_summand_output_to_input_map={0: 1})'}
    ),
    "add_with_doubled_incr_summand": GroundTruthEntity(
        canonical_name='add_with_doubled_incr_summand',
        entity_type=EntityType.CONCEPT,
        description='Add with first summand doubled + 1',
        computational_implementation=lambda a, b: a*2 + 1 + b,
        discovered_names={'compose_(double_add_one_with_add_output_to_input_map={0: 0})',
                          'compose_(double_add_one_with_add_output_to_input_map={0: 1})'}
    ),
    "sum_of_doubles_incr": GroundTruthEntity(
        canonical_name='sum_of_doubles_incr',
        entity_type=EntityType.CONCEPT,
        description='Add with both summands doubled + 1',
        computational_implementation=lambda a, b: a*2 + b*2 + 2,
        discovered_names={'compose_(double_add_one_with_add_with_doubled_incr_summand_output_to_input_map={0: 1})'}
    ),
    "sum_of_even_odd": GroundTruthEntity(
        canonical_name='sum_of_even_odd',
        entity_type=EntityType.CONCEPT,
        description='Add with one summand doubled, one summand doubled and incr.',
        computational_implementation=lambda a, b: a*2 + 1 + b*2 , # Note(Sabrina; 5/6): not accurate to pr
        discovered_names={'compose_(double_add_one_with_add_with_doubled_summand_output_to_input_map={0: 1})',
                          'compose_(double_with_add_with_doubled_incr_summand_output_to_input_map={0: 1})'}
    ),
    "add_one_square": GroundTruthEntity(
        canonical_name="add_one_square",
        entity_type=EntityType.CONCEPT,
        description='add one then square',
        computational_implementation=lambda a: (a+1)**2,
        discovered_names={"compose_(add_one_with_square_output_to_input_map={0: 0})"}
    )      
}

# Note(Sabrina; 5/6): all operations/calcs composed with eq. all of these should have 2 discovered names
NT_EQ_CALCULATIONS = {
    "eq_sum_of_doubles": GroundTruthEntity(
        canonical_name="eq_sum_of_doubles",
        entity_type=EntityType.CONCEPT,
        description='final arg is sum of doubles of first two',
        computational_implementation=lambda a,b,c: a*2 + b*2 == c,
        discovered_names={"compose_(sum_of_doubles_with_eq_output_to_input_map={0: 0})",
                          "compose_(sum_of_doubles_with_eq_output_to_input_map={0: 1})"}
    ),
    "eq_sum_of_doubles_incr": GroundTruthEntity(
        canonical_name="eq_sum_of_doubles_incr",
        entity_type=EntityType.CONCEPT,
        description='final arg is sum of doubles of first two incremented',
        computational_implementation=lambda a,b,c: a*2 + b*2 == c,
        discovered_names={"compose_(sum_of_doubles_incr_with_eq_output_to_input_map={0: 0})",
                          "compose_(sum_of_doubles_incr_with_eq_output_to_input_map={0: 1})"}
    ),
}

NT_PREDICATE_CALCULATIONS = {
    # concept manipulations
    "is_sum_of_evens": GroundTruthEntity(
        canonical_name='is_sum_of_evens',
        entity_type=EntityType.CONCEPT,
        description='Can be written as sum of two evens',
        computational_implementation=lambda a: a % 2 == 0, #Note(Sabrina; 4/22): using thm already
        discovered_names={'exists_(sum_of_doubles_indices_[0, 1])',
                          'exists_(eq_sum_of_doubles_indices_[0, 1])'}
    ),
    "is_sum_of_odds": GroundTruthEntity(
        canonical_name='is_sum_of_odds',
        entity_type=EntityType.CONCEPT,
        description='Can be written as sum of two odds',
        computational_implementation=lambda a: a % 2 == 0,
        discovered_names={'exists_(sum_of_doubles_incr_indices_[0, 1])',
                          'exists_(eq_sum_of_doubles_incr_indices_[0, 1])'}
    ),
    "is_sum_of_even_odd": GroundTruthEntity(
        canonical_name='is_sum_of_even_odd',
        entity_type=EntityType.CONCEPT,
        description='Can be written as sum of an even and an odd',
        computational_implementation=lambda a: a % 2 == 0, 
        discovered_names={'exists_(sum_of_even_odd_indices_[0, 1])'}
    ),
    # number calculations
    "gt_two_even": GroundTruthEntity(
        canonical_name="gt_two_even",
        entity_type=EntityType.CONCEPT,
        description='is even number greater than two',
        computational_implementation=lambda a: a > 2 and a % 2 == 0,
        discovered_names={"compose_(gt_two_with_is_even_shared_vars={0: 0})",
                          "compose_(is_even_with_gt_two_shared_vars={0: 0})"}
    ),
    "is_0_mod_3": GroundTruthEntity(
        canonical_name="is_0_mod_3",
        entity_type=EntityType.CONCEPT,
        description="0 modulo 3 predicate",
        computational_implementation=lambda a: a % 3 == 0,
        discovered_names={"specialized_(divides_at_0_to_three)"}
    ),
}