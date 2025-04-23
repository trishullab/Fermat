from typing import Dict, Set, Optional, Callable, Any, Tuple, List
from dataclasses import dataclass
from enum import Enum
import re

from frame.environments.ground_truth_types import GroundTruthEntity, EntityType


NT_FUNCTIONS: Dict[str, GroundTruthEntity] = {
    # Arithmetic concepts
    "add": GroundTruthEntity(
        canonical_name="add",
        entity_type=EntityType.CONCEPT,
        description="Addition of natural numbers",
        computational_implementation=lambda a, b: a + b,
        discovered_names={"iterate_(successor)"}
    ),
    "double": GroundTruthEntity(
        canonical_name="double",
        entity_type=EntityType.CONCEPT,
        description="Double of a natural number",
        computational_implementation=lambda a: a + a,
        discovered_names={"matched_(add_indices_[0, 1])", "specialized_(multiply_at_0_to_two)", "specialized_(multiply_at_1_to_two)"}
    ),
    "multiply": GroundTruthEntity(
        canonical_name="multiply",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of natural numbers",
        computational_implementation=lambda a, b: a * b,
        discovered_names={"iterate_(add_with_zero)"}
    ),
    "square": GroundTruthEntity(
        canonical_name="square",
        entity_type=EntityType.CONCEPT,
        description="Square of a natural number",
        computational_implementation=lambda a: a * a,
        discovered_names={"matched_(multiply_indices_[0, 1])", "specialized_(power_at_1_to_two)"}
    ),
    "power": GroundTruthEntity(
        canonical_name="power",
        entity_type=EntityType.CONCEPT,
        description="Exponentiation of natural numbers",
        computational_implementation=lambda a, n: a ** n,
        discovered_names={"iterate_(multiply_with_one)"}
    ),
    "cube": GroundTruthEntity(
        canonical_name="cube",
        entity_type=EntityType.CONCEPT,
        description="Cube of a natural number",
        computational_implementation=lambda a: a * a * a,
        discovered_names={"specialized_(power_at_1_to_three)"}
    ),
    "triple": GroundTruthEntity(
        canonical_name="triple",
        entity_type=EntityType.CONCEPT,
        description="Triple of a natural number",
        computational_implementation=lambda a: a * 3,
        discovered_names={"specialized_(multiply_at_0_to_three)", "specialized_(multiply_at_1_to_three)"}
    ),
    "ternary_power": GroundTruthEntity(
        canonical_name="ternary_power",
        entity_type=EntityType.CONCEPT,
        description="Ternary power of a natural number",
        computational_implementation=lambda a: 3 ** a,
        discovered_names={"specialized_(power_at_0_to_three)"}
    ),
    "tau": GroundTruthEntity( # TODO(George; 3/23): In general this should probably not have a computational implementation because we cannot just use the examples known in the universe to compute it.
        canonical_name="tau",
        entity_type=EntityType.CONCEPT,
        description="Number of divisors function",
        computational_implementation=lambda n: len([d for d in range(1, n+1) if n % d == 0]),
        discovered_names={"size_of_(divides_indices_[0])"}
    ),
    "tau_of_tau": GroundTruthEntity( # Note(George; 3/23): HR discovered concept
        canonical_name="tau_of_tau",
        entity_type=EntityType.CONCEPT,
        description="Tau of tau",
        computational_implementation=lambda n: len([d for d in range(1, len([k for k in range(1, n+1) if n % k == 0]) + 1) if len([k for k in range(1, n+1) if n % k== 0]) % d == 0]),
        discovered_names={"compose_(tau_with_tau_output_to_input_map={0: 0})"}
    ),
    "add_with_doubled_summand1": GroundTruthEntity(
        canonical_name='add_with_doubled_summand1',
        entity_type=EntityType.CONCEPT,
        description='Add with first summand doubled',
        computational_implementation=lambda a, b: a*2 + b,
        discovered_names={'compose_(double_with_add_output_to_input_map={0: 0})'}
    ),
    "add_with_doubled_summand2": GroundTruthEntity(
        canonical_name='add_with_doubled_summand2',
        entity_type=EntityType.CONCEPT,
        description='Add with second summand doubled',
        computational_implementation=lambda a, b: a*2 + b,
        discovered_names={'compose_(double_with_add_output_to_input_map={0: 1})'}
    ),
    "sum_of_doubles": GroundTruthEntity(
        canonical_name='sum_of_doubles',
        entity_type=EntityType.CONCEPT,
        description='Add with both summands doubled',
        computational_implementation=lambda a, b: a*2 + b*2,
        discovered_names={'compose_(double_with_add_with_doubled_summand1_output_to_input_map={0: 1})',
                          'compose_(double_with_add_with_doubled_summand2_output_to_input_map={0: 0})'}
    ),
    "add_with_doubled_incr_summand1": GroundTruthEntity(
        canonical_name='add_with_doubled_incr_summand1',
        entity_type=EntityType.CONCEPT,
        description='Add with first summand doubled + 1',
        computational_implementation=lambda a, b: a*2 + 1 + b,
        discovered_names={'compose_(double_add_one_with_add_output_to_input_map={0: 0})'}
    ),
    "add_with_doubled_incr_summand2": GroundTruthEntity(
        canonical_name='add_with_doubled_incr_summand2',
        entity_type=EntityType.CONCEPT,
        description='Add with second summand doubled + 1',
        computational_implementation=lambda a, b: a + 2*b + 1,
        discovered_names={'compose_(double_add_one_with_add_output_to_input_map={0: 1})'}
    ),
    "sum_of_doubles_incr": GroundTruthEntity(
        canonical_name='sum_of_doubles_incr',
        entity_type=EntityType.CONCEPT,
        description='Add with both summands doubled + 1',
        computational_implementation=lambda a, b: a*2 + b*2 + 2,
        discovered_names={'compose_(double_add_one_with_add_with_doubled_incr_summand1_output_to_input_map={0: 1})',
                          'compose_(double_add_one_with_add_with_doubled_incr_summand2_output_to_input_map={0: 0})'}
    ),
    "sum_of_even_odd": GroundTruthEntity(
        canonical_name='sum_of_even_odd',
        entity_type=EntityType.CONCEPT,
        description='Add with first summand doubled, second summand doubled + 1',
        computational_implementation=lambda a, b: a*2 + 1 + b*2 ,
        discovered_names={'compose_(double_add_one_with_add_with_doubled_incr_summand2_output_to_input_map={0: 1})',
                          'compose_(double_with_add_with_doubled_incr_summand1_output_to_input_map={0: 0})'}
    ),
    "sum_of_odd_even": GroundTruthEntity(
        canonical_name='sum_of_odd_even',
        entity_type=EntityType.CONCEPT,
        description='Add with first summand doubled + 1, second summand doubled',
        computational_implementation=lambda a, b: a*2 + 1 + b*2 ,
        discovered_names={'compose_(double_add_one_with_add_with_doubled_summand2_output_to_input_map={0: 0})',
                          'compose_(double_with_add_with_doubled_incr_summand1_output_to_input_map={0: 1})'}
    ),      
}

NT_PREDICATES:  Dict[str, GroundTruthEntity] = {
    "is_square": GroundTruthEntity(
        canonical_name="is_square",
        entity_type=EntityType.CONCEPT,
        description="Squareness predicate",
        computational_implementation=lambda a: a**0.5 == int(a**0.5),
        discovered_names={"exists_(square_indices_[0])"}
    ),
    "is_even": GroundTruthEntity( # TODO(George; 3/22): Failure in specialize for some reason, fix this. (when using two obtained via specialize on successor)
        canonical_name="is_even",
        entity_type=EntityType.CONCEPT,
        description="Evenness predicate",
        computational_implementation=lambda n: n % 2 == 0,
        discovered_names={"exists_(double_indices_[0])", "specialized_(divides_at_0_to_two)", "not_(is_odd)"}
    ),
    "is_odd": GroundTruthEntity(
        canonical_name="is_odd",
        entity_type=EntityType.CONCEPT,
        description="Oddness predicate",
        computational_implementation=lambda n: n % 2 == 1,
        discovered_names={"not_(is_even)", "exists_(double_add_one_indices_[0])"}
    ),
    "leq": GroundTruthEntity(
        canonical_name="leq",
        entity_type=EntityType.CONCEPT,
        description="Less than or equal to predicate",
        computational_implementation=lambda a, b: a <= b,
        discovered_names={"exists_(add_indices_[0])", "exists_(add_indices_[1])"} # Note(George; 3/22): Duplication occurs because addition commutes.
    ),
    "gt": GroundTruthEntity(
        canonical_name="gt",
        entity_type=EntityType.CONCEPT,
        description="Greater than predicate",
        computational_implementation=lambda a, b: a > b,
        discovered_names={"not_(leq)"} 
    ),
    "divides": GroundTruthEntity(
        canonical_name="divides",
        entity_type=EntityType.CONCEPT,
        description="Divisibility relation",
        computational_implementation=lambda a, b: a != 0 and b % a == 0,
        discovered_names={"exists_(multiply_indices_[0])", "exists_(multiply_indices_[1])"} # Note(George; 3/22): Duplication occurs because multiplication commutes.
    ), 
    "is_not_divisor_of": GroundTruthEntity( # Note(George; 3/25): This is a ground truth concept, but its name does not differ. I think it is important we indicate that the model finds this.
        canonical_name="is_not_divisor_of", # Note(Sabrina; 4/16): Changed canonical name from discovered name
        entity_type=EntityType.CONCEPT,
        description="Not divides predicate",
        computational_implementation=lambda a, b: not b % a == 0 ,
        discovered_names={"not_(divides)"}
    ),
    "is_nonunit_divisor_of": GroundTruthEntity(
        canonical_name="is_nonunit_divisor_of",
        entity_type=EntityType.CONCEPT,
        description="Is nonunit divisor of predicate",
        computational_implementation=lambda a, b: b % a == 0 and a > 1,
        discovered_names={"compose_(divides_with_geq_two_shared_vars={0:0})", "compose_(divides_with_gt_one_shared_vars={0: 0})"}
    ),
    "is_proper_divisor_of": GroundTruthEntity(
        canonical_name="is_proper_divisor_of",
        entity_type=EntityType.CONCEPT,
        description="Is proper divisor of predicate",
        computational_implementation=lambda a, b: b % a == 0 and a > 1 and a != b,
        discovered_names={"compose_(divides_with_gt_shared_vars={0:1,1:0})"}
    ),
    "is_sum_of_evens": GroundTruthEntity(
        canonical_name='is_sum_of_evens',
        entity_type=EntityType.CONCEPT,
        description='Can be written as sum of two evens',
        computational_implementation=lambda a: a % 2 == 0, #Note(Sabrina; 4/22): using thm already
        discovered_names={'exists_(sum_of_doubles_indices_[0, 1])'}
    ),
    "is_sum_of_odds": GroundTruthEntity(
        canonical_name='is_sum_of_odds',
        entity_type=EntityType.CONCEPT,
        description='Can be written as sum of two odds',
        computational_implementation=lambda a: a % 2 == 0,
        discovered_names={'exists_(sum_of_doubles_incr_indices_[0, 1])'}
    ),
    "is_sum_of_even_odd": GroundTruthEntity(
        canonical_name='is_sum_of_odds',
        entity_type=EntityType.CONCEPT,
        description='Can be written as sum of an even and an odd',
        computational_implementation=lambda a: a % 2 == 0, 
        discovered_names={'exists_(sum_of_even_odd_indices_[0, 1])',
                          'exists_(sum_of_odd_even_indices_[0, 1])'}
    ),
    "divides_and_multiple_ne_zero": GroundTruthEntity(
        canonical_name='divides_and_multiple_ne_zero',
        entity_type=EntityType.CONCEPT,
        description='n | m and m != 0',
        computational_implementation=lambda a, b: a!=0 and b!=0 and b%a==0,
        discovered_names={"compose_(divides_with_ne_zero_shared_vars={1: 0})"}
    )


}

NT_NUMBERS: Dict[str, GroundTruthEntity] = {
    "eq_zero": GroundTruthEntity(
        canonical_name='eq_zero',
        entity_type=EntityType.CONCEPT,
        description='Is equal to 0',
        computational_implementation=lambda a: a == 0,
        discovered_names={"specialized_(leq_at_1_to_zero)"}
    ),
    "ne_zero": GroundTruthEntity(
        canonical_name="gt_zero",
        entity_type=EntityType.CONCEPT,
        description="Greater than zero predicate",
        computational_implementation=lambda a: a > 0,
        discovered_names={"specialized_(gt_at_1_to_zero)",
                          "not_(eq_zero)"}
    ),
    "one": GroundTruthEntity(
        canonical_name="one",
        entity_type=EntityType.CONCEPT,
        description="The natural number 1",
        computational_implementation=lambda: 1,
        discovered_names={"specialized_(successor_at_0_to_zero)"}
    ),
    "eq_one": GroundTruthEntity(
        canonical_name='eq_one',
        entity_type=EntityType.CONCEPT,
        description='Is equal to 1',
        computational_implementation=lambda a: a == 1,
        discovered_names={"compose_(leq_one_with_gt_zero_shared_vars={0: 0})",
                          "compose_(gt_zero_with_leq_one_shared_vars={0: 0})"}
    ),
    "two": GroundTruthEntity(
        canonical_name="two",
        entity_type=EntityType.CONCEPT,
        description="The natural number 2",
        computational_implementation=lambda: 2,
        discovered_names={"specialized_(successor_at_0_to_one)"} 
    ),
    "three": GroundTruthEntity(
        canonical_name="three",
        entity_type=EntityType.CONCEPT,
        description="The natural number 3",
        computational_implementation=lambda: 3,
        discovered_names={"specialized_(successor_at_0_to_two)"} 
    ),
    "four": GroundTruthEntity(
        canonical_name="four",
        entity_type=EntityType.CONCEPT,
        description="The natural number 4",
        computational_implementation=lambda: 4,
        discovered_names={"specialized_(successor_at_0_to_three)"} 
    )
}