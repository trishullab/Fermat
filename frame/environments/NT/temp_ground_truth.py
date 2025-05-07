from typing import Dict, Set, Optional, Callable, Any, Tuple, List
from dataclasses import dataclass
from enum import Enum
import re

from frame.environments.ground_truth_types import GroundTruthEntity, EntityType
from frame.tools.z3_template import Z3Template

def is_prime(n):
    result = len([d for d in range(1, n+1) if n % d == 0]) == 2
    return result

NT_FUNCTIONS: Dict[str, GroundTruthEntity] = {
    # Arithmetic concepts
    "add": GroundTruthEntity(
        canonical_name="add",
        entity_type=EntityType.CONCEPT,
        description="Addition of natural numbers",
        symbolic_representation=lambda a, b: f"Add({a}, {b})",
        computational_implementation=lambda a, b: a + b,
        discovered_names={"iterate_(successor)"},
        z3_translation=lambda a, b: Z3Template(f"""
            params 2;
            bounded params 0;
            ReturnExpr x_0 + x_1;
            ReturnPred None;
        """,
        a, b
        )
    ),
    "add_three_numbers": GroundTruthEntity(
        canonical_name="add_three_numbers",
        entity_type=EntityType.CONCEPT,
        description="Addition of natural numbers",
        symbolic_representation=lambda a, b: f"Add({a}, {b})",
        computational_implementation=lambda a, b: a + b,
        discovered_names={"compose_(add_with_add_output_to_input_map={0: 0})", 
                          "compose_(add_with_add_output_to_input_map={0: 1})", 
                          "compose_(add_with_add_output_to_input_map={1: 0})", 
                          "compose_(add_with_add_output_to_input_map={1: 1})"},
        z3_translation=lambda a, b, c: Z3Template(f"""
            params 3;
            bounded params 0;
            ReturnExpr x_0 + x_1 + x_2;
            ReturnPred None;
        """,
        a, b, c
        )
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
        discovered_names={"iterate_(add_with_zero)"},
        z3_translation=lambda a, b: Z3Template(f"""
            params 2;
            bounded params 0;
            ReturnExpr x_0 * x_1;
            ReturnPred None;
        """,
        a, b
        )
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
        discovered_names={"iterate_(multiply_with_one)"},
        z3_translation=lambda a, n: Z3Template(f"""
            params 2;
            bounded params 0;
            ReturnExpr x_0 ^ x_1; 
            ReturnPred None;
        """,
        a, n
        )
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
    "product_add": GroundTruthEntity( #Note(Sabrina; 5/3): Doesn't have commutative version 
        canonical_name="product_add",
        entity_type=EntityType.CONCEPT,
        description='Take product then add',
        computational_implementation=lambda a, b, c: a*b + c,
        discovered_names={"compose_(multiply_with_add_output_to_input_map={0: 0})", "compose_(multiply_with_add_output_to_input_map={0: 1})"}
    ),
    "sum_two_products": GroundTruthEntity(
        canonical_name="sum_two_products",
        entity_type=EntityType.CONCEPT,
        description='Sum the products of two pairs of numbers',
        computational_implementation=lambda a,b,c,d: a*b + c*d,
        discovered_names={"compose_(multiply_with_product_add_output_to_input_map={0: 2})"}
    ),
    "power_add": GroundTruthEntity(
      canonical_name="power_add",
      entity_type=EntityType.CONCEPT,
      description="Take power and add",
      computational_implementation=lambda a,b,c: a**b + c,
      discovered_names={"compose_(power_with_add_output_to_input_map={0: 0})"}
    ),
    "sum_two_powers": GroundTruthEntity(
      canonical_name="sum_two_powers",
      entity_type=EntityType.CONCEPT,
      description="Sum of two numbers to respective powers",
      computational_implementation=lambda a,b,c,d: a**b + c**d,
      discovered_names={"compose_(power_with_power_add_output_to_input_map={0: 2})"}
    ),
}

NT_PREDICATES:  Dict[str, GroundTruthEntity] = {
    "divides": GroundTruthEntity(
        canonical_name="divides",
        entity_type=EntityType.CONCEPT,
        description="Divisibility relation",
        computational_implementation=lambda a, b: a != 0 and b % a == 0,
        discovered_names={"exists_(multiply_indices_[0])", "exists_(multiply_indices_[1])"} # Note(George; 3/22): Duplication occurs because multiplication commutes.
    ), 
    "is_square": GroundTruthEntity(
        canonical_name="is_square",
        entity_type=EntityType.CONCEPT,
        description="Squareness predicate",
        computational_implementation=lambda a: a**0.5 == int(a**0.5),
        discovered_names={"exists_(square_indices_[0])"}
    ),
    "is_even": GroundTruthEntity( # TODO(George; 3/22): Failure in specialize for some reason, fix this. (when using two obtained via specialize on successor)
        canonical_name="is_even", # NOTE(Sabrina; 4/25): Specialize works,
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
    "ne": GroundTruthEntity(
        canonical_name="ne",
        entity_type=EntityType.CONCEPT,
        description="Not equal predicate",
        computational_implementation=lambda a, b: a != b,
        discovered_names={"not_(eq)"} 
    ),
    "lt": GroundTruthEntity(
        canonical_name="lt",
        entity_type=EntityType.CONCEPT,
        description="Less than predicate",
        computational_implementation=lambda a, b: a < b,
        discovered_names={"compose_(ne_with_leq_shared_vars={0: 0, 1: 1})",
                          "compose_(leq_with_ne_shared_vars={0: 0, 1: 1})",
                          "compose_(leq_with_ne_shared_vars={0: 1, 1: 0})"} 
    ),
    "geq": GroundTruthEntity(
        canonical_name="geq",
        entity_type=EntityType.CONCEPT,
        description="Greater than or equal to predicate",
        computational_implementation=lambda a, b: a < b,
        discovered_names={"not_(lt)"} 
    ),
    "not_divides": GroundTruthEntity( # Note(George; 3/25): This is a ground truth concept, but its name does not differ. I think it is important we indicate that the model finds this.
        canonical_name="not_divides", 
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
    "divides_and_multiple_gt_zero": GroundTruthEntity(
        canonical_name='divides_and_multiple_gt_zero',
        entity_type=EntityType.CONCEPT,
        description='n | m and m != 0',
        computational_implementation=lambda a, b: a!=0 and b!=0 and b%a==0,
        discovered_names={"compose_(divides_with_gt_zero_shared_vars={1: 0})"}
    ),
    "divides_both_numbers": GroundTruthEntity(
        canonical_name="divides_both_numbers",
        entity_type=EntityType.CONCEPT,
        description='first arg divides both second and third arg',
        computational_implementation=lambda a, b, c: a != 0 and b%a==0 and c%a==0,
        discovered_names={"compose_(divides_with_divides_shared_vars={0: 0})"}
    ),
    "divides_sum_two_products": GroundTruthEntity(
        canonical_name="divides_sum_two_products",
        entity_type=EntityType.CONCEPT,
        description='Sum the products of two pairs of numbers',
        computational_implementation=lambda a,b,c,d,m: m != 0 and (a*b + c*d) % m == 0,
        discovered_names={"compose_(sum_two_products_with_divides_output_to_input_map={0: 1})"}
    ),
    "divides_each_other": GroundTruthEntity(
        canonical_name="divides_each_other",
        entity_type=EntityType.CONCEPT,
        description='a | b ^ b | a',
        computational_implementation=lambda a, b: a == b,
        discovered_names={"compose_(divides_with_divides_shared_vars={0: 1, 1: 0})"}
    ),
    "is_prime": GroundTruthEntity(
        canonical_name="is_prime",
        entity_type=EntityType.CONCEPT,
        description='Only divisors are itself and one',
        computational_implementation=lambda n: is_prime(n),
        discovered_names={"specialized_(tau_output_eq_two)"}
    ),
    "is_prime_square": GroundTruthEntity(
        canonical_name="is_prime_square",
        entity_type=EntityType.CONCEPT,
        description='Is prime and square',
        computational_implementation=lambda n: False,
        discovered_names={"compose_(is_prime_with_is_square_shared_vars={0: 0})",
                          "compose_(is_square_with_is_prime_shared_vars={0: 0})"}
    ),
    "is_even_prime": GroundTruthEntity(
        canonical_name="is_even_prime",
        entity_type=EntityType.CONCEPT,
        description='Is prime and even',
        computational_implementation=lambda n: n == 2,
        discovered_names={"compose_(is_even_with_is_prime_shared_vars={0: 0})",
                          "compose_(is_prime_with_is_even_shared_vars={0: 0})"}
    ),
    "is_product_add": GroundTruthEntity(
        canonical_name="is_product_add",
        entity_type=EntityType.CONCEPT,
        description='a*q + r == b',
        computational_implementation=lambda a, q, r, b: a*q + r ==b,
        discovered_names={"compose_(product_add_with_eq_output_to_input_map={0: 0})",
                          "compose_(product_add_with_eq_output_to_input_map={0: 1})"}
    ),
    "division_algo_condition": GroundTruthEntity(
        canonical_name="division_algo_condition",
        entity_type=EntityType.CONCEPT,
        description='aq +r = b and r < a',
        computational_implementation=lambda a, q,r, b: a*q + r == b and r <a,
        discovered_names={"compose_(is_product_add_with_lt_shared_vars={0: 1, 2: 0})"}
    ),
    "sum_two_powers_eq": GroundTruthEntity(
      canonical_name="sum_two_powers_eq",
      entity_type=EntityType.CONCEPT,
      description="Sum of the two powers is equal to final arg",
      computational_implementation=lambda a,b,c,d,n: a**b + c**d == n,
      discovered_names={"compose_(sum_two_powers_with_eq_output_to_input_map={0: 0})"}
    ),
    "sum_two_powers_eq_power": GroundTruthEntity(
      canonical_name="sum_two_powers_eq_power",
      entity_type=EntityType.CONCEPT,
      description="sum of two powers is equal to power",
      computational_implementation=lambda a,b,c,d,m,n: a**b == c**d + m**n,
      discovered_names={"compose_(power_with_sum_two_powers_eq_output_to_input_map={0: 4})"}
    ),
    "sum_two_powers_eq_power_match_exp": GroundTruthEntity(
      canonical_name="sum_two_powers_eq_power_match_exp",
      entity_type=EntityType.CONCEPT,
      description="sum of two powers is equal to power, all exponents held equal",
      computational_implementation=lambda a,n,b,c: a**n == b**n + c**n,
      discovered_names={"matched_(sum_two_powers_eq_power_indices_[1, 3, 5])"}
    ),
    "fermats_last_thm_pred": GroundTruthEntity(
      canonical_name="fermats_last_thm_pred",
      entity_type=EntityType.CONCEPT,
      description="c^n = a^n + b^n for n > 2",
      computational_implementation=lambda a,n,b,c: a**n == b**n + c**n and n>2,
      discovered_names={"compose_(gt_two_with_sum_two_powers_eq_power_match_exp_shared_vars={0: 1})"}
    ),
    "gt_is_prime": GroundTruthEntity(
        canonical_name="gt_is_prime",
        entity_type=EntityType.CONCEPT,
        description='a > b and a is prime',
        computational_implementation=lambda a, b: a > b and is_prime(a),
        discovered_names={"compose_(gt_with_is_prime_shared_vars={0: 0})"}
    ),
    "exists_gt_is_prime": GroundTruthEntity(
        canonical_name="exists_gt_is_prime",
        entity_type=EntityType.CONCEPT,
        description='there exists a s.t. a > b and a is prime',
        computational_implementation=True,
        discovered_names={"exists_(gt_is_prime_indices_[0])"}
    ),     
    "is_prime_minus_two": GroundTruthEntity(
        canonical_name="is_prime_minus_two",
        entity_type=EntityType.CONCEPT,
        description='Result of adding two is prime',
        computational_implementation=lambda n: is_prime(n+2),
        discovered_names={"compose_(add_two_with_is_prime_output_to_input_map={0: 0})"}
    ),
    "is_twin_prime": GroundTruthEntity(
        canonical_name="is_twin_prime",
        entity_type=EntityType.CONCEPT,
        description='n and n+2 is prime',
        computational_implementation=lambda n: is_prime(n) and is_prime(n+2),
        discovered_names={"compose_(is_prime_minus_two_with_is_prime_shared_vars={0: 0})",
                          "compose_(is_prime_with_is_prime_minus_two_shared_vars={0: 0})"}
    ),    
    "gt_is_twin_prime": GroundTruthEntity(
        canonical_name="gt_is_twin_prime",
        entity_type=EntityType.CONCEPT,
        description='n and n+2 is prime composed with gt',
        computational_implementation=lambda m, n: m > n and is_prime(n) and is_prime(n+2),
        discovered_names={"compose_(gt_with_is_twin_prime_shared_vars={0: 0})"}
    ),    
    "exists_gt_is_twin_prime": GroundTruthEntity(
        canonical_name="exists_gt_is_twin_prime",
        entity_type=EntityType.CONCEPT,
        description='n and n+2 is prime composed with gt',
        computational_implementation=True,
        discovered_names={"exists_(gt_is_twin_prime_indices_[0])"}
    ), 
    "lt_double": GroundTruthEntity(
        canonical_name="lt_double",
        entity_type=EntityType.CONCEPT,
        description='Less than double of second input',
        computational_implementation=lambda a, b: a < 2*b,
        discovered_names={"compose_(double_with_lt_output_to_input_map={0: 1})"}
    ),
    "gt_and_lt_double": GroundTruthEntity(
        canonical_name="gt_and_lt_double",
        entity_type=EntityType.CONCEPT,
        description='a < b < 2*a',
        computational_implementation=lambda a, b: a < b and b < 2*a,
        discovered_names={"compose_(gt_with_lt_double_shared_vars={0: 0, 1: 1})"}
    ),
    "is_prime_gt_and_lt_double": GroundTruthEntity(
        canonical_name="is_prime_gt_and_lt_double",
        entity_type=EntityType.CONCEPT,
        description='a < b < 2*a and b is prime',
        computational_implementation=lambda a, b: is_prime(a) and b < a and b < 2*a, #Note(Sabrina; 5/5): compose switches order
        discovered_names={"compose_(is_prime_with_gt_and_lt_double_shared_vars={0: 1})"}
    ),
    "bertrand_postulate_q": GroundTruthEntity(
        canonical_name="bertrand_postulate_q",
        entity_type=EntityType.CONCEPT,
        description='exists b s.t. a < b < 2*a and b is prime',
        computational_implementation=lambda a: a > 1,
        discovered_names={"exists_(is_prime_gt_and_lt_double_indices_[0])"}
    ),
    "eq_sum": GroundTruthEntity(
        canonical_name="eq_sum",
        entity_type=EntityType.CONCEPT,
        description='a + b == c',
        computational_implementation=lambda a,b,c: a+b==c,
        discovered_names={"compose_(add_with_eq_output_to_input_map={0: 0})",
                         "compose_(add_with_eq_output_to_input_map={0: 1})" }
    ),
    "eq_sum_three_numbers": GroundTruthEntity(
        canonical_name="eq_sum_three_numbers",
        entity_type=EntityType.CONCEPT,
        description='a + b + c == d',
        computational_implementation=lambda a,b,c,d: a+b+c==d,
        discovered_names={"compose_(add_three_numbers_with_eq_output_to_input_map={0: 0})",
                         "compose_(add_three_numbers_with_eq_output_to_input_map={0: 1})"}
    ),
    "eq_sum_prime_summand1": GroundTruthEntity(
        canonical_name="eq_sum_prime_summand1",
        entity_type=EntityType.CONCEPT,
        description='a + b == c and a is prime',
        computational_implementation=lambda a, b,c: is_prime(a) and a+b==c,
        discovered_names={"compose_(is_prime_with_eq_sum_shared_vars={0: 0})",
                          "compose_(is_prime_with_eq_sum_shared_vars={0: 1})"}
    ),
    "eq_sum_three_numbers_prime_summand1": GroundTruthEntity(
        canonical_name="eq_sum_three_numbers_prime_summand1",
        entity_type=EntityType.CONCEPT,
        description='a + b + c == d and a is prime',
        computational_implementation=lambda a,b,c,d: is_prime(a) and a+b+c==d,
        discovered_names={"compose_(is_prime_with_eq_sum_three_numbers_shared_vars={0: 0})",
                          "compose_(is_prime_with_eq_sum_three_numbers_shared_vars={0: 1})",
                          "compose_(is_prime_with_eq_sum_three_numbers_shared_vars={0: 2})"}
    ),
    "eq_sum_of_primes": GroundTruthEntity(
        canonical_name="eq_sum_of_primes",
        entity_type=EntityType.CONCEPT,
        description='a + b == c and a and b are prime',
        computational_implementation=lambda a,b,c: is_prime(a) and is_prime(b) and a+b==c,
        discovered_names={"compose_(is_prime_with_eq_sum_prime_summand1_shared_vars={0: 1})"}
    ),
    "goldbach_strong_q": GroundTruthEntity(
        canonical_name="goldbach_strong_q",
        entity_type=EntityType.CONCEPT,
        description='for a given number there exists two primes that sum to it',
        computational_implementation=lambda a: a % 2 == 0, #Note(Sabrina; 5/5) 
        discovered_names={"exists_(eq_sum_of_primes_indices_[0, 1])"}
    ),
    "eq_sum_three_numbers_prime_summand1_prime_summand2": GroundTruthEntity(
        canonical_name="eq_sum_three_numbers_prime_summand1_prime_summand2",
        entity_type=EntityType.CONCEPT,
        description='a + b + c == d and a is prime and b is prime',
        computational_implementation=lambda a,b,c,d: is_prime(a) and is_prime(b) and a+b+c==d,
        discovered_names={"compose_(is_prime_with_eq_sum_three_numbers_prime_summand1_shared_vars={0: 1})", 
                          "compose_(is_prime_with_eq_sum_three_numbers_prime_summand1_shared_vars={0: 2})"}
    ),
    "eq_sum_three_primes": GroundTruthEntity(
        canonical_name="eq_sum_three_primes",
        entity_type=EntityType.CONCEPT,
        description='a + b + c == d and a, b, c are prime',
        computational_implementation=lambda a,b,c,d: is_prime(a) and is_prime(b) and is_prime(c) and a+b+c==d,
        discovered_names={"compose_(is_prime_with_eq_sum_three_numbers_prime_summand1_prime_summand2_shared_vars={0: 2})"}
    ),
    "goldbach_weak_q": GroundTruthEntity(
        canonical_name="goldbach_weak_q",
        entity_type=EntityType.CONCEPT,
        description='for all numbers bigger than 5 there exists three primes that sum to it',
        computational_implementation=None, #Note(Sabrina; 5/5) 
        discovered_names={"exists_(eq_sum_three_primes_indices_[0, 1, 2])"}
    ),
    "lt_add_one_square": GroundTruthEntity(
        canonical_name="lt_add_one_square",
        entity_type=EntityType.CONCEPT,
        description='less than add one and square of arg',
        computational_implementation=lambda a, b: b < (a+1)**2,
        discovered_names={"compose_(add_one_square_with_lt_output_to_input_map={0: 1})"}
    ),
    "gt_square": GroundTruthEntity(
        canonical_name="gt_square",
        entity_type=EntityType.CONCEPT,
        description='greater than square of arg',
        computational_implementation=lambda a, b: b > a**2,
        discovered_names={"compose_(square_with_gt_output_to_input_map={0: 1})"}
    ),
    "gt_square_lt_add_one_square": GroundTruthEntity(
        canonical_name="gt_square_lt_add_one_square",
        entity_type=EntityType.CONCEPT,
        description='greater than square of arg and less than square of arg + 1',
        computational_implementation=lambda a, b: b > a**2 and b < (a+1)**2,
        discovered_names={"compose_(gt_square_with_lt_add_one_square_shared_vars={0: 0, 1: 1})"}
    ),        
    "is_prime_gt_square_lt_add_one_square": GroundTruthEntity(
        canonical_name="is_prime_gt_square_lt_add_one_square",
        entity_type=EntityType.CONCEPT,
        description='is prime, greater than square of arg and less than square of arg + 1',
        computational_implementation=lambda b,a: b > a**2 and b < (a+1)**2 and is_prime(b),
        discovered_names={"compose_(is_prime_with_gt_square_lt_add_one_square_shared_vars={0: 1})"}
    ),
    "legendre_conjecture_q": GroundTruthEntity(
        canonical_name="legendre_conjecture_q",
        entity_type=EntityType.CONCEPT,
        description='exists p is prime, greater than square of arg and less than square of arg + 1',
        computational_implementation=True,
        discovered_names={"exists_(is_prime_gt_square_lt_add_one_square_indices_[0])"}
    ),
}

NT_NUMBERS: Dict[str, GroundTruthEntity] = {
    "eq_zero": GroundTruthEntity(
        canonical_name='eq_zero',
        entity_type=EntityType.CONCEPT,
        description='Is equal to 0',
        computational_implementation=lambda a: a == 0,
        discovered_names={"specialized_(leq_at_1_to_zero)", "specialized_(eq_at_0_to_zero)",
                          "specialized_(eq_at_1_to_zero)"}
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
    ), 

    "mod_arg1_le_arg2": GroundTruthEntity(
        canonical_name="mod_arg1_le_arg2",
        entity_type=EntityType.CONCEPT,
        symbolic_representation="exists_(product_add_indices_[0])",
        description="mod with arg1 less than or equal to arg2",
        computational_implementation=lambda m, x, y: (x % m == y % m) and x <= y,
        discovered_names={"exists_(product_add_indices_[0])", "exists_(product_add_indices_[1])"}
    )
# compose_(power_with_mod_arg1_le_arg2_output_to_input_map={0: 2})
    # a p m x -> mod_arg1_le_arg2 m x (a^p)
# matched_(compose_(power_with_mod_arg1_le_arg2_output_to_input_map={0: 2})_indices_[0, 3]) 
    # a p m -> a^p = a mod m 
# matched_(matched_(compose_(power_with_mod_arg1_le_arg2_output_to_input_map={0: 2})_indices_[0, 3])_indices_[1, 2])
    # a p  -> a^p = a mod p

    # for all p, p prime => a^p = a mod p
}

# forall_(is_prime_with_matched_(matched_(compose_(power_with_mod_arg1_le_arg2_output_to_input_map={0: 2})_indices_[0, 3])_indices_[1, 2])_indices_to_map_{0: 1}_indices_to_quantify_[0, 1]) (ID: conjecture_12)

# -----
# Fermat's little theorem
# apply exists product_add indices_to_quantify=[0]
# apply compose power mod_arg1_le_arg2 output_to_input_map={0:2}
# apply match compose_(power_with_mod_arg1_le_arg2_output_to_input_map={0: 2}) indices_to_match=[0,3]
# apply match matched_(compose_(power_with_mod_arg1_le_arg2_output_to_input_map={0: 2})_indices_[0, 3]) indices_to_match=[1,2]
# ------ 
