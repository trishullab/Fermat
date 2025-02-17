"""
This package contains production rules for generating new mathematical concepts.

Each production rule takes existing concepts and produces new ones through
various transformations like:
- Map/iteration (e.g., successor -> addition)
- Composition (e.g., add3 ∘ add2 -> add5)
- Negation (e.g., is_even -> is_odd)
- Existential quantification (e.g., divides_and_even -> has_even_divisor)
- Argument matching (e.g., multiply(a,b) -> square(n))
- Specialization (e.g., proper_divisors_count(n,k) -> has_one_proper_divisor(n))
"""

from .compose import ComposeRule, test_compose
from .exists import ExistsRule, test_exists
from .map_iterate import MapIterateRule, test_map_iteration
from .match import MatchRule, test_match
from .negate import NegateRule, test_negate
from .specialize import SpecializeRule, test_specialize

__all__ = [
    'ComposeRule',
    'ExistsRule',
    'MapIterateRule',
    'MatchRule',
    'NegateRule',
    'SpecializeRule',
    'test_compose',
    'test_exists',
    'test_map_iteration',
    'test_match',
    'test_negate',
    'test_specialize'
] 