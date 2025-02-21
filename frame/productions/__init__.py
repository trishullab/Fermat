"""
This package contains production rules for generating new mathematical entities.

It is organized into two main categories:
1. Concept production rules (productions.concepts)
   - Rules that generate new concepts from existing ones
   - Examples: map/iterate, compose, negate, exists, match

2. Conjecture production rules (productions.conjectures)
   - Rules that generate new conjectures from existing concepts/conjectures
   - Examples: equivalence, implication, generalize, compose, strengthen/weaken, analogy
"""

from frame.productions.concepts import (
    ComposeRule,
    ExistsRule,
    MapIterateRule,
    MatchRule,
    NegateRule,
    test_compose,
    test_exists,
    test_map_iteration,
    test_match,
    test_negate
)

from frame.productions.conjectures import (
    EquivalenceRule,
    ImplicationRule,
    test_equivalence,
    test_implication
)

__all__ = [
    # Concept rules
    'ComposeRule',
    'ExistsRule',
    'MapIterateRule',
    'MatchRule',
    'NegateRule',
    'test_compose',
    'test_exists',
    'test_map_iteration',
    'test_match',
    'test_negate',
    
    # Conjecture rules
    'EquivalenceRule',
    'ImplicationRule',
    'test_equivalence',
    'test_implication'
] 