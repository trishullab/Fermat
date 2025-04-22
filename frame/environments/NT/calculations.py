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
}

NT_PREDICATE_CALCULATIONS = {
    "geq_one": GroundTruthEntity(
        canonical_name="geq_one",
        entity_type=EntityType.CONCEPT,
        description="Greater than or equal to one predicate",
        computational_implementation=lambda a: a >= 1,
        discovered_names={"specialized_(leq_than_at_0_to_one)"}
    ),
    "geq_zero": GroundTruthEntity(
        canonical_name="geq_zero",
        entity_type=EntityType.CONCEPT,
        description="Greater than or equal to zero predicate",
        computational_implementation=lambda a: a >= 0,
        discovered_names={"specialized_(leq_than_at_0_to_zero)"}
    ),
    "geq_two": GroundTruthEntity(
        canonical_name="geq_two",
        entity_type=EntityType.CONCEPT,
        description="Greater than or equal to two predicate",
        computational_implementation=lambda a: a >= 2,
        discovered_names={"specialized_(leq_than_at_0_to_two)"}
    ),
    "gt_zero": GroundTruthEntity(
        canonical_name="gt_zero",
        entity_type=EntityType.CONCEPT,
        description="Greater than one predicate",
        computational_implementation=lambda a: a > 0,
        discovered_names={"specialized_(gt_than_at_1_to_zero)"}
    ),
    "gt_one": GroundTruthEntity(
        canonical_name="gt_one",
        entity_type=EntityType.CONCEPT,
        description="Greater than one predicate",
        computational_implementation=lambda a: a > 1,
        discovered_names={"specialized_(gt_than_at_1_to_one)"}
    ),
    "is_0_mod_3": GroundTruthEntity(
        canonical_name="is_0_mod_3",
        entity_type=EntityType.CONCEPT,
        description="0 modulo 3 predicate",
        computational_implementation=lambda a: a % 3 == 0,
        discovered_names={"specialized_(divides_at_0_to_three)"}
    ),
    "is_divisor_of_0": GroundTruthEntity(
        canonical_name="is_divisor_of_0",
        entity_type=EntityType.CONCEPT,
        description="n | 0",
        computational_implementation=lambda a: 0 % a == 0,
        discovered_names={"specialized_(divides_at_1_to_zero)"}
    )
}