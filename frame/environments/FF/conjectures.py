from typing import Dict
from frame.environments.ground_truth_types import GroundTruthEntity, EntityType

FF_CONJECTURES: Dict[str, GroundTruthEntity] = {
    "ff_multiply_zero_eq_zero": GroundTruthEntity(
        canonical_name="ff_multiply_zero_eq_zero",
        entity_type=EntityType.CONJECTURE,
        description="Multiplying a finite field element with zero is equal to zero",
        discovered_names={"forall_(ff_multiply_zero_eq_zero_indices_to_quantify_[0])"}
    ),
    "ff_frobenius_identity": GroundTruthEntity(
        canonical_name="ff_frobenius_identity",
        entity_type=EntityType.CONJECTURE,
        description="Frobenius identity for F_27: x^27 = x",
        discovered_names={"forall_(ff_frobenius_identity_predicate_indices_to_quantify_[0])"}
    ),
    "ff_multiply_one_eq_self": GroundTruthEntity(
        canonical_name="ff_multiply_one_eq_self",
        entity_type=EntityType.CONJECTURE,
        description="Multiplying a finite field element with one is equal to the element itself",
        discovered_names={"forall_(ff_multiply_one_eq_self_indices_to_quantify_[0])"}
    ),
    # TODO: Add discovered_names for this conjecture
    "ff_multiplicative_group_cyclic": GroundTruthEntity(
        canonical_name="ff_multiplicative_group_cyclic",
        entity_type=EntityType.CONJECTURE,
        description="The multiplicative group of a finite field is cyclic",
    ),
    "ff_element_order_divides_group_order": GroundTruthEntity(
        canonical_name="ff_element_order_divides_group_order",
        entity_type=EntityType.CONJECTURE,
        description="The order of an element divides the order of the multiplicative group",
    ),
    "ff_characteristic_p": GroundTruthEntity(
        canonical_name="ff_characteristic_p",
        entity_type=EntityType.CONJECTURE,
        description="The characteristic of the field is p, so n*x = 0 for all x",
        discovered_names={"forall_(ff_sum_three_times_eq_zero_indices_to_quantify_[0])"}
    ),
} 