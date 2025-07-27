from typing import Dict
from frame.environments.ground_truth_types import GroundTruthEntity, EntityType

FF_CONJECTURES: Dict[str, GroundTruthEntity] = {
    # TODO: Add discovered_names for these concepts
    "ff_add_commutative": GroundTruthEntity(
        canonical_name="ff_add_commutative",
        entity_type=EntityType.CONJECTURE,
        description="Addition is commutative in a finite field: a + b = b + a",
    ),
    "ff_multiply_commutative": GroundTruthEntity(
        canonical_name="ff_multiply_commutative",
        entity_type=EntityType.CONJECTURE,
        description="Multiplication is commutative in a finite field: a * b = b * a",
    ),
    "ff_frobenius_identity": GroundTruthEntity(
        canonical_name="ff_frobenius_identity",
        entity_type=EntityType.CONJECTURE,
        description="Frobenius identity for F_27: x^27 = x",
    ),
    "ff_multiplicative_group_cyclic": GroundTruthEntity(
        canonical_name="ff_multiplicative_group_cyclic",
        entity_type=EntityType.CONJECTURE,
        description="The multiplicative group of a finite field is cyclic",
    ),
    "ff_additive_group_cyclic": GroundTruthEntity(
        canonical_name="ff_additive_group_cyclic",
        entity_type=EntityType.CONJECTURE,
        description="The additive group of a finite field is cyclic",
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
    ),
    "ff_cap_set_placeholder": GroundTruthEntity(
        canonical_name="ff_cap_set_placeholder",
        entity_type=EntityType.CONJECTURE,
        description="Placeholder for the cap set problem/conjecture",
    ),
     "ff_symmetries": GroundTruthEntity(
        canonical_name="ff_symmetries",
        entity_type=EntityType.CONJECTURE,
        description="Symmetries of the form c1 * x = c2 * x",
    ),
} 