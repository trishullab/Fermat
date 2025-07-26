from typing import Dict
from frame.environments.ground_truth_types import GroundTruthEntity, EntityType
from frame.knowledge_base.entities import FiniteFieldElement
from frame.tools.z3_template import Z3Template
import galois

DEFAULT_FIELD = galois.GF(27)

def get_order(a: FiniteFieldElement) -> int:
    """Computes the multiplicative order of a finite field element."""
    if a.value == 0:
        return 1  # By convention for this context
    if a.value == 1:
        return 1
    
    # The galois library stores elements as numpy arrays, so we extract the int
    element_val = int(a.value)
    one_val = int(DEFAULT_FIELD(1))
    
    count = 1
    val = element_val
    while val != one_val:
        val = (val * element_val) % DEFAULT_FIELD.order
        count += 1
    return count

FF_CALCULATIONS: Dict[str, GroundTruthEntity] = {
    # TODO: Add discovered_names for these concepts
    "ff_power": GroundTruthEntity(
        canonical_name="ff_power",
        entity_type=EntityType.CONCEPT,
        description="Exponentiation of finite field elements",
        computational_implementation=lambda a, n: a ** n,
    ),
    "ff_subtract": GroundTruthEntity(
        canonical_name="ff_subtract",
        entity_type=EntityType.CONCEPT,
        description="Subtraction of finite field elements",
        computational_implementation=lambda a, b: a - b,
    ),
    "ff_inverse": GroundTruthEntity(
        canonical_name="ff_inverse",
        entity_type=EntityType.CONCEPT,
        description="Multiplicative inverse of a finite field element",
        computational_implementation=lambda a: a.inverse() if int(a.value) != 0 else FiniteFieldElement(0),
    ),
    "ff_frobenius_map": GroundTruthEntity(
        canonical_name="ff_frobenius_map",
        entity_type=EntityType.CONCEPT,
        description="The Frobenius automorphism x -> x^3",
        computational_implementation=lambda a: a ** 3,
    ),
    "ff_element_order": GroundTruthEntity(
        canonical_name="ff_element_order",
        entity_type=EntityType.CONCEPT,
        description="The multiplicative order of a finite field element",
        computational_implementation=get_order,
    ),
}

FF_PREDICATE_CALCULATIONS: Dict[str, GroundTruthEntity] = {
    # TODO: Add discovered_names for these concepts
    "ff_is_primitive_element": GroundTruthEntity(
        canonical_name="ff_is_primitive_element",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a generator of the multiplicative group",
        computational_implementation=lambda a: get_order(a) == (DEFAULT_FIELD.order - 1) if int(a.value) != 0 else False,
    ),
    "ff_is_square": GroundTruthEntity(
        canonical_name="ff_is_square",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a square",
        computational_implementation=lambda a: a.is_square(),
    ),
    "ff_is_cube": GroundTruthEntity(
        canonical_name="ff_is_cube",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a cube",
        computational_implementation=lambda a: a in {e*e*e for e in DEFAULT_FIELD.elements},
    ),
}

FF_CONSTANTS_CALCULATIONS: Dict[str, GroundTruthEntity] = {
    # TODO: Add discovered_names for these concepts
    "ff_num_squares": GroundTruthEntity(
        canonical_name="ff_num_squares",
        entity_type=EntityType.CONCEPT,
        description="The number of distinct squares in the finite field",
        computational_implementation=lambda: len({e*e for e in DEFAULT_FIELD.elements}),
    ),
    "ff_num_cubes": GroundTruthEntity(
        canonical_name="ff_num_cubes",
        entity_type=EntityType.CONCEPT,
        description="The number of distinct cubes in the finite field",
        computational_implementation=lambda: len({e*e*e for e in DEFAULT_FIELD.elements}),
    ),
} 