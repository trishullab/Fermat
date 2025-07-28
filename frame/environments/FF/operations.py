from typing import Dict
from frame.environments.ground_truth_types import GroundTruthEntity, EntityType
from frame.knowledge_base.entities import FiniteFieldElement, DEFAULT_FINITE_FIELD
from frame.tools.z3_template import Z3Template

FF_FUNCTIONS: Dict[str, GroundTruthEntity] = {
    "ff_add": GroundTruthEntity(
        canonical_name="ff_add",
        entity_type=EntityType.CONCEPT,
        description="Addition of finite field elements",
        computational_implementation=lambda a, b: a + b,
        z3_translation=lambda a, b: Z3Template(f"", a, b)
    ),
    "ff_multiply": GroundTruthEntity(
        canonical_name="ff_multiply",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of finite field elements",
        computational_implementation=lambda a, b: a * b,
        z3_translation=lambda a, b: Z3Template(f"", a, b)
    ),
    "ff_additive_inverse": GroundTruthEntity(
        canonical_name="ff_additive_inverse",
        entity_type=EntityType.CONCEPT,
        description="Additive inverse of a finite field element",
        computational_implementation=lambda a: -a,
        z3_translation=lambda a: Z3Template(f"", a)
    ),
    "ff_multiplicative_inverse": GroundTruthEntity(
        canonical_name="ff_multiplicative_inverse",
        entity_type=EntityType.CONCEPT,
        description="Multiplicative inverse of a finite field element",
        computational_implementation=lambda a: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)) / a,
        z3_translation=lambda a: Z3Template(f"", a)
    ),
}

FF_PREDICATES: Dict[str, GroundTruthEntity] = {
    "ff_eq": GroundTruthEntity(
        canonical_name="ff_eq",
        entity_type=EntityType.CONCEPT,
        description="Equality of finite field elements",
        computational_implementation=lambda a, b: a == b,
        z3_translation=lambda a, b: Z3Template(f"", a, b)
    ),
}

FF_CONSTANTS: Dict[str, GroundTruthEntity] = {
    "ff_zero": GroundTruthEntity(
        canonical_name="ff_zero",
        entity_type=EntityType.CONCEPT,
        description="The zero element in the finite field",
        computational_implementation=lambda: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        z3_translation=lambda: Z3Template(f"")
    ),
    "ff_one": GroundTruthEntity(
        canonical_name="ff_one",
        entity_type=EntityType.CONCEPT,
        description="The one element in the finite field",
        computational_implementation=lambda: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)),
        z3_translation=lambda: Z3Template(f"")
    ),
    "ff_alpha": GroundTruthEntity(
        canonical_name="ff_alpha",
        entity_type=EntityType.CONCEPT,
        description="The alpha element in the finite field",
        computational_implementation=lambda: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(3)),
        z3_translation=lambda: Z3Template(f"")
    ),
    "ff_alpha_squared": GroundTruthEntity(
        canonical_name="ff_alpha_squared",
        entity_type=EntityType.CONCEPT,
        description="The alpha squared element in the finite field",
        computational_implementation=lambda: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(9)),
        z3_translation=lambda: Z3Template(f"")
    ),
} 