from typing import Dict
from frame.environments.ground_truth_types import GroundTruthEntity, EntityType
from frame.knowledge_base.entities import FiniteFieldElement, DEFAULT_FINITE_FIELD
from frame.tools.z3_template import Z3Template
import galois


FF_CALCULATIONS: Dict[str, GroundTruthEntity] = {
    # TODO: Add discovered_names for these concepts
    "ff_add_zero": GroundTruthEntity(
        canonical_name="ff_add_zero",
        entity_type=EntityType.CONCEPT,
        description="Addition of finite field element with zero",
        computational_implementation=lambda a: a + FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        z3_translation=lambda a: Z3Template(f"", a), 
        discovered_names={"specialized_(ff_add_at_0_to_ff_zero)", "specialized_(ff_add_at_1_to_ff_zero)" }
    ),
    "ff_add_one": GroundTruthEntity(
        canonical_name="ff_add_one",
        entity_type=EntityType.CONCEPT,
        description="Addition of finite field element with one",
        computational_implementation=lambda a: a + FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)),
        z3_translation=lambda a: Z3Template(f"", a), 
        discovered_names={"specialized_(ff_add_at_0_to_ff_one)", "specialized_(ff_add_at_1_to_ff_one)" }
    ),
    "ff_add_alpha": GroundTruthEntity(
        canonical_name="ff_add_alpha",
        entity_type=EntityType.CONCEPT,
        description="Addition of finite field element with alpha",
        computational_implementation=lambda a: a + FiniteFieldElement(DEFAULT_FINITE_FIELD.field(3)),
        z3_translation=lambda a: Z3Template(f"", a), 
        discovered_names={"specialized_(ff_add_at_0_to_ff_alpha)", "specialized_(ff_add_at_1_to_ff_alpha)" }
    ),
    "ff_add_alpha_squared": GroundTruthEntity(
        canonical_name="ff_add_alpha_squared",
        entity_type=EntityType.CONCEPT,
        description="Addition of finite field element with alpha squared",
        computational_implementation=lambda a: a + FiniteFieldElement(DEFAULT_FINITE_FIELD.field(9)),
        z3_translation=lambda a: Z3Template(f"", a), 
        discovered_names={"specialized_(ff_add_at_0_to_ff_alpha_squared)", "specialized_(ff_add_at_1_to_ff_alpha_squared)" }
    ),
    "ff_power": GroundTruthEntity(
        canonical_name="ff_power",
        entity_type=EntityType.CONCEPT,
        description="Exponentiation of finite field elements",
        computational_implementation=lambda a, n: a ** n,
        discovered_names={"iterate_(ff_multiply_with_ff_one)"},
    ),
    "ff_subtract": GroundTruthEntity(
        canonical_name="ff_subtract",
        entity_type=EntityType.CONCEPT,
        description="Subtraction of finite field elements",
        discovered_names={"compose_(ff_additive_inverse_with_ff_add_output_to_input_map={0: 1})"},
        computational_implementation=lambda a, b: a - b,
    ),
    "ff_division": GroundTruthEntity(
        canonical_name="ff_division",
        entity_type=EntityType.CONCEPT,
        description="Division of finite field elements",
        discovered_names={"compose_(ff_multiplicative_inverse_with_ff_multiply_output_to_input_map={0: 1})"},
        computational_implementation=lambda a, b: a / b,
    ),
    "ff_square": GroundTruthEntity(
        canonical_name="ff_square",
        entity_type=EntityType.CONCEPT,
        description="Square of a finite field element",
        computational_implementation=lambda a: a * a,
        discovered_names={"matched_(ff_multiply_indices_[0, 1])", "specialized_(ff_power_at_1_to_two)"}
    ),
    "ff_frobenius_map": GroundTruthEntity(
        canonical_name="ff_frobenius_map",
        entity_type=EntityType.CONCEPT,
        description="The Frobenius automorphism x -> x^3",
        computational_implementation=lambda a: a ** 3,
        discovered_names={"specialized_(ff_power_at_1_to_three)"}
    ),
    "ff_element_order": GroundTruthEntity(
        canonical_name="ff_element_order",
        entity_type=EntityType.CONCEPT,
        description="The multiplicative order of a finite field element",
        computational_implementation=lambda a: DEFAULT_FINITE_FIELD.multiplicative_order(a.value),
    ),
}

FF_PREDICATE_CALCULATIONS: Dict[str, GroundTruthEntity] = {
    # TODO: Add discovered_names for these concepts
    "ff_is_primitive_element": GroundTruthEntity(
        canonical_name="ff_is_primitive_element",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a generator of the multiplicative group",
        computational_implementation=lambda a: DEFAULT_FINITE_FIELD.multiplicative_order(a.value) == DEFAULT_FINITE_FIELD.order - 1,
    ),
    "ff_is_square": GroundTruthEntity(
        canonical_name="ff_is_square",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a square",
        computational_implementation=lambda a: DEFAULT_FINITE_FIELD.is_square(a.value),
        discovered_names={"exists_(ff_square_indices_[0])"}
    ),
    "ff_is_cube": GroundTruthEntity(
        canonical_name="ff_is_cube",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a cube",
        computational_implementation=lambda a: a in {e*e*e for e in DEFAULT_FINITE_FIELD.elements},
        discovered_names={"exists_(ff_frobenius_map_indices_[0])"}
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