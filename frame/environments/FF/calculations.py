from typing import Dict
from frame.environments.ground_truth_types import GroundTruthEntity, EntityType
from frame.knowledge_base.entities import FiniteFieldElement, DEFAULT_FINITE_FIELD
from frame.tools.z3_template import Z3Template
import galois


FF_CALCULATIONS: Dict[str, GroundTruthEntity] = {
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
    "ff_multiply_zero": GroundTruthEntity(
        canonical_name="ff_multiply_zero",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of finite field element with zero",
        computational_implementation=lambda a: a * FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        z3_translation=lambda a: Z3Template(f"", a), 
        discovered_names={"specialized_(ff_multiply_at_0_to_ff_zero)", "specialized_(ff_multiply_at_1_to_ff_zero)" }
    ),
    "ff_multiply_one": GroundTruthEntity(
        canonical_name="ff_multiply_one",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of finite field element with one",
        computational_implementation=lambda a: a * FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)),
        z3_translation=lambda a: Z3Template(f"", a), 
        discovered_names={"specialized_(ff_multiply_at_0_to_ff_one)", "specialized_(ff_multiply_at_1_to_ff_one)" }
    ),
    "ff_multiply_one_eq": GroundTruthEntity(
        canonical_name="ff_multiply_one_eq",
        entity_type=EntityType.CONCEPT,
        description="Multiplying a finite field element with one is equal to the element itself",
        computational_implementation=lambda a: a * FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)) == a,
        discovered_names={"compose_(ff_multiply_one_with_ff_eq_output_to_input_map={0: 0})"}
    ),
    "ff_multiply_one_eq_self": GroundTruthEntity(
        canonical_name="ff_multiply_one_eq_self",
        entity_type=EntityType.CONCEPT,
        description="Multiplying a finite field element with one is equal to the element itself",
        computational_implementation=lambda a: a * FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)) == a,
        discovered_names={"matched_(ff_multiply_one_eq_indices_[0, 1])"}
    ),
    "ff_multiply_alpha": GroundTruthEntity(
        canonical_name="ff_multiply_alpha",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of finite field element with alpha",
        computational_implementation=lambda a: a * FiniteFieldElement(DEFAULT_FINITE_FIELD.field(3)),
        z3_translation=lambda a: Z3Template(f"", a), 
        discovered_names={"specialized_(ff_multiply_at_0_to_ff_alpha)", "specialized_(ff_multiply_at_1_to_ff_alpha)" }
    ),
    "ff_multiply_alpha_squared": GroundTruthEntity(
        canonical_name="ff_multiply_alpha_squared",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of finite field element with alpha squared",
        computational_implementation=lambda a: a * FiniteFieldElement(DEFAULT_FINITE_FIELD.field(9)),
        z3_translation=lambda a: Z3Template(f"", a), 
        discovered_names={"specialized_(ff_multiply_at_0_to_ff_alpha_squared)", "specialized_(ff_multiply_at_1_to_ff_alpha_squared)" }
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
    "ff_sum_of_three_elements": GroundTruthEntity(
        canonical_name="ff_sum_of_three_elements",
        entity_type=EntityType.CONCEPT,
        description="Sum of three finite field elements",
        computational_implementation=lambda a, b, c: a + b + c,
        discovered_names={"compose_(ff_add_with_ff_add_output_to_input_map={0: 0})", 
                          "compose_(ff_add_with_ff_add_output_to_input_map={0: 1})", 
                          "compose_(ff_add_with_ff_add_output_to_input_map={1: 0})", 
                          "compose_(ff_add_with_ff_add_output_to_input_map={1: 1})"}
    ),
    "ff_multiply_of_three_elements": GroundTruthEntity(
        canonical_name="ff_multiply_of_three_elements",
        entity_type=EntityType.CONCEPT,
        description="Multiply three finite field elements",
        computational_implementation=lambda a, b, c: a * b * c,
        discovered_names={"compose_(ff_multiply_with_ff_multiply_output_to_input_map={0: 0})", 
                          "compose_(ff_multiply_with_ff_multiply_output_to_input_map={0: 1})", 
                          "compose_(ff_multiply_with_ff_multiply_output_to_input_map={1: 0})", 
                          "compose_(ff_multiply_with_ff_multiply_output_to_input_map={1: 1})"}
    ),
    "ff_multiply_of_three_elements_eq": GroundTruthEntity(
        canonical_name="ff_multiply_of_three_elements_eq",
        entity_type=EntityType.CONCEPT,
        description="Multiply three finite field elements is equal to a",
        computational_implementation=lambda a, b, c, d: a * b * c == d,
        discovered_names={"compose_(ff_multiply_of_three_elements_with_ff_eq_output_to_input_map={0: 0})"}
    ),
    "ff_multiply_of_three_elements_eq_zero": GroundTruthEntity(
        canonical_name="ff_multiply_of_three_elements_eq_zero",
        entity_type=EntityType.CONCEPT,
        description="Multiply three finite field elements is equal to zero",
        computational_implementation=lambda a, b, c: a * b * c == FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        discovered_names={"specialized_(ff_multiply_of_three_elements_eq_at_1_to_ff_zero)"}
    ),
    "ff_sum_three_times": GroundTruthEntity(
        canonical_name="ff_sum_three_times",
        entity_type=EntityType.CONCEPT,
        description="Sum a finite field element three times",
        computational_implementation=lambda a: a + a + a,
        discovered_names={"matched_(ff_sum_of_three_elements_indices_[0, 1, 2])"}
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
        discovered_names={"specialized_(ff_power_at_1_to_three), matched_(ff_multiply_of_three_elements_indices_[0, 1, 2])"}
    ),
    "ff_twenty_seven_power": GroundTruthEntity(
        canonical_name="ff_twenty_seven_power",
        entity_type=EntityType.CONCEPT,
        description="The power of 27",
        computational_implementation=lambda a: a ** 27,
        discovered_names={"specialized_(ff_power_at_1_to_twenty_seven)"}
    ),
    "ff_frobenius_identity_predicate": GroundTruthEntity(
        canonical_name="ff_frobenius_identity_predicate",
        entity_type=EntityType.CONCEPT,
        description="The Frobenius automorphism x -> x^27",
        computational_implementation=lambda a: a ** 27 == a,
        discovered_names={"matched_(ff_eq_power_of_twenty_seven_indices_[0, 1])"}
    ),
}

FF_PREDICATE_CALCULATIONS: Dict[str, GroundTruthEntity] = {
    "ff_eq_zero": GroundTruthEntity(
        canonical_name="ff_eq_zero",
        entity_type=EntityType.CONCEPT,
        description="True if the element is equal to zero",
        computational_implementation=lambda a: a == FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        discovered_names={"specialized_(ff_eq_at_1_to_ff_zero)", "specialized_(ff_eq_at_0_to_ff_zero)"}
    ),
    "ff_multiply_zero_eq": GroundTruthEntity(
        canonical_name="ff_multiply_zero_eq",
        entity_type=EntityType.CONCEPT,
        description="True if the element is equal to zero",
        computational_implementation=lambda a: a * FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)) == FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        discovered_names={"compose_(ff_multiply_zero_with_ff_eq_output_to_input_map={0: 0})"}
    ),
    "ff_multiply_zero_eq_zero": GroundTruthEntity(
        canonical_name="ff_multiply_zero_eq_zero",
        entity_type=EntityType.CONCEPT,
        description="True if the element is equal to zero",
        computational_implementation=lambda a: a * FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)) == FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        discovered_names={"specialized_(ff_multiply_zero_eq_at_1_to_ff_zero)"}
    ),
    "ff_sum_three_times_eq": GroundTruthEntity(
        canonical_name="ff_sum_three_times_eq_zero",
        entity_type=EntityType.CONCEPT,
        description="Sum a finite field element three times is equal to zero",
        computational_implementation=lambda a, b: a + a + a == b,
        discovered_names={"compose_(ff_sum_three_times_with_ff_eq_output_to_input_map={0: 0})"}
    ),
    # important for characteristic conjecture
    "ff_sum_three_times_eq_zero": GroundTruthEntity(
        canonical_name="ff_sum_three_times_eq_zero",
        entity_type=EntityType.CONCEPT,
        description="Sum a finite field element three times is equal to zero",
        computational_implementation=lambda a: a + a + a == FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        discovered_names={"specialized_(ff_sum_three_times_eq_at_1_to_ff_zero)"}
    ),
    "ff_sum_of_three_elements_eq": GroundTruthEntity(
        canonical_name="ff_sum_of_three_elements_eq",
        entity_type=EntityType.CONCEPT,
        description="Sum of three finite field elements is equal to zero",
        computational_implementation=lambda a, b, c: a + b + c == b,
        discovered_names={"compose_(ff_sum_of_three_elements_with_ff_eq_output_to_input_map={0: 0})"}
    ),
    # line towards cap set statement
    "ff_sum_of_three_elements_eq_zero": GroundTruthEntity(
        canonical_name="ff_sum_of_three_elements_eq_zero",
        entity_type=EntityType.CONCEPT,
        description="Sum of three finite field elements is equal to zero",
        computational_implementation=lambda a, b, c: a + b + c == FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        discovered_names={"specialized_(ff_sum_of_three_elements_eq_at_1_to_ff_zero)"}
    ),
    "ff_is_square": GroundTruthEntity(
        canonical_name="ff_is_square",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a square",
        computational_implementation=lambda a: DEFAULT_FINITE_FIELD.is_square(a.value),
        discovered_names={"exists_(ff_square_indices_[0])"}
    ),
    "ff_eq_power_of_twenty_seven": GroundTruthEntity(
        canonical_name="ff_eq_power_of_twenty_seven",
        entity_type=EntityType.CONCEPT,
        description="True if the element is equal to a power of 27",
        computational_implementation=lambda a, b: a ** 27 == b,
        discovered_names={"compose_(ff_twenty_seven_power_with_ff_eq_output_to_input_map={0: 0})"}
    ),
    "ff_is_cube": GroundTruthEntity(
        canonical_name="ff_is_cube",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a cube",
        computational_implementation=lambda a: a in {e*e*e for e in DEFAULT_FINITE_FIELD.elements},
        discovered_names={"exists_(ff_frobenius_map_indices_[0])"}
    ),
    "ff_power_is_value": GroundTruthEntity(
        canonical_name="ff_power_is_value",
        entity_type=EntityType.CONCEPT,
        description="True if the element raised to the power of d is equal to v",
        computational_implementation=lambda a, d, v: a ** d == v,
        discovered_names={"compose_(ff_power_with_ff_eq_output_to_input_map={0: 0})", 
        "compose_(ff_power_with_ff_eq_output_to_input_map={0: 1})"}
    ),
    "ff_power_is_one": GroundTruthEntity(
        canonical_name="ff_power_is_one",
        entity_type=EntityType.CONCEPT,
        description="True if the element raised to the power of d is one",
        computational_implementation=lambda a, d: a ** d == FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)),
        discovered_names={"specialized_(ff_power_output_eq_ff_one)", 
        "specialized_(ff_power_is_value_at_2_to_ff_one)"}
    ),
    "ff_is_order": GroundTruthEntity(
        canonical_name="ff_is_order",
        entity_type=EntityType.CONCEPT,
        description="True if the element has order d",
        computational_implementation=lambda a, d: DEFAULT_FINITE_FIELD.multiplicative_order(a.value) == d,
        discovered_names={"forall_(ff_power_is_one_with_divides_indices_to_map_{1: 1}_indices_to_quantify_[2])"}
    ),
    "ff_is_primitive_element": GroundTruthEntity(
        canonical_name="ff_is_primitive_element",
        entity_type=EntityType.CONCEPT,
        description="True if the element is a generator of the multiplicative group",
        computational_implementation=lambda a: DEFAULT_FINITE_FIELD.multiplicative_order(a.value) == DEFAULT_FINITE_FIELD.order - 1,
        discovered_names={"specialized_(ff_is_order_at_1_to_twenty_six)"}
    ),
}

FF_CONSTANTS_CALCULATIONS: Dict[str, GroundTruthEntity] = {
    "ff_num_squares": GroundTruthEntity(
        canonical_name="ff_num_squares",
        entity_type=EntityType.CONCEPT,
        description="The number of distinct squares in the finite field",
        computational_implementation=lambda: len({e*e for e in DEFAULT_FINITE_FIELD.elements}),
        discovered_names={"size_of_(ff_is_square_indices_[0])"}
    ),
    "ff_num_cubes": GroundTruthEntity(
        canonical_name="ff_num_cubes",
        entity_type=EntityType.CONCEPT,
        description="The number of distinct cubes in the finite field",
        computational_implementation=lambda: len({e*e*e for e in DEFAULT_FINITE_FIELD.elements}),
        discovered_names={"size_of_(ff_is_cube_indices_[0])"}
    ),
} 