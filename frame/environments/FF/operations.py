from typing import Dict
from frame.environments.ground_truth_types import GroundTruthEntity, EntityType
from frame.knowledge_base.entities import FiniteFieldElement
from frame.tools.z3_template import Z3Template

FF_FUNCTIONS: Dict[str, GroundTruthEntity] = {
    "ff_add": GroundTruthEntity(
        canonical_name="ff_add",
        entity_type=EntityType.CONCEPT,
        description="Addition of finite field elements",
        computational_implementation=lambda a, b: a + b,
        z3_translation=lambda a, b: Z3Template(f"""
            # TODO: Implement Z3 translation for finite field addition
            params 2;
            bounded params 0;
            ReturnExpr x_0 + x_1;
            ReturnPred None;
        """, a, b)
    ),
    "ff_multiply": GroundTruthEntity(
        canonical_name="ff_multiply",
        entity_type=EntityType.CONCEPT,
        description="Multiplication of finite field elements",
        computational_implementation=lambda a, b: a * b,
        z3_translation=lambda a, b: Z3Template(f"""
            # TODO: Implement Z3 translation for finite field multiplication
            params 2;
            bounded params 0;
            ReturnExpr x_0 * x_1;
            ReturnPred None;
        """, a, b)
    ),
}

FF_PREDICATES: Dict[str, GroundTruthEntity] = {
    "ff_eq": GroundTruthEntity(
        canonical_name="ff_eq",
        entity_type=EntityType.CONCEPT,
        description="Equality of finite field elements",
        computational_implementation=lambda a, b: a == b,
        z3_translation=lambda a, b: Z3Template(f"""
            # TODO: Implement Z3 translation for finite field equality
            params 2;
            bounded params 0;
            ReturnExpr None;
            ReturnPred x_0 == x_1;
        """, a, b)
    ),
}

FF_CONSTANTS: Dict[str, GroundTruthEntity] = {
    "ff_zero": GroundTruthEntity(
        canonical_name="ff_zero",
        entity_type=EntityType.CONCEPT,
        description="The zero element in the finite field",
        computational_implementation=lambda: FiniteFieldElement(0),
        z3_translation=lambda: Z3Template(f"""
            # TODO: Implement Z3 translation for finite field zero
            params 0;
            bounded params 0;
            ReturnExpr 0;
            ReturnPred None;
        """)
    ),
    "ff_one": GroundTruthEntity(
        canonical_name="ff_one",
        entity_type=EntityType.CONCEPT,
        description="The one element in the finite field",
        computational_implementation=lambda: FiniteFieldElement(1),
        z3_translation=lambda: Z3Template(f"""
            # TODO: Implement Z3 translation for finite field one
            params 0;
            bounded params 0;
            ReturnExpr 1;
            ReturnPred None;
        """)
    ),
    "ff_three": GroundTruthEntity(
        canonical_name="ff_three",
        entity_type=EntityType.CONCEPT,
        description="The three element in the finite field",
        computational_implementation=lambda: FiniteFieldElement(3),
        z3_translation=lambda: Z3Template(f"""
            # TODO: Implement Z3 translation for finite field three
            params 0;
            bounded params 0;
            ReturnExpr 3;
            ReturnPred None;
        """)
    ),
    "ff_nine": GroundTruthEntity(
        canonical_name="ff_nine",
        entity_type=EntityType.CONCEPT,
        description="The nine element in the finite field",
        computational_implementation=lambda: FiniteFieldElement(9),
        z3_translation=lambda: Z3Template(f"""
            # TODO: Implement Z3 translation for finite field nine
            params 0;
            bounded params 0;
            ReturnExpr 9;
            ReturnPred None;
        """)
    ),
} 