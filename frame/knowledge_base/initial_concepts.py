"""
Defines basic initial concepts commonly used as starting points for theory building,
accessed via factory functions.
"""

from frame.knowledge_base.entities import (
    Concept, ExampleStructure, ExampleType, ConceptType,
    Zero, Succ, Nat, Fold, Lambda, Var, Exists, NatDomain, Equals,
    ConceptApplication, FiniteField, FiniteFieldElement, DEFAULT_FINITE_FIELD
)
from frame.tools.z3_template import Z3Template

def create_successor_concept():
    """Factory function to create the successor concept."""
    succ = Concept(
        name="successor",
        description="The successor function n -> n+1",
        computational_implementation=lambda n: n + 1,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=1,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda n: Z3Template(
            """
            params 1;
            bounded params 0;
            ReturnExpr x_0 + 1;
            ReturnPred None;
            """,
            n
        )
    )
    # Add examples
    for i in range(20):
        succ.add_example((i, i + 1))
    # Add non-example
    succ.add_nonexample((3, 5))
    succ.add_nonexample((0, 2))
    succ.add_nonexample((0, 0))
    succ.add_nonexample((1, 1))
    succ.add_nonexample((2, 2))
    succ.add_nonexample((3, 3))
    succ.add_nonexample((4, 4))
    succ.add_nonexample((5, 5))
    succ.add_nonexample((2, 4))
    return succ


def create_zero_concept():
    """Factory function to create the zero concept."""
    zero = Concept(
        name="zero",
        description="The constant zero",
        computational_implementation=lambda: 0,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            params 0;
            bounded params 0;
            ReturnExpr 0;
            ReturnPred None;
            """,
        )
    )
    zero.add_example((0,))
    zero.add_nonexample((1,))
    zero.add_nonexample((2,))
    zero.add_nonexample((3,))
    zero.add_nonexample((4,))
    return zero


def create_one_concept():
    """Factory function to create the one concept."""
    one = Concept(
        name="one",
        description="The constant one",
        computational_implementation=lambda: 1,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            params 0;
            bounded params 0;
            ReturnExpr 1;
            ReturnPred None;
            """,
        )
    )
    one.add_example((1,))
    one.add_nonexample((0,))
    one.add_nonexample((2,))
    one.add_nonexample((3,))
    one.add_nonexample((4,))
    return one

def create_two_concept():
    """Factory function to create the two concept."""
    two = Concept(
        name="two",
        description="The constant two",
        computational_implementation=lambda: 2,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            params 0;
            bounded params 0;
            ReturnExpr 2;
            ReturnPred None;
            """,
        )
    )
    two.add_example((2,))
    two.add_nonexample((0,))    
    two.add_nonexample((1,))
    two.add_nonexample((3,))
    two.add_nonexample((4,))
    return two

def create_three_concept():
    """Factory function to create the three concept."""
    three = Concept(
        name="three",
        description="The constant three",
        computational_implementation=lambda: 3,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            params 0;
            bounded params 0;
            ReturnExpr 3;
            ReturnPred None;
            """,
        )
    )
    three.add_example((3,))
    three.add_nonexample((0,))    
    three.add_nonexample((1,))
    three.add_nonexample((2,))
    three.add_nonexample((4,))
    return three

def create_nine_concept():
    """Factory function to create the nine concept."""
    nine = Concept(
        name="nine",
        description="The constant nine",
        computational_implementation=lambda: 9,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            params 0;
            bounded params 0;
            ReturnExpr 9;
            ReturnPred None;
            """,
        )
    )
    nine.add_example((9,))
    nine.add_nonexample((0,))    
    nine.add_nonexample((1,))
    nine.add_nonexample((2,))
    nine.add_nonexample((4,))
    return nine

def create_thirteen_concept():
    """Factory function to create the thirteen concept."""
    thirteen = Concept(
        name="thirteen",
        description="The constant thirteen",
        computational_implementation=lambda: 13,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            params 0;
            bounded params 0;
            ReturnExpr 13;
            ReturnPred None;
            """,
        )
    )
    thirteen.add_example((13,))
    thirteen.add_nonexample((0,))    
    thirteen.add_nonexample((1,))
    thirteen.add_nonexample((2,))
    thirteen.add_nonexample((4,))
    return thirteen

def create_twenty_six_concept():
    """Factory function to create the twenty-six concept."""
    twenty_six = Concept(
        name="twenty_six",
        description="The constant twenty-six",
        computational_implementation=lambda: 26,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            params 0;
            bounded params 0;
            ReturnExpr 26;
            ReturnPred None;
            """,
        )
    ) 
    twenty_six.add_example((26,))
    twenty_six.add_nonexample((0,))    
    twenty_six.add_nonexample((1,))
    twenty_six.add_nonexample((2,))
    twenty_six.add_nonexample((4,))
    return twenty_six

def create_twenty_seven_concept():
    """Factory function to create the twenty-seven concept."""
    twenty_seven = Concept(
        name="twenty_seven",
        description="The constant twenty-seven",
        computational_implementation=lambda: 27,
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.NUMERIC,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            params 0;
            bounded params 0;
            ReturnExpr 27;
            ReturnPred None;
            """,
        )
    )
    twenty_seven.add_example((27,))
    twenty_seven.add_nonexample((0,))    
    twenty_seven.add_nonexample((1,))
    twenty_seven.add_nonexample((2,))
    twenty_seven.add_nonexample((4,))
    return twenty_seven

def create_addition_concept():
    """Factory function to create the addition concept."""
    add = Concept(
        name="add",
        description="Addition of natural numbers defined by repeated succession",
        computational_implementation=lambda a, b: a + b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a, b: Z3Template(
            """
            params 2;
            bounded params 0;
            ReturnExpr x_0 + x_1;
            ReturnPred None;
            """,
            a, b
        )
    )
    # Add examples (identity, commutativity, small values)
    for i in range(5):
        add.add_example((i, 0, i))
        add.add_example((0, i, i))
    add.add_example((2, 3, 5))
    add.add_example((3, 2, 5))
    add.add_example((4, 5, 9))
    # Add non-examples
    add.add_nonexample((2, 3, 6))
    add.add_nonexample((1, 1, 3))
    add.add_nonexample((0, 2, 1))
    add.add_nonexample((0, 0, 1))
    add.add_nonexample((0, 1, 2))
    add.add_nonexample((1, 0, 2))
    add.add_nonexample((1, 1, 3))
    add.add_nonexample((1, 2, 4))
    add.add_nonexample((2, 1, 4))
    add.add_nonexample((2, 2, 5))
    add.add_nonexample((2, 3, 6))
    add.add_nonexample((3, 2, 6))
    return add


def create_multiplication_concept():
    """Factory function to create the multiplication concept."""
    mult = Concept(
        name="multiply",
        description="Multiplication of natural numbers defined by repeated addition",
        computational_implementation=lambda a, b: a * b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a, b: Z3Template(
            """
            params 2;
            bounded params 0;
            ReturnExpr x_0 * x_1;
            ReturnPred None;
            """,
            a, b
        )
    )
    # Add examples (zero, identity, commutativity, small values)
    for i in range(5):
        mult.add_example((i, 0, 0))
        mult.add_example((0, i, 0))
        mult.add_example((i, 1, i))
        mult.add_example((1, i, i))
    mult.add_example((2, 3, 6))
    mult.add_example((3, 2, 6))
    mult.add_example((4, 5, 20))
    mult.add_example((5, 4, 20))
    # Add non-examples
    mult.add_nonexample((2, 3, 5))
    mult.add_nonexample((4, 1, 5))
    mult.add_nonexample((0, 0, 1))
    mult.add_nonexample((1, 0, 1))
    mult.add_nonexample((0, 1, 1))
    mult.add_nonexample((1, 1, 2))
    
    return mult


def create_divides_concept():
    """Factory function to create the divides concept (predicate)."""
    div = Concept(
        name="divides",
        description="a divides b if there exists n such that b = a*n",
        computational_implementation=lambda a, b: (a == 0 and b == 0) or (a != 0 and b % a == 0),
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a, b: Z3Template(
            """
            params 2;
            bounded params 0;
            ReturnExpr None;
            ReturnPred Exists([b_0], b_0 * x_0 = x_1);
            """,
            a, b
        )
    )
    # Add examples (reflexive, 1 divides all, a divides 0, etc.)
    div.add_example((0, 0))
    for i in range(1, 6):
        div.add_example((i, i))
        div.add_example((1, i))
        div.add_example((i, 0))
    div.add_example((2, 4))
    div.add_example((2, 6))
    div.add_example((3, 6))
    # Add non-examples
    div.add_nonexample((0, 5))
    div.add_nonexample((5, 1))
    div.add_nonexample((2, 5))
    div.add_nonexample((3, 5))
    div.add_nonexample((2, 3))
    return div


def create_leq_than_concept():
    """Factory function to create the less-than-or-equal concept (predicate)."""
    leq = Concept(
        name="leq_than",
        description="a ≤ b if there exists m such that b = a + m",
        computational_implementation=lambda a, b: a <= b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a, b: Z3Template(
            """
            params 2;
            bounded params 0;
            ReturnExpr None;
            ReturnPred (x_0 <= x_1);
            """,
            a, b
        )
    )
    # Add examples (reflexive, transitive hint, specific cases)
    for i in range(5):
        leq.add_example((i, i))
        leq.add_example((i, i + 1))
    leq.add_example((2, 5))
    leq.add_example((0, 2))
    leq.add_example((0, 3))
    leq.add_example((0, 4))
    leq.add_example((0, 5))
    # Add non-examples
    for i in range(1, 5):
        leq.add_nonexample((i + 1, i))
    leq.add_nonexample((5, 2))
    leq.add_nonexample((2, 0))
    leq.add_nonexample((3, 0))
    leq.add_nonexample((4, 0))
    leq.add_nonexample((5, 0))
    return leq


def create_equality_concept():
    """Factory function to create the equality concept (predicate)."""
    eq = Concept(
        name="eq",
        description="a equals b",
        computational_implementation=lambda a, b: a == b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
            input_arity=2,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a, b: Z3Template(
            """
            params 2;
            bounded params 0;
            ReturnExpr None;
            ReturnPred x_0 == x_1;
            """,
            a, b
        )
    )
    # Add examples (reflexive)
    for i in range(5):
        eq.add_example((i, i))
    # Add non-examples
    eq.add_nonexample((2, 3))
    eq.add_nonexample((0, 1))
    eq.add_nonexample((4, 0))
    eq.add_nonexample((0, 2))
    eq.add_nonexample((0, 3))
    eq.add_nonexample((0, 4))
    eq.add_nonexample((0, 5))
    eq.add_nonexample((1, 2))
    eq.add_nonexample((1, 3))
    eq.add_nonexample((1, 4))
    eq.add_nonexample((1, 5))
    eq.add_nonexample((2, 3))
    eq.add_nonexample((2, 4))
    eq.add_nonexample((2, 5))
    eq.add_nonexample((3, 4))
    eq.add_nonexample((3, 5))
    return eq

# =============================================================================
# Finite Field Concepts
# =============================================================================

def create_finite_field_zero_concept():
    """Factory function to create the zero concept for finite fields."""
    zero = Concept(
        name="ff_zero",
        description="The constant zero in a finite field",
        computational_implementation=lambda: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0)),
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            # TODO: Implement Z3 translation for finite field zero
            params 0;
            bounded params 0;
            ReturnExpr 0;
            ReturnPred None;
            """,
        )
    )
    zero.add_example((FiniteFieldElement(0),))
    zero.add_nonexample((FiniteFieldElement(1),))
    return zero

def create_finite_field_one_concept():
    """Factory function to create the one concept for finite fields."""
    one = Concept(
        name="ff_one",
        description="The constant one in a finite field",
        computational_implementation=lambda: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)),
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template(
            """
            # TODO: Implement Z3 translation for finite field one
            params 0;
            bounded params 0;
            ReturnExpr 1;
            ReturnPred None;
            """,
        )
    )
    one.add_example((FiniteFieldElement(1),))
    one.add_nonexample((FiniteFieldElement(0),))
    return one

def create_finite_field_alpha_concept():
    """Factory function to create the alpha concept for finite fields (a generator)."""
    alpha = Concept(
        name="ff_alpha",
        description="The constant alpha in a finite field (a generator)",
        computational_implementation=lambda: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(3)),
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template("")
    )

    return alpha

def create_finite_field_alpha_squared_concept():
    """Factory function to create the alpha squared concept for finite fields (a generator)."""
    alpha_squared = Concept(
        name="ff_alpha_squared",
        description="The constant alpha squared in a finite field (a generator)",
        computational_implementation=lambda: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(9)),
        example_structure=ExampleStructure(
            concept_type=ConceptType.CONSTANT,
            component_types=(ExampleType.FINITEFIELD_ELEMENT,),
            input_arity=0,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda: Z3Template("")
    )

    return alpha_squared

def create_finite_field_addition_concept():
    """Factory function to create the addition concept for finite fields."""
    add = Concept(
        name="ff_add",
        description="Addition of finite field elements",
        computational_implementation=lambda a, b: a + b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT),
            input_arity=2,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a, b: Z3Template(
            """
            # TODO: Implement Z3 translation for finite field addition
            params 2;
            bounded params 0;
            ReturnExpr x_0 + x_1;
            ReturnPred None;
            """,
            a, b
        )
    )
    # Add examples (identity, commutativity, small values)
    zero = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0))
    for i in range(5):
        elem = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(i))
        add.add_example((elem, zero, elem))
        add.add_example((zero, elem, elem))
    
    a = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(5))
    b = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(10))
    c = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(12))
    d = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(15))

    add.add_example((a, b, a + b))
    add.add_example((b, a, b + a)) # a+b = b+a
    add.add_example((c, d, c + d))

    # Add non-examples
    add.add_nonexample((a, b, a + b + FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1))))
    add.add_nonexample((c, d, c * d))
    add.add_nonexample((FiniteFieldElement(DEFAULT_FINITE_FIELD.field(2)), FiniteFieldElement(DEFAULT_FINITE_FIELD.field(3)), FiniteFieldElement(DEFAULT_FINITE_FIELD.field(6))))
    return add

def create_finite_field_multiplication_concept():
    """Factory function to create the multiplication concept for finite fields."""
    mult = Concept(
        name="ff_multiply",
        description="Multiplication of finite field elements",
        computational_implementation=lambda a, b: a * b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT),
            input_arity=2,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a, b: Z3Template(
            """
            # TODO: Implement Z3 translation for finite field multiplication
            params 2;
            bounded params 0;
            ReturnExpr x_0 * x_1;
            ReturnPred None;
            """,
            a, b
        )
    )
    # Add examples (zero, identity, commutativity, small values)
    zero = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(0))
    one = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1))
    for i in range(5):
        elem = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(i))
        mult.add_example((elem, one, elem))
        mult.add_example((one, elem, elem))
        mult.add_example((elem, zero, zero))
        mult.add_example((zero, elem, zero))

    a = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(5))
    b = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(10))
    c = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(4))
    d = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(7)) # 4*7 = 28 mod 27 = 1

    mult.add_example((a, b, a * b))
    mult.add_example((b, a, a * b)) # a*b = b*a
    mult.add_example((c, d, c * d))

    # Add non-examples
    mult.add_nonexample((a, b, a + b))
    mult.add_nonexample((c, d, FiniteFieldElement(DEFAULT_FINITE_FIELD.field(26))))
    mult.add_nonexample((FiniteFieldElement(DEFAULT_FINITE_FIELD.field(2)), FiniteFieldElement(DEFAULT_FINITE_FIELD.field(3)), FiniteFieldElement(DEFAULT_FINITE_FIELD.field(5))))
    return mult

def create_finite_field_additive_inverse_concept():
    """Factory function to create the additive inverse concept for finite fields."""
    add_inv = Concept(
        name="ff_additive_inverse",
        description="Additive inverse of a finite field element",
        computational_implementation=lambda a: -a,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT),
            input_arity=1,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a: Z3Template("")
    )
    return add_inv

def create_finite_field_multiplicative_inverse_concept():
    """Factory function to create the multiplicative inverse concept for finite fields."""
    mult_inv = Concept(
        name="ff_multiplicative_inverse",
        description="Multiplicative inverse of a finite field element",
        computational_implementation=lambda a: FiniteFieldElement(DEFAULT_FINITE_FIELD.field(1)) / a,
        example_structure=ExampleStructure(
            concept_type=ConceptType.FUNCTION,
            component_types=(ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT),
            input_arity=1,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a: Z3Template("") 
    )
    return mult_inv

def create_finite_field_equality_concept():
    """Factory function to create the equality concept for finite fields."""
    eq = Concept(
        name="ff_eq",
        description="a equals b in a finite field",
        computational_implementation=lambda a, b: a == b,
        example_structure=ExampleStructure(
            concept_type=ConceptType.PREDICATE,
            component_types=(ExampleType.FINITEFIELD_ELEMENT, ExampleType.FINITEFIELD_ELEMENT),
            input_arity=2,
        ),
        can_add_examples=True,
        can_add_nonexamples=True,
        z3_translation=lambda a, b: Z3Template("",
            a, b
        )
    )
    # Add examples (reflexive)
    for i in range(5):
        elem = FiniteFieldElement(DEFAULT_FINITE_FIELD.field(i))
        eq.add_example((elem, elem))

    # Add non-examples
    for i in range(1, 5):
        eq.add_nonexample((FiniteFieldElement(DEFAULT_FINITE_FIELD.field(i)), FiniteFieldElement(DEFAULT_FINITE_FIELD.field(i + 5))))
        eq.add_nonexample((FiniteFieldElement(DEFAULT_FINITE_FIELD.field(i + 5)), FiniteFieldElement(DEFAULT_FINITE_FIELD.field(i))))
    eq.add_nonexample((FiniteFieldElement(DEFAULT_FINITE_FIELD.field(10)), FiniteFieldElement(DEFAULT_FINITE_FIELD.field(20))))
    return eq


# =============================================================================
# Instantiate concepts for easy import elsewhere (e.g., demonstrations.py)
# =============================================================================
zero_concept = create_zero_concept()
one_concept = create_one_concept()
two_concept = create_two_concept()
three_concept = create_three_concept()
nine_concept = create_nine_concept()
thirteen_concept = create_thirteen_concept()
twenty_six_concept = create_twenty_six_concept()
twenty_seven_concept = create_twenty_seven_concept()
successor_concept = create_successor_concept()
addition_concept = create_addition_concept()
multiplication_concept = create_multiplication_concept()
divides_concept = create_divides_concept()
leq_than_concept = create_leq_than_concept()
equality_concept = create_equality_concept()
ff_zero_concept = create_finite_field_zero_concept()
ff_one_concept = create_finite_field_one_concept()
ff_alpha_concept = create_finite_field_alpha_concept()
ff_alpha_squared_concept = create_finite_field_alpha_squared_concept()
ff_addition_concept = create_finite_field_addition_concept()
ff_multiplication_concept = create_finite_field_multiplication_concept()
ff_additive_inverse_concept = create_finite_field_additive_inverse_concept()
ff_multiplicative_inverse_concept = create_finite_field_multiplicative_inverse_concept()
ff_equality_concept = create_finite_field_equality_concept()