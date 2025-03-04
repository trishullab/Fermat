"""
This module implements concrete mathematical concepts and demonstrations using the expression framework.

It contains implementations of:
- Basic arithmetic operations (addition, multiplication)
- Number theory concepts (divisibility, primality, perfect numbers)
- Comparison operators (less than, greater than, etc.)
- Set theory operations (union, intersection, power set)
- Mathematical conjectures (infinitude of primes, twin prime conjecture)

Each concept is defined with:
- Symbolic representation using the expression framework
- Computational implementation for concrete evaluation
- Translation rules for different target languages (Lean 4, Prolog, Z3)
- Example management and testing infrastructure

The module also includes comprehensive tests and demonstrations that can be run directly.
"""

from typing import List, Union, Optional, Any, Tuple, Set
from frame.knowledge_base.entities import (
    Expression,
    Var,
    PropVar,
    Not,
    And,
    Or,
    Implies,
    Forall,
    Exists,
    Set,
    SetDomain,
    In,
    Zero,
    Succ,
    Nat,
    NatDomain,
    Lambda,
    Apply,
    Equals,
    SetCardinality,
    SetSum,
    Fold,
    Concept,
    ExampleType,
    Example,
    Conjecture,
    ConceptApplication,
    Context,
    ExampleStructure,
    ConceptType,
    Group,
    GroupElementDomain,
    GroupElement,
    FunctionDomain,
)

# =============================================================================
# Arithmetic/Number Theory Concepts & Conjectures
# =============================================================================

one = Concept(
    name="one",
    description="The number one",
    symbolic_definition=lambda: Nat(1),
    computational_implementation=lambda: 1,
)

addition = Concept(
    name="addition",
    description="Addition of natural numbers defined by repeated succession",
    symbolic_definition=lambda a, b: Fold(b, a, Lambda("x", Succ(Var("x")))),
    computational_implementation=lambda a, b: a + b,
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
    lean4_translation=lambda a, b: f"({a} + {b})",
    prolog_translation=lambda a, b: f"plus({a}, {b}, Result)",
    z3_translation=lambda a, b: f"(+ {a} {b})",
)

multiplication = Concept(
    name="multiplication",
    description="Multiplication of natural numbers defined by repeated addition",
    symbolic_definition=lambda a, b: Fold(
        b, Zero(), Lambda("x", addition(Var("x"), a))
    ),
    computational_implementation=lambda a, b: a * b,
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
    lean4_translation=lambda a, b: f"({a} * {b})",
    prolog_translation=lambda a, b: f"times({a}, {b}, Result)",
    z3_translation=lambda a, b: f"(* {a} {b})",
)

# Update divides concept to use simpler manual translations
divides = Concept(
    name="divides",
    description="a divides b if there exists n such that b = a*n",
    symbolic_definition=lambda a, b: Exists(
        "n", NatDomain(), Equals(b, multiplication(a, Var("n")))
    ),
    computational_implementation=lambda a, b: a == 0
    and b == 0  # Special case: 0 divides 0
    or a != 0
    and b % a == 0,  # Normal case
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
    lean4_translation=lambda a, b: f"(∃ n : ℕ, {b} = {a} * n)",
    prolog_translation=lambda a, b: f"(0 is {b} mod {a})",
    z3_translation=lambda a, b: f"(exists ((n Int)) (= {b} (* {a} n)))",
)

less_than = Concept(
    name="less_than",
    description="a < b if there exists m such that b = a + succ(m)",
    symbolic_definition=lambda a, b: Exists(
        "m", NatDomain(), Equals(b, addition(a, Succ(Var("m"))))
    ),
    computational_implementation=lambda a, b: a < b,
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
    lean4_translation=lambda a, b, ctx=None: f"({a} < {b})",
    prolog_translation=lambda a, b: f"({a} < {b})",
    z3_translation=lambda a, b: f"(< {a} {b})",
)

# Now we can define proper_divisors using divides and less_than
proper_divisors = Concept(
    name="proper_divisors",
    description="The set of proper divisors of n (positive divisors less than n)",
    symbolic_definition=lambda n: Set(
        domain=NatDomain(),
        predicate=Lambda(
            "d",
            And(
                And(
                    ConceptApplication(divides, Var("d"), n),
                    ConceptApplication(less_than, Zero(), Var("d")),
                ),
                ConceptApplication(less_than, Var("d"), n),
            ),
        ),
    ),
    computational_implementation=lambda n: {i for i in range(1, n) if n % i == 0},
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.NUMERIC, ExampleType.SET),
        input_arity=1,
    ),
)

# Define is_prime using proper_divisors and divides
is_prime = Concept(
    name="is_prime",
    description="A number greater than 1 whose number of divisors is exactly 2",
    symbolic_definition=lambda n: And(
        ConceptApplication(less_than, Nat(1), n),
        Equals(
            SetCardinality(
                Set(
                    domain=NatDomain(),
                    predicate=Lambda("k", ConceptApplication(divides, Var("k"), n)),
                )
            ),
            Nat(2),
        ),
    ),
    computational_implementation=lambda n: n > 1
    and all(n % i != 0 for i in range(2, int(n**0.5) + 1)),
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC,),
        input_arity=1,
    ),
    lean4_translation=lambda n: f"(Nat.Prime {n})",
    prolog_translation=lambda n: f"is_prime({n})",
    z3_translation=lambda n: f"(is_prime {n})",
)

is_perfect = Concept(
    name="is_perfect",
    description="A number that equals the sum of its proper divisors",
    symbolic_definition=lambda n: Equals(
        n, SetSum(ConceptApplication(proper_divisors, n))
    ),
    computational_implementation=lambda n: n
    == sum(i for i in range(1, n) if n % i == 0),
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC,),
        input_arity=1,
    ),
)

is_even = Concept(
    name="is_even",
    description="A number divisible by 2",
    symbolic_definition=lambda n: ConceptApplication(divides, Nat(2), n),
    computational_implementation=lambda n: n % 2 == 0,
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC,),
        input_arity=1,
    ),
)

is_odd = Concept(
    name="is_odd",
    description="Tests if a number is not divisible by 2",
    symbolic_definition=lambda n: Not(ConceptApplication(is_even, n)),
    computational_implementation=lambda n: n % 2 == 1,
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC,),
        input_arity=1,
    ),
)

leq_than = Concept(
    name="leq_than",
    description="a ≤ b if there exists m such that b = a + m",
    symbolic_definition=lambda a, b: Exists(
        "m", NatDomain(), Equals(b, addition(a, Var("m")))
    ),
    computational_implementation=lambda a, b: a <= b,
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
    lean4_translation=lambda a, b, ctx=None: f"({a} ≤ {b})",
    prolog_translation=lambda a, b: f"({a} =< {b})",
    z3_translation=lambda a, b: f"(<= {a} {b})",
)

greater_than = Concept(
    name="greater_than",
    description="a > b if not (a ≤ b)",
    symbolic_definition=lambda a, b: Not(ConceptApplication(leq_than, a, b)),
    computational_implementation=lambda a, b: a > b,
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
    lean4_translation=lambda a, b: f"({a} > {b})",
    prolog_translation=lambda a, b: f"({a} > {b})",
    z3_translation=lambda a, b: f"(> {a} {b})",
)

geq_than = Concept(
    name="geq_than",
    description="a ≥ b if not (a < b)",
    symbolic_definition=lambda a, b: Not(ConceptApplication(less_than, a, b)),
    computational_implementation=lambda a, b: a >= b,
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
    lean4_translation=lambda a, b: f"({a} ≥ {b})",
    prolog_translation=lambda a, b: f"({a} >= {b})",
    z3_translation=lambda a, b: f"(>= {a} {b})",
)

gcd = Concept(
    name="gcd",
    description="Greatest common divisor - largest number that divides both inputs",
    symbolic_definition=lambda a, b: Lambda(
        "d",
        And(
            And(
                ConceptApplication(divides, Var("d"), a),
                ConceptApplication(divides, Var("d"), b),
            ),
            Forall(
                "k",
                NatDomain(),
                Implies(
                    And(
                        ConceptApplication(divides, Var("k"), a),
                        ConceptApplication(divides, Var("k"), b),
                    ),
                    ConceptApplication(leq_than, Var("k"), Var("d")),
                ),
            ),
        ),
    ),
    computational_implementation=lambda a, b: b if a == 0 else gcd.compute(b % a, a),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
)

lcm = Concept(
    name="lcm",
    description="Least common multiple - smallest number divisible by both inputs",
    symbolic_definition=lambda a, b: Lambda(
        "l",
        And(
            And(
                ConceptApplication(divides, a, Var("l")),
                ConceptApplication(divides, b, Var("l")),
            ),
            Forall(
                "k",
                NatDomain(),
                Implies(
                    And(
                        ConceptApplication(divides, a, Var("k")),
                        ConceptApplication(divides, b, Var("k")),
                    ),
                    ConceptApplication(leq_than, Var("l"), Var("k")),
                ),
            ),
        ),
    ),
    computational_implementation=lambda a, b: abs(a * b) // gcd.compute(a, b),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
        input_arity=2,
    ),
)

# TODO(George; 2/14): Reconsider example_structure for conjectures. Different conjectures may need different
# example handling approaches. For instance, some conjectures might need counterexamples, others might
# need families of examples, and others might not need examples at all. Consider making example_structure
# optional for conjectures or developing a more flexible system for conjecture examples.

infinitude_of_primes = Conjecture(
    name="infinitude_of_primes",
    description="For every natural number n, there exists a prime number greater than n",
    symbolic_definition=lambda: Forall(
        "n",
        NatDomain(),
        Exists(
            "p",
            NatDomain(),
            And(
                ConceptApplication(greater_than, Var("p"), Var("n")),
                ConceptApplication(is_prime, Var("p")),
            ),
        ),
    ),
    computational_implementation=lambda bound=1000: all(
        any(p > n and is_prime.compute(p) for p in range(n + 1, min(2 * n, bound)))
        for n in range(1, bound)
    ),
)

twin_prime_conjecture = Conjecture(
    name="twin_prime_conjecture",
    description="There are infinitely many pairs of prime numbers that differ by 2",
    symbolic_definition=lambda: Forall(
        "n",
        NatDomain(),
        Exists(
            "p",
            NatDomain(),
            And(
                ConceptApplication(greater_than, Var("p"), Var("n")),
                And(
                    ConceptApplication(is_prime, Var("p")),
                    ConceptApplication(is_prime, addition(Var("p"), Nat(2))),
                ),
            ),
        ),
    ),
    computational_implementation=lambda bound=1000: all(
        any(
            is_prime.compute(p) and is_prime.compute(p + 2)
            for p in range(n + 1, min(2 * n, bound))
        )
        for n in range(1, bound)
    ),
)

goldbach_conjecture = Conjecture(
    name="goldbach_conjecture",
    description="Every even integer greater than 2 can be expressed as the sum of two primes",
    symbolic_definition=lambda: Forall(
        "n",
        NatDomain(),
        Implies(
            And(
                ConceptApplication(greater_than, Var("n"), Nat(2)),
                ConceptApplication(is_even, Var("n")),
            ),
            Exists(
                "p",
                NatDomain(),
                Exists(
                    "q",
                    NatDomain(),
                    And(
                        And(
                            ConceptApplication(is_prime, Var("p")),
                            ConceptApplication(is_prime, Var("q")),
                        ),
                        Equals(Var("n"), addition(Var("p"), Var("q"))),
                    ),
                ),
            ),
        ),
    ),
    computational_implementation=lambda bound=1000: all(
        any(is_prime.compute(p) and is_prime.compute(n - p) for p in range(2, n - 1))
        for n in range(4, bound, 2)
    ),
)

# =============================================================================
# Demonstrations: Set Theory Concepts & Conjectures
# =============================================================================

# Define set union
set_union = Concept(
    name="union",
    description="Union of two sets (A ∪ B) = {x | x ∈ A ∨ x ∈ B}",
    symbolic_definition=lambda A, B: Set(
        domain=A.domain,  # Assuming both sets have same domain
        predicate=Lambda("x", Or(In(Var("x"), A), In(Var("x"), B))),
    ),
    computational_implementation=lambda A, B: A.union(B),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.SET, ExampleType.SET, ExampleType.SET),
        input_arity=2,
    ),
    lean4_translation=lambda A, B: f"({A} ∪ {B})",
    prolog_translation=lambda A, B: f"union({A}, {B}, Result)",
    z3_translation=lambda A, B: f"(union {A} {B})",
)

# Define set intersection
set_intersection = Concept(
    name="intersection",
    description="Intersection of two sets (A ∩ B) = {x | x ∈ A ∧ x ∈ B}",
    symbolic_definition=lambda A, B: Set(
        domain=A.domain,  # Assuming both sets have same domain
        predicate=Lambda("x", And(In(Var("x"), A), In(Var("x"), B))),
    ),
    computational_implementation=lambda A, B: A.intersection(B),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.SET, ExampleType.SET, ExampleType.SET),
        input_arity=2,
    ),
    lean4_translation=lambda A, B: f"({A} ∩ {B})",
    prolog_translation=lambda A, B: f"intersection({A}, {B}, Result)",
    z3_translation=lambda A, B: f"(inter {A} {B})",
)

# Define set difference
set_difference = Concept(
    name="difference",
    description="Set difference (A \\ B) = {x | x ∈ A ∧ x ∉ B}",
    symbolic_definition=lambda A, B: Set(
        domain=A.domain,  # Assuming both sets have same domain
        predicate=Lambda("x", And(In(Var("x"), A), Not(In(Var("x"), B)))),
    ),
    computational_implementation=lambda A, B: A.difference(B),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.SET, ExampleType.SET, ExampleType.SET),
        input_arity=2,
    ),
    lean4_translation=lambda A, B: f"({A} \\ {B})",
    prolog_translation=lambda A, B: f"subtract({A}, {B}, Result)",
    z3_translation=lambda A, B: f"(setminus {A} {B})",
)

# Define symmetric difference
symmetric_difference = Concept(
    name="symmetric_difference",
    description="Symmetric difference of two sets (A △ B) = {x | (x ∈ A ∧ x ∉ B) ∨ (x ∈ B ∧ x ∉ A)}",
    symbolic_definition=lambda A, B: Set(
        domain=A.domain,  # Assuming both sets have same domain
        predicate=Lambda(
            "x",
            Or(
                And(In(Var("x"), A), Not(In(Var("x"), B))),
                And(In(Var("x"), B), Not(In(Var("x"), A))),
            ),
        ),
    ),
    computational_implementation=lambda A, B: A.symmetric_difference(B),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.SET, ExampleType.SET, ExampleType.SET),
        input_arity=2,
    ),
    lean4_translation=lambda A, B: f"(({A} \\ {B}) ∪ ({B} \\ {A}))",
    prolog_translation=lambda A, B: f"symmetric_difference({A}, {B}, Result)",
    z3_translation=lambda A, B: f"(union (setminus {A} {B}) (setminus {B} {A}))",
)

# Define subset
subset = Concept(
    name="subset",
    description="A is a subset of B (A ⊆ B) if every element of A is in B",
    symbolic_definition=lambda A, B: Forall(
        "x", A.domain, Implies(In(Var("x"), A), In(Var("x"), B))
    ),
    computational_implementation=lambda A, B: A.issubset(B),
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.SET, ExampleType.SET),
        input_arity=2,
    ),
    lean4_translation=lambda A, B: f"({A} ⊆ {B})",
    prolog_translation=lambda A, B: f"subset({A}, {B})",
    z3_translation=lambda A, B: f"(subset {A} {B})",
)

# Define power set
power_set = Concept(
    name="power_set",
    description="Power set of A (𝒫(A)) is the set of all subsets of A",
    symbolic_definition=lambda A: Set(
        domain=SetDomain(),  # The domain is now a set of sets
        predicate=Lambda("B", ConceptApplication(subset, Var("B"), A)),
    ),
    computational_implementation=lambda A: {
        frozenset(x for j, x in enumerate(A) if i & (1 << j))
        for i in range(1 << len(A))
    },
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.SET, ExampleType.SET),
        input_arity=1,
    ),
)

distributivity_union_over_intersection = Conjecture(
    name="distributivity_union_over_intersection",
    description="Union distributes over intersection: A ∪ (B ∩ C) = (A ∪ B) ∩ (A ∪ C)",
    symbolic_definition=lambda: Forall(
        "A",
        SetDomain(),
        Forall(
            "B",
            SetDomain(),
            Forall(
                "C",
                SetDomain(),
                Equals(
                    ConceptApplication(
                        set_union,
                        Var("A"),
                        ConceptApplication(set_intersection, Var("B"), Var("C")),
                    ),
                    ConceptApplication(
                        set_intersection,
                        ConceptApplication(set_union, Var("A"), Var("B")),
                        ConceptApplication(set_union, Var("A"), Var("C")),
                    ),
                ),
            ),
        ),
    ),
    computational_implementation=lambda bound=10: all(
        A.union(B.intersection(C)) == A.union(B).intersection(A.union(C))
        for A in [{i for i in range(bound)} for _ in range(3)]
        for B in [{i for i in range(bound)} for _ in range(3)]
        for C in [{i for i in range(bound)} for _ in range(3)]
    ),
)

# =============================================================================
# Demonstrations: Group Theory Concepts & Conjectures
# =============================================================================

# Define group of order 2
group_order_2 = Concept(
    name="group_order_2",
    description="""The cyclic group of order 2, also known as Z₂ or C₂.
    This is the smallest non-trivial group, with elements {0,1} where:
    - 0 is the identity element
    - 1 is the generator
    - The operation is addition modulo 2
    - Each element is its own inverse
    This group is isomorphic to the multiplicative group {1,-1} and the
    symmetric group S₂.""",
    symbolic_definition=lambda: Group(
        carrier=Set(GroupElementDomain(), {GroupElement(0), GroupElement(1)}),
        op=lambda a, b: GroupElement((a.evaluate() + b.evaluate()) % 2),
        identity=GroupElement(0),
        inverse=lambda a: a,  # Inverses are the same as the elements
    ),
    computational_implementation=lambda: group_order_2[
        "symbolic_definition"
    ](),  # for groups computational definition is the same as symbolic definition
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.GROUP,),
        input_arity=0,
    ),
    lean4_translation=lambda: "ZMod 2",  # Lean 4's built-in cyclic group of order 2
    prolog_translation=lambda: "zmod2",  # Prolog representation
    z3_translation=lambda: "(zmod2)",  # Z3 representation
)

# Define group of order 3
group_order_3 = Concept(
    name="group_order_3",
    description="A group with three elements: the identity and two other elements",
    symbolic_definition=lambda: Group(
        carrier=Set(
            GroupElementDomain(), {GroupElement(0), GroupElement(1), GroupElement(2)}
        ),
        op=lambda a, b: GroupElement((a.evaluate() + b.evaluate()) % 3),
        identity=GroupElement(0),
        inverse=lambda a: GroupElement(
            (3 - a.evaluate()) % 3
        ),  # Inverses are the additive inverses
    ),
    computational_implementation=lambda: group_order_3["symbolic_definition"](),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.GROUP,),
        input_arity=0,
    ),
)

# Define Klein group of order 4
klein_group = Concept(
    name="klein_group",
    description="The Klein group, a group with four elements",
    symbolic_definition=lambda: Group(
        carrier=Set(
            GroupElementDomain(),
            {
                GroupElement([[1, 0], [0, 1]]),
                GroupElement([[1, 0], [0, -1]]),
                GroupElement([[-1, 0], [0, 1]]),
                GroupElement([[-1, 0], [0, -1]]),
            },
        ),
        op=lambda a, b: [
            [
                a.evaluate()[0][0] * b.evaluate()[0][0]
                + a.evaluate()[0][1] * b.evaluate()[1][0],
                a.evaluate()[0][0] * b.evaluate()[0][1]
                + a.evaluate()[0][1] * b.evaluate()[1][1],
            ],
            [
                a.evaluate()[1][0] * b.evaluate()[0][0]
                + a.evaluate()[1][1] * b.evaluate()[1][0],
                a.evaluate()[1][0] * b.evaluate()[0][1]
                + a.evaluate()[1][1] * b.evaluate()[1][1],
            ],
        ],
        identity=GroupElement([[1, 0], [0, 1]]),
        inverse=lambda a: a,  # Inverses are the same as the elements in klein four group
    ),
    computational_implementation=lambda: klein_group["symbolic_definition"](),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.GROUP,),
        input_arity=0,
    ),
)

# Define cyclic group of order 4
cyclic_group_order_4 = Concept(
    name="cyclic_group_order_4",
    description="A cyclic group with four elements: the identity and three other elements",
    symbolic_definition=lambda: Group(
        carrier=Set(
            GroupElementDomain(),
            {GroupElement(0), GroupElement(1), GroupElement(2), GroupElement(3)},
        ),
        op=lambda a, b: GroupElement((a.evaluate() + b.evaluate()) % 4),
        identity=GroupElement(0),
        inverse=lambda a: GroupElement(
            (4 - a.evaluate()) % 4
        ),  # Inverses are the additive inverses
    ),
    computational_implementation=lambda: cyclic_group_order_4["symbolic_definition"](),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.GROUP,),
        input_arity=0,
    ),
)

# Define group cardinality
group_cardinality = Concept(
    name="group_cardinality",
    description=(
        "The cardinality of a group is the number of elements in its carrier (underlying set). "
        "For a group represented as an instance of Group, this is simply the size of its carrier."
    ),
    # Symbolically, we extract the carrier (a Set) from the group and apply SetCardinality.
    symbolic_definition=lambda grp: SetCardinality(grp.carrier),
    # Computationally, we evaluate the carrier to a concrete Python set and take its length.
    computational_implementation=lambda grp: len(grp.carrier.evaluate()),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(ExampleType.GROUP, ExampleType.NUMERIC),
        input_arity=1,
    ),
    lean4_translation=lambda grp: f"|{grp.carrier.to_lean4()}|",
    prolog_translation=lambda grp: f"group_cardinality({grp.carrier.to_prolog()}, Result)",
    z3_translation=lambda grp: f"(cardinality {grp.carrier.to_z3()})",
)

# Define abelian group
is_abelian = Concept(
    name="is_abelian",
    description="A group is abelian if its operation is commutative.",
    symbolic_definition=lambda grp: Forall(
        "a",
        grp.carrier,
        Forall(
            "b",
            grp.carrier,
            Equals(
                grp.op(Var("a"), Var("b")),
                grp.op(Var("b"), Var("a")),
            ),
        ),
    ),
    computational_implementation=lambda grp: all(
        grp.op(a, b) == grp.op(b, a)
        for a in grp.carrier.evaluate()
        for b in grp.carrier.evaluate()
    ),
    example_structure=ExampleStructure(
        concept_type=ConceptType.PREDICATE,
        component_types=(ExampleType.GROUP,),
        input_arity=1,
    ),
)

# Define conjugation by element
conjugation = Concept(
    name="conjugation",
    description=(
        "Conjugation of a group element x by an element g is defined as g * x * g⁻¹. "
        "This operation is fundamental in group theory, capturing how one element 'acts' on another."
    ),
    # Symbolic definition: for a group 'grp', g and x in its carrier, the conjugate is:
    # op(op(g, x), inverse(g))
    symbolic_definition=lambda grp, g, x: ConceptApplication(
        grp.op, ConceptApplication(grp.op, g, x), ConceptApplication(grp.inverse, g)
    ),
    # Computational implementation: perform the operation using the group's op and inverse functions.
    computational_implementation=lambda grp, g, x: grp.op(grp.op(g, x), grp.inverse(g)),
    example_structure=ExampleStructure(
        concept_type=ConceptType.FUNCTION,
        component_types=(
            ExampleType.GROUP,  # group (an instance of Group)
            ExampleType.GROUPELEMENT,  # element g
            ExampleType.GROUPELEMENT,  # element x
            ExampleType.GROUPELEMENT,  # result
        ),
        input_arity=3,
    ),
    lean4_translation=lambda grp, g, x: f"({g} * {x} * {grp.inverse(g)})",
    prolog_translation=lambda grp, g, x: f"conjugate({grp.to_prolog()}, {g}, {x}, Result)",
    z3_translation=lambda grp, g, x: f"(conjugate {grp.to_z3()} {g} {x})",
)

# Define isomorphism of two groups
is_isomorphic = Concept(
    name="is_isomorphic",
    description=(
        "Two groups are isomorphic if there exists a bijective homomorphism between them. "
        "This means there is a structure-preserving map that preserves the group operation "
        "and has both a one-to-one correspondence and maps onto the entire codomain."
    ),
    symbolic_definition=lambda g1, g2: Exists(
        "f",
        FunctionDomain(g1.carrier, g2.carrier),
        And(
            # f is a homomorphism: f(a * b) = f(a) * f(b)
            Forall(
                "a",
                g1.carrier,
                Forall(
                    "b",
                    g1.carrier,
                    Equals(
                        ConceptApplication("f", g1.op(Var("a"), Var("b"))),
                        g2.op(
                            ConceptApplication("f", Var("a")),
                            ConceptApplication("f", Var("b")),
                        ),
                    ),
                ),
            ),
            # f is injective (one-to-one)
            Forall(
                "x",
                g1.carrier,
                Forall(
                    "y",
                    g1.carrier,
                    Implies(
                        Equals(
                            ConceptApplication("f", Var("x")),
                            ConceptApplication("f", Var("y")),
                        ),
                        Equals(Var("x"), Var("y")),
                    ),
                ),
            ),
            # f is surjective (onto)
            Forall(
                "y",
                g2.carrier,
                Exists(
                    "x", g1.carrier, Equals(ConceptApplication("f", Var("x")), Var("y"))
                ),
            ),
        ),
    ),
    example_structure=ExampleStructure(
        concept_type=ConceptType.RELATION,
        component_types=(ExampleType.GROUP, ExampleType.GROUP),
        input_arity=2,
    ),
)

# =============================================================================
# Example Usage and Testing
# =============================================================================

if __name__ == "__main__":

    def test_concept(concept, args, name=None):
        if name is None:
            name = concept.name

        if not isinstance(args, tuple):
            args = (args,)

        print(f"\n=== Testing {name} ===")
        print(
            "Arguments:",
            ", ".join(
                str(arg.value) if isinstance(arg, Nat) else str(arg) for arg in args
            ),
        )

        # Test base symbolic translation
        print("Base translation:")
        base = concept.to_lean4(*args, optimize=False)
        print(f"  {base}")

        # Test optimized translation
        print("Optimized translation:")
        opt = concept.to_lean4(*args, optimize=True)
        print(f"  {opt}")

        # Show that they're different
        if base != opt:
            print("✓ Base and optimized translations differ as expected")
        else:
            print("! Base and optimized translations are the same")

        # Test computation if all arguments are concrete
        try:
            if all(hasattr(arg, "evaluate") for arg in args):
                result = concept.compute(*(arg.evaluate() for arg in args))
                print(f"Computed result: {result}")
        except Exception as e:
            print(f"Computation failed: {e}")

    # Test cases
    six = Nat(6)
    two = Nat(2)
    three = Nat(3)
    four = Nat(4)
    five = Nat(5)
    x = Var("x")

    # Test basic arithmetic with concrete values
    test_concept(addition, (two, three))
    test_concept(multiplication, (two, three))

    # Test predicates with concrete values
    test_concept(divides, (two, six))
    test_concept(less_than, (two, six))
    test_concept(is_even, six)

    # Test with symbolic variables
    test_concept(addition, (x, two), "addition with symbolic")
    test_concept(is_even, x, "is_even with symbolic")

    # Test nested concepts
    test_concept(proper_divisors, six)
    test_concept(is_perfect, six)
    test_concept(is_prime, Nat(7))

    # Test comparison operators
    print("\n=== Testing Comparison Operators ===")
    print("Testing various comparisons between 2 and 3")
    test_concept(less_than, (two, three))
    test_concept(leq_than, (two, three))
    test_concept(greater_than, (three, two))
    test_concept(geq_than, (three, two))

    # Test equality cases
    print("\nTesting equality cases with leq_than")
    test_concept(leq_than, (two, two))
    test_concept(geq_than, (two, two))

    # Test transitivity
    print("\nTesting transitivity with 2 ≤ 3 ≤ 4")
    test_concept(leq_than, (two, three))
    test_concept(leq_than, (three, four))
    test_concept(leq_than, (two, four))

    # Test gcd and lcm with various inputs
    print("\n=== Testing GCD and LCM ===")
    # Test with numbers having common factors
    twelve = Nat(12)
    eighteen = Nat(18)
    print("Testing gcd(12, 18) and lcm(12, 18)")
    test_concept(gcd, (twelve, eighteen))
    test_concept(lcm, (twelve, eighteen))

    # Test with coprime numbers
    seven = Nat(7)
    print("\nTesting gcd(7, 18) and lcm(7, 18) - coprime numbers")
    test_concept(gcd, (seven, eighteen))
    test_concept(lcm, (seven, eighteen))

    # Test with equal numbers
    print("\nTesting gcd(6, 6) and lcm(6, 6) - equal numbers")
    test_concept(gcd, (six, six))
    test_concept(lcm, (six, six))

    # Test with one number being a multiple of the other
    print("\nTesting gcd(2, 6) and lcm(2, 6) - one divides the other")
    test_concept(gcd, (two, six))
    test_concept(lcm, (two, six))

    # Test is_prime with detailed variable tracking
    print("\n=== Testing is_prime with variable tracking ===")
    print("Testing is_prime(7) - a prime number")

    # Create a context to track variables
    ctx = Context()

    # Test without optimization (using symbolic definition)
    print("\nBase translation (with context):")
    base = is_prime.to_lean4(seven, optimize=False, ctx=ctx)
    print(f"  {base}")

    # Reset context and test with optimization
    ctx = Context()
    print("\nOptimized translation (with context):")
    opt = is_prime.to_lean4(seven, optimize=True, ctx=ctx)
    print(f"  {opt}")

    # Test with a composite number
    print("\nTesting is_prime(6) - a composite number")
    six = Nat(6)

    # Reset context and test without optimization
    ctx = Context()
    print("\nBase translation (with context):")
    base = is_prime.to_lean4(six, optimize=False, ctx=ctx)
    print(f"  {base}")

    # Reset context and test with optimization
    ctx = Context()
    print("\nOptimized translation (with context):")
    opt = is_prime.to_lean4(six, optimize=True, ctx=ctx)
    print(f"  {opt}")

    # Test computation
    print("\nComputed results:")
    print(f"is_prime(7) = {is_prime.compute(7)}")
    print(f"is_prime(6) = {is_prime.compute(6)}")

    # Test example management
    print("\n=== Testing Example Management ===")

    # Test addition examples
    print("\nTesting addition examples:")
    addition.add_example((2, 3, 5))  # Valid example: 2 + 3 = 5
    addition.add_example((3, 4, 7))  # Valid example: 3 + 4 = 7
    try:
        addition.add_example((2, 3, 6))  # Invalid example - wrong result
        print("✗ Failed to catch invalid addition example")
    except ValueError:
        print("✓ Caught invalid addition example")

    try:
        addition.add_example((2, 3))  # Invalid example - wrong tuple size
        print("✗ Failed to catch wrong tuple size")
    except TypeError:
        print("✓ Caught wrong tuple size")

    # Test multiplication examples
    print("\nTesting multiplication examples:")
    multiplication.add_example((2, 3, 6))  # Valid example: 2 * 3 = 6
    multiplication.add_example((3, 4, 12))  # Valid example: 3 * 4 = 12
    try:
        multiplication.add_example((2, 3, 7))  # Invalid example - wrong result
        print("✗ Failed to catch invalid multiplication example")
    except ValueError:
        print("✓ Caught invalid multiplication example")

    try:
        multiplication.add_example((2, 3))  # Invalid example - wrong tuple size
        print("✗ Failed to catch wrong tuple size")
    except TypeError:
        print("✓ Caught wrong tuple size")

    # Test is_prime examples
    print("\nTesting is_prime examples:")
    is_prime.add_example((7,))  # Valid example
    is_prime.add_example((11,))  # Valid example
    is_prime.add_nonexample((1,))  # Valid nonexample
    is_prime.add_nonexample((4,))  # Valid nonexample

    try:
        is_prime.add_example((4,))  # Invalid example - not prime
        print("✗ Failed to catch non-prime example")
    except ValueError:
        print("✓ Caught non-prime example")

    # Test is_perfect examples
    print("\nTesting is_perfect examples:")
    is_perfect.add_example(
        (6,)
    )  # Valid example - sum of proper divisors (1+2+3) equals 6
    is_perfect.add_example(
        (28,)
    )  # Valid example - sum of proper divisors (1+2+4+7+14) equals 28
    is_perfect.add_nonexample(
        (10,)
    )  # Valid nonexample - sum of proper divisors (1+2+5) doesn't equal 10

    try:
        is_perfect.add_example((10,))  # Invalid example - not perfect
        print("✗ Failed to catch non-perfect number")
    except ValueError:
        print("✓ Caught non-perfect number")

    print("\nExample management tests completed successfully.")

    # Test set theory concepts
    print("\n=== Testing Set Theory Concepts ===")

    # Create some test sets
    set1 = {1, 2, 3}
    set2 = {2, 3, 4}
    set3 = {3, 4, 5}
    set4 = {2, 3}  # subset of set1 and set2
    set5 = {1, 2, 3, 4, 5}  # superset of all other sets

    # Test set membership
    print("\nTesting set membership:")
    print(f"2 ∈ {set1} = {2 in set1}")
    print(f"5 ∈ {set1} = {5 in set1}")

    # Test set operations
    print("\nTesting set operations:")
    print(f"{set1} ∪ {set2} = {set_union.compute(set1, set2)}")
    print(f"{set1} ∩ {set2} = {set_intersection.compute(set1, set2)}")
    print(f"{set1} \\ {set2} = {set_difference.compute(set1, set2)}")
    print(f"{set1} △ {set2} = {symmetric_difference.compute(set1, set2)}")

    # Test subset relationships
    print("\nTesting subset relationships:")
    print(f"{set4} ⊆ {set1} = {subset.compute(set4, set1)}")  # True
    print(f"{set4} ⊆ {set2} = {subset.compute(set4, set2)}")  # True
    print(f"{set1} ⊆ {set5} = {subset.compute(set1, set5)}")  # True
    print(f"{set1} ⊆ {set2} = {subset.compute(set1, set2)}")  # False

    # Test subset with empty set and self
    empty_set = set()
    print("\nTesting subset with empty set and self:")
    print(
        f"∅ ⊆ {set1} = {subset.compute(empty_set, set1)}"
    )  # True (empty set is subset of all sets)
    print(
        f"{set1} ⊆ {set1} = {subset.compute(set1, set1)}"
    )  # True (every set is subset of itself)
    print(f"{set1} ⊆ ∅ = {subset.compute(set1, empty_set)}")  # False

    # Test subset symbolic representation
    print("\nTesting subset symbolic representation:")
    ctx = Context()
    print("Subset translation (Lean4):")
    print(subset.to_lean4(set1, set2, optimize=True, ctx=ctx))
    print("Subset translation (Prolog):")
    print(subset.to_prolog(set1, set2, optimize=True, ctx=ctx))
    print("Subset translation (Z3):")
    print(subset.to_z3(set1, set2, optimize=True, ctx=ctx))

    # Test power set
    print("\nTesting power set:")
    small_set = {1, 2}  # Use a small set to demonstrate power set
    power_set_result = power_set.compute(small_set)
    print(f"𝒫({small_set}) = {power_set_result}")

    # Verify properties of power set
    print("\nVerifying power set properties:")
    # Check that empty set is in power set
    print(f"∅ ∈ 𝒫({small_set}) = {frozenset() in power_set_result}")
    # Check that original set is in power set
    print(f"{small_set} ∈ 𝒫({small_set}) = {frozenset(small_set) in power_set_result}")
    # Check cardinality (should be 2^n where n is size of original set)
    print(f"|𝒫({small_set})| = {len(power_set_result)} (should be {2**len(small_set)})")

    # Test power set symbolic representation
    print("\nTesting power set symbolic representation:")
    ctx = Context()
    print("Power set translation (Lean4):")
    print(power_set.to_lean4(small_set, optimize=True, ctx=ctx))
    print("Power set translation (Prolog):")
    print(power_set.to_prolog(small_set, optimize=True, ctx=ctx))
    print("Power set translation (Z3):")
    print(power_set.to_z3(small_set, optimize=True, ctx=ctx))

    # Test distributivity conjecture
    print("\nTesting distributivity of union over intersection:")
    result = distributivity_union_over_intersection.compute()
    print(f"Conjecture holds for small sets: {result}")

    # Test translations
    print("\nTesting set operation translations:")
    ctx = Context()
    print("Union translation (Lean4):")
    print(set_union.to_lean4(set1, set2, optimize=True, ctx=ctx))
    print("Intersection translation (Prolog):")
    print(set_intersection.to_prolog(set1, set2, optimize=True, ctx=ctx))
    print("Set difference translation (Z3):")
    print(set_difference.to_z3(set1, set2, optimize=True, ctx=ctx))

# =============================================================================
# Tests
# =============================================================================


def test_basic_arithmetic():
    """Test basic arithmetic operations with concrete values."""
    two = Nat(2)
    three = Nat(3)

    # Test addition
    result = addition.compute(2, 3)
    assert result == 5

    # Test multiplication
    result = multiplication.compute(2, 3)
    assert result == 6


def test_predicates():
    """Test basic predicates with concrete values."""
    # Test divides
    assert divides.compute(2, 6) == True
    assert divides.compute(3, 7) == False

    # Test less_than
    assert less_than.compute(2, 6) == True
    assert less_than.compute(6, 2) == False

    # Test is_even
    assert is_even.compute(6) == True
    assert is_even.compute(7) == False


def test_prime_numbers():
    """Test prime number related functions."""
    # Test is_prime
    assert is_prime.compute(7) == True
    assert is_prime.compute(6) == False
    assert is_prime.compute(11) == True
    assert is_prime.compute(1) == False


def test_gcd_lcm():
    """Test GCD and LCM computations."""
    # Test GCD
    assert gcd.compute(12, 18) == 6
    assert gcd.compute(7, 18) == 1
    assert gcd.compute(6, 6) == 6

    # Test LCM
    assert lcm.compute(12, 18) == 36
    assert lcm.compute(7, 18) == 126
    assert lcm.compute(6, 6) == 6


def test_set_operations():
    """Test set operations."""
    set1 = {1, 2, 3}
    set2 = {2, 3, 4}

    # Test union
    assert set_union.compute(set1, set2) == {1, 2, 3, 4}

    # Test intersection
    assert set_intersection.compute(set1, set2) == {2, 3}

    # Test difference
    assert set_difference.compute(set1, set2) == {1}

    # Test subset relationships
    set4 = {2, 3}
    assert subset.compute(set4, set1) == True
    assert subset.compute(set1, set2) == False


def test_example_management():
    """Test example management functionality."""
    # Test addition examples
    addition.add_example((2, 3, 5))  # Valid example: 2 + 3 = 5
    addition.add_example((3, 4, 7))  # Valid example: 3 + 4 = 7

    try:
        addition.add_example((2, 3, 6))  # Invalid example - wrong result
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

    # Test is_prime examples
    is_prime.add_example(7)  # Valid example
    is_prime.add_example(11)  # Valid example
    is_prime.add_nonexample(1)  # Valid nonexample
    is_prime.add_nonexample(4)  # Valid nonexample

    try:
        is_prime.add_example(4)  # Invalid example - not prime
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


# TODO(George; 2/12): This is a basic implementation of Z3 for finding examples of primes.
# We need to identify the best way to do counterexample synthesis/proof finding here.
def test_z3_prime_examples():
    """Test using Z3 to find prime and non-prime numbers and add them as examples."""
    from z3 import Int, Solver, Not, And, Or, Exists, ForAll

    print("\nTesting Z3 prime number example generation:")

    # Create Z3 solver
    s = Solver()
    n = Int("n")

    print("\nDefining primality in Z3:")
    print("A number n is prime if:")
    print("1. n > 1")
    print("2. For all k between 1 and n:")
    print("   If k divides n, then k must be either 1 or n")

    # Define primality using Z3's quantifiers and arithmetic:
    # n is prime if:
    # 1. n > 1
    # 2. For all k between 1 and n, if k divides n then k must be 1 or n
    k = Int("k")
    divides = n % k == 0  # k divides n
    z3_is_prime = And(
        n > 1,
        ForAll(
            k,
            Implies(
                And(k > 0, k <= n),  # For all k in range [1, n]
                Implies(
                    divides,  # If k divides n
                    Or(k == 1, k == n),  # Then k must be 1 or n
                ),
            ),
        ),
    )

    print("\nLooking for a prime number with constraints:")
    print("- Using Z3's definition of primality")
    print("- n < 100 (for reasonable bounds)")

    # Add constraints
    s.add(z3_is_prime)  # Must be prime by our definition
    s.add(n < 100)  # Reasonable upper bound

    # Find a prime number
    print("\nChecking satisfiability for prime...")
    if s.check().r == 1:  # 1 means satisfiable
        m = s.model()
        prime_value = m[n].as_long()
        print(f"Z3 found prime number: {prime_value}")
        print(
            f"Verifying {prime_value} is prime using our computational implementation..."
        )
        is_prime.add_example(prime_value)
        assert is_prime.verify_example(prime_value)
        print(f"✓ Verified {prime_value} is prime")
    else:
        print("No solution found for prime number")

    # Reset solver and find a non-prime
    s.reset()

    print("\nLooking for a non-prime number with constraints:")
    print("- Must have a proper divisor (not 1 or itself)")
    print("- n > 1 (to avoid trivial cases)")
    print("- n < 100 (for reasonable bounds)")

    # For non-prime numbers, we can use a simpler definition:
    # There exists a k between 1 and n that divides n and is not 1 or n
    z3_is_composite = And(n > 1, Exists(k, And(k > 1, k < n, divides)))  # k divides n

    # Add constraints for non-prime
    s.add(z3_is_composite)  # Must be composite
    s.add(n < 100)  # Reasonable bound

    print("\nChecking satisfiability for non-prime...")
    if s.check().r == 1:
        m = s.model()
        non_prime_value = m[n].as_long()
        print(f"Z3 found non-prime number: {non_prime_value}")
        print(
            f"Verifying {non_prime_value} is not prime using our computational implementation..."
        )
        is_prime.add_nonexample(non_prime_value)
        assert not is_prime.verify_example(non_prime_value)
        print(f"✓ Verified {non_prime_value} is not prime")
    else:
        print("No solution found for non-prime number")
