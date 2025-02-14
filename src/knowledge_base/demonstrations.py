"""
This module implements concrete mathematical concepts and demonstrations using the expression framework.

It contains implementations of:
- Basic arithmetic operations (addition, multiplication)
- Number theory concepts (divisibility, primality, perfect numbers)
- Comparison operators (less than, greater than, etc.)
- Set theory operations (union, intersection, power set)
- Mathematical conjectures (infinitude of primes, twin prime conjecture)
- TODO(George; 2/12): Add concepts for group theory eventually.

Each concept is defined with:
- Symbolic representation using the expression framework
- Computational implementation for concrete evaluation
- Translation rules for different target languages (Lean 4, Prolog, Z3)
- Example management and testing infrastructure

The module also includes comprehensive tests and demonstrations that can be run directly.
"""

from typing import List, Union, Optional, Any, Tuple, Set
from .expressions import (
    Expression,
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
)
from .entities import (
    Concept,
    ExampleType,
    Example,
    Conjecture,
    ConceptApplication,
    Context,
)

# =============================================================================
# Arithmetic/Number Theory Concepts & Conjectures
# =============================================================================

addition = Concept(
    name="addition",
    description="Addition of natural numbers defined by repeated succession",
    symbolic_definition=lambda a, b: Fold(b, a, Lambda("x", Succ(PropVar("x")))),
    computational_implementation=lambda a, b: a + b,
    example_type=ExampleType.is_tuple_type(
        ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC
    ),
    lean4_translation=lambda a, b: f"({a} + {b})",
    prolog_translation=lambda a, b: f"plus({a}, {b}, Result)",
    z3_translation=lambda a, b: f"(+ {a} {b})",
)

multiplication = Concept(
    name="multiplication",
    description="Multiplication of natural numbers defined by repeated addition",
    symbolic_definition=lambda a, b: Fold(
        b, Zero(), Lambda("x", addition(PropVar("x"), a))
    ),
    computational_implementation=lambda a, b: a * b,
    example_type=ExampleType.is_tuple_type(
        ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC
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
        "n", NatDomain(), Equals(b, multiplication(a, PropVar("n")))
    ),
    computational_implementation=lambda a, b: b % a == 0,
    example_type=ExampleType.NUMERIC,
    lean4_translation=lambda a, b: f"(∃ n : ℕ, {b} = {a} * n)",
    prolog_translation=lambda a, b: f"(0 is {b} mod {a})",
    z3_translation=lambda a, b: f"(exists ((n Int)) (= {b} (* {a} n)))",
)

less_than = Concept(
    name="less_than",
    description="a < b if there exists m such that b = a + succ(m)",
    symbolic_definition=lambda a, b: Exists(
        "m", NatDomain(), Equals(b, addition(a, Succ(PropVar("m"))))
    ),
    computational_implementation=lambda a, b: a < b,
    example_type=ExampleType.NUMERIC,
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
                    ConceptApplication(divides, PropVar("d"), n),
                    ConceptApplication(less_than, Zero(), PropVar("d")),
                ),
                ConceptApplication(less_than, PropVar("d"), n),
            ),
        ),
    ),
    computational_implementation=lambda n: {i for i in range(1, n) if n % i == 0},
    example_type=ExampleType.is_tuple_type(ExampleType.NUMERIC, ExampleType.SET),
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
                    predicate=Lambda("k", ConceptApplication(divides, PropVar("k"), n)),
                )
            ),
            Nat(2),
        ),
    ),
    computational_implementation=lambda n: n > 1
    and all(n % i != 0 for i in range(2, int(n**0.5) + 1)),
)

is_perfect = Concept(
    name="is_perfect",
    description="A number that equals the sum of its proper divisors",
    symbolic_definition=lambda n: Equals(
        n, SetSum(ConceptApplication(proper_divisors, n))
    ),
    computational_implementation=lambda n: n
    == sum(i for i in range(1, n) if n % i == 0),
)

is_even = Concept(
    name="is_even",
    description="A number divisible by 2",
    symbolic_definition=lambda n: ConceptApplication(divides, Nat(2), n),
    computational_implementation=lambda n: n % 2 == 0,
)

leq_than = Concept(
    name="leq_than",
    description="a ≤ b if there exists m such that b = a + m",
    symbolic_definition=lambda a, b: Exists(
        "m", NatDomain(), Equals(b, addition(a, PropVar("m")))
    ),
    computational_implementation=lambda a, b: a <= b,
    lean4_translation=lambda a, b, ctx=None: f"({a} ≤ {b})",
    prolog_translation=lambda a, b: f"({a} =< {b})",
    z3_translation=lambda a, b: f"(<= {a} {b})",
)

greater_than = Concept(
    name="greater_than",
    description="a > b if not (a ≤ b)",
    symbolic_definition=lambda a, b: Not(ConceptApplication(leq_than, a, b)),
    computational_implementation=lambda a, b: a > b,
    lean4_translation=lambda a, b: f"({a} > {b})",
    prolog_translation=lambda a, b: f"({a} > {b})",
    z3_translation=lambda a, b: f"(> {a} {b})",
)

geq_than = Concept(
    name="geq_than",
    description="a ≥ b if not (a < b)",
    symbolic_definition=lambda a, b: Not(ConceptApplication(less_than, a, b)),
    computational_implementation=lambda a, b: a >= b,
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
                ConceptApplication(divides, PropVar("d"), a),
                ConceptApplication(divides, PropVar("d"), b),
            ),
            Forall(
                "k",
                NatDomain(),
                Implies(
                    And(
                        ConceptApplication(divides, PropVar("k"), a),
                        ConceptApplication(divides, PropVar("k"), b),
                    ),
                    ConceptApplication(leq_than, PropVar("k"), PropVar("d")),
                ),
            ),
        ),
    ),
    computational_implementation=lambda a, b: b if a == 0 else gcd.compute(b % a, a),
    example_type=ExampleType.NUMERIC,
)

lcm = Concept(
    name="lcm",
    description="Least common multiple - smallest number divisible by both inputs",
    symbolic_definition=lambda a, b: Lambda(
        "l",
        And(
            And(
                ConceptApplication(divides, a, PropVar("l")),
                ConceptApplication(divides, b, PropVar("l")),
            ),
            Forall(
                "k",
                NatDomain(),
                Implies(
                    And(
                        ConceptApplication(divides, a, PropVar("k")),
                        ConceptApplication(divides, b, PropVar("k")),
                    ),
                    ConceptApplication(leq_than, PropVar("l"), PropVar("k")),
                ),
            ),
        ),
    ),
    computational_implementation=lambda a, b: abs(a * b) // gcd.compute(a, b),
)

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
                ConceptApplication(greater_than, PropVar("p"), PropVar("n")),
                ConceptApplication(is_prime, PropVar("p")),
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
                ConceptApplication(greater_than, PropVar("p"), PropVar("n")),
                And(
                    ConceptApplication(is_prime, PropVar("p")),
                    ConceptApplication(is_prime, Apply(addition, PropVar("p"), Nat(2))),
                ),
            ),
        ),
    ),
    computational_implementation=lambda bound=1000: any(
        is_prime.compute(p) and is_prime.compute(p + 2) for p in range(bound)
    ),
)

goldbach_conjecture = Conjecture(
    name="goldbach_conjecture",
    description="Every even integer greater than 2 can be expressed as the sum of two prime numbers",
    symbolic_definition=lambda: Forall(
        "n",
        NatDomain(),
        Implies(
            And(
                ConceptApplication(greater_than, PropVar("n"), Nat(2)),
                ConceptApplication(is_even, PropVar("n")),
            ),
            Exists(
                "p1",
                NatDomain(),
                Exists(
                    "p2",
                    NatDomain(),
                    And(
                        And(
                            ConceptApplication(is_prime, PropVar("p1")),
                            ConceptApplication(is_prime, PropVar("p2")),
                        ),
                        Equals(
                            PropVar("n"),
                            ConceptApplication(addition, PropVar("p1"), PropVar("p2")),
                        ),
                    ),
                ),
            ),
        ),
    ),
    computational_implementation=lambda bound=1000: all(
        any(is_prime.compute(p) and is_prime.compute(n - p) for p in range(2, n))
        for n in range(4, bound, 2)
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
                        PropVar("A"),
                        ConceptApplication(
                            set_intersection, PropVar("B"), PropVar("C")
                        ),
                    ),
                    ConceptApplication(
                        set_intersection,
                        ConceptApplication(set_union, PropVar("A"), PropVar("B")),
                        ConceptApplication(set_union, PropVar("A"), PropVar("C")),
                    ),
                ),
            ),
        ),
    ),
    computational_implementation=lambda bound=10: all(
        set().union(A, B.intersection(C))
        == set().union(A, B).intersection(set().union(A, C))
        for n in range(1, bound)
        for A in [set(range(i)) for i in range(n)]
        for B in [set(range(i)) for i in range(n)]
        for C in [set(range(i)) for i in range(n)]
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
        predicate=Lambda("x", Or(In(PropVar("x"), A), In(PropVar("x"), B))),
    ),
    computational_implementation=lambda A, B: A.union(B),
    example_type=ExampleType.is_tuple_type(
        ExampleType.SET, ExampleType.SET, ExampleType.SET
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
        predicate=Lambda("x", And(In(PropVar("x"), A), In(PropVar("x"), B))),
    ),
    computational_implementation=lambda A, B: A.intersection(B),
    example_type=ExampleType.is_tuple_type(
        ExampleType.SET, ExampleType.SET, ExampleType.SET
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
        predicate=Lambda("x", And(In(PropVar("x"), A), Not(In(PropVar("x"), B)))),
    ),
    computational_implementation=lambda A, B: A.difference(B),
    example_type=ExampleType.is_tuple_type(
        ExampleType.SET, ExampleType.SET, ExampleType.SET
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
                And(In(PropVar("x"), A), Not(In(PropVar("x"), B))),
                And(In(PropVar("x"), B), Not(In(PropVar("x"), A))),
            ),
        ),
    ),
    computational_implementation=lambda A, B: A.symmetric_difference(B),
    example_type=ExampleType.is_tuple_type(
        ExampleType.SET, ExampleType.SET, ExampleType.SET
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
        "x", A.domain, Implies(In(PropVar("x"), A), In(PropVar("x"), B))
    ),
    computational_implementation=lambda A, B: A.issubset(B),
    example_type=ExampleType.is_tuple_type(ExampleType.SET, ExampleType.SET),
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
        predicate=Lambda("B", ConceptApplication(subset, PropVar("B"), A)),
    ),
    computational_implementation=lambda A: {
        frozenset(x for j, x in enumerate(A) if i & (1 << j))
        for i in range(1 << len(A))
    },
    example_type=ExampleType.is_tuple_type(
        ExampleType.SET, ExampleType.SET
    ),  # Input is a set, output is a set (of sets)
)


# =============================================================================
# Demonstrations: Group Theory Concepts & Conjectures
# =============================================================================

# Define group
group = Concept(
    name="group",
    description="A set G with a binary operation * that satisfies closure, associativity, identity, and invertibility",
    symbolic_definition=lambda G, op: And(
        # Closure: ∀ a, b ∈ G, a * b ∈ G
        Forall(
            "a",
            G.domain,
            Forall("b", G.domain, In(Apply(op, PropVar("a"), PropVar("b")), G)),
        ),
        And(
            # Associativity: ∀ a, b, c ∈ G, (a * b) * c = a * (b * c)
            Forall(
                "a",
                G.domain,
                Forall(
                    "b",
                    G.domain,
                    Forall(
                        "c",
                        G.domain,
                        Equals(
                            Apply(
                                op, Apply(op, PropVar("a"), PropVar("b")), PropVar("c")
                            ),
                            Apply(
                                op, PropVar("a"), Apply(op, PropVar("b"), PropVar("c"))
                            ),
                        ),
                    ),
                ),
            ),
            And(
                # Identity: ∃ e ∈ G, ∀ a ∈ G, a * e = e * a = a
                Exists(
                    "e",
                    G.domain,
                    And(
                        Forall(
                            "a",
                            G.domain,
                            And(
                                Equals(
                                    Apply(op, PropVar("a"), PropVar("e")), PropVar("a")
                                ),
                                Equals(
                                    Apply(op, PropVar("e"), PropVar("a")), PropVar("a")
                                ),
                            ),
                        ),
                        # Invertibility: ∀ a ∈ G, ∃ b ∈ G, a * b = b * a = e
                        Forall(
                            "a",
                            G.domain,
                            Exists(
                                "b",
                                G.domain,
                                And(
                                    Equals(
                                        Apply(op, PropVar("a"), PropVar("b")),
                                        PropVar("e"),
                                    ),
                                    Equals(
                                        Apply(op, PropVar("b"), PropVar("a")),
                                        PropVar("e"),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    ),
    computational_implementation=lambda G, op, e: all(
        op(a, b) in G
        and e in G
        and op(op(a, b), c) == op(a, op(b, c))
        and op(a, e) == a
        and op(e, a) == a
        and any(op(a, b) == e and op(b, a) == e for b in G)
        for a in G
        for b in G
        for c in G
    ),
    example_type=ExampleType.is_tuple_type(ExampleType.SET, ExampleType.FUNCTION),
)

# Define abelian group
abelian_group = Concept(
    name="abelian_group",
    description="An abelian group is a group whose binary operation is commutative.",
    symbolic_definition=lambda G, op: And(
        # Must be a group...
        group.symbolic_definition(G, op),
        # ...and the operation is commutative: ∀ a, b ∈ G, a * b = b * a
        Forall(
            "a",
            G.domain,
            Forall(
                "b",
                G.domain,
                Equals(
                    Apply(op, PropVar("a"), PropVar("b")),
                    Apply(op, PropVar("b"), PropVar("a")),
                ),
            ),
        ),
    ),
    computational_implementation=lambda G, op: (
        group.computational_implementation(G, op)
        and all(op(a, b) == op(b, a) for a in G for b in G)
    ),
    example_type=ExampleType.is_tuple_type(ExampleType.SET, ExampleType.FUNCTION),
)

subgroup = Concept(
    name="subgroup",
    description="A subgroup H of a group G is a subset of G that forms a group under the same binary operation.",
    symbolic_definition=lambda G, H, op: And(
        # H is a subset of G
        subset.symbolic_definition(H, G),
        # H with op must itself satisfy the group axioms
        group.symbolic_definition(H, op),
    ),
    computational_implementation=lambda G, H, op: (
        subset.computational_implementation(H, G)
        and group.computational_implementation(H, op)
    ),
    example_type=ExampleType.is_tuple_type(
        ExampleType.SET, ExampleType.SET, ExampleType.FUNCTION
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
    x = PropVar("x")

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
    is_prime.add_example(7)  # Valid example
    is_prime.add_example(11)  # Valid example
    is_prime.add_nonexample(1)  # Valid nonexample
    is_prime.add_nonexample(4)  # Valid nonexample

    try:
        is_prime.add_example(4)  # Invalid example - not prime
        print("✗ Failed to catch non-prime example")
    except ValueError:
        print("✓ Caught non-prime example")

    # Test is_perfect examples
    print("\nTesting is_perfect examples:")
    is_perfect.add_example(6)  # Valid example - sum of proper divisors (1+2+3) equals 6
    is_perfect.add_example(
        28
    )  # Valid example - sum of proper divisors (1+2+4+7+14) equals 28
    is_perfect.add_nonexample(
        10
    )  # Valid nonexample - sum of proper divisors (1+2+5) doesn't equal 10

    try:
        is_perfect.add_example(10)  # Invalid example - not perfect
        print("✗ Failed to catch non-perfect number")
    except ValueError:
        print("✓ Caught non-perfect number")

    # Test example verification with timeout
    print("\nTesting example verification timeout:")

    def slow_verify(x):
        import time

        time.sleep(2)  # Sleep for 2 seconds
        return True

    try:
        # This should proceed without verification due to timeout
        is_prime.examples.add(Example(11, ExampleType.NUMERIC, True), slow_verify)
        print("✓ Handled verification timeout gracefully")
    except TimeoutError:
        print("✗ Failed to handle verification timeout")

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
