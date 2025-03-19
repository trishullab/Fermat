Demonstrations
==============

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

.. contents:: Table of Contents
   :local:
   :depth: 2


Other Concepts
--------------

``addition``
~~~~~~~~~~~~

**Description**: Addition of natural numbers defined by repeated succession

----

``conjugation``
~~~~~~~~~~~~~~~

**Description**: Conjugation of a group element x by an element g is defined as g * x * g⁻¹. This operation is fundamental in group theory, capturing how one element 'acts' on another.

----

``distributivity_union_over_intersection``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Description**: Union distributes over intersection: A ∪ (B ∩ C) = (A ∪ B) ∩ (A ∪ C)

----

``divides``
~~~~~~~~~~~

**Description**: a divides b if there exists n such that b = a*n

----

``gcd``
~~~~~~~

**Description**: Greatest common divisor - largest number that divides both inputs

----

``geq_than``
~~~~~~~~~~~~

**Description**: a ≥ b if not (a < b)

----

``goldbach_conjecture``
~~~~~~~~~~~~~~~~~~~~~~~

**Description**: Every even integer greater than 2 can be expressed as the sum of two primes

----

``greater_than``
~~~~~~~~~~~~~~~~

**Description**: a > b if not (a ≤ b)

----

``group_cardinality``
~~~~~~~~~~~~~~~~~~~~~

**Description**: The cardinality of a group is the number of elements in its carrier (underlying set). For a group represented as an instance of Group, this is simply the size of its carrier.

----

``infinitude_of_primes``
~~~~~~~~~~~~~~~~~~~~~~~~

**Description**: For every natural number n, there exists a prime number greater than n

----

``is_abelian``
~~~~~~~~~~~~~~

**Description**: A group is abelian if its operation is commutative.

----

``is_even``
~~~~~~~~~~~

**Description**: A number divisible by 2

----

``is_odd``
~~~~~~~~~~

**Description**: Tests if a number is not divisible by 2

----

``is_perfect``
~~~~~~~~~~~~~~

**Description**: A number that equals the sum of its proper divisors

----

``is_prime``
~~~~~~~~~~~~

**Description**: A number greater than 1 whose number of divisors is exactly 2

----

``lcm``
~~~~~~~

**Description**: Least common multiple - smallest number divisible by both inputs

----

``leq_than``
~~~~~~~~~~~~

**Description**: a ≤ b if there exists m such that b = a + m

----

``less_than``
~~~~~~~~~~~~~

**Description**: a < b if there exists m such that b = a + succ(m)

----

``multiplication``
~~~~~~~~~~~~~~~~~~

**Description**: Multiplication of natural numbers defined by repeated addition

----

``power_set``
~~~~~~~~~~~~~

**Description**: Power set of A (𝒫(A)) is the set of all subsets of A

----

``proper_divisors``
~~~~~~~~~~~~~~~~~~~

**Description**: The set of proper divisors of n (positive divisors less than n)

----

``set_difference``
~~~~~~~~~~~~~~~~~~

**Description**: Set difference (A \ B) = {x | x ∈ A ∧ x ∉ B}

----

``set_intersection``
~~~~~~~~~~~~~~~~~~~~

**Description**: Intersection of two sets (A ∩ B) = {x | x ∈ A ∧ x ∈ B}

----

``set_union``
~~~~~~~~~~~~~

**Description**: Union of two sets (A ∪ B) = {x | x ∈ A ∨ x ∈ B}

----

``subset``
~~~~~~~~~~

**Description**: A is a subset of B (A ⊆ B) if every element of A is in B

----

``symmetric_difference``
~~~~~~~~~~~~~~~~~~~~~~~~

**Description**: Symmetric difference of two sets (A △ B) = {x | (x ∈ A ∧ x ∉ B) ∨ (x ∈ B ∧ x ∉ A)}

----

``twin_prime_conjecture``
~~~~~~~~~~~~~~~~~~~~~~~~~

**Description**: There are infinitely many pairs of prime numbers that differ by 2

