"""
This module defines the core expression classes for representing mathematical concepts and formulas.

It provides a rich hierarchy of expression types including:
- Base Expression class and Context for variable tracking
- Propositional logic (And, Or, Not, Implies)
- First-order logic quantifiers (Forall, Exists)
- Set theory operations and predicates
- Natural number arithmetic
- Lambda calculus and function application
- Equality relations

Each expression type supports translation to multiple target languages:
- Lean 4 theorem prover
- Prolog logic programming
- Z3 SMT solver

The expressions defined here form the foundation for defining and manipulating
mathematical concepts in the knowledge base.
"""

from abc import ABC, abstractmethod
from typing import List, Union, Optional, Any, Tuple, TYPE_CHECKING
import re

if TYPE_CHECKING:
    from .entities import Entity

# =============================================================================
# Base Class for All Expressions
# =============================================================================


class Context:
    """Tracks bound variables and other context during expression manipulation"""

    def __init__(self):
        self.bound_vars = set()
        self.var_counter = {}  # Maps base names to count of usage

    def is_bound(self, var: str) -> bool:
        return var in self.bound_vars

    def add_bound_var(self, var: str):
        self.bound_vars.add(var)

    def remove_bound_var(self, var: str):
        self.bound_vars.remove(var)

    def get_fresh_var(self, base: str) -> str:
        """Returns a fresh variable name based on the base name"""
        count = self.var_counter.get(base, 0)
        self.var_counter[base] = count + 1
        if count == 0:
            return base
        return f"{base}_{count}"


class Expression(ABC):
    @abstractmethod
    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Return a Lean 4 representation."""
        pass

    @abstractmethod
    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Return a Prolog representation."""
        pass

    @abstractmethod
    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Return a Z3 (Python API or SMT-LIB) representation."""
        pass


class ConceptApplication(Expression):
    """Represents application of a mathematical concept"""

    def __init__(self, concept: "Entity", *args):
        self.concept = concept
        self.args = args

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._lean4:
            translated_args = [
                arg.to_lean4(optimize, ctx) if isinstance(arg, Expression) else str(arg)
                for arg in self.args
            ]
            return self.concept._lean4(*translated_args)
        return self.concept.symbolic(*self.args).to_lean4(optimize, ctx)

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._prolog:
            translated_args = [
                (
                    arg.to_prolog(optimize, ctx)
                    if isinstance(arg, Expression)
                    else str(arg)
                )
                for arg in self.args
            ]
            return self.concept._prolog(*translated_args)
        return self.concept.symbolic(*self.args).to_prolog(optimize, ctx)

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._z3:
            translated_args = [
                arg.to_z3(optimize, ctx) if isinstance(arg, Expression) else str(arg)
                for arg in self.args
            ]
            return self.concept._z3(*translated_args)
        return self.concept.symbolic(*self.args).to_z3(optimize, ctx)


# =============================================================================
# Propositional Logic Classes
# =============================================================================


class PropVar(Expression):
    """A propositional variable (atomic proposition)."""

    def __init__(self, name: str):
        self.name = name

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return self.name

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # In Prolog, atoms are lowercase
        return self.name.lower()

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return self.name


class Not(Expression):
    def __init__(self, expr: Expression):
        self.expr = expr

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"(¬ {self.expr.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"not({self.expr.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"Not({self.expr.to_z3(optimize, ctx)})"


class And(Expression):
    def __init__(self, left: Expression, right: Expression):
        self.left = left
        self.right = right

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to both sides
        left = self.left.to_lean4(optimize, ctx)
        right = self.right.to_lean4(optimize, ctx)
        return f"({left} ∧ {right})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to both sides
        left = self.left.to_prolog(optimize, ctx)
        right = self.right.to_prolog(optimize, ctx)
        return f"({left}, {right})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to both sides
        left = self.left.to_z3(optimize, ctx)
        right = self.right.to_z3(optimize, ctx)
        return f"And({left}, {right})"


class Or(Expression):
    def __init__(self, left: Expression, right: Expression):
        self.left = left
        self.right = right

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.left.to_lean4(optimize, ctx)} ∨ {self.right.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.left.to_prolog(optimize, ctx)}; {self.right.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return (
            f"Or({self.left.to_z3(optimize, ctx)}, {self.right.to_z3(optimize, ctx)})"
        )


class Implies(Expression):
    def __init__(self, antecedent: Expression, consequent: Expression):
        self.antecedent = antecedent
        self.consequent = consequent

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.antecedent.to_lean4(optimize, ctx)} → {self.consequent.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Note: Prolog does not have a direct "implies" operator.
        return f"implies({self.antecedent.to_prolog(optimize, ctx)}, {self.consequent.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"Implies({self.antecedent.to_z3(optimize, ctx)}, {self.consequent.to_z3(optimize, ctx)})"


# =============================================================================
# Quantifiers
# =============================================================================


class Forall(Expression):
    def __init__(self, var: str, domain: Expression, body: Expression):
        """
        var: variable name (as a string)
        domain: an expression denoting the domain of the variable
        body: the predicate in which var appears
        """
        self.var = var
        self.domain = domain
        self.body = body

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to domain and body
        domain = self.domain.to_lean4(optimize, ctx)
        body = self.body.to_lean4(optimize, ctx)
        return f"(∀ {self.var} : {domain}, {body})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to domain and body
        domain = self.domain.to_prolog(optimize, ctx)
        body = self.body.to_prolog(optimize, ctx)
        return f"forall({self.var}, {domain}, {body})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to domain and body
        domain = self.domain.to_z3(optimize, ctx)
        body = self.body.to_z3(optimize, ctx)
        return f"(forall (({self.var} {domain})) {body})"


class Exists(Expression):
    def __init__(self, var: str, domain: Expression, body: Expression):
        self.var = var
        self.domain = domain
        self.body = body

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to domain and body
        domain = self.domain.to_lean4(optimize, ctx)
        body = self.body.to_lean4(optimize, ctx)
        return f"(∃ {self.var} : {domain}, {body})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to domain and body
        domain = self.domain.to_prolog(optimize, ctx)
        body = self.body.to_prolog(optimize, ctx)
        return f"exists({self.var}, {domain}, {body})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to domain and body
        domain = self.domain.to_z3(optimize, ctx)
        body = self.body.to_z3(optimize, ctx)
        return f"(exists (({self.var} {domain})) {body})"


# =============================================================================
# Set Theory Classes
# =============================================================================


class Set(Expression):
    """
    Represents a set with a specified element type.
    Can be defined either by listing elements or by a predicate.
    """

    def __init__(
        self,
        domain: Expression,
        elements: Optional[List[Expression]] = None,
        predicate: Optional[Expression] = None,
    ):
        if elements is None and predicate is None:
            raise ValueError("Must provide either elements or predicate")
        if elements is not None and predicate is not None:
            raise ValueError("Cannot provide both elements and predicate")
        self.domain = domain
        self.elements = elements
        self.predicate = predicate

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if self.elements is not None:
            elems = ", ".join(e.to_lean4(optimize, ctx) for e in self.elements)
            return f"{{" + elems + "}}"
        else:
            # Use Lean's set comprehension syntax
            var = self.predicate.var_name
            # Ensure optimize parameter is propagated to the predicate body
            body = self.predicate.body.to_lean4(optimize, ctx)
            return f"{{x : {self.domain.to_lean4(optimize, ctx)} | {body}}}"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if self.elements is not None:
            elems = ", ".join(e.to_prolog(optimize, ctx) for e in self.elements)
            return f"[{elems}]"
        else:
            var = self.predicate.var_name
            # Ensure optimize parameter is propagated to the predicate body
            body = self.predicate.body.to_prolog(optimize, ctx)
            return f"findall(X, ({body}), Set)"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if self.elements is not None:
            elems = ", ".join(e.to_z3(optimize, ctx) for e in self.elements)
            return f"(const_array Int Bool {elems})"
        else:
            var = self.predicate.var_name
            # Ensure optimize parameter is propagated to the predicate body
            body = self.predicate.body.to_z3(optimize, ctx)
            return f"(lambda (({var} {self.domain.to_z3(optimize, ctx)})) {body})"

    def evaluate(self) -> Optional[set]:
        """
        Attempts to evaluate the set to a concrete Python set.
        Returns None if the set cannot be evaluated (e.g., symbolic variables).
        """
        if self.elements is not None:
            try:
                return {e.evaluate() for e in self.elements}
            except AttributeError:
                return None
        elif isinstance(self.domain, NatDomain):
            # For natural numbers, we can try to evaluate up to some bound
            raise NotImplementedError(
                "Evaluation of predicate-defined sets requires a proper bounding strategy"
            )
        return None


class SetDomain(Expression):
    """Represents the domain/type of sets"""

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "Set"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "set"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "(Array Int Bool)"  # Z3 represents sets as arrays of booleans


class In(Expression):
    """Represents set membership (x ∈ A)"""

    def __init__(self, element: Expression, set_expr: Expression):
        self.element = element
        self.set_expr = set_expr

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.element.to_lean4(optimize, ctx)} ∈ {self.set_expr.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"member({self.element.to_prolog(optimize, ctx)}, {self.set_expr.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"(select {self.set_expr.to_z3(optimize, ctx)} {self.element.to_z3(optimize, ctx)})"


class SetCardinality(Expression):
    """Represents the cardinality of a set"""

    def __init__(self, set_expr: Expression):
        if not isinstance(set_expr, (Set, ConceptApplication)):
            raise TypeError(
                "SetCardinality can only be applied to set-valued expressions"
            )
        self.set = set_expr

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to the set
        set_str = self.set.to_lean4(optimize, ctx)
        return f"(Finset.card {set_str})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to the set
        set_str = self.set.to_prolog(optimize, ctx)
        return f"length({set_str}, Len)"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to the set
        set_str = self.set.to_z3(optimize, ctx)
        return f"(card {set_str})"

    def evaluate(self) -> Optional[int]:
        """
        Attempts to evaluate the cardinality for concrete cases.
        Returns:
        - The number of elements for concrete sets
        - None if the cardinality cannot be determined (e.g., symbolic sets or concept applications)
        """
        if isinstance(self.set, Set) and self.set.elements is not None:
            try:
                return len(self.set.elements)
            except AttributeError:
                return None
        elif isinstance(self.set, ConceptApplication):
            try:
                # Try to compute the concept and get the length of its result if possible
                result = self.set.concept.compute(
                    *[arg.evaluate() for arg in self.set.args]
                )
                if isinstance(result, set):
                    return len(result)
            except (AttributeError, TypeError):
                pass
        return None


class SetSum(Expression):
    """Represents the sum of elements in a set-valued expression"""

    def __init__(self, set_expr: Expression):
        if not isinstance(set_expr, (Set, ConceptApplication)):
            raise TypeError("SetSum can only be applied to set-valued expressions")
        self.set_expr = set_expr

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        set_str = self.set_expr.to_lean4(optimize, ctx)
        return f"(Finset.sum {set_str} id)"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        set_str = self.set_expr.to_prolog(optimize, ctx)
        return f"sum_list({set_str}, Sum)"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        set_str = self.set_expr.to_z3(optimize, ctx)
        return f"(sum_set {set_str})"

    def evaluate(self) -> Optional[int]:
        """
        Attempts to evaluate the sum for concrete cases.
        Returns:
        - The sum of elements for concrete sets
        - None if the sum cannot be determined (e.g., symbolic sets or concept applications)
        """
        if isinstance(self.set_expr, Set) and self.set_expr.elements is not None:
            try:
                return sum(e.evaluate() for e in self.set_expr.elements)
            except AttributeError:
                return None
        elif isinstance(self.set_expr, ConceptApplication):
            try:
                # Try to compute the concept and sum its result if possible
                result = self.set_expr.concept.compute(
                    *[arg.evaluate() for arg in self.set_expr.args]
                )
                if isinstance(result, set):
                    return sum(result)
            except (AttributeError, TypeError):
                pass
        return None


# =============================================================================
# Natural Numbers Classes
# =============================================================================


class Zero(Expression):
    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "0"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "zero"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "0"


class Succ(Expression):
    def __init__(self, n: Expression):
        self.n = n

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"(succ {self.n.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"succ({self.n.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"(succ {self.n.to_z3(optimize, ctx)})"


class Nat(Expression):
    """A natural number"""

    def __init__(self, value: int):
        if not isinstance(value, int) or value < 0:
            raise ValueError("Natural numbers must be non-negative integers")
        self.value = value

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return str(self.value)  # Direct number representation

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return str(self.value)

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return str(self.value)

    def evaluate(self) -> int:
        return self.value


class NatDomain(Expression):
    """Represents the domain/type of natural numbers"""

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "ℕ"  # Unicode for natural numbers

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "nat"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "Int"  # Z3 doesn't have built-in naturals, we use integers


# =============================================================================
# Function Classes
# =============================================================================


class Lambda(Expression):
    """Represents a lambda/anonymous function"""

    def __init__(self, var_name: str, body: Expression):
        self.var_name = var_name
        self.body = body

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to the body
        body = self.body.to_lean4(optimize, ctx)
        return f"(λ {self.var_name} => {body})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to the body
        body = self.body.to_prolog(optimize, ctx)
        return f"lambda({self.var_name}, {body})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to the body
        body = self.body.to_z3(optimize, ctx)
        return f"(lambda (({self.var_name} Int)) {body})"


class Apply(Expression):
    """Represents function application"""

    def __init__(self, fn: Expression, arg: Expression):
        self.fn = fn
        self.arg = arg

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.fn.to_lean4(optimize, ctx)} {self.arg.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"apply({self.fn.to_prolog(optimize, ctx)}, {self.arg.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"(apply {self.fn.to_z3(optimize, ctx)} {self.arg.to_z3(optimize, ctx)})"


class Equals(Expression):
    """Represents mathematical equality between two expressions"""

    def __init__(self, left: Expression, right: Expression):
        self.left = left
        self.right = right

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to both sides
        left = self.left.to_lean4(optimize, ctx)
        right = self.right.to_lean4(optimize, ctx)
        return f"({left} = {right})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to both sides
        left = self.left.to_prolog(optimize, ctx)
        right = self.right.to_prolog(optimize, ctx)
        return f"equals({left}, {right})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to both sides
        left = self.left.to_z3(optimize, ctx)
        right = self.right.to_z3(optimize, ctx)
        return f"(= {left} {right})"

    def evaluate(self) -> Optional[bool]:
        """
        Attempts to evaluate equality for concrete cases.
        Returns:
        - True/False for concrete cases (Nat and explicit Sets)
        - None if equality cannot be determined (e.g., symbolic expressions or predicate-defined sets)
        """
        try:
            # Handle Nat equality
            if isinstance(self.left, Nat) and isinstance(self.right, Nat):
                return self.left.evaluate() == self.right.evaluate()

            # Handle explicit Set equality
            if (
                isinstance(self.left, Set)
                and isinstance(self.right, Set)
                and self.left.elements is not None
                and self.right.elements is not None
            ):
                left_vals = self.left.evaluate()
                right_vals = self.right.evaluate()
                if left_vals is not None and right_vals is not None:
                    return left_vals == right_vals

            return None  # Cannot evaluate equality
        except AttributeError:
            return None


class Fold(Expression):
    """
    Represents folding/iteration over natural numbers.
    fold(n, base, f) represents applying f n times starting with base.
    For example:
    - Addition(a,b) = fold(b, a, succ)  # Add b to a by applying succ b times
    - Multiplication(a,b) = fold(b, 0, λx.add(a,x))  # Add a to itself b times
    """

    def __init__(self, count: Expression, base: Expression, step_fn: Expression):
        self.count = count  # How many times to apply step_fn
        self.base = base  # Starting value
        self.step_fn = step_fn  # Function to apply at each step

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"(fold {self.count.to_lean4(optimize, ctx)} {self.base.to_lean4(optimize, ctx)} {self.step_fn.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"fold({self.count.to_prolog(optimize, ctx)}, {self.base.to_prolog(optimize, ctx)}, {self.step_fn.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Z3 doesn't have direct fold, we'd need to use recursion/quantifiers
        return f"(fold {self.count.to_z3(optimize, ctx)} {self.base.to_z3(optimize, ctx)} {self.step_fn.to_z3(optimize, ctx)})"
