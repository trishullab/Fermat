"""
This module defines the core abstractions for representing mathematical concepts, formulas, and entities.

It provides:

Expression Framework:
- Base Expression class and Context for variable tracking
- Propositional logic (And, Or, Not, Implies)
- First-order logic quantifiers (Forall, Exists)
- Set theory operations and predicates
- Natural number arithmetic
- Lambda calculus and function application
- Equality relations

Entity Framework:
- Example management system for tracking and validating examples/nonexamples
- Base Entity class for mathematical objects with both symbolic and computational aspects
- Concept class for representing mathematical objects, properties, functions, and relations
- Conjecture class for representing mathematical claims and hypotheses
- Type system for mathematical objects (numeric, sets, groups, functions)

Each expression type supports translation to multiple target languages:
- Lean 4 theorem prover
- Prolog logic programming
- Z3 SMT solver

Each mathematical entity supports:
- Symbolic definitions using the expression framework
- Computational implementations for concrete evaluation
- Translation to multiple target languages (Lean 4, Prolog, Z3)
- Example management with automatic validation
- Metadata and documentation

The expressions and entities defined here form the foundation for defining and manipulating
mathematical concepts in the knowledge base.
"""

from abc import ABC, abstractmethod
from enum import Enum
from functools import total_ordering
import re
import signal
from typing import List, Union, Optional, Any, Tuple, Callable, Set, Literal, Dict
from contextlib import contextmanager
from frame.provers.base_prover import ProofResult
from frame.provers.proof import Proof

from frame.utils.logging import logger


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


class Var(Expression):
    """A variable."""

    def __init__(self, name: str):
        self.name = name

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return self.name

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # In Prolog, atoms are lowercase
        return self.name.lower()

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return self.name


class ConceptApplication(Expression):
    """Represents application of a mathematical concept"""

    def __init__(self, concept: "Entity", *args):
        self.concept = concept
        self.args = args

    def _filter_example_type(self, arg: Any) -> Any:
        """Filter out ExampleType values from arguments"""
        if isinstance(arg, ExampleType):
            return None  # Skip ExampleType values
        return arg

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._lean4:
            translated_args = [
                (
                    arg.to_lean4(optimize, ctx)
                    if isinstance(arg, Expression)
                    else str(self._filter_example_type(arg))
                )
                for arg in self.args
            ]
            filtered_args = [arg for arg in translated_args if arg is not None]
            return self.concept._lean4(*filtered_args)
        return self.concept.symbolic(*self.args).to_lean4(optimize, ctx)

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._prolog:
            translated_args = [
                (
                    arg.to_prolog(optimize, ctx)
                    if isinstance(arg, Expression)
                    else str(self._filter_example_type(arg))
                )
                for arg in self.args
            ]
            filtered_args = [arg for arg in translated_args if arg is not None]
            return self.concept._prolog(*filtered_args)
        return self.concept.symbolic(*self.args).to_prolog(optimize, ctx)

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._z3:
            translated_args = [
                (
                    arg.to_z3(optimize, ctx)
                    if isinstance(arg, Expression)
                    else str(self._filter_example_type(arg))
                )
                for arg in self.args
            ]
            filtered_args = [arg for arg in translated_args if arg is not None]
            return self.concept._z3(*filtered_args)
        return self.concept.symbolic(*self.args).to_z3(optimize, ctx)


# =============================================================================
# Propositional Logic Classes
# =============================================================================


class PropVar(Var):
    """A propositional variable (atomic proposition)."""

    def __init__(self, name: str):
        super().__init__(name)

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
    def __init__(self, var: str, iterable: Expression, body: Expression):
        """
        var: variable name (as a string)
        iterable: an expression denoting the iterable (domain, set, etc.) of the variable
        body: the predicate in which var appears
        """
        self.var = var
        self.iterable = iterable
        self.body = body

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to iterable and body
        iterable = self.iterable.to_lean4(optimize, ctx)
        body = self.body.to_lean4(optimize, ctx)
        return f"(∀ {self.var} : {iterable}, {body})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to iterable and body
        iterable = self.iterable.to_prolog(optimize, ctx)
        body = self.body.to_prolog(optimize, ctx)
        return f"forall({self.var}, {iterable}, {body})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Ensure optimize parameter is propagated to iterable and body
        iterable = self.iterable.to_z3(optimize, ctx)
        body = self.body.to_z3(optimize, ctx)
        return f"(forall (({self.var} {iterable})) {body})"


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
        elements: Optional[
            List[Expression]
        ] = None,  # TODO: Change to Set[Expression] but Set is defined twice (once here and once in typing)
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
                # If elements are already Python objects (like integers), return them directly
                if all(not hasattr(e, "evaluate") for e in self.elements):
                    return set(self.elements)
                # Otherwise try to evaluate each element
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


class TupleDomain(Expression):
    """
    Represents a product domain for a tuple of quantified variables.
    For example, in Lean: D1 × D2 × ...
    """

    def __init__(self, domains: Tuple["Entity", ...]):
        self.domains = domains

    def to_lean4(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return " × ".join(d.to_lean4(optimize, ctx) for d in self.domains)

    def to_prolog(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return f"tuple_domain({', '.join(d.to_prolog(optimize, ctx) for d in self.domains)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return f"(tuple {' '.join(d.to_z3(optimize, ctx) for d in self.domains)})"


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
    

class GroupDomain(Expression):
    """Represents the domain/type of groups"""

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "Group" 

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "Unimplemented"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "Unimplemented"

class GroupElementDomain(Expression):
    """Represents the domain/type of group elements"""

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "G"  # In Lean, groups are typically defined over a type 'G'

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "group_element"  # A clear Prolog atom for group elements

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # In Z3, group elements can be modeled as an uninterpreted sort 'G'
        return "G"


class TupleDomain(SetDomain):
    """
    Represents a product domain for a tuple of quantified variables.
    For example, in Lean: D1 × D2 × ...
    """

    def __init__(self, domains: "Union[List[Entity], Tuple[Entity, ...]]"):
        # Convert to tuple to communicate immutability
        self.domains = tuple(domains)

    def to_lean4(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return " × ".join(d.to_lean4(optimize, ctx) for d in self.domains)

    def to_prolog(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return f"tuple_domain({', '.join(d.to_prolog(optimize, ctx) for d in self.domains)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Any] = None) -> str:
        return f"(tuple {' '.join(d.to_z3(optimize, ctx) for d in self.domains)})"


class TupleExpr(Expression):
    """
    Represents a tuple of expressions.
    For example: (x₁, x₂, ..., xₙ)
    """
    
    def __init__(self, elements: "Union[List[Expression], Tuple[Expression, ...]]"):
        # Convert to tuple to communicate immutability
        self.elements = tuple(elements)
        
    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # In Lean4, tuples are represented using parentheses and commas
        elements_str = ", ".join(e.to_lean4(optimize, ctx) for e in self.elements)
        return f"({elements_str})"
        
    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # In Prolog, tuples are represented using parentheses and commas
        elements_str = ", ".join(e.to_prolog(optimize, ctx) for e in self.elements)
        return f"({elements_str})"
        
    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # In Z3, tuples are constructed using mk-tuple
        elements_str = " ".join(e.to_z3(optimize, ctx) for e in self.elements)
        return f"(mk-tuple {elements_str})"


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


# =============================================================================
# Group Classes
# =============================================================================


class GroupElement(Expression):
    """Represents a group element, wrapping any value and providing a consistent interface."""

    def __init__(self, value: Any):
        """
        Initialize a group element with any value.

        Parameters:
        - value: The underlying value of the group element (e.g., integer, permutation, matrix)
        """
        self.value = value

    def evaluate(self) -> Any:
        """Returns the underlying value of the group element."""
        return self.value

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Convert the group element to Lean 4 syntax."""
        if hasattr(self.value, "to_lean4"):
            return self.value.to_lean4(optimize, ctx)
        return str(self.value)

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Convert the group element to Prolog syntax."""
        if hasattr(self.value, "to_prolog"):
            return self.value.to_prolog(optimize, ctx)
        return str(self.value)

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Convert the group element to Z3 syntax."""
        if hasattr(self.value, "to_z3"):
            return self.value.to_z3(optimize, ctx)
        return str(self.value)

    def __eq__(self, other: Any) -> bool:
        """Two group elements are equal if their underlying values are equal."""
        if not isinstance(other, GroupElement):
            return NotImplemented
        return self.value == other.value

    def __hash__(self) -> int:
        """Hash based on the underlying value."""
        return hash(self.value)


class GroupElementDomain(Expression):
    """Represents the domain/type of group elements"""

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "G"  # In Lean4, group elements are of type G

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "G"  # In Prolog, group elements are of type G

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "G"  # In Z3, group elements can be modeled as an uninterpreted sort 'G'


class SetExpr(Expression):
    """A set expression that can be evaluated to a Python set."""

    def __init__(
        self,
        domain: Expression,
        elements: Optional[List[Expression]] = None,
        predicate: Optional[Expression] = None,
    ):
        self.domain = domain
        self.elements = elements
        self.predicate = predicate

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if self.elements is not None:
            return f"{{{', '.join(e.to_lean4(optimize, ctx) for e in self.elements)}}}"
        elif self.predicate is not None:
            return f"{{x : {self.domain.to_lean4(optimize, ctx)} | {self.predicate.to_lean4(optimize, ctx)}}}"
        else:
            return f"{{x : {self.domain.to_lean4(optimize, ctx)}}}"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if self.elements is not None:
            return f"[{', '.join(e.to_prolog(optimize, ctx) for e in self.elements)}]"
        elif self.predicate is not None:
            return f"{{X : {self.domain.to_prolog(optimize, ctx)} | {self.predicate.to_prolog(optimize, ctx)}}}"
        else:
            return f"{{X : {self.domain.to_prolog(optimize, ctx)}}}"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if self.elements is not None:
            return f"(set {', '.join(e.to_z3(optimize, ctx) for e in self.elements)})"
        elif self.predicate is not None:
            return f"(set {self.domain.to_z3(optimize, ctx)} {self.predicate.to_z3(optimize, ctx)})"
        else:
            return f"(set {self.domain.to_z3(optimize, ctx)})"

    def evaluate(self) -> Optional[set]:
        """Evaluate the set expression to a Python set."""
        if self.elements is not None:
            return {e.evaluate() for e in self.elements}
        elif self.predicate is not None:
            # For now, we can't evaluate predicate-based sets
            return None
        else:
            # For now, we can't evaluate domain-based sets
            return None


class Group(Expression):
    """
    Represents a group structure with a carrier (set), a binary operation, an identity element,
    and an inverse function. Optionally, the group axioms can be checked if the carrier is concrete.
    """

    def __init__(
        self,
        carrier: Set,
        op: Union[
            Callable[[GroupElement, GroupElement], GroupElement],
            Dict[Tuple[GroupElement, GroupElement], GroupElement],
        ],  # can be a function or a multiplication table
        identity: GroupElement,
        inverse: Callable[[GroupElement], GroupElement],
        check_axioms: bool = False,
    ):
        """
        Initializes a Group instance.

        Parameters:
        - carrier: A Set instance representing the group's carrier.
        - op: A binary operation (can be a function or symbolic Expression) representing the group operation.
        - identity: The identity element.
        - inverse: A function (or symbolic Expression) that returns the inverse of a given element.
        - check_axioms: If True and the carrier is concrete (has elements), perform a computational check of the group axioms.
        """
        self.carrier = carrier
        self.op = op
        self.identity = identity
        self.inverse = inverse

        # Optionally check the axioms if the carrier has concrete elements.
        if check_axioms and self.carrier.elements is not None:
            if not self._check_axioms():
                raise ValueError(
                    "The provided structure does not satisfy the group axioms."
                )

    def _check_axioms(self) -> bool:
        """
        Performs a computational check of the group axioms on the concrete carrier.
        Returns True if all axioms hold, otherwise False.
        Note: This method only works if self.carrier.elements is a concrete iterable.
        """
        # For brevity, we assume self.carrier.elements is a Python set or list.
        elems = self.carrier.elements
        if elems is None:
            raise ValueError("Carrier elements are not concrete; cannot check axioms.")

        # Check closure: For all a, b in carrier, op(a, b) must be in carrier.
        for a in elems:
            for b in elems:
                try:
                    result = self.op(a, b)
                except Exception as e:
                    raise ValueError(f"Error applying the group operation: {e}")
                if result not in elems:
                    return False

        # Check associativity: For all a, b, c in carrier, op(op(a, b), c) == op(a, op(b, c))
        for a in elems:
            for b in elems:
                for c in elems:
                    if self.op(self.op(a, b), c) != self.op(a, self.op(b, c)):
                        return False

        # Check identity: identity must be in carrier and op(identity, a) == a == op(a, identity)
        if self.identity not in elems:
            return False
        for a in elems:
            if self.op(self.identity, a) != a or self.op(a, self.identity) != a:
                return False

        # Check inverses: For each a in carrier, its inverse must be in carrier and op(a, inv(a)) == identity.
        for a in elems:
            inv_a = self.inverse(a)
            if inv_a not in elems:
                return False
            if self.op(a, inv_a) != self.identity or self.op(inv_a, a) != self.identity:
                return False

        return True

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return (
            f"Group({self.carrier.to_lean4(optimize, ctx)}, "
            f"{self.op.to_lean4(optimize, ctx) if hasattr(self.op, 'to_lean4') else self.op}, "
            f"{self.identity.to_lean4(optimize, ctx) if hasattr(self.identity, 'to_lean4') else self.identity}, "
            f"{self.inverse.to_lean4(optimize, ctx) if hasattr(self.inverse, 'to_lean4') else self.inverse})"
        )

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return (
            f"group({self.carrier.to_prolog(optimize, ctx)}, "
            f"{self.op.to_prolog(optimize, ctx) if hasattr(self.op, 'to_prolog') else self.op}, "
            f"{self.identity.to_prolog(optimize, ctx) if hasattr(self.identity, 'to_prolog') else self.identity}, "
            f"{self.inverse.to_prolog(optimize, ctx) if hasattr(self.inverse, 'to_prolog') else self.inverse})"
        )

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return (
            f"(group {self.carrier.to_z3(optimize, ctx)} "
            f"{self.op.to_z3(optimize, ctx) if hasattr(self.op, 'to_z3') else self.op} "
            f"{self.identity.to_z3(optimize, ctx) if hasattr(self.identity, 'to_z3') else self.identity} "
            f"{self.inverse.to_z3(optimize, ctx) if hasattr(self.inverse, 'to_z3') else self.inverse})"
        )

    def evaluate(self) -> Any:
        """
        In a concrete setting, this could return a tuple representing the group structure.
        """
        return (
            self.carrier.evaluate(),
            self.op,
            self.identity.evaluate(),
            self.inverse,
        )


class CyclicGroup(Group):
    """Base class for cyclic groups of order n."""

    def __init__(self, n: int):
        """
        Initialize a cyclic group of order n.

        Args:
            n: The order of the group (number of elements)
        """
        carrier = SetExpr(GroupElementDomain(), {GroupElement(i) for i in range(n)})
        super().__init__(
            carrier=carrier,
            op=lambda a, b: GroupElement((a.evaluate() + b.evaluate()) % n),
            identity=GroupElement(0),
            inverse=lambda a: GroupElement((n - a.evaluate()) % n),
            check_axioms=True,
        )
        self.order = n


class Z2(CyclicGroup):
    """The cyclic group of order 2, also known as Z₂ or C₂.

    This is the smallest non-trivial group, with elements {0,1} where:
    - 0 is the identity element
    - 1 is the generator
    - The operation is addition modulo 2
    - Each element is its own inverse
    This group is isomorphic to the multiplicative group {1,-1} and the
    symmetric group S₂.
    """

    def __init__(self):
        super().__init__(2)


class Z3(CyclicGroup):
    """The cyclic group of order 3, also known as Z₃ or C₃.

    Elements are {0,1,2} with addition modulo 3.
    """

    def __init__(self):
        super().__init__(3)


class Z4(CyclicGroup):
    """The cyclic group of order 4, also known as Z₄ or C₄.

    Elements are {0,1,2,3} with addition modulo 4.
    """

    def __init__(self):
        super().__init__(4)


class KleinFourGroup(Group):
    """The Klein four-group, also known as V₄ or Z₂ × Z₂.

    This is a group with four elements represented as 2x2 diagonal matrices:
    - Identity: [[1,0],[0,1]]
    - a: [[1,0],[0,-1]]
    - b: [[-1,0],[0,1]]
    - c: [[-1,0],[0,-1]]

    It is the smallest non-cyclic group and is isomorphic to Z₂ × Z₂.
    """

    def __init__(self):
        # Define the elements as 2x2 diagonal matrices
        elements = {
            GroupElement([[1, 0], [0, 1]]),  # identity
            GroupElement([[1, 0], [0, -1]]),  # a
            GroupElement([[-1, 0], [0, 1]]),  # b
            GroupElement([[-1, 0], [0, -1]]),  # c
        }

        carrier = SetExpr(GroupElementDomain(), elements)

        def matrix_multiply(a: GroupElement, b: GroupElement) -> GroupElement:
            """Multiply two 2x2 diagonal matrices."""
            a_val = a.evaluate()
            b_val = b.evaluate()
            return GroupElement(
                [
                    [
                        a_val[0][0] * b_val[0][0] + a_val[0][1] * b_val[1][0],
                        a_val[0][0] * b_val[0][1] + a_val[0][1] * b_val[1][1],
                    ],
                    [
                        a_val[1][0] * b_val[0][0] + a_val[1][1] * b_val[1][0],
                        a_val[1][0] * b_val[0][1] + a_val[1][1] * b_val[1][1],
                    ],
                ]
            )

        super().__init__(
            carrier=carrier,
            op=matrix_multiply,
            identity=GroupElement([[1, 0], [0, 1]]),
            inverse=lambda a: a,  # In Klein four-group, each element is its own inverse
            check_axioms=True,
        )
        self.order = 4


class SymmetricGroup(Group):
    """Base class for symmetric groups."""

    def __init__(self, n: int):
        """
        Initialize the symmetric group Sₙ on n elements.

        Args:
            n: The number of elements being permuted
        """

        # Generate all permutations of [0,1,...,n-1]
        def generate_permutations(n: int) -> Set[Tuple[int, ...]]:
            if n == 0:
                return {()}
            perms = set()
            for p in generate_permutations(n - 1):
                for i in range(n):
                    new_p = list(p)
                    new_p.insert(i, n - 1)
                    perms.add(tuple(new_p))
            return perms

        elements = {GroupElement(p) for p in generate_permutations(n)}
        carrier = SetExpr(GroupElementDomain(), elements)

        def compose(p: GroupElement, q: GroupElement) -> GroupElement:
            """Compose two permutations."""
            p_val = p.evaluate()
            q_val = q.evaluate()
            return GroupElement(tuple(p_val[i] for i in q_val))

        def inverse(p: GroupElement) -> GroupElement:
            """Find the inverse of a permutation."""
            p_val = p.evaluate()
            result = [0] * len(p_val)
            for i, j in enumerate(p_val):
                result[j] = i
            return GroupElement(tuple(result))

        super().__init__(
            carrier=carrier,
            op=compose,
            identity=GroupElement(tuple(range(n))),
            inverse=inverse,
            check_axioms=True,
        )
        self.order = n


class S3(SymmetricGroup):
    """The symmetric group on 3 elements, S₃.

    This is the smallest non-abelian group, with 6 elements:
    - Identity: (0,1,2)
    - Transpositions: (1,0,2), (2,1,0), (0,2,1)
    - 3-cycles: (1,2,0), (2,0,1)
    """

    def __init__(self):
        super().__init__(3)


class GroupDomain(Expression):
    """Represents the domain/type of groups"""

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "Group"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "Unimplemented"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return "Unimplemented"


class FunctionDomain(Expression):
    """Represents the domain/type of functions from one set to another"""

    def __init__(self, domain: Expression, codomain: Expression):
        self.domain = domain
        self.codomain = codomain

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"{self.domain.to_lean4(optimize, ctx)} → {self.codomain.to_lean4(optimize, ctx)}"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"function({self.domain.to_prolog(optimize, ctx)}, {self.codomain.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"(Array {self.domain.to_z3(optimize, ctx)} {self.codomain.to_z3(optimize, ctx)})"


# =============================================================================
# Example Management Classes
# =============================================================================


class TimeoutError(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutError()


class ExampleType(Enum):
    """Types of mathematical objects that can be examples"""

    NUMERIC = "numeric"
    SET = "set"
    GROUP = "group"
    FUNCTION = "function"
    GROUPELEMENT = "group_element"
    ANY = "ANY"

    @staticmethod
    def is_tuple_type(*types: "ExampleType") -> "ExampleType":
        """Create a tuple type from component types"""
        return tuple(types)


class ConceptType(Enum):
    """Types of mathematical concepts"""

    RELATION = "relation"  # General n-ary relation
    FUNCTION = "function"  # Maps inputs to outputs
    PREDICATE = "predicate"  # Special case: returns boolean
    CONSTANT = "constant"  # Represents a fixed mathematical object


class ExampleStructure:
    """
    Represents the structure of examples for a concept, including both their
    type information and semantic meaning.
    """

    def __init__(
        self,
        concept_type: ConceptType,
        component_types: Tuple[ExampleType, ...],
        input_arity: Optional[int] = None,
    ):  # Required for both functions and predicates
        self.concept_type = concept_type
        self.component_types = component_types
        self.input_arity = input_arity

        # Validate the structure
        if (
            concept_type in (ConceptType.FUNCTION, ConceptType.PREDICATE)
            and input_arity is None
        ):
            raise ValueError(f"{concept_type.value} must specify input_arity")

        if concept_type == ConceptType.FUNCTION:
            # For functions, component_types should include input types and at least one output type
            if len(component_types) <= input_arity:
                raise ValueError(
                    f"Functions with arity {input_arity} must have at least {input_arity + 1} component types "
                    f"(got {len(component_types)})"
                )
        elif concept_type == ConceptType.PREDICATE:
            # For predicates, component_types should only include input types
            if len(component_types) != input_arity:
                raise ValueError(
                    f"Predicates with arity {input_arity} must have {input_arity} component types "
                    f"(got {len(component_types)})"
                )

    def validate_example(self, value: Any) -> bool:
        """Validate that a value matches this example structure"""
        if not isinstance(value, tuple):
            # Convert single values to 1-tuples for unary predicates/functions
            if self.input_arity == 1:
                value = (value,)
            else:
                return False

        expected_len = len(self.component_types)
        if len(value) != expected_len:
            return False

        return all(
            self._validate_single_type(val, typ)
            for val, typ in zip(value, self.component_types)
        )

    def _validate_single_type(self, value: Any, example_type: ExampleType) -> bool:
        """Validate a single value against its expected type"""
        if example_type == ExampleType.NUMERIC:
            return isinstance(value, (int, float))
        elif example_type == ExampleType.SET:
            return isinstance(value, (set, frozenset))
        elif example_type == ExampleType.GROUP:
            return hasattr(value, "carrier")
        elif example_type == ExampleType.FUNCTION:
            return callable(value)
        elif example_type == ExampleType.CONSTANT:
            return isinstance(value, tuple) and len(value) == 1
        elif example_type == ExampleType.GROUPELEMENT:
            return True
        return False

    def __str__(self) -> str:
        """Returns a human-readable string representation of the example structure."""
        concept_type_str = self.concept_type.value if self.concept_type else "None"

        if isinstance(self.component_types, tuple):
            types_str = ", ".join(t.value for t in self.component_types)
        else:
            types_str = self.component_types.value if self.component_types else "None"

        arity_str = str(self.input_arity) if self.input_arity is not None else "None"

        return (
            f"ExampleStructure("
            f"concept_type={concept_type_str}, "
            f"component_types=({types_str}), "
            f"input_arity={arity_str})"
        )

    def __repr__(self) -> str:
        """Returns the same string as __str__ for consistency in error messages."""
        return self.__str__()


@total_ordering
class Example:
    """
    Represents an example or nonexample of a mathematical concept.
    """

    def __init__(
        self,
        value: Tuple[Any, ...],
        example_structure: ExampleStructure,
        is_example: bool = True,
    ):
        self.value = value
        self.example_structure = example_structure
        self.is_example = is_example

        # Validate value type based on example_structure
        if not example_structure.validate_example(value):
            raise TypeError(
                f"Value {value} is not valid for example structure {example_structure}"
            )

    def size(self) -> "Union[int, float, Tuple[int, ...]]":
        """
        Returns a measure of the size of the example.
        For numeric values: absolute value
        For sets: cardinality
        For tuples: tuple of sizes
        For groups: size of carrier set
        """
        if isinstance(self.example_structure.component_types, tuple):
            return tuple(
                self._single_size(val, typ)
                for val, typ in zip(self.value, self.example_structure.component_types)
            )
        return self._single_size(self.value, self.example_structure.component_types)

    def _single_size(self, value: Any, example_type: ExampleType) -> int:
        """Calculate size for a single value of given type"""
        if example_type == ExampleType.NUMERIC:
            return abs(value)
        elif example_type == ExampleType.SET:
            return len(value)
        elif example_type == ExampleType.GROUP:
            return len(value.carrier)
        return float("inf")  # Functions don't have a well-defined size

    def __eq__(self, other: "Example") -> bool:
        if not isinstance(other, Example):
            return NotImplemented
        return (
            self.value == other.value
            and self.example_structure == other.example_structure
            and self.is_example == other.is_example
        )

    def __lt__(self, other: "Example") -> bool:
        if not isinstance(other, Example):
            return NotImplemented
        if (
            self.example_structure.component_types
            != other.example_structure.component_types
        ):
            return (
                self.example_structure.component_types.value
                < other.example_structure.component_types.value
            )

        # Compare based on size first
        self_size = self.size()
        other_size = other.size()

        if isinstance(self_size, tuple) and isinstance(other_size, tuple):
            # For tuples, compare element-wise
            if len(self_size) != len(other_size):
                return len(self_size) < len(other_size)
            return self_size < other_size

        if isinstance(self_size, (int, float)) and isinstance(other_size, (int, float)):
            if self_size != other_size:
                return self_size < other_size

        # If sizes are equal, compare values
        if isinstance(self.value, tuple) and isinstance(other.value, tuple):
            return self.value < other.value
        return str(self.value) < str(other.value)

    def __hash__(self) -> int:
        """Make Example hashable for storage in sets."""
        # Convert value to a hashable form
        hashable_value = self.value
        if isinstance(self.value, tuple):
            # Convert any unhashable elements in the tuple to strings
            hashable_value = tuple(
                str(x) if isinstance(x, (set, list, dict)) else x for x in self.value
            )
        elif isinstance(self.value, (set, list, dict)):
            hashable_value = str(self.value)

        return hash(
            (hashable_value, self.example_structure.concept_type, self.is_example)
        )


class ExampleCollection:
    """
    Manages a collection of examples and nonexamples for a concept.
    Provides methods for adding, retrieving, and verifying examples.
    """

    def __init__(self, example_structure: ExampleStructure):
        """Initialize empty sets for examples and nonexamples"""
        self.example_structure = example_structure
        self._examples = set()  # Set of valid examples
        self._nonexamples = set()  # Set of valid nonexamples
        self._warned_duplicates = set()  # Track duplicates we've warned about

    def add(self, example: Example, verify_fn: Optional[Callable] = None, override: bool = False):
        """
        Add an example or nonexample to the collection.
        Optionally verify it using the provided verification function.
        Duplicates are not added, and warnings are issued for repeated attempts.
        
        Args:
            example: The example to add
            verify_fn: Function to verify the example (if None, no verification is performed)
            override: If True, bypass verification regardless of verify_fn
        """
        if (
            example.example_structure.component_types
            != self.example_structure.component_types
        ):
            raise TypeError(
                f"Example structure {example.example_structure} does not match collection structure {self.example_structure}"
            )

        # Check for duplicates before proceeding
        target_set = self._examples if example.is_example else self._nonexamples
        if example in target_set:
            if example not in self._warned_duplicates:
                self._warned_duplicates.add(example)
            return

        # If verification function provided and override is False, verify the example
        if verify_fn is not None and not override:
            try:
                with timeout(1):  # 1 second timeout for verification
                    # Split input and output based on input_arity
                    input_arity = self.example_structure.input_arity
                    inputs = example.value[:input_arity]
                    expected_outputs = example.value[input_arity:]

                    # For functions, verify that f(inputs) = expected_outputs
                    if self.example_structure.concept_type == ConceptType.FUNCTION:
                        actual_outputs = verify_fn(*inputs)
                        # Convert single outputs to tuples for consistent handling
                        if not isinstance(actual_outputs, tuple):
                            actual_outputs = (actual_outputs,)
                        if not isinstance(expected_outputs, tuple):
                            expected_outputs = (expected_outputs,)
                        if example.is_example and actual_outputs != expected_outputs:
                            raise ValueError(
                                f"Function example verification failed: f{inputs} computed {actual_outputs} but expected {expected_outputs}"
                            )
                        elif (
                            not example.is_example
                            and actual_outputs == expected_outputs
                        ):
                            raise ValueError(
                                f"Function nonexample verification failed: f{inputs} computed {actual_outputs} which equals expected {expected_outputs}"
                            )

                    # For constants, verify that the output matches the example value
                    elif (
                        self.example_structure.concept_type == ConceptType.CONSTANT
                        and example.is_example
                    ):
                        actual_value = verify_fn()
                        expected_value = example.value[
                            0
                        ]  # Constants have single values
                        if actual_value != expected_value:
                            raise ValueError(
                                f"Example verification failed: {example.value} (got {actual_value}, expected {expected_value})"
                            )

                    # For predicates, verify boolean output
                    elif example.is_example and not verify_fn(*inputs):
                        raise ValueError(
                            f"Predicate example verification failed: P{inputs} computed False but expected True"
                        )
                    elif not example.is_example and verify_fn(*inputs):
                        raise ValueError(
                            f"Predicate nonexample verification failed: P{inputs} computed True but expected False"
                        )
            except ValueError as e:
                if "verification failed" in str(e):
                    raise e
                else:
                    raise ValueError(f"Verification failed: {str(e)}")
                
        # Add to appropriate set
        target_set.add(example)

    def get_smallest_examples(self, n: int) -> "List[Example]":
        """Return the n smallest examples"""
        return sorted(self._examples)[:n]

    def get_smallest_nonexamples(self, n: int) -> "List[Example]":
        """Return the n smallest nonexamples"""
        return sorted(self._nonexamples)[:n]

    def get_examples(self) -> "Set[Example]":
        """Get all examples"""
        return self._examples

    def get_nonexamples(self) -> "Set[Example]":
        """Get all nonexamples"""
        return self._nonexamples


# =============================================================================
# Mathematical Concepts
# =============================================================================


class Entity:
    """
    Base class for mathematical entities (concepts, conjectures, theorems).
    Each entity has:
    1. Symbolic definition using the expression framework
    2. Computational implementation for concrete evaluation
    3. Translation rules for different target languages
    4. Example management system
    """

    def __init__(
        self,
        name: str,
        description: str,
        symbolic_definition: callable,
        computational_implementation: callable,
        example_structure: "Optional[ExampleStructure]" = None,
        lean4_translation: "Optional[callable]" = None,
        prolog_translation: "Optional[callable]" = None,
        z3_translation: "Optional[callable]" = None,
        can_add_examples: bool = True,  # NOTE: These names are provisional and may change
        can_add_nonexamples: bool = True,  # NOTE: These names are provisional and may change
    ):
        """Initialize a mathematical entity with its definitions and translations"""
        self.name = name
        self.description = description
        self._symbolic = symbolic_definition
        self._compute = computational_implementation
        self._has_computational_implementation = (
            computational_implementation is not None
        )
        self._lean4 = lean4_translation
        self._prolog = prolog_translation
        self._z3 = z3_translation
        self.examples = ExampleCollection(example_structure)
        
        # Flags indicating whether computational implementation can reliably verify examples/nonexamples
        self.can_add_examples = can_add_examples
        self.can_add_nonexamples = can_add_nonexamples

    def add_example(self, value: Tuple[Any, ...], override: bool = False):
        """
        Add an example of the concept
        
        Args:
            value: The example value to add
            override: If True, bypass computational verification and add directly
        """
        example = Example(value, self.examples.example_structure, True)
        self.examples.add(
            example, 
            None if override or not self.can_add_examples else self._compute, 
            override=override
        )

    def add_nonexample(self, value: Tuple[Any, ...], override: bool = False):
        """
        Add a nonexample of the concept
        
        Args:
            value: The nonexample value to add
            override: If True, bypass computational verification and add directly
        """
        example = Example(value, self.examples.example_structure, False)
        self.examples.add(
            example, 
            None if override or not self.can_add_nonexamples else self._compute,
            override=override
        )

    def get_smallest_examples(self, n: int) -> "List[Example]":
        """Get the n smallest examples"""
        return self.examples.get_smallest_examples(n)

    def get_smallest_nonexamples(self, n: int) -> "List[Example]":
        """Get the n smallest nonexamples"""
        return self.examples.get_smallest_nonexamples(n)

    def verify_example(self, value: "Union[Any, Tuple[Any, ...]]") -> bool:
        """
        Verify if a given value is actually an example of the concept
        by using the computational implementation
        """
        try:
            if not isinstance(value, tuple):
                value = (value,)

            # For functions, verify output matches computation
            if self.examples.example_structure.concept_type == ConceptType.FUNCTION:
                inputs = value[:-1]  # All but last value
                expected_outputs = value[-1]  # Last value
                actual_outputs = self.compute(*inputs)
                return actual_outputs == expected_outputs

            # For predicates, just run computation
            return self.compute(*value)

        except Exception as e:
            return False

    def symbolic(self, *args) -> Expression:
        """Returns the raw symbolic mathematical definition"""
        return self._symbolic(*args)

    def compute(self, *args):
        """Returns the computational result"""
        return self._compute(*args)

    def has_computational_implementation(self) -> bool:
        """Returns True if this entity has a computational implementation, False otherwise."""
        return self._has_computational_implementation

    def _replace_bound_vars(self, translation: str, ctx: Optional[Context]) -> str:
        """
        Identifies bound variables in a translation and replaces them with fresh names.
        Uses proper regex to handle:
        - Lean4: ∀ x : ℕ, ∃ y : Type
        - Z3: forall ((x Int)), exists ((y Real))
        - Prolog: forall(X, exists(Y
        Also handles references to bound variables after their binding.
        """
        if not ctx:
            return translation

        # Track variable renamings
        var_map = {}  # Maps original var names to fresh names
        pos = 0  # Keep track of current position to avoid infinite loops

        # For Lean4
        # Match: ∀ x : Type or ∃ x : Type with optional spaces
        lean_pattern = r"([∀∃])\s*(\w+)\s*:\s*[^,\s)]*"
        while True:
            match = re.search(lean_pattern, translation[pos:])
            if not match:
                break
            quantifier, var = match.groups()
            if var not in var_map:
                var_map[var] = ctx.get_fresh_var(var)
            start = pos + match.start(2)
            end = pos + match.end(2)
            translation = translation[:start] + var_map[var] + translation[end:]
            pos = start + len(var_map[var])  # Move position past the replacement

        # Reset position for Z3 pattern
        pos = 0
        # For Z3
        # Match: forall ((x Type)) or exists ((x Type)) with optional spaces
        z3_pattern = r"(forall|exists)\s*\(\((\w+)\s+[^)]*\)\)"
        while True:
            match = re.search(z3_pattern, translation[pos:])
            if not match:
                break
            quantifier, var = match.groups()
            if var not in var_map:
                var_map[var] = ctx.get_fresh_var(var)
            start = pos + match.start(2)
            end = pos + match.end(2)
            translation = translation[:start] + var_map[var] + translation[end:]
            pos = start + len(var_map[var])  # Move position past the replacement

        # Reset position for Prolog pattern
        pos = 0
        # For Prolog
        # Match: forall(X, or exists(X, with optional spaces
        prolog_pattern = r"(forall|exists)\s*\((\w+)\s*,"
        while True:
            match = re.search(prolog_pattern, translation[pos:])
            if not match:
                break
            quantifier, var = match.groups()
            if var not in var_map:
                var_map[var] = ctx.get_fresh_var(var)
            start = pos + match.start(2)
            end = pos + match.end(2)
            translation = translation[:start] + var_map[var] + translation[end:]
            pos = start + len(var_map[var])  # Move position past the replacement

        # Replace all remaining references to bound variables
        for var, fresh_var in var_map.items():
            # Look for the variable with word boundaries to avoid partial matches
            pattern = r"\b" + re.escape(var) + r"\b"
            translation = re.sub(pattern, fresh_var, translation)

        return translation

    def to_lean4(
        self, *args, optimize: bool = True, ctx: Optional[Context] = None
    ) -> str:
        """Returns Lean 4 translation. If optimize=True, uses optimized translation if available."""
        # First translate all arguments
        translated_args = [
            arg.to_lean4(optimize, ctx) if isinstance(arg, Expression) else str(arg)
            for arg in args
        ]
        # Get the translation, either from manual override or symbolic definition
        if optimize and self._lean4:
            translation = self._lean4(*translated_args)
        else:
            translation = self.symbolic(*args).to_lean4(optimize, ctx)
        # Always apply variable replacement
        return self._replace_bound_vars(translation, ctx)

    def to_prolog(
        self, *args, optimize: bool = True, ctx: Optional[Context] = None
    ) -> str:
        """Returns Prolog translation. If optimize=True, uses optimized translation if available."""
        # First translate all arguments
        translated_args = [
            arg.to_prolog(optimize, ctx) if isinstance(arg, Expression) else str(arg)
            for arg in args
        ]
        # Get the translation, either from manual override or symbolic definition
        if optimize and self._prolog:
            translation = self._prolog(*translated_args)
        else:
            translation = self.symbolic(*args).to_prolog(optimize, ctx)
        # Always apply variable replacement
        return self._replace_bound_vars(translation, ctx)

    def to_z3(self, *args, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Returns Z3 translation. If optimize=True, uses optimized translation if available."""
        # First translate all arguments
        translated_args = [
            arg.to_z3(optimize, ctx) if isinstance(arg, Expression) else str(arg)
            for arg in args
        ]
        # Get the translation, either from manual override or symbolic definition
        if optimize and self._z3:
            translation = self._z3(*translated_args)
        else:
            translation = self.symbolic(*args).to_z3(optimize, ctx)
        # Always apply variable replacement
        return self._replace_bound_vars(translation, ctx)

    def __call__(self, *args) -> Expression:
        """Returns symbolic definition unless one of the arguments is an Entity."""
        # Check if any of the arguments is an Entity
        if any(isinstance(arg, Entity) for arg in args):
            # If we have nested concepts, evaluate them first
            evaluated_args = [
                arg(*args) if isinstance(arg, Entity) else arg for arg in args
            ]
            return self.symbolic(*evaluated_args)
        # Otherwise just return the symbolic definition
        return self.symbolic(*args)

    def set_computational_implementation(self, implementation: callable, 
                                    can_add_examples: bool = True, 
                                    can_add_nonexamples: bool = True):
        """Set or update the computational implementation after entity creation.
        
        Args:
            implementation: A callable that implements the computation for this entity
            can_add_examples: Whether this entity can reliably verify examples
            can_add_nonexamples: Whether this entity can reliably verify nonexamples
        """
        self._compute = implementation
        self._has_computational_implementation = True
        self.can_add_examples = can_add_examples
        self.can_add_nonexamples = can_add_nonexamples
        return self

    def __eq__(self, other: "Entity") -> bool:
        """
        Check if two entities are equal by comparing their symbolic definitions.
        Two entities are considered equal if:
        1. They are of the same type (both Concepts, both Conjectures, or both Theorems)
        2. If they are concepts, they must have the same concept type (function/predicate)
        3. If they have arities, they must match
        4. Their symbolic definitions produce identical expressions for all possible inputs
        """
        if not isinstance(other, Entity):
            return NotImplemented

        # Must be same subclass type
        if type(self) != type(other):
            return False

        # For concepts, check concept type (function vs predicate)
        if isinstance(self, Concept):
            if not hasattr(self.examples, "example_structure") or not hasattr(
                other.examples, "example_structure"
            ):
                return False

            # Check concept types match (function vs predicate)
            if (
                self.examples.example_structure.concept_type
                != other.examples.example_structure.concept_type
            ):
                return False

            # Check arities match if they exist
            if hasattr(self.examples.example_structure, "input_arity"):
                if (
                    self.examples.example_structure.input_arity
                    != other.examples.example_structure.input_arity
                ):
                    return False

        # Compare symbolic definitions
        if hasattr(self, "_symbolic") and hasattr(other, "_symbolic"):
            try:
                # Get function signatures
                self_sig = self._symbolic.__code__.co_argcount
                other_sig = other._symbolic.__code__.co_argcount

                if self_sig != other_sig:
                    return False

                # Create dummy arguments for testing symbolic equality
                dummy_args = tuple(0 for _ in range(self_sig))

                # Compare symbolic expressions with dummy arguments
                self_expr = self.symbolic(*dummy_args)
                other_expr = other.symbolic(*dummy_args)
                return self_expr == other_expr
            except Exception:
                # If any error occurs during comparison, consider entities different
                return False

        return False

    def __hash__(self) -> int:
        """
        Make Entity hashable based on name and type.
        This is a conservative implementation - two equal entities will have the same hash,
        but two entities with the same hash may not be equal.
        """
        return hash((self.name, type(self)))


class Concept(Entity):
    """
    A mathematical concept represents a mathematical object, property, function, or relation.
    Examples include:
    - Properties: is_prime, is_even
    - Functions: addition, multiplication
    - Relations: less_than, divides
    - Constructions: specific groups, sets
    """

    def __init__(
        self,
        name: str,
        description: str,
        symbolic_definition: callable,
        computational_implementation: callable,
        example_structure: ExampleStructure,
        lean4_translation: "Optional[callable]" = None,
        prolog_translation: "Optional[callable]" = None,
        z3_translation: "Optional[callable]" = None,
        can_add_examples: bool = True,
        can_add_nonexamples: bool = True,
    ):
        super().__init__(
            name,
            description,
            symbolic_definition,
            computational_implementation,
            example_structure,
            lean4_translation,
            prolog_translation,
            z3_translation,
            can_add_examples,
            can_add_nonexamples,
        )


class Conjecture(Entity):
    """
    A mathematical conjecture that may or may not be provable.
    Conjectures can have:
    1. Symbolic definition (required)
    2. Computational implementation (optional - may be partial or None)
    3. Examples and nonexamples
    4. Translations to target languages
    """

    def __init__(
        self,
        name: str,
        description: str,
        symbolic_definition: callable,
        example_structure: "Optional[ExampleStructure]" = None,
        lean4_translation: "Optional[callable]" = None,
        prolog_translation: "Optional[callable]" = None,
        z3_translation: "Optional[callable]" = None,
        computational_implementation: callable = None,
        can_add_examples: bool = True, 
        can_add_nonexamples: bool = True,
    ):
        # For conjectures, computational_implementation might be a partial check
        # or a function that returns None/raises NotImplementedError
        if computational_implementation is None:
            computational_implementation = lambda *args: None
        super().__init__(
            name,
            description,
            symbolic_definition,
            computational_implementation,
            example_structure,
            lean4_translation,
            prolog_translation,
            z3_translation,
            can_add_examples,
            can_add_nonexamples,
        )

    def verify_example(self, value: "Union[Any, Tuple[Any, ...]]") -> bool:
        """Conjectures don't have examples to verify"""
        raise NotImplementedError("Conjectures don't have examples to verify")

    def add_example(self, value: "Union[Any, Tuple[Any, ...]]", override: bool = False):
        """Conjectures don't have examples"""
        raise NotImplementedError("Conjectures don't have examples")

    def add_nonexample(self, value: "Union[Any, Tuple[Any, ...]]", override: bool = False):
        """Conjectures don't have non-examples"""
        raise NotImplementedError("Conjectures don't have non-examples")


class Theorem(Entity):
    """
    Represents a proven mathematical statement with an associated proof.
    Unlike conjectures, theorems have been formally verified.
    """

    def __init__(
        self,
        name: str,
        description: str,
        symbolic_definition: callable,
        proof: Proof,
        example_structure: "Optional[ExampleStructure]" = None,
        lean4_translation: "Optional[callable]" = None,
        prolog_translation: "Optional[callable]" = None,
        z3_translation: "Optional[callable]" = None,
        computational_implementation: callable = None,
        can_add_examples: bool = True,
        can_add_nonexamples: bool = True,
    ):
        super().__init__(
            name=name,
            description=description,
            symbolic_definition=symbolic_definition,
            computational_implementation=computational_implementation,
            example_structure=example_structure,
            lean4_translation=lean4_translation,
            prolog_translation=prolog_translation,
            z3_translation=z3_translation,
            can_add_examples=can_add_examples,
            can_add_nonexamples=can_add_nonexamples,
        )
        self.proof = proof


@contextmanager
def timeout(seconds: int):
    """Context manager for timing out function calls."""
    import threading

    # Only use signals in the main thread
    if threading.current_thread() is threading.main_thread():
        def handler(signum, frame):
            raise TimeoutError("Function call timed out")

        # Set up the signal handler
        old_handler = signal.signal(signal.SIGALRM, handler)
        signal.alarm(seconds)

        try:
            yield
        finally:
            # Restore the old handler and cancel the alarm
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        # In non-main threads, just yield without timeout
        yield
