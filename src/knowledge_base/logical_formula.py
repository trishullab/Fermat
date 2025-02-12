from abc import ABC, abstractmethod
from typing import List, Union, Optional, Any, Tuple, TYPE_CHECKING
import re
import signal
from enum import Enum
from functools import total_ordering

if TYPE_CHECKING:
    from typing import Union, Tuple, Any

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
        return f"Or({self.left.to_z3(optimize, ctx)}, {self.right.to_z3(optimize, ctx)})"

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

# Quantifiers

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

class SetExpr(Expression):
    """Represents a set (or type) in our language.
    For simplicity, this example uses a list of elements (which themselves are Expressions).
    In a more advanced setting the set may be defined by a predicate.
    """
    def __init__(self, elements: List[Expression]):
        self.elements = elements

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        elems = ", ".join(e.to_lean4(optimize, ctx) for e in self.elements)
        return f"{{{elems}}}"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        elems = ", ".join(e.to_prolog(optimize, ctx) for e in self.elements)
        return f"[{elems}]"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Z3 does not have a built‐in set literal in the same way; this is a placeholder.
        elems = ", ".join(e.to_z3(optimize, ctx) for e in self.elements)
        return f"Set({elems})"

class Union(Expression):
    def __init__(self, set1: Expression, set2: Expression):
        self.set1 = set1
        self.set2 = set2

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.set1.to_lean4(optimize, ctx)} ∪ {self.set2.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"union({self.set1.to_prolog(optimize, ctx)}, {self.set2.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"SetUnion({self.set1.to_z3(optimize, ctx)}, {self.set2.to_z3(optimize, ctx)})"

class Intersection(Expression):
    def __init__(self, set1: Expression, set2: Expression):
        self.set1 = set1
        self.set2 = set2

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.set1.to_lean4(optimize, ctx)} ∩ {self.set2.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"intersection({self.set1.to_prolog(optimize, ctx)}, {self.set2.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"SetIntersect({self.set1.to_z3(optimize, ctx)}, {self.set2.to_z3(optimize, ctx)})"

class SetDifference(Expression):
    def __init__(self, set1: Expression, set2: Expression):
        self.set1 = set1
        self.set2 = set2

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.set1.to_lean4(optimize, ctx)} \\ {self.set2.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"set_difference({self.set1.to_prolog(optimize, ctx)}, {self.set2.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"SetDifference({self.set1.to_z3(optimize, ctx)}, {self.set2.to_z3(optimize, ctx)})"

class Subset(Expression):
    def __init__(self, set1: Expression, set2: Expression):
        self.set1 = set1
        self.set2 = set2

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"({self.set1.to_lean4(optimize, ctx)} ⊆ {self.set2.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"subset({self.set1.to_prolog(optimize, ctx)}, {self.set2.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"Subset({self.set1.to_z3(optimize, ctx)}, {self.set2.to_z3(optimize, ctx)})"

# =============================================================================
# Group Theory Classes
# TODO(George; 2/11): This is not expressive enough -- add more later.
# =============================================================================

class GroupDefinition(Expression):
    """A group is defined by its carrier set, binary operation, identity element, and inverse function."""
    def __init__(self,
                 carrier: Expression,
                 op: Expression,
                 identity: Expression,
                 inverse_func: Expression):
        self.carrier = carrier
        self.op = op
        self.identity = identity
        self.inverse_func = inverse_func

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # This is a simplified Lean 4 structure.
        return (
            "structure Group where\n"
            "  carrier : Type\n"
            "  op : carrier → carrier → carrier\n"
            "  identity : carrier\n"
            "  inv : carrier → carrier\n"
            "  -- Group axioms would go here\n"
        )

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Prolog representation might list components as facts.
        return (
            f"group(carrier({self.carrier.to_prolog(optimize, ctx)}), "
            f"op({self.op.to_prolog(optimize, ctx)}), "
            f"identity({self.identity.to_prolog(optimize, ctx)}), "
            f"inverse({self.inverse_func.to_prolog(optimize, ctx)}).)"
        )

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # In Z3, one would declare sorts and functions. Here is a placeholder.
        return (
            f"; Z3 Group Definition:\n"
            f"(declare-sort Group)\n"
            f"(declare-fun op (Group Group) Group)\n"
            f"(declare-const identity Group)\n"
            f"(declare-fun inv (Group) Group)\n"
            f"; Axioms would be added here\n"
        )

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

class Set(Expression):
    """
    Represents a set with a specified element type.
    Can be defined either by listing elements or by a predicate.
    """
    def __init__(self, domain: Expression, elements: Optional[List[Expression]] = None, predicate: Optional[Expression] = None):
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
            raise NotImplementedError("Evaluation of predicate-defined sets requires a proper bounding strategy")
        return None

class SetCardinality(Expression):
    """Represents the cardinality of a set"""
    def __init__(self, set_expr: Expression):
        if not isinstance(set_expr, (Set, ConceptApplication)):
            raise TypeError("SetCardinality can only be applied to set-valued expressions")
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
                result = self.set.concept.compute(*[arg.evaluate() for arg in self.set.args])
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
                result = self.set_expr.concept.compute(*[arg.evaluate() for arg in self.set_expr.args])
                if isinstance(result, set):
                    return sum(result)
            except (AttributeError, TypeError):
                pass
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
        self.base = base   # Starting value
        self.step_fn = step_fn  # Function to apply at each step

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"(fold {self.count.to_lean4(optimize, ctx)} {self.base.to_lean4(optimize, ctx)} {self.step_fn.to_lean4(optimize, ctx)})"

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        return f"fold({self.count.to_prolog(optimize, ctx)}, {self.base.to_prolog(optimize, ctx)}, {self.step_fn.to_prolog(optimize, ctx)})"

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        # Z3 doesn't have direct fold, we'd need to use recursion/quantifiers
        return f"(fold {self.count.to_z3(optimize, ctx)} {self.base.to_z3(optimize, ctx)} {self.step_fn.to_z3(optimize, ctx)})"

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
            if (isinstance(self.left, Set) and isinstance(self.right, Set) and 
                self.left.elements is not None and self.right.elements is not None):
                left_vals = self.left.evaluate()
                right_vals = self.right.evaluate()
                if left_vals is not None and right_vals is not None:
                    return left_vals == right_vals
            
            return None  # Cannot evaluate equality
        except AttributeError:
            return None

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

    @staticmethod
    def is_tuple_type(*types: 'ExampleType') -> 'ExampleType':
        """Creates a tuple type from multiple ExampleTypes"""
        return tuple(types)

    def __eq__(self, other):
        if isinstance(other, tuple) and isinstance(self, tuple):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return super().__eq__(other)

@total_ordering
class Example:
    """
    Represents an example or nonexample of a mathematical concept.
    For unary concepts (like is_prime), value is a single item.
    For binary concepts (like multiplication), value is a tuple.
    For concepts with different input/output types (like proper_divisors),
    example_type should be a tuple of types matching the value tuple.
    """
    def __init__(self, value: 'Union[Any, Tuple[Any, ...]]', example_type: 'Union[ExampleType, Tuple[ExampleType, ...]]', is_example: bool = True):
        self.value = value
        self.example_type = example_type
        self.is_example = is_example
        
        # Validate value type based on example_type
        if not self._validate_type():
            raise TypeError(f"Value {value} is not valid for example type {example_type}")

    def _validate_type(self) -> bool:
        """Validate that the value matches the expected type"""
        # For tuple types, validate each component
        if isinstance(self.example_type, tuple):
            if not isinstance(self.value, tuple):
                return False
            if len(self.value) != len(self.example_type):
                return False
            return all(self._validate_single_type(val, typ) 
                      for val, typ in zip(self.value, self.example_type))
        
        # For single types, validate directly
        return self._validate_single_type(self.value, self.example_type)

    def _validate_single_type(self, value: Any, example_type: ExampleType) -> bool:
        """Validate a single value against its expected type"""
        if example_type == ExampleType.NUMERIC:
            return isinstance(value, (int, float))
        elif example_type == ExampleType.SET:
            return isinstance(value, (set, frozenset))
        elif example_type == ExampleType.GROUP:
            return hasattr(value, 'carrier')
        elif example_type == ExampleType.FUNCTION:
            return callable(value)
        return False

    def size(self) -> 'Union[int, float, Tuple[int, ...]]':
        """
        Returns a measure of the size of the example.
        For numeric values: absolute value
        For sets: cardinality
        For tuples: tuple of sizes
        For groups: size of carrier set
        """
        if isinstance(self.example_type, tuple):
            return tuple(self._single_size(val, typ) 
                        for val, typ in zip(self.value, self.example_type))
        return self._single_size(self.value, self.example_type)

    def _single_size(self, value: Any, example_type: ExampleType) -> int:
        """Calculate size for a single value of given type"""
        if example_type == ExampleType.NUMERIC:
            return abs(value)
        elif example_type == ExampleType.SET:
            return len(value)
        elif example_type == ExampleType.GROUP:
            return len(value.carrier)
        return float('inf')  # Functions don't have a well-defined size

    def __eq__(self, other: 'Example') -> bool:
        if not isinstance(other, Example):
            return NotImplemented
        return (self.value == other.value and 
                self.example_type == other.example_type and 
                self.is_example == other.is_example)

    def __lt__(self, other: 'Example') -> bool:
        if not isinstance(other, Example):
            return NotImplemented
        if self.example_type != other.example_type:
            return self.example_type.value < other.example_type.value
        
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

class ExampleCollection:
    """
    Manages a collection of examples and nonexamples for a concept.
    All examples in a set must be of the same type.
    """
    def __init__(self, example_type: ExampleType):
        self.example_type = example_type
        self.examples: 'List[Example]' = []
        self.nonexamples: 'List[Example]' = []

    def add(self, example: Example, verify_fn: 'Optional[callable]' = None):
        """
        Add an example or nonexample.
        If verify_fn is provided, use it to verify the example is correct.
        """
        if example.example_type != self.example_type:
            raise TypeError(f"Example type {example.example_type} does not match set type {self.example_type}")

        # Verify example if function provided
        if verify_fn is not None:
            try:
                # Set 1-second timeout
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(1)
                
                if isinstance(example.value, tuple):
                    # For operations with results (e.g., multiplication)
                    if len(example.value) > 2:  # Has inputs and expected output
                        inputs = example.value[:-1]  # All but last value are inputs
                        expected_output = example.value[-1]  # Last value is expected output
                        actual_output = verify_fn(*inputs)
                        is_valid = (actual_output == expected_output) == example.is_example
                    else:  # Just inputs for predicates
                        is_valid = verify_fn(*example.value) == example.is_example
                else:
                    is_valid = verify_fn(example.value) == example.is_example
                    
                signal.alarm(0)  # Disable alarm
                
                if not is_valid:
                    raise ValueError(f"Example {example.value} verification failed")
            except TimeoutError:
                # If verification times out, proceed without verification
                pass
            except Exception as e:
                raise ValueError(f"Example verification failed: {str(e)}")

        target_list = self.examples if example.is_example else self.nonexamples
        target_list.append(example)
        target_list.sort()  # Sort using Example's comparison methods

    def get_smallest_examples(self, n: int) -> 'List[Example]':
        """Return the n smallest examples"""
        return sorted(self.examples)[:n]

    def get_smallest_nonexamples(self, n: int) -> 'List[Example]':
        """Return the n smallest nonexamples"""
        return sorted(self.nonexamples)[:n]

    def get_examples(self, limit: 'Optional[int]' = None) -> 'List[Example]':
        """Get examples, optionally limited to a certain number"""
        return self.examples[:limit] if limit else self.examples

    def get_nonexamples(self, limit: 'Optional[int]' = None) -> 'List[Example]':
        """Get nonexamples, optionally limited to a certain number"""
        return self.nonexamples[:limit] if limit else self.nonexamples

# =============================================================================
# Mathematical Concepts
# =============================================================================

class MathConcept:
    """
    Bundles together the symbolic definition and computational interpretation of a mathematical concept.
    Now includes examples and nonexamples of the concept.
    """
    def __init__(self, 
                 name: str,
                 description: str,
                 symbolic_definition: callable,
                 computational_implementation: callable,
                 example_type: ExampleType = ExampleType.NUMERIC,
                 lean4_translation: 'Optional[callable]' = None,
                 prolog_translation: 'Optional[callable]' = None,
                 z3_translation: 'Optional[callable]' = None):
        self.name = name
        self.description = description
        self._symbolic = symbolic_definition
        self._compute = computational_implementation
        self._lean4 = lean4_translation
        self._prolog = prolog_translation
        self._z3 = z3_translation
        self.examples = ExampleCollection(example_type)
    
    def add_example(self, value: 'Union[Any, Tuple[Any, ...]]'):
        """Add an example of the concept"""
        example = Example(value, self.examples.example_type, True)
        self.examples.add(example, self._compute)

    def add_nonexample(self, value: 'Union[Any, Tuple[Any, ...]]'):
        """Add a nonexample of the concept"""
        example = Example(value, self.examples.example_type, False)
        self.examples.add(example, self._compute)

    def get_smallest_examples(self, n: int) -> 'List[Example]':
        """Get the n smallest examples"""
        return self.examples.get_smallest_examples(n)

    def get_smallest_nonexamples(self, n: int) -> 'List[Example]':
        """Get the n smallest nonexamples"""
        return self.examples.get_smallest_nonexamples(n)

    def verify_example(self, value: 'Union[Any, Tuple[Any, ...]]') -> bool:
        """
        Verify if a given value is actually an example of the concept
        by using the computational implementation
        """
        try:
            if isinstance(value, tuple):
                return bool(self._compute(*value))
            return bool(self._compute(value))
        except Exception:
            return False

    def symbolic(self, *args) -> Expression:
        """Returns the raw symbolic mathematical definition"""
        return self._symbolic(*args)
    
    def compute(self, *args):
        """Returns the computational result"""
        return self._compute(*args)

    # Note(George; 2/11): This is a method (paired with the Context class) meant to avoid variable name conflicts. It has not been *thoroughly* tested.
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
        lean_pattern = r'([∀∃])\s*(\w+)\s*:\s*[^,\s)]*'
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
        z3_pattern = r'(forall|exists)\s*\(\((\w+)\s+[^)]*\)\)'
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
        prolog_pattern = r'(forall|exists)\s*\((\w+)\s*,'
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
            pattern = r'\b' + re.escape(var) + r'\b'
            translation = re.sub(pattern, fresh_var, translation)

        return translation

    def to_lean4(self, *args, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Returns Lean 4 translation. If optimize=True, uses optimized translation if available."""
        # First translate all arguments
        translated_args = [arg.to_lean4(optimize, ctx) if isinstance(arg, Expression) else str(arg) for arg in args]
        # Get the translation, either from manual override or symbolic definition
        if optimize and self._lean4:
            translation = self._lean4(*translated_args)
        else:
            translation = self.symbolic(*args).to_lean4(optimize, ctx)
        # Always apply variable replacement
        return self._replace_bound_vars(translation, ctx)

    def to_prolog(self, *args, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        """Returns Prolog translation. If optimize=True, uses optimized translation if available."""
        # First translate all arguments
        translated_args = [arg.to_prolog(optimize, ctx) if isinstance(arg, Expression) else str(arg) for arg in args]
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
        translated_args = [arg.to_z3(optimize, ctx) if isinstance(arg, Expression) else str(arg) for arg in args]
        # Get the translation, either from manual override or symbolic definition
        if optimize and self._z3:
            translation = self._z3(*translated_args)
        else:
            translation = self.symbolic(*args).to_z3(optimize, ctx)
        # Always apply variable replacement
        return self._replace_bound_vars(translation, ctx)

    def __call__(self, *args) -> Expression:
        """
        Returns symbolic definition unless one of the arguments is a MathConcept.
        """
        # Check if any of the arguments is a MathConcept
        if any(isinstance(arg, MathConcept) for arg in args):
            # If we have nested concepts, evaluate them first
            evaluated_args = [arg(*args) if isinstance(arg, MathConcept) else arg for arg in args]
            return self.symbolic(*evaluated_args)
        # Otherwise just return the symbolic definition
        return self.symbolic(*args)

class ConceptApplication(Expression):
    """Represents application of a mathematical concept"""
    def __init__(self, concept: 'MathConcept', *args):
        self.concept = concept
        self.args = args

    def to_lean4(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._lean4:
            translated_args = [arg.to_lean4(optimize, ctx) if isinstance(arg, Expression) else str(arg) for arg in self.args]
            return self.concept._lean4(*translated_args)
        return self.concept.symbolic(*self.args).to_lean4(optimize, ctx)

    def to_prolog(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._prolog:
            translated_args = [arg.to_prolog(optimize, ctx) if isinstance(arg, Expression) else str(arg) for arg in self.args]
            return self.concept._prolog(*translated_args)
        return self.concept.symbolic(*self.args).to_prolog(optimize, ctx)

    def to_z3(self, optimize: bool = True, ctx: Optional[Context] = None) -> str:
        if optimize and self.concept._z3:
            translated_args = [arg.to_z3(optimize, ctx) if isinstance(arg, Expression) else str(arg) for arg in self.args]
            return self.concept._z3(*translated_args)
        return self.concept.symbolic(*self.args).to_z3(optimize, ctx)

# =============================================================================
# Demonstrations: Basic arithmetic concepts with translation overrides
# Question(George; 2/11): Should we have a separate file for examples & tests?
# TODO(George; 2/11): Add demonstrations for set theory (De Morgan's Laws, etc.) and group theory (order of an element, etc.)
# =============================================================================

addition = MathConcept(
    name="addition",
    description="Addition of natural numbers defined by repeated succession",
    symbolic_definition=lambda a, b: 
        Fold(b, a, Lambda("x", Succ(PropVar("x")))),
    computational_implementation=lambda a, b: a + b,
    example_type=ExampleType.is_tuple_type(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
    lean4_translation=lambda a, b: f"({a} + {b})",
    prolog_translation=lambda a, b: f"plus({a}, {b}, Result)",
    z3_translation=lambda a, b: f"(+ {a} {b})"
)

multiplication = MathConcept(
    name="multiplication",
    description="Multiplication of natural numbers defined by repeated addition",
    symbolic_definition=lambda a, b:
        Fold(b, Zero(), Lambda("x", addition(PropVar("x"), a))),
    computational_implementation=lambda a, b: a * b,
    example_type=ExampleType.is_tuple_type(ExampleType.NUMERIC, ExampleType.NUMERIC, ExampleType.NUMERIC),
    lean4_translation=lambda a, b: f"({a} * {b})",
    prolog_translation=lambda a, b: f"times({a}, {b}, Result)",
    z3_translation=lambda a, b: f"(* {a} {b})"
)

# Update divides concept to use simpler manual translations
divides = MathConcept(
    name="divides",
    description="a divides b if there exists n such that b = a*n",
    symbolic_definition=lambda a, b: 
        Exists("n", NatDomain(), 
            Equals(b, multiplication(a, PropVar("n")))
        ),
    computational_implementation=lambda a, b: b % a == 0,
    example_type=ExampleType.NUMERIC,
    lean4_translation=lambda a, b: f"(∃ n : ℕ, {b} = {a} * n)",
    prolog_translation=lambda a, b: f"(0 is {b} mod {a})",
    z3_translation=lambda a, b: f"(exists ((n Int)) (= {b} (* {a} n)))"
)

less_than = MathConcept(
    name="less_than",
    description="a < b if there exists m such that b = a + succ(m)",
    symbolic_definition=lambda a, b:
        Exists("m", NatDomain(),
            Equals(b, addition(a, Succ(PropVar("m"))))
        ),
    computational_implementation=lambda a, b: a < b,
    example_type=ExampleType.NUMERIC,
    lean4_translation=lambda a, b, ctx=None: f"({a} < {b})",
    prolog_translation=lambda a, b: f"({a} < {b})",
    z3_translation=lambda a, b: f"(< {a} {b})"
)

# Now we can define proper_divisors using divides and less_than
proper_divisors = MathConcept(
    name="proper_divisors",
    description="The set of proper divisors of n (positive divisors less than n)",
    symbolic_definition=lambda n: 
        Set(
            domain=NatDomain(),
            predicate=Lambda("d", And(
                And(
                    ConceptApplication(divides, PropVar("d"), n),
                    ConceptApplication(less_than, Zero(), PropVar("d"))
                ),
                ConceptApplication(less_than, PropVar("d"), n)
            ))
        ),
    computational_implementation=lambda n: 
        {i for i in range(1, n) if n % i == 0},
    example_type=ExampleType.is_tuple_type(ExampleType.NUMERIC, ExampleType.SET)
)

# Define is_prime using proper_divisors and divides
is_prime = MathConcept(
    name="is_prime",
    description="A number greater than 1 whose number of divisors is exactly 2",
    symbolic_definition=lambda n:
        And(
            ConceptApplication(less_than, Nat(1), n),
            Equals(
                SetCardinality(
                    Set(
                        domain=NatDomain(),
                        predicate=Lambda("k", ConceptApplication(divides, PropVar("k"), n))
                    )
                ),
                Nat(2)
            )
        ),
    computational_implementation=lambda n:
        n > 1 and all(n % i != 0 for i in range(2, int(n ** 0.5) + 1))
)

# Define is_perfect using proper_divisors
is_perfect = MathConcept(
    name="is_perfect",
    description="A number that equals the sum of its proper divisors",
    symbolic_definition=lambda n:
        Equals(n, SetSum(ConceptApplication(proper_divisors, n))),
    computational_implementation=lambda n: 
        n == sum(i for i in range(1, n) if n % i == 0)
)

# Define is_even using divides
is_even = MathConcept(
    name="is_even",
    description="A number divisible by 2",
    symbolic_definition=lambda n: 
        ConceptApplication(divides, Nat(2), n),
    computational_implementation=lambda n: n % 2 == 0
)

# Define leq_than (less than or equal)
leq_than = MathConcept(
    name="leq_than",
    description="a ≤ b if there exists m such that b = a + m",
    symbolic_definition=lambda a, b:
        Exists("m", NatDomain(),
            Equals(b, addition(a, PropVar("m")))
        ),
    computational_implementation=lambda a, b: a <= b,
    lean4_translation=lambda a, b, ctx=None: f"({a} ≤ {b})",
    prolog_translation=lambda a, b: f"({a} =< {b})",
    z3_translation=lambda a, b: f"(<= {a} {b})"
)

# Define greater_than using negation of leq_than
greater_than = MathConcept(
    name="greater_than",
    description="a > b if not (a ≤ b)",
    symbolic_definition=lambda a, b:
        Not(ConceptApplication(leq_than, a, b)),
    computational_implementation=lambda a, b: a > b,
    lean4_translation=lambda a, b: f"({a} > {b})",
    prolog_translation=lambda a, b: f"({a} > {b})",
    z3_translation=lambda a, b: f"(> {a} {b})"
)

# Define geq_than using negation of less_than
geq_than = MathConcept(
    name="geq_than",
    description="a ≥ b if not (a < b)",
    symbolic_definition=lambda a, b:
        Not(ConceptApplication(less_than, a, b)),
    computational_implementation=lambda a, b: a >= b,
    lean4_translation=lambda a, b: f"({a} ≥ {b})",
    prolog_translation=lambda a, b: f"({a} >= {b})",
    z3_translation=lambda a, b: f"(>= {a} {b})"
)

# Update gcd definition to use simpler manual translations
gcd = MathConcept(
    name="gcd",
    description="Greatest common divisor - largest number that divides both inputs",
    symbolic_definition=lambda a, b:
        Lambda("d", And(
            And(
                ConceptApplication(divides, PropVar("d"), a),
                ConceptApplication(divides, PropVar("d"), b)
            ),
            Forall("k", NatDomain(),
                Implies(
                    And(
                        ConceptApplication(divides, PropVar("k"), a),
                        ConceptApplication(divides, PropVar("k"), b)
                    ),
                    ConceptApplication(leq_than, PropVar("k"), PropVar("d"))
                )
            )
        )),
    computational_implementation=lambda a, b:
        b if a == 0 else gcd.compute(b % a, a)
)

# Update lcm definition to use simpler manual translations
lcm = MathConcept(
    name="lcm",
    description="Least common multiple - smallest number divisible by both inputs",
    symbolic_definition=lambda a, b:
        Lambda("l", And(
            And(
                ConceptApplication(divides, a, PropVar("l")),
                ConceptApplication(divides, b, PropVar("l"))
            ),
            Forall("k", NatDomain(),
                Implies(
                    And(
                        ConceptApplication(divides, a, PropVar("k")),
                        ConceptApplication(divides, b, PropVar("k"))
                    ),
                    ConceptApplication(leq_than, PropVar("l"), PropVar("k"))
                )
            )
        )),
    computational_implementation=lambda a, b:
        abs(a * b) // gcd.compute(a, b)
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
        print("Arguments:", ", ".join(str(arg.value) if isinstance(arg, Nat) else str(arg) for arg in args))
        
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
            if all(hasattr(arg, 'evaluate') for arg in args):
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
    is_perfect.add_example(28)  # Valid example - sum of proper divisors (1+2+4+7+14) equals 28
    is_perfect.add_nonexample(10)  # Valid nonexample - sum of proper divisors (1+2+5) doesn't equal 10
    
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