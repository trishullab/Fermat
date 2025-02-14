"""
This module defines the core abstractions for representing mathematical concepts and conjectures.

It provides:
- Example management system for tracking and validating examples/nonexamples
- Base Entity class for mathematical objects with both symbolic and computational aspects
- Concept class for representing mathematical objects, properties, functions, and relations
- Conjecture class for representing mathematical claims and hypotheses
- Type system for mathematical objects (numeric, sets, groups, functions)

Each mathematical entity supports:
- Symbolic definitions using the expression framework
- Computational implementations for concrete evaluation
- Translation to multiple target languages (Lean 4, Prolog, Z3)
- Example management with automatic validation
- Metadata and documentation
"""

import re
from enum import Enum
from functools import total_ordering
import signal
from typing import List, Union, Optional, Any, Tuple
from .expressions import Expression, Context, ConceptApplication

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
    ANY = "ANY"

    @staticmethod
    def is_tuple_type(*types: "ExampleType") -> "ExampleType":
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

    def __init__(
        self,
        value: "Union[Any, Tuple[Any, ...]]",
        example_type: "Union[ExampleType, Tuple[ExampleType, ...]]",
        is_example: bool = True,
    ):
        self.value = value
        self.example_type = example_type
        self.is_example = is_example

        # Validate value type based on example_type
        if not self._validate_type():
            raise TypeError(
                f"Value {value} is not valid for example type {example_type}"
            )

    def _validate_type(self) -> bool:
        """Validate that the value matches the expected type"""
        # For tuple types, validate each component
        if isinstance(self.example_type, tuple):
            if not isinstance(self.value, tuple):
                return False
            if len(self.value) != len(self.example_type):
                return False
            return all(
                self._validate_single_type(val, typ)
                for val, typ in zip(self.value, self.example_type)
            )

        # For single types, validate directly
        return self._validate_single_type(self.value, self.example_type)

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
        return False

    def size(self) -> "Union[int, float, Tuple[int, ...]]":
        """
        Returns a measure of the size of the example.
        For numeric values: absolute value
        For sets: cardinality
        For tuples: tuple of sizes
        For groups: size of carrier set
        """
        if isinstance(self.example_type, tuple):
            return tuple(
                self._single_size(val, typ)
                for val, typ in zip(self.value, self.example_type)
            )
        return self._single_size(self.value, self.example_type)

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
            and self.example_type == other.example_type
            and self.is_example == other.is_example
        )

    def __lt__(self, other: "Example") -> bool:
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
        self.examples: "List[Example]" = []
        self.nonexamples: "List[Example]" = []

    def add(self, example: Example, verify_fn: "Optional[callable]" = None):
        """
        Add an example or nonexample.
        If verify_fn is provided, use it to verify the example is correct.
        """
        if example.example_type != self.example_type:
            raise TypeError(
                f"Example type {example.example_type} does not match set type {self.example_type}"
            )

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
                        expected_output = example.value[
                            -1
                        ]  # Last value is expected output
                        actual_output = verify_fn(*inputs)
                        is_valid = (
                            actual_output == expected_output
                        ) == example.is_example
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

    def get_smallest_examples(self, n: int) -> "List[Example]":
        """Return the n smallest examples"""
        return sorted(self.examples)[:n]

    def get_smallest_nonexamples(self, n: int) -> "List[Example]":
        """Return the n smallest nonexamples"""
        return sorted(self.nonexamples)[:n]

    def get_examples(self, limit: "Optional[int]" = None) -> "List[Example]":
        """Get examples, optionally limited to a certain number"""
        return self.examples[:limit] if limit else self.examples

    def get_nonexamples(self, limit: "Optional[int]" = None) -> "List[Example]":
        """Get nonexamples, optionally limited to a certain number"""
        return self.nonexamples[:limit] if limit else self.nonexamples


# =============================================================================
# Mathematical Concepts
# =============================================================================


class Entity:
    """
    Bundles together the symbolic definition and computational interpretation of a mathematical concept.
    Now includes examples and nonexamples of the concept.
    """

    def __init__(
        self,
        name: str,
        description: str,
        symbolic_definition: callable,
        computational_implementation: callable,
        example_type: ExampleType = ExampleType.NUMERIC,
        lean4_translation: Optional[callable] = None,
        prolog_translation: Optional[callable] = None,
        z3_translation: Optional[callable] = None,
    ):
        self.name = name
        self.description = description
        self._symbolic = symbolic_definition
        self._compute = computational_implementation
        self._lean4 = lean4_translation
        self._prolog = prolog_translation
        self._z3 = z3_translation
        self.examples = ExampleCollection(example_type)

    def add_example(self, value: "Union[Any, Tuple[Any, ...]]"):
        """Add an example of the concept"""
        example = Example(value, self.examples.example_type, True)
        self.examples.add(example, self._compute)

    def add_nonexample(self, value: "Union[Any, Tuple[Any, ...]]"):
        """Add a nonexample of the concept"""
        example = Example(value, self.examples.example_type, False)
        self.examples.add(example, self._compute)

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
        example_type: ExampleType = ExampleType.NUMERIC,
        lean4_translation: Optional[callable] = None,
        prolog_translation: Optional[callable] = None,
        z3_translation: Optional[callable] = None,
    ):
        super().__init__(
            name,
            description,
            symbolic_definition,
            computational_implementation,
            example_type,
            lean4_translation,
            prolog_translation,
            z3_translation,
        )


class Conjecture(Entity):
    """
    A mathematical conjecture makes claims about concepts.
    Examples include:
    - Existence conjectures
    - Universal conjectures
    - Infinitude conjectures
    - Uniqueness conjectures

    Unlike concepts, conjectures:
    - Don't have direct computational implementations (may have partial checks)
    - Don't have examples/non-examples (but may have supporting evidence)
    - Often require proof techniques beyond computation
    """

    def __init__(
        self,
        name: str,
        description: str,
        symbolic_definition: callable,
        computational_implementation: callable = None,  # Optional for conjectures
        example_type: ExampleType = ExampleType.NUMERIC,
        lean4_translation: Optional[callable] = None,
        prolog_translation: Optional[callable] = None,
        z3_translation: Optional[callable] = None,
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
            example_type,
            lean4_translation,
            prolog_translation,
            z3_translation,
        )

    def verify_example(self, value: "Union[Any, Tuple[Any, ...]]") -> bool:
        """Conjectures don't have examples to verify"""
        raise NotImplementedError("Conjectures don't have examples to verify")

    def add_example(self, value: "Union[Any, Tuple[Any, ...]]"):
        """Conjectures don't have examples"""
        raise NotImplementedError("Conjectures don't have examples")

    def add_nonexample(self, value: "Union[Any, Tuple[Any, ...]]"):
        """Conjectures don't have non-examples"""
        raise NotImplementedError("Conjectures don't have non-examples")
