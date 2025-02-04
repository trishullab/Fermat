from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional, Union
from abc import ABC, abstractmethod

class QuantifierType(Enum):
    FORALL = "∀"
    EXISTS = "∃"

class ConnectiveType(Enum):
    AND = "∧"
    OR = "∨"
    IMPLIES = "⇒"
    IFF = "⇔"
    NOT = "¬"

@dataclass
class Variable:
    """Represents a variable in a logical formula."""
    name: str
    type_: str  # e.g., "Int", "Set", "Group", etc.

@dataclass
class Constant:
    """Represents a constant in a logical formula."""
    value: Any
    type_: str

class Term(ABC):
    """Abstract base class for terms in logical formulas."""
    @abstractmethod
    def __str__(self) -> str:
        pass

@dataclass
class VariableTerm(Term):
    """A term that is a variable."""
    variable: Variable
    
    def __str__(self) -> str:
        return f"{self.variable.name}"

@dataclass
class ConstantTerm(Term):
    """A term that is a constant."""
    constant: Constant
    
    def __str__(self) -> str:
        return str(self.constant.value)

@dataclass
class FunctionTerm(Term):
    """A term that is a function application."""
    function_name: str
    arguments: List[Term]
    
    def __str__(self) -> str:
        args_str = ", ".join(str(arg) for arg in self.arguments)
        return f"{self.function_name}({args_str})"

class Formula(ABC):
    """Abstract base class for logical formulas."""
    @abstractmethod
    def __str__(self) -> str:
        pass

@dataclass
class AtomicFormula(Formula):
    """An atomic formula (predicate application)."""
    predicate_name: str
    arguments: List[Term]
    
    def __str__(self) -> str:
        args_str = ", ".join(str(arg) for arg in self.arguments)
        return f"{self.predicate_name}({args_str})"

@dataclass
class ConnectiveFormula(Formula):
    """A formula formed by connecting other formulas."""
    connective: ConnectiveType
    subformulas: List[Formula]
    
    def __str__(self) -> str:
        if self.connective == ConnectiveType.NOT:
            return f"{self.connective.value}{str(self.subformulas[0])}"
        subformulas_str = f" {self.connective.value} ".join(str(f) for f in self.subformulas)
        return f"({subformulas_str})"

@dataclass
class QuantifiedFormula(Formula):
    """A formula with a quantifier (∀ or ∃)."""
    
    def __init__(self, quantifier: QuantifierType, variable: Variable, subformula: Formula):
        self.quantifier = quantifier
        self.variable = variable
        self.subformula = subformula
    
    def __str__(self) -> str:
        return f"{self.quantifier.value}{self.variable.name}:{self.variable.type_}. {self.subformula}"
