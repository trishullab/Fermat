from abc import ABC, abstractmethod
from typing import List, Optional, Any, Dict, Tuple
from dataclasses import dataclass
from frame.knowledge_base.logical_formula import (
    Formula, Variable, VariableTerm, AtomicFormula, QuantifiedFormula,
    QuantifierType, ConnectiveFormula, ConnectiveType
)

@dataclass
class RuleApplication:
    """Result of applying a rule."""
    formula: Formula
    confidence: float
    metadata: Dict[str, Any]

class Rule(ABC):
    """Abstract base class for concept synthesis rules."""
    
    @property
    @abstractmethod
    def arity(self) -> int:
        """Number of input concepts this rule requires."""
        pass
    
    @abstractmethod
    def apply(self, formulas: List[Formula]) -> List[RuleApplication]:
        """
        Apply the rule to input formulas.
        
        Args:
            formulas: List of input formulas (length should match arity)
            
        Returns:
            List of possible results from applying the rule
        """
        pass

class CompositionRule(Rule):
    """Rule for composing two concepts."""
    
    @property
    def arity(self) -> int:
        return 2
    
    def apply(self, formulas: List[Formula]) -> List[RuleApplication]:
        if len(formulas) != self.arity:
            raise ValueError(f"Expected {self.arity} formulas, got {len(formulas)}")
        
        # TODO: Implement composition of formulas
        # This should handle cases like:
        # - Function composition
        # - Predicate composition
        # - Combining quantifiers
        raise NotImplementedError()

class GeneralizationRule(Rule):
    """Rule for generalizing a concept by weakening conditions."""
    
    @property
    def arity(self) -> int:
        return 1
    
    def apply(self, formulas: List[Formula]) -> List[RuleApplication]:
        if len(formulas) != self.arity:
            raise ValueError(f"Expected {self.arity} formulas, got {len(formulas)}")
        
        # TODO: Implement concept generalization
        # This should handle cases like:
        # - Removing conditions
        # - Weakening bounds
        # - Replacing constants with variables
        raise NotImplementedError()

class ProductRule(Rule):
    """Rule for taking products of concepts."""
    
    @property
    def arity(self) -> int:
        return 2
    
    def apply(self, formulas: List[Formula]) -> List[RuleApplication]:
        if len(formulas) != self.arity:
            raise ValueError(f"Expected {self.arity} formulas, got {len(formulas)}")
        
        # TODO: Implement product construction
        # This should handle cases like:
        # - Cartesian products
        # - Direct products
        # - Semidirect products
        raise NotImplementedError()

class InverseRule(Rule):
    """Rule for taking inverses or opposites of concepts."""
    
    @property
    def arity(self) -> int:
        return 1
    
    def apply(self, formulas: List[Formula]) -> List[RuleApplication]:
        if len(formulas) != self.arity:
            raise ValueError(f"Expected {self.arity} formulas, got {len(formulas)}")
        
        try:
            formula = formulas[0]
            
            # Handle different types of formulas
            if isinstance(formula, AtomicFormula):
                # For atomic formulas, negate them
                return [RuleApplication(
                    formula=ConnectiveFormula(
                        ConnectiveType.NOT,
                        [formula]
                    ),
                    confidence=1.0,
                    metadata={"rule": "inverse", "type": "negation"}
                )]
            
            elif isinstance(formula, QuantifiedFormula):
                # For quantified formulas, try both negation and quantifier switching
                results = []
                
                # Negate the entire formula
                results.append(RuleApplication(
                    formula=ConnectiveFormula(
                        ConnectiveType.NOT,
                        [formula]
                    ),
                    confidence=1.0,
                    metadata={"rule": "inverse", "type": "negation"}
                ))
                
                # Switch quantifier and negate subformula
                new_quantifier = (QuantifierType.EXISTS 
                                if formula.quantifier == QuantifierType.FORALL 
                                else QuantifierType.FORALL)
                results.append(RuleApplication(
                    formula=QuantifiedFormula(
                        new_quantifier,
                        formula.variable,
                        ConnectiveFormula(
                            ConnectiveType.NOT,
                            [formula.subformula]
                        )
                    ),
                    confidence=0.8,
                    metadata={"rule": "inverse", "type": "quantifier_switch"}
                ))
                
                return results
            
            else:
                # For other formulas, just negate them
                return [RuleApplication(
                    formula=ConnectiveFormula(
                        ConnectiveType.NOT,
                        [formula]
                    ),
                    confidence=1.0,
                    metadata={"rule": "inverse", "type": "negation"}
                )]
                
        except Exception as e:
            print(f"Error applying inverse rule: {e}")
            return []