"""
This module defines the base ProductionRule class for generating new mathematical concepts.

Production rules are transformations that take existing mathematical entities
(concepts, conjectures) and produce new ones. They can operate on:
- Symbolic definitions
- Computational implementations
- Example sets
- Target language translations (Lean4, Prolog, Z3)
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Set, Tuple, Any, Literal
from frame.knowledge_base.entities import Entity, Concept, Conjecture, Example, ExampleType

class ProductionRule(ABC):
    """
    Abstract base class for production rules that generate new mathematical entities.
    
    A production rule takes one or more input entities and produces a new entity
    through some transformation of their components (symbolic definitions,
    computational implementations, examples, etc.)
    """
    
    def __init__(self, name: str, description: str, type: Literal["Concept", "Conjecture"]):
        self.name = name
        self.description = description
        self.type = type
        self.max_examples = 50  # Maximum number of examples to generate per transformation
    
    @abstractmethod
    def can_apply(self, *inputs: Entity) -> bool:
        """
        Check if this production rule can be applied to the given input entities.
        
        Args:
            *inputs: Variable number of Entity objects to check
            
        Returns:
            bool: True if the rule can be applied to these inputs
        """
        raise NotImplementedError
    
    @abstractmethod
    def apply(self, *inputs: Entity) -> Entity:
        """
        Apply this production rule to the input entities to produce a new entity.
        
        Args:
            *inputs: Variable number of Entity objects to transform
            
        Returns:
            Entity: The newly generated mathematical entity
        """
        raise NotImplementedError
    
    def transform_examples(self, new_concept: Entity, *inputs: Entity):
        """
        Transform examples from input concepts to examples for the new concept.
        Each production rule should implement its own _transform_examples method.
        """
        raise NotImplementedError
    
    def transform_nonexamples(self, *inputs: Entity) -> Set[Example]:
        """
        Transform the non-examples from input entities into non-examples for the output entity.
        This is an optional operation - some rules may not operate on examples.
        
        Args:
            *inputs: Variable number of Entity objects whose non-examples to transform
            
        Returns:
            Set[Example]: The transformed set of non-examples, may be empty
        """
        return set()  # Default implementation returns empty set
    
    def verify_example(self, example: Example, *inputs: Entity) -> bool:
        """
        Verify if a transformed example is valid for the output entity.
        This is an optional operation - some rules may not operate on examples.
        
        Args:
            example: The example to verify
            *inputs: The input entities used to generate this example
            
        Returns:
            bool: True if the example is valid, False otherwise
        """
        return True  # Default implementation accepts all examples
    
    def __str__(self) -> str:
        return f"{self.name}: {self.description}" 