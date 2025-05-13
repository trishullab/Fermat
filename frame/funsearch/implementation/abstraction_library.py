"""Data structures for managing learned abstractions in FunSearch."""
import dataclasses
from typing import Optional, List, Dict
import logging
import textwrap
import random # Add random import

logger = logging.getLogger(__name__)

@dataclasses.dataclass(frozen=True)
class Abstraction:
    """Represents a single learned abstraction function."""
    name: str         # e.g., _abstraction_lib_func_1
    signature: str    # e.g., (entity_id: str, graph: KnowledgeGraph) -> float
    description: str  # Concise natural language docstring from LLM
    code: str         # Full Python code definition of the function, including 'def' line

class AbstractionLibrary:
    """Manages a collection of learned Abstraction objects for a single island."""
    def __init__(self):
        self._abstractions: Dict[str, Abstraction] = {} # name -> Abstraction

    def add_abstraction(self, abstraction: Abstraction) -> bool:
        """Adds a new abstraction to the library. Returns True if added, False otherwise."""
        if not isinstance(abstraction, Abstraction):
             logger.error(f"Attempted to add non-Abstraction object: {type(abstraction)}")
             return False
        if not abstraction.name or not abstraction.code:
             logger.error(f"Attempted to add abstraction with missing name or code: {abstraction}")
             return False
             
        if abstraction.name in self._abstractions:
            logger.warning(f"Abstraction '{abstraction.name}' already exists in this library. Skipping.")
            return False
            
        self._abstractions[abstraction.name] = abstraction
        logger.info(f"Added abstraction '{abstraction.name}' to library: {abstraction.description[:80]}...")
        # Log code separately to avoid f-string issues with newlines/quotes
        logger.debug(f"Full code for '{abstraction.name}':")
        logger.debug(abstraction.code) # Log raw code on its own line
        return True

    def get_abstractions(self) -> List[Abstraction]:
        """Returns a list of all Abstraction objects in the library."""
        return list(self._abstractions.values())

    def __len__(self) -> int:
        """Returns the number of abstractions in the library."""
        return len(self._abstractions)

    def format_for_sampler_prompt(self) -> str:
        """Generates a formatted string list of available abstractions for the Sampler's system prompt."""
        if not self._abstractions:
            return "  (No abstraction functions available in this island yet.)"
        
        prompt_lines = ["**Available Abstraction Functions:**"]
        
        abstractions_list = list(self._abstractions.values()) # Get a list of abstractions
        num_abstractions = len(abstractions_list)
        
        indices_to_show_code = []
        if num_abstractions > 0:
            # Determine how many to pick (up to 2)
            k = min(num_abstractions, 2)
            indices_to_show_code = random.sample(range(num_abstractions), k)
            
        # Sort alphabetically for consistent prompt appearance (after random selection)
        # We sort the original list, then iterate with original indices
        sorted_abstractions_with_original_indices = sorted(
            [(i, abs_obj) for i, abs_obj in enumerate(abstractions_list)], 
            key=lambda x: x[1].name
        )

        for original_idx, abs_obj in sorted_abstractions_with_original_indices:
            base_info = f"- `{abs_obj.name}{abs_obj.signature}`: {abs_obj.description}"
            if original_idx in indices_to_show_code:
                prompt_lines.append(base_info)
                prompt_lines.append("  ```python")
                prompt_lines.append(textwrap.indent(abs_obj.code, '  '))
                prompt_lines.append("  ```")
            else:
                prompt_lines.append(base_info)
        return "\n".join(prompt_lines)

    def generate_definitions_for_sandbox(self) -> str:
        """Generates a string containing Python code definitions for all abstractions.
        DEPRECATED: Use get_definitions_file_content instead.
        """
        # Keep this for potential compatibility if needed elsewhere, but log warning
        logger.warning("generate_definitions_for_sandbox is deprecated. Use get_definitions_file_content.")
        if not self._abstractions:
            return ""
        # Simple concatenation for the old method
        return "\n\n".join(abstraction.code for abstraction in self._abstractions.values()) + "\n\n"

    def get_definitions_file_content(self, include_imports: bool = True) -> str:
        """Generates the full content for a Python file containing all abstraction definitions.

        Args:
            include_imports: Whether to include a standard set of imports typically
                             needed by abstractions (math, typing, numpy, KnowledgeGraph).

        Returns:
            A string representing the content of the Python file.
        """
        # If there are no abstractions, return an empty string immediately.
        if not self._abstractions:
            # logger.debug("Abstraction library is empty, returning empty content string.")
            return ""
            
        content_parts = []

        # 1. Add standard imports if requested (only if abstractions exist)
        if include_imports:
            # TODO(George; 4/16): Consider making these imports configurable or dynamically detected (interestingness prompt already has this)
            standard_imports = [
                "import math",
                "import numpy as np",
                "from typing import Dict, Any, List, Set, Optional, Union",
                "from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType",
                "# Assuming primitives might be needed by some complex abstractions",
                "from frame.interestingness.learning.dsl_primitives import * # Import all primitives"
            ]
            content_parts.extend(standard_imports)
            content_parts.append("\n") # Add space after imports

        # 2. Add the code for each abstraction (we know abstractions exist here)
        sorted_abstractions = sorted(self._abstractions.values(), key=lambda x: x.name)
        for abstraction in sorted_abstractions:
            content_parts.append(abstraction.code)
            content_parts.append("\n") # Add space between functions

        return "\n".join(content_parts)

    def __len__(self) -> int:
        """Returns the number of abstractions in the library."""
        return len(self._abstractions) 