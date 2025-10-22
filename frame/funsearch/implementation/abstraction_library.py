"""Data structures for managing learned abstractions in FunSearch."""
import dataclasses
from typing import Optional, List, Dict
import logging
import textwrap
import random # Add random import
import ast # Add ast import
import numpy as np

logger = logging.getLogger(__name__)

@dataclasses.dataclass(frozen=True)
class Abstraction:
    """Represents a single learned abstraction function."""
    name: str         # e.g., _abstraction_lib_func_1
    signature: str    # e.g., (entity_id: str, graph: KnowledgeGraph) -> float
    description: str  # Concise natural language docstring from LLM
    code: str         # Full Python code definition of the function, including 'def' line
    score: float      # Average score of source programs that led to this abstraction
    source_program_scores: List[float]  # Individual scores of programs used to create this abstraction

    def get_code_without_docstring(self) -> str:
        """
        Returns the function's code without its docstring.
        If parsing fails or no docstring is found, returns the original code.
        """
        try:
            tree = ast.parse(self.code)
            if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
                # Not a function definition at the top level, return original code
                return self.code

            func_def_node = tree.body[0]

            # Check if the first statement in the function body is a docstring
            if (func_def_node.body and 
                isinstance(func_def_node.body[0], ast.Expr) and
                isinstance(func_def_node.body[0].value, ast.Constant) and
                isinstance(func_def_node.body[0].value.value, str)):
                # Remove the docstring node
                func_def_node.body = func_def_node.body[1:]
            
            return ast.unparse(tree)
        except SyntaxError:
            # If parsing fails, return the original code as a fallback
            logger.warning(f"Could not parse code for abstraction '{self.name}' to remove docstring. Returning original code.")
            return self.code
        except Exception as e:
            logger.error(f"Unexpected error removing docstring for abstraction '{self.name}': {e}. Returning original code.")
            return self.code

class AbstractionLibrary:
    """Manages a collection of learned Abstraction objects for a single island."""
    def __init__(self, max_abstractions_per_prompt: int = 5, sampling_temperature: float = 0.1): # Top N abstractions to show
        self._abstractions: Dict[str, Abstraction] = {} # name -> Abstraction
        self._max_abstractions_per_prompt = max_abstractions_per_prompt
        self._sampling_temperature = sampling_temperature
        logger.info(f"AbstractionLibrary initialized with max_abstractions_per_prompt: {self._max_abstractions_per_prompt}, temperature: {self._sampling_temperature}")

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

    def format_for_sampler_prompt(self, temperature: Optional[float] = None) -> str:
        """
        Generates a formatted string of abstractions sampled probabilistically by score for the Sampler's system prompt.
        Uses softmax sampling with temperature to favor higher-scoring abstractions while maintaining diversity.
        
        Args:
            temperature: Controls sampling diversity. Lower values favor higher scores more strongly.
                        If None, uses the library's configured temperature.
        """
        if not self._abstractions:
            return "  (No abstraction functions available in this island yet.)"

        # Use provided temperature or fall back to library's configured temperature
        effective_temperature = temperature if temperature is not None else self._sampling_temperature

        header = "**Available Abstraction Functions (Implementations):**\n"
        
        # Convert abstractions to list and extract scores
        abstraction_list = list(self._abstractions.values())
        scores = np.array([abs_obj.score for abs_obj in abstraction_list])
        
        # Apply softmax with temperature to get sampling probabilities
        probabilities = self._softmax(scores, effective_temperature)
        
        # Sample abstractions probabilistically (with replacement to allow duplicates if needed)
        num_to_sample = min(len(abstraction_list), self._max_abstractions_per_prompt)
        sampled_indices = np.random.choice(
            len(abstraction_list), 
            size=num_to_sample, 
            p=probabilities,
            replace=False  # Don't allow duplicates
        )
        
        # Sort sampled abstractions by score for consistent ordering in prompt
        sampled_abstractions = [abstraction_list[i] for i in sampled_indices]
        sampled_abstractions.sort(key=lambda abs_obj: -abs_obj.score)  # Descending by score
        
        selected_abstractions_code = []
        for abs_obj in sampled_abstractions:
            code_without_docstring = abs_obj.get_code_without_docstring()
            # Add score information as a comment
            score_comment = f"# Score: {abs_obj.score:.4f} (from programs with scores: {[f'{s:.2f}' for s in abs_obj.source_program_scores]})\n"
            code_block_to_add = score_comment + code_without_docstring + "\n\n"
            selected_abstractions_code.append(code_block_to_add)
        
        if not selected_abstractions_code:
            logger.warning("No abstractions available for prompt formatting.")
            return "  (No abstraction functions could be included.)"

        final_prompt_str = header + "".join(selected_abstractions_code)
        logger.info(f"Sampled {len(selected_abstractions_code)} abstractions for prompt (out of {len(self._abstractions)} total) "
                   f"using temperature {effective_temperature}. Score range: {sampled_abstractions[0].score:.4f} to {sampled_abstractions[-1].score:.4f}")
        return final_prompt_str
    
    def _softmax(self, logits: np.ndarray, temperature: float) -> np.ndarray:
        """Returns the tempered softmax of 1D finite `logits`."""
        if temperature == 0:
            # If temperature is 0, return one-hot for the maximum
            result = np.zeros_like(logits)
            result[np.argmax(logits)] = 1.0
            return result
        
        scaled_logits = logits / temperature
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits))  # Subtract max for numerical stability
        return exp_logits / np.sum(exp_logits)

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