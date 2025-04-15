"""Specification file for FunSearch interestingness functions."""

import re
from typing import Dict, Any, Optional, List, Union
import math

# Note(George; 4/11): The default implementation starts with essentially a random policy.
class InterestingnessSpec:
    """Specification for interestingness function to use with FunSearch."""
    
    @staticmethod
    def get_function_signature() -> str:
        """
        Returns the function signature for the interestingness function.
        
        Returns:
            A string containing the function signature
        """
        return (
            "def calculate_interestingness(entity_id: str, graph: KnowledgeGraph) -> float:"
        )
    
    @staticmethod
    def get_function_header() -> str:
        """
        Returns the full header (signature + docstring) for the interestingness function.
        
        Returns:
            A string containing the function header
        """
        signature = InterestingnessSpec.get_function_signature()
        docstring = '''\n    """Calculate the interestingness score for a given entity.\n    \n    Args:\n        entity_id: The ID of the entity to score.\n        graph: The knowledge graph containing the entity.\n        \n    Returns:\n        A float value representing the interestingness score (higher is more interesting).\n    """'''
        return signature + docstring
    
    @staticmethod
    def get_default_function() -> str:
        """
        Returns a default implementation of the interestingness function.
        
        Returns:
            A string containing the full function implementation
        """
        header = InterestingnessSpec.get_function_header()
        implementation = """
    # Random implementation
    try:
        return 0.0
        
    except Exception as e:
        # Log the error if possible, or just return 0
        # print(f"Error scoring entity {entity_id}: {e}") # Avoid print in prod
        return 0.0
"""
        return header + implementation
    
    # TODO(George; 4/11): Figure out a way to not hardcode this.
    @staticmethod
    def get_imports() -> str:
        """
        Returns the import statements needed for the interestingness function.
        
        Returns:
            A string containing the import statements
        """
        return """
import math
import numpy as np
from typing import Dict, Any, List, Set

from frame.interestingness.learning.dsl_primitives import (
    get_ancestors, get_descendants, get_construction_depth,
    get_in_degree, get_out_degree, get_construction_history_rule_names,
    get_entity_step_age, get_num_concepts, get_num_conjectures,
    get_entity_node_type, get_concept_category, get_input_arity, get_num_component_types,
    get_examples, get_nonexamples,
    get_num_construction_inputs, is_proven, create_weighted_interestingness_function
)
"""
    
    @staticmethod
    def validate_function(function_code: str) -> bool:
        """
        Validates that the function code adheres to the expected signature.
        
        Args:
            function_code: The Python code string to validate
            
        Returns:
            True if the function code is valid, False otherwise
        """
        # Check if the function code contains the expected function name
        if "def calculate_interestingness(" not in function_code:
            return False
        
        # Check parameters using a regex pattern
        pattern = r"def\s+calculate_interestingness\s*\(\s*entity_id\s*:\s*str\s*,\s*graph\s*:\s*KnowledgeGraph\s*\)\s*->\s*float\s*:"
        if not re.search(pattern, function_code):
            return False
        
        return True
    
    @staticmethod
    def create_full_function_code() -> str:
        """
        Creates a complete function code with imports, function signature, and implementation.
        
        Returns:
            A string containing the complete function code
        """
        imports = InterestingnessSpec.get_imports()
        function_code = InterestingnessSpec.get_default_function()
        
        return imports + function_code
