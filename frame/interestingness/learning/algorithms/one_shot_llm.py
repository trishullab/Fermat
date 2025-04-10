"""Interestingness function generation using LLMs.

This module implements the LLM-based approach for generating
interestingness functions using a one-shot learning approach.
"""

import os
import re
import ast
import yaml
import time
import asyncio
import inspect
import logging
import traceback
from typing import Dict, List, Any, Optional, Callable, Union, Tuple
from datetime import datetime
import secrets

from frame.knowledge_base.knowledge_graph import KnowledgeGraph
from frame.tools.llm_caller import LLMCaller
from frame.interestingness.learning.base import BaseInterestingnessGenerator
from frame.interestingness.learning.dsl_primitives import ALL_PRIMITIVES


class OneShotLLMGenerator(BaseInterestingnessGenerator):
    """
    Generate interestingness functions using Large Language Models.
    
    This class handles:
    1. Prompt creation with available primitives
    2. LLM interaction to generate Python code for interestingness functions
    3. Validation and loading of generated functions
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        prompt_template: Optional[str] = None,
        model_config_path: str = "frame/configs/models/gpt4o-mini.yaml",
        prompt_template_path: Optional[str] = None,
        output_dir: str = "frame/interestingness/learning/generated_programs",
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the LLM interestingness function generator.
        
        Args:
            model: LLM model to use (overrides model_config)
            temperature: Temperature for generation (overrides model_config)
            prompt_template: Template for the prompt as a string (if provided directly)
            model_config_path: Path to the model configuration YAML
            prompt_template_path: Path to the prompt template YAML (if not provided directly)
            output_dir: Directory to save generated functions
            logger: Optional logger instance
        """
        # Initialize the base class
        super().__init__(config_path=model_config_path, output_dir=output_dir, logger=logger)
        
        # Store parameters
        self.model = model
        self.temperature = temperature
        self.prompt_template_path = prompt_template_path
        
        # Load and prepare the model configuration
        self.model_config = self._load_model_config(model_config_path)
        if model:
            self.model_config.name = model
        if temperature is not None:
            self.model_config.temperature = temperature
            
        # Store the prompt template
        self.prompt_template = prompt_template
        if prompt_template is None and prompt_template_path:
            self.prompt_template = self._load_prompt_template(prompt_template_path)
        
        # Initialize LLM caller
        self.llm_caller = LLMCaller(model_config=self.model_config, logger=self.logger)
        
        # Track our generated function code
        self.generated_function_code = None
        
    def _load_model_config(self, config_path: str) -> Any:
        """
        Load a model configuration from a YAML file.
        
        Args:
            config_path: Path to the YAML config file
            
        Returns:
            Model configuration object
        """
        try:
            # Resolve the path correctly
            resolved_path = self._resolve_path(config_path)
            
            self.logger.info(f"Loading model config from: {resolved_path}")
            
            # Check if the file exists
            if not os.path.exists(resolved_path):
                self.logger.error(f"Model config file not found at {resolved_path}")
                raise FileNotFoundError(f"Model config file not found at {resolved_path}")
                
            # Load the config
            config_dict = self._load_yaml_config(resolved_path)
                
            # Convert to an object with attributes
            class Config:
                def __init__(self, config_dict):
                    for key, value in config_dict.items():
                        setattr(self, key, value)
                        
            return Config(config_dict)
        except Exception as e:
            self.logger.error(f"Error loading model config: {e}")
            # Create a default config
            class DefaultConfig:
                def __init__(self):
                    self.name = "gpt-4o-mini"
                    self.temperature = 0.7
                    self.max_tokens = 4000
                    self.system_prompt = "You are a mathematical assistant that specializes in creating interestingness functions."
                    
            return DefaultConfig()
        
    def _load_prompt_template(self, template_path: str) -> Dict[str, Any]:
        """
        Load prompt template from a YAML file.
        
        Args:
            template_path: Path to the YAML template file
            
        Returns:
            Loaded template as a dictionary, not a string. Use generate_prompt to convert to a string.
        """
        try:
            # Resolve the path
            resolved_path = self._resolve_path(template_path)
            
            self.logger.info(f"Loading prompt template from: {resolved_path}")
            
            # Load the template
            return self._load_yaml_config(resolved_path)
            
        except Exception as e:
            self.logger.error(f"Error loading prompt template: {e}")
            raise
    
    def get_primitive_categories(self) -> Dict[str, List[str]]:
        """
        Get standard categories for DSL primitives.
        
        Returns:
            Dictionary mapping category names to lists of function names
        """
        return {
            "Graph Structure Primitives": [
                "get_ancestors", "get_descendants", "get_construction_depth",
                "get_in_degree", "get_out_degree", "get_construction_history_rule_names"
            ],
            "Entity Attribute Primitives": [
                "get_entity_node_type", "get_concept_category", "get_input_arity",
                "get_num_component_types" 
            ],
            "Example/Non-Example Primitives": [
                "get_examples", "get_nonexamples",
            ],
            "Construction Step Primitives": [
                "get_num_construction_inputs"
            ],
            "Conjecture/Theorem Primitives": [
                "is_proven"
            ],
            "General Primitives": [
                "create_weighted_interestingness_function"
            ]
        }
    
    # Alias for backward compatibility
    get_standard_primitive_categories = get_primitive_categories
    
    def format_primitives(self, primitive_categories: Dict[str, List[str]]) -> str:
        """
        Format DSL primitives for inclusion in the prompt.
        
        Args:
            primitive_categories: Dictionary mapping categories to function names
            
        Returns:
            Formatted string for inclusion in the prompt
        """
        primitives_text = []
        
        # Process each category
        for category, function_names in primitive_categories.items():
            primitives_text.append(f"### {category}")
            
            # Find each function in ALL_PRIMITIVES and format its documentation
            for fn_name in function_names:
                # Find the function in ALL_PRIMITIVES
                fn = next((f for f in ALL_PRIMITIVES if f.__name__ == fn_name), None)
                if fn:
                    doc = fn.__doc__ or ""
                    # Determine return type from docstring if possible
                    return_type = "float" if "float" in doc else "int" if "int" in doc else "Any"
                    # Extract first line of docstring as description
                    description = doc.strip().split("\n")[0] if doc else ""
                    primitives_text.append(f"- {fn_name}(entity_id, graph) -> {return_type}: {description}")
            
            # Add a blank line after each category
            primitives_text.append("")
        
        return "\n".join(primitives_text)
    
    def generate_primitives_dict(self, categories: Optional[Dict[str, List[str]]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Generate a dictionary of primitives organized by category.
        
        Args:
            categories: Optional category mapping (uses default if None)
            
        Returns:
            Dictionary mapping categories to primitives info
        """
        # Use provided categories or default
        if categories is None:
            categories = self.get_standard_primitive_categories()
        
        primitives_dict = {}
        
        # Go through each category and collect information about each primitive
        for category, function_names in categories.items():
            primitives_dict[category] = {}
            
            for fn_name in function_names:
                # Find the function in ALL_PRIMITIVES
                fn = next((f for f in ALL_PRIMITIVES if f.__name__ == fn_name), None)
                
                if fn:
                    doc = fn.__doc__ or ""
                    # Determine return type from docstring if possible
                    return_type = "float" if "float" in doc else "int" if "int" in doc else "Any"
                    # Extract first line of docstring as description
                    description = doc.strip().split("\n")[0] if doc else ""
                    
                    primitives_dict[category][fn_name] = {
                        "name": fn_name,
                        "description": description,
                        "return_type": return_type,
                        "docstring": doc
                    }
        
        return primitives_dict
    
    def generate_prompt(self, 
                       template_path: Optional[str] = None,
                       primitive_categories: Optional[Dict[str, Dict[str, Any]]] = None,
                       additional_context: Optional[str] = None) -> str:
        """
        Generate a prompt for the LLM to create an interestingness function.
        
        Args:
            template_path: Path to the prompt template YAML
            primitive_categories: Dictionary containing primitive information
            additional_context: Optional additional context to add to the prompt
            
        Returns:
            Formatted prompt string
        """
        # Load the template if needed
        if self.prompt_template is None:
            if template_path:
                template = self._load_prompt_template(template_path)
            else:
                template_path = "frame/configs/prompts/interestingness_prompt.yaml"
                template = self._load_prompt_template(template_path)
        else:
            template = self.prompt_template
            
        # Get primitive categories if not provided
        if primitive_categories is None:
            categories = self.get_standard_primitive_categories()
            primitive_categories = self.generate_primitives_dict(categories)
        
        # Format the primitives for the prompt
        primitives_text = []
        for category, primitives in primitive_categories.items():
            primitives_text.append(f"### {category}")
            for name, info in primitives.items():
                return_type = info.get("return_type", "Any")
                description = info.get("description", "")
                primitives_text.append(f"- {name}(entity_id, graph) -> {return_type}: {description}")
            primitives_text.append("")
        
        formatted_primitives = "\n".join(primitives_text)
        
        # Build sections of the prompt
        sections = [
            template.get('title', ''),
            '',
            template.get('introduction', ''),
            '',
            template.get('context', ''),
            '',
            template.get('primitives_intro', ''),
            '',
            formatted_primitives
        ]
        
        # Add additional context if provided
        if additional_context:
            sections.append('')
            sections.append("## Additional Context")
            sections.append(additional_context)
            
        # Add task description and template
        sections.append('')
        sections.append(template.get('task', ''))
        sections.append('')
        sections.append(template.get('template', ''))
        sections.append('')
        sections.append(template.get('closing', ''))
        
        # Join sections to create final prompt
        prompt = '\n'.join(sections)
        return prompt
    
    def save_prompt(self, prompt: str, output_path: str) -> None:
        """
        Save the generated prompt to a file.
        
        Args:
            prompt: The prompt text to save
            output_path: Path to save the prompt to
        """
        # Ensure the directory exists
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        
        # Write the prompt to the file
        with open(output_path, 'w') as f:
            f.write(prompt)
    
    async def generate(self, conversation_id: Optional[str] = None, **kwargs) -> Tuple[Callable, Optional[str]]:
        """
        Generate an interestingness function using the LLM.
        
        Args:
            conversation_id: Unique identifier for the conversation
            **kwargs: Additional arguments for generation
            
        Returns:
            Tuple of (interestingness_function, path_if_saved)
        """
        # Generate a unique identifier if none provided
        if conversation_id is None:
            # Use a more robust ID format with timestamp and random hash
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            random_hash = secrets.token_hex(4)  # 8-character hex string
            conversation_id = f"interestingness_{timestamp}_{random_hash}"
        
        # Extract relevant kwargs
        prompt_template_path = kwargs.get('prompt_template_path', None)
        additional_context = kwargs.get('additional_context', None)
        save_function = kwargs.get('save_function', True)
        
        try:
            # Prepare the prompt
            prompt_str = ""
            if self.prompt_template is None:
                # If no prompt template provided, generate one
                self.logger.info("No prompt template provided, generating default prompt.")
                
                # Get primitive categories
                categories = self.get_primitive_categories()
                
                # Generate primitives dictionary
                primitives_dict = self.generate_primitives_dict(categories)
                
                # Generate the prompt
                prompt_str = self.generate_prompt(
                    template_path=prompt_template_path or "frame/configs/prompts/interestingness_prompt.yaml",
                    primitive_categories=primitives_dict,
                    additional_context=additional_context
                )
                
                self.prompt_template = prompt_str
            else:
                # If prompt_template is already set, ensure it's a string
                if isinstance(self.prompt_template, dict):
                    # It's a loaded YAML template, convert it to a string
                    prompt_str = self.generate_prompt(
                        template_path=None,  # Use already loaded template
                        additional_context=additional_context
                    )
                else:
                    # It's already a string
                    prompt_str = self.prompt_template
            
            # Call the LLM
            self.logger.info(f"Calling LLM to generate interestingness function for {conversation_id}")
            response = await self.llm_caller.call_model(
                conversation_id=conversation_id, 
                prompt=prompt_str,  # Use string prompt
                model=getattr(self.model_config, 'name', None),
                temperature=getattr(self.model_config, 'temperature', 0.7),
                max_tokens=getattr(self.model_config, 'max_tokens', None),
                system_prompt=getattr(self.model_config, 'system_prompt', None)
            )
            
            # Extract content from the response, handling different response formats
            content = ""
            if isinstance(response, dict):
                # Handle dictionary response (like from OpenAI API)
                if 'choices' in response and len(response['choices']) > 0:
                    if 'message' in response['choices'][0]:
                        content = response['choices'][0]['message']['content']
                    elif 'text' in response['choices'][0]:
                        content = response['choices'][0]['text']
                # Hugging Face format
                elif 'content' in response:
                    content = response['content']
            else:
                # Handle object-like response
                try:
                    content = response.choices[0].message.content
                except (AttributeError, IndexError):
                    try:
                        content = response.choices[0].text
                    except (AttributeError, IndexError):
                        raise ValueError("Could not extract content from LLM response")
            
            # Extract the function code using regex pattern for code blocks
            function_content = self._extract_code_from_response(content)
            if not function_content:
                raise ValueError("No valid code found in the LLM response.")
            
            # Store the generated code
            self.generated_function_code = function_content
            
            # Create a callable function from the code
            interestingness_function = self._create_function_from_code(function_content, conversation_id)
            
            # Save the function if requested
            function_path = None
            if save_function:
                function_path = self.save(function_content, conversation_id)
            
            # Return the function and path
            return interestingness_function, function_path
            
        except Exception as e:
            self.logger.error(f"Error generating interestingness function: {e}")
            self.logger.error(traceback.format_exc())
            raise
    
    def _extract_code_from_response(self, response_text: str) -> str:
        """
        Extract Python code from the LLM response.
        
        Args:
            response_text: The LLM response text
            
        Returns:
            Extracted Python code as string
        """
        # Use regex to find code blocks (```python ... ```)
        python_code_pattern = r"```(?:python)?\s*([\s\S]*?)```"
        matches = re.findall(python_code_pattern, response_text)
        
        if not matches:
            # If no code blocks found, try to extract the function directly
            function_pattern = r"def calculate_interestingness\(.*?\)[\s\S]*?(?:return|pass)"
            matches = re.findall(function_pattern, response_text)
            
        if matches:
            # Take the first match or combine multiple matches
            return "\n".join(matches) 
        else:
            # No code found
            return ""
    
    def _create_function_from_code(self, code: str, function_id: str) -> Callable:
        """
        Create a function from code string.
        
        Args:
            code: Python code string
            function_id: Unique identifier for the function
            
        Returns:
            Callable function
        """
        try:
            # Parse the code to ensure it's valid Python
            ast.parse(code)
            
            # Create a namespace to exec the code in
            namespace = {}
            
            # Add necessary imports to the namespace
            # Note: exec runs in the provided namespace dict
            exec("import math", namespace)
            exec("import numpy as np", namespace)
            exec("from frame.knowledge_base.knowledge_graph import KnowledgeGraph", namespace)
            # Also provide commonly used types if the LLM uses them without importing
            exec("from typing import Any, List, Dict, Optional, Tuple, Union", namespace)
            
            # Prepend common imports to the generated code string itself as a safety measure
            # This helps if the code relies on these imports directly during execution
            code_prefix = "\n".join([
                 "from typing import Any, List, Dict, Optional, Tuple, Union",
                 "import math",
                 "import numpy as np",
                 "from frame.knowledge_base.knowledge_graph import KnowledgeGraph",
                 "# Add more common imports here if needed"
                 "\n"
            ])
            full_code = code_prefix + code

            # Execute the modified code in the namespace
            try:
                exec(full_code, namespace)
            except NameError as ne:
                self.logger.error(f"NameError during exec: {ne}. This might indicate a missing import not covered by the prefix.")
                raise # Re-raise the original error after logging
            except Exception as exec_err:
                 self.logger.error(f"Error executing generated code: {exec_err}")
                 raise # Re-raise other execution errors

            # Get the interestingness function
            interestingness_function = None
            target_function_name = "calculate_interestingness"
            for name, obj in namespace.items():
                if callable(obj) and "interestingness" in name.lower():
                    interestingness_function = obj
                    break
            if not interestingness_function:
                raise ValueError("No interestingness function found in generated code")
            
            # Test the function with minimal inputs to ensure it works
            try:
                result = interestingness_function("dummy_id", KnowledgeGraph())
                self.logger.info(f"Test call succeeded, returned: {result}")
            except Exception as e:
                self.logger.warning(f"Test call to generated function failed: {e}")
                # Continue anyway, as the function might work with real inputs
            
            return interestingness_function
            
        except SyntaxError as e:
            self.logger.error(f"Syntax error in generated code: {e}")
            raise ValueError(f"Syntax error in generated interestingness function: {e}")
        except Exception as e:
            self.logger.error(f"Error creating function: {e}")
            raise ValueError(f"Error creating interestingness function: {e}")
    
    def save(self, artifact: str, output_path: Optional[str] = None) -> str:
        """
        Save the generated interestingness function to a file.
        
        Args:
            artifact: The function code to save
            output_path: Path or identifier for the output file
            
        Returns:
            Path to the saved function file
        """
        # Create a formatted timestamp for the function generation
        timestamp = datetime.now().isoformat()
        
        # Determine output path
        if output_path is None:
            # Generate a unique ID
            timestamp_short = datetime.now().strftime("%Y%m%d_%H%M%S")
            random_hash = secrets.token_hex(4)
            function_id = f"interestingness_{timestamp_short}_{random_hash}"
        elif isinstance(output_path, str) and not output_path.endswith('.py'):
            # Use the provided identifier
            function_id = output_path
        else:
            # Use the full path
            filepath = output_path
            # Ensure the directory exists
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            # Write the file
            with open(filepath, 'w') as f:
                f.write(artifact)
            return filepath
            
        # Ensure function ID has a prefix if it doesn't already
        if not function_id.startswith("interestingness_"):
            function_id = f"interestingness_{function_id}"
            
        # Prepare the file header
        function_header = [
            "\"\"\"",
            f"Generated interestingness function: {function_id}",
            f"Generation time: {timestamp}",
            "\"\"\"",
            "",
            "# TODO(George; 4/1): figure out how to keep a better database of these programs.",
            "",
            "from frame.knowledge_base.knowledge_graph import KnowledgeGraph",
            "import math",
            "import numpy as np",
            "",
            "# Import necessary DSL primitives",
            "from frame.interestingness.learning.dsl_primitives import (",
            "    get_ancestors, get_descendants, get_construction_depth,",
            "    get_in_degree, get_out_degree, get_construction_history_rule_names,",
            "    get_entity_step_age, get_num_concepts, get_num_conjectures,",
            "    get_entity_node_type, get_concept_category, get_input_arity, get_num_component_types,",
            "    get_examples, get_nonexamples,",
            "    get_num_construction_inputs, is_proven, create_weighted_interestingness_function",
            ")",
            ""
        ]
        
        # Extract the function code
        function_code = artifact
            
        # Combine header and function code
        full_function_text = '\n'.join(function_header) + '\n' + function_code
        
        # Handle the output directory path
        output_dir = self._resolve_path(self.output_dir)
        
        # Ensure the directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Create the file path
        filename = f"{function_id}.py"
        filepath = os.path.join(output_dir, filename)
        
        # Save the file
        with open(filepath, 'w') as f:
            f.write(full_function_text)
            
        self.logger.info(f"Saved interestingness function to {filepath}")
        return filepath
    
    @classmethod
    def load(cls, artifact_path: str) -> Callable:
        """
        Load a previously generated interestingness function.
        
        Args:
            artifact_path: Path to the saved function file
            
        Returns:
            Loaded interestingness function
        """
        return cls.load_function_from_file(artifact_path)


# Utility functions that can be used outside the class

def prepare_prompt(
    primitive_categories: Optional[Dict[str, List[str]]] = None,
    template_path: str = "frame/configs/prompts/interestingness_prompt.yaml",
    additional_context: Optional[str] = None
) -> str:
    """
    Prepare a prompt for generating an interestingness function.
    
    Args:
        primitive_categories: Optional mapping of categories to primitive names
        template_path: Path to the prompt template YAML
        additional_context: Optional additional context to add to the prompt
        
    Returns:
        Formatted prompt string
    """
    # Create a temporary generator to use its methods
    generator = OneShotLLMGenerator(prompt_template_path=template_path)
    
    # Get primitive categories if not provided
    if primitive_categories is None:
        primitive_categories = generator.get_standard_primitive_categories()
    
    # Generate the primitives dictionary
    primitives_dict = generator.generate_primitives_dict(primitive_categories)
    
    # Generate and return the prompt
    return generator.generate_prompt(
        template_path=template_path,
        primitive_categories=primitives_dict,
        additional_context=additional_context
    )

def get_standard_primitive_categories() -> Dict[str, List[str]]:
    """
    Get standard categories for DSL primitives.
    
    Returns:
        Dictionary mapping category names to lists of function names
    """
    return OneShotLLMGenerator().get_primitive_categories()

async def test_parser():
    """Test the code parser on a sample LLM response."""
    # Sample response with Python code blocks
    sample_response = """
Here's an interestingness function based on your specifications:

```python
def calculate_interestingness(entity_id: str, graph: KnowledgeGraph) -> float:
    \"\"\"
    Calculate the interestingness of an entity based on various factors.
    
    Args:
        entity_id: The ID of the entity to evaluate
        graph: The knowledge graph containing the entity
        
    Returns:
        A float between 0 and 1 representing the interestingness score
    \"\"\"
    # Get basic information about the entity
    node_type = get_entity_node_type(entity_id, graph)
    
    # Different scoring strategies based on entity type
    if node_type == 1.0:  # Concept
        return score_concept(entity_id, graph)
    elif node_type == 2.0:  # Conjecture
        return score_conjecture(entity_id, graph)
    else:
        # Default scoring for other types
        return 0.5  # Neutral score

def score_concept(entity_id: str, graph: KnowledgeGraph) -> float:
    # Implementation here
    return 0.7

def score_conjecture(entity_id: str, graph: KnowledgeGraph) -> float:
    # Implementation here
    return 0.8
```

The function uses different scoring strategies based on entity type and combines multiple factors.
"""

    # Create a generator and test the parser
    generator = OneShotLLMGenerator()
    code = generator._extract_code_from_response(sample_response)
    print(f"Extracted code:\n{code}")
    
    # Test creating a function
    try:
        fn = generator._create_function_from_code(code, "test_function")
        print("Successfully created function")
    except Exception as e:
        print(f"Error creating function: {e}")

async def main():
    """Run a test of the LLM interestingness generator."""
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("test")
    
    # Create a generator
    generator = OneShotLLMGenerator(
        model="gpt-4o-mini",
        temperature=0.7,
        logger=logger
    )
    
    # Generate an interestingness function
    try:
        function, path = await generator.generate(save_function=True)
        print(f"Generated function saved to: {path}")
        
        # Test the function
        result = function("test_id", KnowledgeGraph())
        print(f"Test result: {result}")
        
        # Load the function from file
        loaded_function = OneShotLLMGenerator.load(path)
        loaded_result = loaded_function("test_id", KnowledgeGraph())
        print(f"Loaded function result: {loaded_result}")
        
    except Exception as e:
        logger.error(f"Error in test: {e}")
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    asyncio.run(main()) 