# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Class for sampling new programs."""
from collections.abc import Sequence

import numpy as np
import logging
import time
from typing import List
import yaml # Import YAML library
import os # Import os for path joining
import re # Import re for regular expressions

# Set up module-level logger
logger = logging.getLogger(__name__)

# Assume LLMCaller provides the necessary interface
from frame.tools.llm_caller import LLMCaller  

from frame.funsearch.implementation import evaluator
from frame.funsearch.implementation import programs_database

# Path to the YAML configuration file relative to this script's location
# Assuming this script is in frame/funsearch/implementation
_PROMPT_YAML_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'configs', 'prompts', 'interestingness_prompt.yaml')

def _format_primitives(primitive_data: dict) -> str:
    """Formats the primitive data from YAML into a flat markdown list for the FunSearch prompt."""
    formatted_lines = [] # Initialize a list to hold the formatted lines
    for category, data in primitive_data.get('primitive_categories', {}).items():
        # Skip adding category headers and descriptions
        # primitives_string += f"\n**{category}:**\n"
        # if 'description' in data:
        #     primitives_string += f"{data['description']}\n"
        for primitive in data.get('primitives', []):
            name = primitive.get('name', 'N/A')
            full_desc = primitive.get('description', 'No description available.')
            
            # Try to extract arguments like `(args): ` from the description start
            args_match = re.match(r"^\s*(\(.*?\)):\s*(.*)", full_desc)
            if args_match:
                args = args_match.group(1).strip() # Extract e.g., (entity_id, graph)
                desc = args_match.group(2).strip() # Extract the rest of the description
                # Format with arguments inside backticks
                formatted_lines.append(f"- `{name}{args}`: {desc}")
            else:
                # Fallback if arguments format not found
                args = "" # No arguments to display
                desc = full_desc # Use the full description
                formatted_lines.append(f"- `{name}`: {desc}")
                
    return "\n".join(formatted_lines) # Join the list of lines

# --- System Prompt for FunSearch Sampler --- #
# TODO(George; 4/15): This is hard-coded and we need to change it somewhere.
FUNSEARCH_SAMPLER_SYSTEM_PROMPT = """You are an expert Python programming assistant specializing in evolving code based on performance feedback.

You are participating in an evolutionary function discovery process (FunSearch) to find a high-performing Python function called `calculate_interestingness`. This function evaluates the 'interestingness' of mathematical entities within a knowledge graph.

The user prompt contains several **example implementations** of this function (named `calculate_interestingness_v0`, `calculate_interestingness_v1`, etc.), showcasing different approaches that have shown some success. The prompt ends with the header for the **new function** you need to generate: `def calculate_interestingness_vN(entity_id: str, graph: KnowledgeGraph) -> float:`.

Your specific task is to **generate a new, potentially improved version** of the `calculate_interestingness` function, named `calculate_interestingness_vN`. You should **analyze all the example functions** provided in the user prompt (`_v0` to `_v(N-1)`) to understand different successful strategies and potentially combine or adapt their ideas.

The function you write will receive `entity_id` (string) and `graph` (a `KnowledgeGraph` object) as input. You can use the following methods on the `graph` object to get information about the entity (`entity_id`) or the graph itself:
- `get_ancestors(entity_id, graph)`: Returns list of ancestor node IDs.
- `get_descendants(entity_id, graph)`: Returns list of descendant node IDs.
- `get_construction_depth(entity_id, graph)`: Returns the longest path from a root node.
- `get_in_degree(entity_id, graph)`: Returns the number of direct parent nodes.
- `get_out_degree(entity_id, graph)`: Returns the number of direct child nodes.
- `get_construction_history_rule_names(entity_id, graph)`: Returns list of rule names used in construction.
- `get_entity_step_age(entity_id, graph)`: Returns the entity's age in construction steps.
- `get_num_concepts(graph)`: Returns the total number of concepts.
- `get_num_conjectures(graph)`: Returns the total number of conjectures.
- `get_entity_node_type(entity_id, graph)`: Returns numeric type (Concept=1, Conj=2, Thm=3).
- `get_concept_category(entity_id, graph)`: Returns numeric concept category (Predicate=1, Func=2,...).
- `get_input_arity(entity_id, graph)`: Returns input arity.
- `get_num_component_types(entity_id, graph)`: Returns number of component types in examples.
- `get_examples(entity_id, graph)`: Returns list of positive examples.
- `get_nonexamples(entity_id, graph)`: Returns list of negative examples.
- `get_num_construction_inputs(entity_id, graph)`: Returns number of direct construction inputs.
- `is_proven(entity_id, graph)`: Returns 1.0 if proven theorem, 0.0 otherwise.

You also have access to standard Python libraries like `math`.

The goal is to create a function that receives a higher score when evaluated, indicating it better captures mathematical interestingness.

**Output Constraints:**
- You **MUST** respond with **only** the complete, syntactically correct Python code for the new function (`calculate_interestingness_vN`).
- Include the `def calculate_interestingness_vN(...):` signature line and the function body. Add a concise docstring.
- **DO NOT** include any introductory text, explanations, comments outside the function body, or usage examples in your response.
- Enclose the entire function definition within a single markdown code block like this:
```python
def calculate_interestingness_vN(entity_id: str, graph: KnowledgeGraph) -> float:
    \"\"\"A new function version inspired by provided examples.\"\"\"
    # ... implementation ...
    return score
```
"""
# --- End System Prompt --- #


class Sampler:
  """Node that samples program continuations and sends them for analysis."""

  def __init__(
      self,
      database: programs_database.ProgramsDatabase,
      evaluators: Sequence[evaluator.Evaluator],
      llm_caller: LLMCaller,  # Required LLM caller
      samples_per_prompt: int,
      prompt_yaml_path: str, # Add path parameter
  ) -> None:
    self._database = database
    self._evaluators = evaluators
    self._llm_caller = llm_caller  # Store the LLM caller
    self._samples_per_prompt = samples_per_prompt
    self._prompt_yaml_path = prompt_yaml_path # Store path
    
    # Load prompt configuration from YAML using the provided path
    try:
        with open(self._prompt_yaml_path, 'r') as f:
            self._prompt_config = yaml.safe_load(f)
        logger.info(f"Successfully loaded prompt config from {self._prompt_yaml_path}")
        # Pre-format the primitives section
        self._formatted_primitives = _format_primitives(self._prompt_config)
        # Pre-construct the system prompt template
        self._system_prompt_template = self._prompt_config['funsearch_system_prompt'] # Use direct access
        # Check primitive categories exist for formatting
        if 'primitive_categories' not in self._prompt_config:
            raise KeyError(f"Key 'primitive_categories' not found in {self._prompt_yaml_path}")
            
    except FileNotFoundError:
        logger.error(f"Prompt config file not found at {self._prompt_yaml_path}")
        raise # Re-raise
    except yaml.YAMLError as e:
        logger.error(f"Error parsing prompt config YAML: {e}")
        raise RuntimeError(f"Failed to parse YAML config: {self._prompt_yaml_path}") from e
    except KeyError as e:
        logger.error(f"Missing required key ({e}) in prompt config YAML: {self._prompt_yaml_path}")
        raise # Re-raise
    except Exception as e:
        logger.error(f"Unexpected error loading prompt config: {e}")
        raise RuntimeError(f"Unexpected error loading prompt config from {self._prompt_yaml_path}") from e
        
    logger.info(f"Sampler initialized with {len(evaluators)} evaluators and {samples_per_prompt} samples per prompt.")

  def generate(self, prompt: str, num_samples: int) -> List[str]:
    """Generate samples using the LLM caller.
    
    Args:
        prompt: The prompt to send to the LLM
        num_samples: Number of samples to generate
        
    Returns:
        List of generated code samples
    """
    import asyncio
    
    async def _call_llm():
      # Create a unique conversation ID
      conversation_id = f"funsearch_{int(time.time())}"
      
      # Construct the final system prompt
      final_system_prompt = self._system_prompt_template.format(primitives_section=self._formatted_primitives)
      
      logger.info(f"Sampler: Final system prompt:\n---\n{final_system_prompt}\n---")
      # Initialize samples list
      samples = []
      
      # Call the LLM for each sample
      for i in range(num_samples):
        try:
          # Call the LLM with the prompt and the system prompt
          response = await self._llm_caller.call_model(
            conversation_id=f"{conversation_id}_{i}",
            system_prompt=final_system_prompt, # Use the dynamically constructed prompt
            prompt=prompt, # User prompt with code examples
          )
          
          # Extract the generated code
          if hasattr(response, 'choices') and len(response.choices) > 0:
            sample = response.choices[0].message.content
            samples.append(sample)
        except Exception as e:
          logger.error(f"Error calling LLM: {e}")
          # Return an empty sample to maintain count
          samples.append("")
          
      return samples
    
    # Run the async call in the event loop
    logger.info(f"Sampler: Calling LLM for prompt...")
    try:
      # Start timer for LLM call
      start_time = time.time()
      samples = asyncio.run(_call_llm())
      end_time = time.time()
      logger.info(f"Sampler: LLM call completed in {end_time - start_time:.2f} seconds.")
      
      logger.info(f"Sampler: Received {len(samples)} raw samples from LLM:")
      for i, sample_content in enumerate(samples):
          # Log first 200 chars for brevity
          logger.info(f"  Sample {i+1}:\n---\n{sample_content}\n---") 
      logger.info(f"Sampler: Received {len(samples)} samples from LLM. Dispatching to evaluators...")
      return samples
    except Exception as e:
      # Log the full traceback for better debugging
      logger.error(f"Error during asyncio.run(_call_llm()) in generate: {e}", exc_info=True) 
      logger.error("Returning empty samples due to error.")
      # Return empty samples if there's an error
      return [""] * num_samples

  def sample(self, iteration: int):
    """Gets prompts, samples programs, sends them for analysis."""
    logger.info("Sampler: Getting prompt from database...")
    prompt = self._database.get_prompt()
    logger.info(f"Sampler: Calling LLM for prompt (island {prompt.island_id}, version {prompt.version_generated})...")
    # --- Log the prompt content --- 
    logger.debug(f"Sampler: Prompt content:\n---\n{prompt.code}\n---")
    # --- End log --- 
      
    # Generate samples
    samples = self.generate(
      prompt=prompt.code,
      num_samples=self._samples_per_prompt
    )
      
    # Dispatch samples to evaluators
    for sample in samples:
      if not sample.strip():  # Skip empty samples
        logger.warning("Skipping empty sample")
        continue
        
      # Choose a random evaluator
      chosen_evaluator = np.random.choice(self._evaluators)
      # Pass iteration number to the evaluator
      chosen_evaluator.analyse(
        sample, prompt.island_id, prompt.version_generated, iteration=iteration
      )
    
    logger.info("Sampler: Finished dispatching samples for this prompt.")
