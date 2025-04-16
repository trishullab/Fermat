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

"""Class for evaluating programs proposed by the Sampler."""
import ast
from collections.abc import Sequence
import copy
from typing import Any, Optional
import sys
import threading
import time
import traceback
import logging
import re
import textwrap

# Set up module-level logger
logger = logging.getLogger(__name__)

from frame.funsearch.implementation import code_manipulation
from frame.funsearch.implementation import programs_database
from frame.funsearch.theory_builder_sandbox import TheoryBuilderSandbox


class _FunctionLineVisitor(ast.NodeVisitor):
  """Visitor that finds the start and end line numbers of a function body."""

  def __init__(self, target_function_name: str) -> None:
    self._target_function_name: str = target_function_name
    self._body_start_line: int | None = None
    self._body_end_line: int | None = None

  def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
    if node.name == self._target_function_name:
      if node.body:
        # Body starts at the first statement's line number
        self._body_start_line = node.body[0].lineno
        # Consider docstring: if the first node is a docstring, body starts after it
        if isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
             if len(node.body) > 1:
                  self._body_start_line = node.body[1].lineno
             else: # Only docstring exists
                  self._body_start_line = node.end_lineno + 1 # Indicate empty body

        # Body ends at the function's end line number
        self._body_end_line = node.end_lineno
      else: # Function has no body statements (e.g., just 'pass' implicitly or explicitly)
           # Use function's definition line to indicate no real body content
           self._body_start_line = node.lineno + 1 
           self._body_end_line = node.lineno 
    self.generic_visit(node) # Continue traversal

  @property
  def body_start_line(self) -> int | None:
    return self._body_start_line

  @property
  def body_end_line(self) -> int | None:
    return self._body_end_line

def _trim_function_body(generated_code: str) -> str:
  """Extracts the body of the generated function using code_manipulation.text_to_function.

  Assumes `generated_code` contains a single, complete function definition.
  Trims surrounding whitespace before parsing.
  
  Args:
    generated_code: The string containing the function definition.
  
  Returns:
    The extracted function body as a string.
  
  Raises:
    ValueError: If parsing fails or the input is invalid.
  """
  logger.debug("_trim_function_body called using code_manipulation")
  if not generated_code or not generated_code.strip():
    logger.error("Received empty code block in _trim_function_body.")
    raise ValueError("Input code block is empty or contains only whitespace.")

  code_to_parse = generated_code.strip()
  logger.debug(f"Attempting to parse code with text_to_function:\n{code_to_parse[:200]}...")

  try:
    # Use text_to_function to parse the input string
    parsed_function = code_manipulation.text_to_function(code_to_parse)
    
    # Check if a valid body was extracted
    if parsed_function.body is None:
         # This case might be less likely if text_to_function raises errors on empty bodies
         logger.error("text_to_function succeeded but returned None for the body.")
         raise ValueError("Function body could not be extracted (returned None).")
    
    # Return the extracted body
    # Add trailing newlines to match original function's behavior? 
    # The original added '\n\n'. Let's add one newline for now.
    body = parsed_function.body
    logger.debug(f"Successfully extracted body using text_to_function:\n{body[:200]}...")
    return body + '\n' # Add one trailing newline

  except ValueError as ve:
    # text_to_function raises ValueError if it expects 1 func but gets 0 or >1
    logger.error(f"code_manipulation.text_to_function failed: {ve}")
    raise ValueError(f"Failed to parse the input as a single function: {ve}") from ve
  except SyntaxError as se:
    # ast.parse within text_to_function might raise SyntaxError
    logger.error(f"SyntaxError during parsing in text_to_function: {se}")
    raise ValueError(f"Invalid Python syntax in generated code: {se}") from se
  except Exception as e:
    # Catch any other unexpected errors from text_to_function
    logger.error(f"Unexpected error using text_to_function: {e}", exc_info=True)
    raise ValueError(f"Unexpected error parsing function code: {e}") from e

def _sample_to_program(
    generated_code: str,
    version_generated: int | None,
    template: code_manipulation.Program,
    function_to_evolve: str,
) -> tuple[code_manipulation.Function, str]:
    """Creates a Function object and the full runnable program string.

    Uses regex to extract the code block first, then trims/parses using the simplified _trim_function_body.
    Raises ValueError if parsing or program creation fails.
    """
    logger.debug("_sample_to_program called.")
    
    # --- Improved Code Extraction and Cleaning ---
    extracted_code = ""
    cleaned_code = "" # Initialize cleaned_code
    # 1. Try extracting fenced code block first (more flexible regex)
    # Matches ```python ... ``` or ``` ... ```
    python_code_pattern = r"```(?:python)?\s*([\s\S]*?)```"
    matches = re.findall(python_code_pattern, generated_code)
    
    logger.debug(f"Regex matches found: {matches}") # Log matches
    
    if matches:
        extracted_code = matches[0].strip()
        logger.debug(f"Extracted code before cleaning:\n---\n{extracted_code}\n---") # Log extracted
        
        # --- REVISED CLEANING ORDER ---
        # 1. Unescape standard sequences first
        try:
             cleaned_code_step1 = bytes(extracted_code, "utf-8").decode("unicode_escape")
             # logger.debug(f"Code after initial unescaping:\\n---\\n{cleaned_code_step1}\\n---") # Original log
        except Exception as e:
             logger.warning(f"Unicode unescaping failed: {e}. Using raw extracted code.")
             cleaned_code_step1 = extracted_code # Fallback

        # 2. Explicitly replace remaining literal \\n and \\t 
        cleaned_code = cleaned_code_step1.replace(r'\\n', '\n').replace(r'\\t', '\t')
        # logger.debug(f"Code after explicit replace:\\n---\\n{cleaned_code}\\n---") # Original log

    else:
        # Handle fallbacks similarly...
        # ... (existing fallback logic remains the same) ...
        # Ensure cleaned_code is assigned in all fallback paths too
        # Example for one fallback branch:
        def_match = re.search(r"def\\s+\\w+\\(.*", generated_code, re.DOTALL)
        if def_match:
             extracted_code = def_match.group(0)
             # ... (rest of fallback extraction) ...
             extracted_code = extracted_code[:end_index].strip()
             logger.debug(f"Extracted code starting from 'def'. Applying cleaning.")
             
             # --- REVISED CLEANING ORDER ---\n            # 1. Unescape standard sequences first\n            try:\n                 cleaned_code_step1 = bytes(extracted_code, \"utf-8\").decode(\"unicode_escape\")\n                 logger.debug(f\"Fallback code after initial unescaping:\\\\n---\\\\n{cleaned_code_step1}\\\\n---\")\n            except Exception as e:\n                 logger.warning(f\"Unicode unescaping failed on fallback code: {e}. Using raw extracted code.\")\n                 cleaned_code_step1 = extracted_code # Fallback\n\n            # 2. Explicitly replace remaining literal \\\\n and \\\\t \n            cleaned_code = cleaned_code_step1.replace(r\'\\n\', \'\\n\').replace(r\'\\t\', \'\\t\')\n            logger.debug(f\"Fallback code after explicit replace:\\\\n---\\\\n{cleaned_code}\\\\n---\")\n\n        else:\n            # Last resort fallback\n            logger.warning(\"Could not find \'def\' start. Using entire response as code block. Attempting cleaning.\")\n            extracted_code = generated_code.strip()\n            \n            # --- REVISED CLEANING ORDER ---\n            # 1. Unescape standard sequences first\n            try:\n                 cleaned_code_step1 = bytes(extracted_code, \"utf-8\}).decode(\"unicode_escape\")\n                 logger.debug(f\"Entire response after initial unescaping:\\\\n---\\\\n{cleaned_code_step1}\\\\n---\")\n            except Exception as e:\n                 logger.warning(f\"Unicode unescaping failed on entire response: {e}. Using raw extracted code.\")\n                 cleaned_code_step1 = extracted_code # Fallback\n\n            # 2. Explicitly replace remaining literal \\\\n and \\\\t \n            cleaned_code = cleaned_code_step1.replace(r\'\\n\', \'\\n\').replace(r\'\\t\', \'\\t\')\n            logger.debug(f\"Entire response after explicit replace:\\\\n---\\\\n{cleaned_code}\\\\n---\")

    # Log the final cleaned code before passing to _trim_function_body
    logger.debug(f"Final cleaned code before _trim_function_body:\n---\n{cleaned_code}\n---")

    # 4. Basic Cleaning (already applied during extraction/unescaping)
    # logger.debug("Applying basic cleaning to extracted code...")

    # 2. Get the function body using the simplified _trim_function_body
    # This will raise ValueError if extraction/parsing fails or body is empty
    logger.debug("Calling _trim_function_body on cleaned code...")
    body = _trim_function_body(cleaned_code) # Use cleaned and unescaped code
    # If _trim_function_body succeeded, body is guaranteed to be non-empty
    logger.debug(f"Successfully extracted function body via _trim_function_body:\n---\n{body}\n---")
    
    # Removed the block that defaults body to "pass", as _trim_function_body now raises errors.
    # if not body or body == "pass":
    #      logger.warning(f"Extracted function body is empty or invalid, resulting in 'pass'. Original response snippet:\n{generated_code[:200]}...")
    #      body = "pass" # Ensure body is explicitly 'pass'
    # else:
    #      logger.debug(f"Successfully extracted function body:\n---\n{body}\n---")


    # 3. Rename calls if needed
    logger.debug("Attempting to rename function calls if necessary.")
    if version_generated is not None:
        try:
             # Ensure the target function name exists in the template before renaming
             template.get_function(function_to_evolve) # Raises ValueError if not found
             
             # Only rename if the original function name exists in the body
             original_func_name = f'{function_to_evolve}_v{version_generated}'
             if original_func_name in body:
                  logger.debug(f"Renaming calls from '{original_func_name}' to '{function_to_evolve}'.")
                  body = code_manipulation.rename_function_calls(
                      body,
                      original_func_name,
                      function_to_evolve)
             else:
                  logger.debug(f"Original function name '{original_func_name}' not found in body, skipping rename.")

        except ValueError as ve:
             # This indicates a mismatch between the evolution target and the template. Re-raise.
             logger.error(f"Target function '{function_to_evolve}' not found in template during rename check: {ve}")
             raise ValueError(f"Template error: Function '{function_to_evolve}' to evolve not found in template.") from ve
        except Exception as rename_e:
             # If rename fails for other reasons, it's a problem.
             logger.error(f"Error renaming function calls in body: {rename_e}. Raising error.", exc_info=True)
             raise ValueError(f"Failed to rename function calls: {rename_e}") from rename_e
    else:
        logger.debug("No version_generated provided, skipping rename.")


    # 4. Create the Program object
    logger.debug("Creating Program object from template and extracted body.")
    program = copy.deepcopy(template)
    try:
        evolved_function = program.get_function(function_to_evolve)
        evolved_function.body = body 
        
        # Create the full program string for the sandbox
        full_program_str = str(program)
        logger.debug(f"Constructed full program string for sandbox:\n---\n{full_program_str}\n---")
        logger.debug("_sample_to_program finished successfully.")
        return evolved_function, full_program_str
    
    except ValueError as e:
         # Raised by program.get_function or potentially str(program) if template is malformed
         logger.error(f"Error getting/modifying function '{function_to_evolve}' in template or creating program string: {e}", exc_info=True)
         raise ValueError(f"Failed to integrate extracted body into program template: {e}") from e
         # Removed dummy function return
         # dummy_func = code_manipulation.Function(name=function_to_evolve, args="entity_id: str, graph: KnowledgeGraph", body="pass", return_type="float")
         # minimal_program_str = template.preface + "\n" + str(dummy_func) if hasattr(template, 'preface') else str(dummy_func)
         # return dummy_func, minimal_program_str
    except Exception as e:
        # Catch any other unexpected errors during program creation
        logger.error(f"Unexpected error creating program object: {e}", exc_info=True)
        raise ValueError(f"Unexpected error creating program object: {e}") from e
        # Removed dummy function return
        # dummy_func = code_manipulation.Function(name=function_to_evolve, args="entity_id: str, graph: KnowledgeGraph", body="pass", return_type="float")
        # minimal_program_str = template.preface + "\n" + str(dummy_func) if hasattr(template, 'preface') else str(dummy_func)
        # return dummy_func, minimal_program_str


class Sandbox:
  """Sandbox for executing generated code."""

  def run(
      self,
      program: str,
      function_to_run: str,
      test_input: str,
      timeout_seconds: int,
  ) -> tuple[Any, bool]:
    """Returns `function_to_run(test_input)` and whether execution succeeded."""
    raise NotImplementedError(
        'Must provide a sandbox for executing untrusted code.')


def _calls_ancestor(program: str, function_to_evolve: str) -> bool:
  """Returns whether the generated function is calling an earlier version."""
  for name in code_manipulation.get_functions_called(program):
    # In `program` passed into this function the most recently generated
    # function has already been renamed to `function_to_evolve` (wihout the
    # suffix). Therefore any function call starting with `function_to_evolve_v`
    # is a call to an ancestor function.
    if name.startswith(f'{function_to_evolve}_v'):
      return True
  return False


class Evaluator:
  """Class that analyses functions generated by LLMs."""

  def __init__(
      self,
      database: programs_database.ProgramsDatabase,
      template: code_manipulation.Program,
      function_to_evolve: str,
      function_to_run: str,
      inputs: Sequence[Any],
      timeout_seconds: int = 30,
      sandbox: TheoryBuilderSandbox = None
  ):
    self._database = database
    self._template = template
    self._function_to_evolve = function_to_evolve
    self._function_to_run = function_to_run
    self._inputs = inputs
    self._timeout_seconds = timeout_seconds
    # Ensure a sandbox is provided
    if sandbox is None:
        raise ValueError("Evaluator requires a TheoryBuilderSandbox instance.")
    self._sandbox: TheoryBuilderSandbox = sandbox
    # logger.info(f"Evaluator initialized with sandbox: {type(self._sandbox).__name__}")

  def analyse(
      self,
      sample: str,
      island_id: int | None,
      version_generated: int | None,
      iteration: Optional[int] = None,
  ) -> None:
    """Compiles the sample into a program and executes it using the TheoryBuilder sandbox."""
    logger.debug(f"analyse called for island {island_id}, version {version_generated}, iteration {iteration}.")
    try:
        # Attempt to parse the sample and create the program object and string
        logger.debug("Attempting to parse sample and create program...")
        new_function, program_str = _sample_to_program(
            sample, version_generated, self._template, self._function_to_evolve)
        logger.debug("Successfully created program object and string.")

    except ValueError as parsing_error:
        # Catch errors specifically from _sample_to_program (parsing, template issues)
        logger.error(f"Failed to parse sample or create program: {parsing_error}")
        logger.debug(f"Original sample (first 500 chars):\n{sample[:500]}...")
        # Do not proceed with evaluation if parsing failed
        return 
    except Exception as general_parsing_error:
        # Catch any other unexpected errors during parsing/program creation
        logger.error(f"Unexpected error during program creation: {general_parsing_error}", exc_info=True)
        logger.debug(f"Original sample (first 500 chars):\n{sample[:500]}...")
        # Do not proceed
        return

    try:
        # Run the evaluation using TheoryBuilderSandbox which handles its own inputs and logic
        # It expects the full program string including the candidate function.
        # Note: Timeout is handled within the sandbox based on its configuration.
        logger.debug(f"Running sandbox evaluation for program derived from sample...")
        reward, success = self._sandbox.run(program_str, iteration=iteration)
        logger.debug(f"Sandbox evaluation completed. Success: {success}, Reward: {reward}")

        # Check if the evaluation was successful and the program doesn't call an older version
        if success and not _calls_ancestor(program_str, self._function_to_evolve):
            # Register the program with the single reward value obtained from the sandbox
            # We store it in a dictionary format as expected by ProgramsDatabase
            logger.info(f"Registering program with reward: {reward}")
            self._database.register_program(
                new_function, island_id, {'eval_score': reward}
            )
        elif not success:
            logger.warning(f"Program evaluation failed or returned non-finite reward ({reward}). Skipping registration.")
        elif _calls_ancestor(program_str, self._function_to_evolve):
            logger.warning(f"Program calls an ancestor function, skipping registration.")

    except Exception as e:
        # Catch errors during sandbox execution or registration
        logger.error(f"Exception during sandbox execution or program registration: {e}")
        logger.debug(traceback.format_exc())
    finally:
        logger.debug(f"analyse finished for island {island_id}, version {version_generated}, iteration {iteration}.")
