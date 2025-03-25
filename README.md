# FRAME: Formal Reasoning and Mathematical Exploration or Theory Formation + Reasoning with Mathematical Exploration

FRAME is a system for automated mathematical theory exploration. It combines concept synthesis, conjecture generation, and automated theorem proving to discover and verify new mathematical knowledge.

## Overview

The system works by:
1. Synthesizing new mathematical concepts from existing ones
2. Generating conjectures about these concepts
3. Attempting to prove or disprove the conjectures using multiple provers
4. Using interestingness measures to guide the exploration

## Components

- **Knowledge Base**: Graph-based storage of concepts, conjectures, and theorems
- **Concept Synthesizer**: Generates new concepts using rules and patterns
- **Conjecturer**: Generates conjectures about concepts
- **Provers**: Multiple proving strategies (LLM-based, Z3)
- **Interestingness Measures**: Evaluate concepts and conjectures
- **Theory Builder**: Coordinates the exploration process

## Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/frame.git
cd frame
```

2. Create and activate conda environment:
```bash
conda env create --prefix ./.conda -f environment.yml
conda activate frame
```

3. Create secrets directory and add API keys:
```bash
mkdir secrets
echo "ANTHROPIC_API_KEY=your_key_here" > secrets/api_keys.py
```

4. Run tests:
```bash
python -m pytest
```

## Generating Documentation 

1. **Generated API Documentation**: We used `sphinx-apidoc` to automatically generate RST files for all your Python modules.

2. **Built the Documentation**: We built the HTML documentation using the `make html` command.

3. **Created a Script**: We created a `generate_docs.sh` script to make it easy to regenerate the documentation in the future.

## How to Use the Documentation

1. **View the Documentation**: Open `docs/build/html/index.html` in your web browser to view the documentation.

2. **Regenerate the Documentation**: When you make changes to the codebase, run `./generate_docs.sh` from the `docs` directory to regenerate the documentation.

3. **Serving the Documentation**: When you want to serve the documentation, run `./serve_docs.sh` from the `docs` directory to serve the generated documentation.

## What's Included in the Documentation

- **Module Documentation**: Documentation for all your Python modules, including classes, functions, and variables.
- **Class Hierarchy**: Inheritance diagrams for your classes.
- **Search Functionality**: A search feature to find specific items in your documentation.
- **Cross-References**: Links between related items in your documentation.


## Usage

Basic usage:
```python
from src.theory_builder import TheoryBuilder

# Initialize the builder
builder = TheoryBuilder()

# Add some seed concepts
# ... add your initial concepts ...

# Start exploration
builder.explore()
```

## Mathematical Discovery REPL

FRAME includes a REPL (Read-Eval-Print Loop) interface for interactive mathematical discovery. The REPL allows you to explore mathematical concepts, apply production rules, and discover new mathematical relationships.

### Starting the REPL

To start the REPL, run:
```bash
python -m frame.repl
```

### Basic Commands

- `help`: Display available commands and their descriptions
- `list concepts`: Show all available mathematical concepts
- `list rules`: Display available production rules
- `list conjectures`: Show discovered conjectures
- `inspect <entity>`: Show detailed information about a concept or conjecture
- `apply <rule> <inputs...>`: Apply a production rule to create new concepts/conjectures
- `rename <old> <new>`: Rename an entity
- `visualize`: Create a visualization of the current knowledge graph
- `clear`: Clear the screen
- `exit`: Exit the REPL

### Example Session

```
math> list concepts
# Shows available concepts like zero, successor, etc.

math> inspect zero
# Displays detailed information about the zero concept

math> apply specialize successor zero
# Creates a new concept by specializing successor with zero

math> list conjectures
# Shows any conjectures that have been discovered
```

## Unimplemented Features

### Gym-like environment
- Implement a gym-like environment for the theory builder (must be able to be used for RL, specify actions)
- Frame it as a non-episodic task, where we can restrict the number of actions taken by the agent manually. In particular, following HR, we also output statistics of the theory building run such as: time taken, number of steps, number of concepts, number of conjectures, number of iff conjectures, number of examples, number of categorizations, number of theorems, number of open conjectures, average complexity, surprisingness, applicability, novelty


### Concept Synthesis
- Pattern-based concept generation
- Example-based concept generation
- ML-based concept generation
- Implementation of synthesis rules

### Conjecture Generation
- Pattern-based conjecture generation
- Example-based conjecture generation
- ML-based conjecture generation

### Provers
- LLM proof generation strategies
    - Implement Sonnet calling
    - Include prompts for Sonnet
    - Implement proof verification with itp interface
    - Implement proof extraction
- Z3 proof generation
    - extract proofs from Z3
    - extract counterexamples from Z3
    - log time taken for proofs/disproofs

### Translations
- Translation to/from Lean format
- Translation to/from Z3 format
- Translation to/from ILP format

### Interestingness Measures
- Utility scoring implementation
    - if a conjecture is related/derived from a conjecture of interest, and is proved, then this is a measure of utility
    - concepts which lead to proofs of useful conjectures are also useful
    - concepts which lead to simplificaions of theorem proofs are also useful (could be a spot for reward hacking though)
- Novelty scoring implementation
    - based some surprisingness measures
    - like structural similarity to previous concepts + conjectures
- Difficulty scoring implementation
    - can be based on proof length
    - can be based on failure to find proofs
- Comprehensibility and structural simplicity
    - can push new definitions to be stated more soundly
    - can revise old definitions to a more condensed formulation based on theory development (refactoring, this could also be too complex for a first experiment)

### Theory Builder
- Advanced exploration strategies (RL)
    - Eventually, implement some RL methods for choosing actions
    - Review the intrinsic motivation literature for ways to go about this

### Visualization
- Implement a visualization of the theory building process
- Implement ways to see/explore the knowledge base

### Specific TODOs:
- Start with Peano axioms (get a Lean project started that has listed them all out)
- When passing a conjecture to Sonnet, we can append all history of previously proven theorems (the prompt to Sonnet must indicate that it cannot use Mathlib, and we should let it use previously proven theorems; it may refuse because certain important lemmas may not yet exist, but this is fine)
- Want an efficient sampling mechanism for making interesting conjectures (need to define some rules, work exclusive in the logical formula for now.)
- Want an efficient sampling mechanism for making concepts as well
- Fill in the secrets file

### Longer Term:
- Switch to investigating multi-agent RL methods for building theories, simulating the Lakatos Method (see HRLPlus + the ideas from Lakatos about the social nature of mathematics)
- Could use some sort of environmental prior in the way that mathematics is unreasonably effective (Wigner)