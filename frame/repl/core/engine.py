"""Core REPL system for mathematical discovery."""

import time
from typing import List, Dict, Any, Optional, Tuple

from frame.environments.math_env import MathEnv
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, NodeType
from frame.productions.base import ProductionRule
from frame.repl.core.events import EventEmitter, Event, EventType, create_new_entity_event
from frame.repl.core.state import StateSnapshot, CommandHistory
from frame.repl.commands.base import BaseCommandRegistry
from frame.repl.interface.protocols import CommandResult
from frame.environments.ground_truth_entities import is_ground_truth_entity, update_entity_implementation, normalize_name

class MathREPLCore(EventEmitter):
    """Core logic for the mathematical discovery REPL."""
    
    def __init__(self, initial_graph: Optional[KnowledgeGraph] = None,
                 production_rules: Optional[List[ProductionRule]] = None,
                 # To start the REPL with the Number Theory domain by default, change "ff" to "nt"
                 domain: str = "ff"):
        """Initialize the REPL core with optional initial state."""
        super().__init__()
        
        # Initialize command registry
        self.registry = BaseCommandRegistry()
        
        # Initialize history
        self.history: List[CommandHistory] = []
        
        # Initialize environment
        self.env = MathEnv(
            initial_graph=initial_graph or self._create_initial_graph(domain),
            production_rules=production_rules or self._get_default_rules(),
            max_steps=1000,
            enumerate_actions=True
        )
        
    def get_state(self) -> StateSnapshot:
        """Get current REPL state."""
        return StateSnapshot(
            command_registry=self.registry,
            knowledge_graph=self.env.graph,
            rules=self.env.rules,
            history=self.history,
            event_emitter=self
        )
        
    def execute_command(self, command_str: str) -> CommandResult:
        """Execute a command string."""
        # Parse command and arguments
        parts = command_str.strip().split()
        if not parts:
            return CommandResult(False, "Empty command")
            
        cmd_name, args = parts[0], parts[1:]
        
        # Handle the domain command as a special case to reset the environment
        if cmd_name == "domain":
            if len(args) != 1 or args[0] not in ['nt', 'ff']:
                return CommandResult(False, "Usage: domain <nt|ff>")
            domain_name = args[0]
            self.reset_with_domain(domain_name)
            return CommandResult(True, f"Domain changed to '{domain_name}'. Environment has been reset.")

        # Get command handler
        command = self.registry.get_command(cmd_name)
        if not command:
            return CommandResult(False, f"Unknown command: {cmd_name}")
            
        try:
            # Get state before command execution
            old_state = self.get_state()
            
            # Execute command
            result = command.execute(old_state, *args)
            
            # Record in history if successful
            if result.success:
                self.history.append(CommandHistory(
                    command=cmd_name,
                    args=args,
                    result=result,
                    timestamp=time.time()
                ))
                
                # Get new state and check for new entities
                new_state = self.get_state()
                self._check_for_new_entities(old_state, new_state)
                
            # Emit command executed event
            self.emit(Event(
                type=EventType.COMMAND_EXECUTED,
                data={'command': cmd_name, 'args': args},
                message=result.message
            ))
            
            return result
            
        except Exception as e:
            # Emit error event
            self.emit(Event(
                type=EventType.ERROR,
                message=str(e)
            ))
            return CommandResult(False, f"Error executing command: {e}")
            
    def get_completions(self, partial: str) -> List[str]:
        """Get possible completions for partial input."""
        return self.registry.get_completions(self.get_state(), partial)
        
    def _check_for_new_entities(self, old_state: StateSnapshot, new_state: StateSnapshot):
        """Check for new entities and emit events for them."""
        # Get sets of entity IDs
        old_concepts = set(old_state.graph.get_all_concepts())
        new_concepts = set(new_state.graph.get_all_concepts())
        old_conjectures = set(old_state.graph.get_all_conjectures())
        new_conjectures = set(new_state.graph.get_all_conjectures())
        
        # Find new concepts
        for concept_id in new_concepts - old_concepts:
            concept, _, _ = new_state.graph.get_node(concept_id)
            self.emit(create_new_entity_event(concept, concept_id, "concept"))
            
        # Find new conjectures
        for conjecture_id in new_conjectures - old_conjectures:
            conjecture, _, _ = new_state.graph.get_node(conjecture_id)
            self.emit(create_new_entity_event(conjecture, conjecture_id, "conjecture"))
        
    def reset_with_domain(self, domain_name: str):
        """Resets the environment with a new initial graph for the given domain."""
        new_initial_graph = self._create_initial_graph(domain_name)
        self.env.initial_graph = new_initial_graph
        self.env.reset()
        self.history.clear()
        
    def _create_initial_graph(self, domain: str = "ff") -> KnowledgeGraph:
        """Create initial graph based on the specified domain."""
        graph = KnowledgeGraph()

        if domain == "nt":
            from frame.knowledge_base.initial_concepts import create_successor_concept, zero_concept, create_equality_concept
            graph.add_concept(zero_concept)
            graph.add_concept(create_successor_concept())
            graph.add_concept(create_equality_concept())
        elif domain == "ff":
            from frame.knowledge_base.initial_concepts import (
                create_successor_concept, 
                zero_concept, 
                create_equality_concept,
                create_finite_field_zero_concept,
                create_finite_field_one_concept,
                create_finite_field_alpha_concept,
                create_finite_field_alpha_squared_concept,
                create_finite_field_addition_concept,
                create_finite_field_multiplication_concept,
                create_finite_field_additive_inverse_concept,
                create_finite_field_multiplicative_inverse_concept,
                create_finite_field_equality_concept,
            )
            graph.add_concept(create_finite_field_zero_concept())
            graph.add_concept(create_finite_field_one_concept())
            graph.add_concept(create_finite_field_alpha_concept())
            graph.add_concept(create_finite_field_alpha_squared_concept())
            graph.add_concept(create_finite_field_addition_concept())
            graph.add_concept(create_finite_field_multiplication_concept())
            graph.add_concept(create_finite_field_additive_inverse_concept())
            graph.add_concept(create_finite_field_multiplicative_inverse_concept())
            graph.add_concept(create_finite_field_equality_concept())
            graph.add_concept(zero_concept)
            graph.add_concept(create_successor_concept())
            graph.add_concept(create_equality_concept())
        else:
            raise ValueError(f"Unknown domain for initial graph: {domain}")

        return graph
        
    def _get_default_rules(self) -> List[ProductionRule]:
        """Get default set of production rules."""
        from frame.productions.concepts import (
            MapIterateRule, ComposeRule, NegateRule, ExistsRule,
            MatchRule, SpecializeRule, SizeRule, ConstantRule, ForallRule
        )
        from frame.productions.conjectures import (
            EquivalenceRule, ImplicationRule, NonexistenceRule
        )
        from frame.productions.conjectures.exclusivity import ExclusivityRule
        
        return [
            MapIterateRule(),
            ComposeRule(),
            NegateRule(),
            ExistsRule(),
            MatchRule(),
            SpecializeRule(),
            SizeRule(),
            ConstantRule(),
            ForallRule(),
            EquivalenceRule(),
            ImplicationRule(),
            NonexistenceRule(),
            ExclusivityRule()
        ] 