"""Math-specific commands for the REPL interface."""

from typing import List, Dict, Any, Optional
import ast
from rich.table import Table
from rich import box
from frame.repl.commands.base import BaseCommand
from frame.repl.interface.protocols import CommandResult, REPLContext
from frame.repl.core.events import Event, EventType
from frame.knowledge_base.entities import Concept, Conjecture
from frame.knowledge_base.knowledge_graph import NodeType
from frame.repl.core.exceptions import EntityNotFoundError, InvalidArgumentError

class ApplyRuleCommand(BaseCommand):
    """Apply a production rule to create new concepts/conjectures.
    
    Usage: apply <rule_name> <input_entities...> [param1=value1 param2=value2 ...]
    
    Examples:
        apply map_iterate successor
        apply match multiplication indices_to_match=[0,1]
        apply exists multiplication indices_to_quantify=[0]
    """
    
    @property
    def name(self) -> str:
        """Get the command name."""
        return "apply"
    
    def execute(self, state: REPLContext, *args) -> CommandResult:
        """Execute the rule application command."""
        if not args:
            return CommandResult(False, "Usage: apply <rule_name> <input_entities...> [params...]")
            
        rule_name = args[0]
        rule = state.get_rule_by_name(rule_name)
        if not rule:
            state.emit_event(Event(
                type=EventType.ERROR,
                data={'message': f"Unknown rule: {rule_name}"}
            ))
            return CommandResult(False, f"Unknown rule: {rule_name}")
            
        # Parse input entities
        input_entities = []
        current_arg = 1
        while current_arg < len(args) and '=' not in args[current_arg]:
            entity = state.get_entity_by_name(args[current_arg])
            if not entity:
                return CommandResult(False, f"Unknown entity: {args[current_arg]}")
            input_entities.append(entity)
            current_arg += 1
            
        # Parse parameters
        params = {}
        for arg in args[current_arg:]:
            if '=' not in arg:
                return CommandResult(False, f"Invalid parameter format: {arg}")
            key, value = arg.split('=', 1)
            
            # Try to safely evaluate the value string
            try:
                # Use ast.literal_eval for safe evaluation of literals
                parsed_value = ast.literal_eval(value)
                params[key] = parsed_value
            except (ValueError, SyntaxError):
                # If literal_eval fails, keep as string
                params[key] = value
                
        try:
            # Apply the rule
            result = rule.apply(*input_entities, **params)
            # Get the name of the result if it has one
            result_name = result.name if hasattr(result, 'name') else str(result)
            
            # Add the new entity to the graph
            if isinstance(result, Concept):
                entity_id = state.graph.add_concept(result)
            elif isinstance(result, Conjecture):
                entity_id = state.graph.add_conjecture(result)
            else:
                return CommandResult(False, f"Rule produced unknown entity type: {type(result)}")
                
            # Emit NEW_ENTITY event
            state.emit_event(Event(
                type=EventType.NEW_ENTITY,
                data={'entity': result, 'name': result_name, 'entity_id': entity_id}
            ))
            
            return CommandResult(True, f"Created new entity: {result_name} (ID: {entity_id})")
        except Exception as e:
            return CommandResult(False, f"Error applying rule: {str(e)}")
            
    def get_completions(self, state: REPLContext, partial: str) -> List[str]:
        """Get completions for rule names and entity names."""
        parts = partial.strip().split()
        
        if len(parts) <= 1:
            # Complete rule names
            rules = [rule.name for rule in state.available_rules]
            if not partial:
                return rules
            return [r for r in rules if r.startswith(partial)]
            
        # Complete entity names
        entities = []
        for concept in state.get_concepts():
            if hasattr(concept, 'name'):
                entities.append(concept.name)
        for conjecture in state.get_conjectures():
            if hasattr(conjecture, 'name'):
                entities.append(conjecture.name)
                
        return [e for e in entities if e.startswith(parts[-1])]

class InspectCommand(BaseCommand):
    """Command to inspect entities in the knowledge graph."""
    
    def validate_args(self, args: tuple, kwargs: dict) -> None:
        """Validate inspect command arguments."""
        if not args:
            raise InvalidArgumentError(
                "Entity name or ID is required",
                self.name,
                "entity"
            )
        
        # Validate flags if present
        valid_flags = {"examples", "nonexamples", "symbolic", "computational"}
        for flag in kwargs:
            if flag not in valid_flags:
                raise InvalidArgumentError(
                    f"Invalid flag: {flag}. Valid flags are: {', '.join(valid_flags)}",
                    self.name,
                    flag
                )
    
    def execute(self, entity_name: str, **kwargs) -> CommandResult:
        """Execute the inspect command.
        
        Args:
            entity_name: Name or ID of the entity to inspect
            **kwargs: Optional flags for what to show
            
        Returns:
            CommandResult with inspection information
        """
        # Get the entity from the knowledge graph
        entity = self.context.graph.get_entity(entity_name)
        if not entity:
            raise EntityNotFoundError(entity_name, self.name)
        
        # Create a table for the output
        table = Table(box=box.ROUNDED)
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        
        # Add basic information
        table.add_row("Name", entity.name)
        table.add_row("Type", entity.__class__.__name__)
        table.add_row("ID", str(entity.id))
        
        # Add examples if requested
        if kwargs.get("examples", True):
            examples = entity.get_examples()
            if examples:
                table.add_row("Examples", "\n".join(str(e) for e in examples))
        
        # Add nonexamples if requested
        if kwargs.get("nonexamples", True):
            nonexamples = entity.get_nonexamples()
            if nonexamples:
                table.add_row("Nonexamples", "\n".join(str(e) for e in nonexamples))
        
        # Add symbolic definition if requested
        if kwargs.get("symbolic", True):
            symbolic_def = entity.get_symbolic_definition()
            if symbolic_def:
                table.add_row("Symbolic Definition", str(symbolic_def))
        
        # Add computational implementation if requested
        if kwargs.get("computational", True):
            comp_impl = entity.get_computational_implementation()
            if comp_impl:
                table.add_row("Computational Implementation", str(comp_impl))
        
        return CommandResult(
            success=True,
            message="Entity inspection complete",
            data=table
        )
    
    def get_completions(self, partial: str) -> List[str]:
        """Get completions for entity names and flags."""
        completions = []
        
        # Add entity names
        for entity in self.context.graph.get_all_entities():
            if entity.name.startswith(partial):
                completions.append(entity.name)
        
        # Add flag completions
        flags = ["--examples", "--nonexamples", "--symbolic", "--computational"]
        for flag in flags:
            if flag.startswith(partial):
                completions.append(flag)
        
        return completions 