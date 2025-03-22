"""Tests for the REPL system."""

import unittest
from unittest.mock import Mock, patch
from typing import List, Dict, Any, Optional
import io
import sys

from frame.repl.core.engine import MathREPLCore
from frame.repl.core.state import StateSnapshot, CommandHistory
from frame.repl.interface.cli import MathREPLShell
from frame.repl.interface.protocols import CommandResult
from frame.repl.commands.base import BaseCommand, BaseCommandRegistry
from frame.repl.commands.math import ApplyRuleCommand
from frame.repl.core.events import EventType, Event
from frame.knowledge_base.knowledge_graph import KnowledgeGraph
from frame.productions.concepts.map_iterate import create_successor_concept, zero_concept
from frame.productions.concepts import (
    MapIterateRule, ComposeRule, NegateRule, ExistsRule,
    MatchRule, SpecializeRule, SizeRule, ConstantRule, ForallRule
)
from frame.productions.conjectures import (
    EquivalenceRule, ImplicationRule, NonexistenceRule, ExclusivityRule
)

# TODO(George; 3/21): Can add support for inspect/visualize and other commands if necessary

class TestCommand(BaseCommand):
    """Test command implementation."""
    
    _name = "test"
    _help = "Test command"
    
    @property
    def name(self) -> str:
        return self._name
        
    @property
    def help(self) -> str:
        return self._help
        
    def execute(self, context: Any, *args) -> CommandResult:
        return CommandResult(True, f"Executed {self.name} with args {args}")
        
    def get_completions(self, context: Any, partial: str) -> List[str]:
        """Get command completions."""
        return []  # No completions for test commands

class TestHelpCommand(TestCommand):
    """Help command for testing."""
    _name = "help"
    _help = "Show help"

class TestListCommand(TestCommand):
    """List command for testing."""
    _name = "list"
    _help = "List items"

class TestInspectCommand(TestCommand):
    """Inspect command for testing."""
    _name = "inspect"
    _help = "Inspect entity"

class TestREPLCore(unittest.TestCase):
    """Test cases for the REPL core functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.repl = MathREPLCore()
        
        # Add test commands
        self.help_cmd = TestHelpCommand()
        self.list_cmd = TestListCommand()
        self.inspect_cmd = TestInspectCommand()
        
        self.repl.registry.register(self.help_cmd)
        self.repl.registry.register(self.list_cmd)
        self.repl.registry.register(self.inspect_cmd)
        
    def test_initial_state(self):
        """Test initial REPL state."""
        state = self.repl.get_state()
        
        # Check command registry
        self.assertIsInstance(state.get_command_registry(), BaseCommandRegistry)
        commands = state.get_available_commands()
        self.assertEqual(len(commands), 3)
        self.assertIn("help", commands)
        self.assertIn("list", commands)
        self.assertIn("inspect", commands)
        
        # Check initial graph has Zero and Successor
        concepts = state.get_concepts()
        self.assertEqual(len(concepts), 2)
        concept_names = [c.name for c in concepts if hasattr(c, 'name')]
        self.assertIn("zero", concept_names)
        self.assertIn("successor", concept_names)
        
        # Check empty history
        self.assertEqual(len(state.command_history), 0)
        
    def test_command_execution(self):
        """Test command execution and history tracking."""
        # Execute help command
        result = self.repl.execute_command("help")
        self.assertTrue(result.success)
        self.assertEqual(len(self.repl.history), 1)
        self.assertEqual(self.repl.history[0].command, "help")
        
        # Execute unknown command
        result = self.repl.execute_command("unknown")
        self.assertFalse(result.success)
        self.assertEqual(len(self.repl.history), 1)  # History unchanged
        
        # Execute command with args
        result = self.repl.execute_command("inspect zero")
        self.assertTrue(result.success)
        self.assertEqual(len(self.repl.history), 2)
        self.assertEqual(self.repl.history[1].command, "inspect")
        self.assertEqual(self.repl.history[1].args, ["zero"])

class TestREPLShell(unittest.TestCase):
    """Test cases for the REPL shell interface."""
    
    def setUp(self):
        """Set up test environment."""
        self.shell = MathREPLShell()
        # Initialize the REPL core with test commands
        self.shell.repl = MathREPLCore()
        self.shell.repl.registry.register(TestHelpCommand())
        self.shell.repl.registry.register(TestListCommand())
        self.shell.repl.registry.register(TestInspectCommand())
        
    def test_help_command(self):
        """Test help command functionality."""
        # Capture stdout to verify help output
        stdout = io.StringIO()
        with patch('sys.stdout', stdout):
            self.shell.do_help("")
            output = stdout.getvalue()
            self.assertIn("Available Commands", output)
            self.assertIn("help", output)
            self.assertIn("list", output)
            self.assertIn("inspect", output)
            
    def test_exit_command(self):
        """Test exit command."""
        result = self.shell.do_exit("")
        self.assertTrue(result)  # Should return True to exit
        
    def test_command_execution(self):
        """Test command execution through the shell."""
        # Capture stdout to verify command output
        stdout = io.StringIO()
        with patch('sys.stdout', stdout):
            self.shell.onecmd("help")
            output = stdout.getvalue()
            self.assertIn("Available Commands", output)
            
        # Test unknown command
        stdout = io.StringIO()
        with patch('sys.stdout', stdout):
            self.shell.onecmd("unknown")
            output = stdout.getvalue()
            self.assertIn("Unknown command", output)

class TestMathCommands(unittest.TestCase):
    """Test cases for mathematical REPL commands."""
    
    def setUp(self):
        """Set up test environment."""
        # Create production rules
        self.rules = [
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
            ExclusivityRule(),
        ]
        
        # Initialize REPL with rules
        self.repl = MathREPLCore(production_rules=self.rules)
        
        # Register math commands
        from frame.repl.commands.basic import RenameCommand
        self.repl.registry.register(RenameCommand())
        self.repl.registry.register(ApplyRuleCommand())
        
        # Track emitted events
        self.events = []
        def event_handler(event: Event):
            self.events.append(event)
        
        # Subscribe to all event types
        for event_type in EventType:
            self.repl.subscribe(event_type, event_handler)
            
        # Add initial concepts
        state = self.repl.get_state()
        self.successor = create_successor_concept()
        self.successor_id = state.graph.add_concept(self.successor)
        self.zero_id = state.graph.add_concept(zero_concept)
            
    def test_apply_rule_command(self):
        """Test applying production rules via command."""
        # Test creating addition from successor using map_iteration
        result = self.repl.execute_command("apply map_iteration successor")
        self.assertTrue(result.success, f"Command failed: {result.message}")
        self.assertIn("iterate_(successor)", result.message)
        
        # Test error cases
        result = self.repl.execute_command("apply nonexistent_rule successor")
        self.assertFalse(result.success)
        self.assertIn("Unknown rule", result.message)
        
        result = self.repl.execute_command("apply map_iteration nonexistent_concept")
        self.assertFalse(result.success)
        self.assertIn("Unknown entity", result.message)
        
    def test_apply_rule_with_params(self):
        """Test applying rules with parameters."""
        # First create multiplication concept
        result = self.repl.execute_command("apply map_iteration successor")
        self.assertTrue(result.success, f"Failed to create addition: {result.message}")
        
        # Now test match rule with parameters
        result = self.repl.execute_command("apply match iterate_(successor) indices_to_match=[0,1]")
        self.assertTrue(result.success, f"Failed to apply match rule: {result.message}")
        
        # Test exists rule with parameters
        result = self.repl.execute_command("apply exists iterate_(successor) indices_to_quantify=[0]")
        self.assertTrue(result.success, f"Failed to apply exists rule: {result.message}")
        
    def test_apply_rule_events(self):
        """Test event emission for rule application."""
        # Clear events from initialization
        self.events.clear()
        
        # Apply a rule
        result = self.repl.execute_command("apply map_iteration successor")
        self.assertTrue(result.success, f"Command failed: {result.message}")
        
        # Check command executed event
        command_events = [e for e in self.events 
                         if e.type == EventType.COMMAND_EXECUTED]
        self.assertEqual(len(command_events), 1)
        self.assertEqual(command_events[0].data['command'], 'apply')
        
        # Check new entity event
        new_entity_events = [e for e in self.events 
                            if e.type == EventType.NEW_ENTITY]
        self.assertEqual(len(new_entity_events), 1)
        
        # Verify the event data
        event = new_entity_events[0]
        self.assertIn('entity', event.data)
        self.assertIn('name', event.data)
        self.assertEqual(event.data['name'], 'iterate_(successor)')
        
        # Check error event for invalid rule
        self.events.clear()
        result = self.repl.execute_command("apply nonexistent_rule successor")
        error_events = [e for e in self.events if e.type == EventType.ERROR]
        self.assertEqual(len(error_events), 1)
        
    def test_apply_rule_chain(self):
        """Test chaining multiple rule applications."""
        # Create addition from successor
        result = self.repl.execute_command("apply map_iteration successor")
        self.assertTrue(result.success, "Failed to create addition")
        
        result = self.repl.execute_command("rename iterate_(successor) add")
        self.assertTrue(result.success, "Failed to rename addition")

        # Create multiplication from addition
        result = self.repl.execute_command("apply map_iteration add zero")
        self.assertTrue(result.success, "Failed to create multiplication")
        
        result = self.repl.execute_command("rename iterate_(add_with_zero) multiply")
        self.assertTrue(result.success, "Failed to rename multiplication")

        
        # Create square from multiplication using match
        result = self.repl.execute_command("apply match multiply indices_to_match=[0,1]")
        self.assertTrue(result.success, "Failed to create square")
        
        # Create divides from multiplication using exists
        result = self.repl.execute_command("apply exists multiply indices_to_quantify=[0]")
        self.assertTrue(result.success, "Failed to create divides")
        
        # Verify the concepts were created
        state = self.repl.get_state()
        concepts = state.get_concepts()
        concept_names = [c.name for c in concepts if hasattr(c, 'name')]
        
        # Verify the construction history through command history
        history = self.repl.history
        self.assertEqual(len(history), 6)  # One entry for each successful command
        
        # Verify each command in history has the correct result
        for entry in history:
            self.assertTrue(entry.result.success)

if __name__ == '__main__':
    unittest.main() 