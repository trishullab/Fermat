import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
import tempfile
import shutil
from frame.theory_builder import TheoryBuilder
from frame.knowledge_base.knowledge_graph import KnowledgeGraph
from frame.concept_synthesizer.concept_maker import PatternBasedConceptMaker
from frame.conjecturer.conjecturer import PatternBasedConjecturer
from frame.provers.llm_prover import LLMProver
from frame.provers.z3_prover import Z3Prover

class TestTheoryBuilder(unittest.TestCase):
    def setUp(self):
        # Create temporary directories for testing
        self.test_dir = tempfile.mkdtemp()
        self.checkpoint_dir = Path(self.test_dir) / "checkpoints"
        self.log_dir = Path(self.test_dir) / "logs"
        
        # Mock configuration
        self.config = MagicMock()
        self.config.exploration.max_iterations = 10
        self.config.exploration.checkpoint_frequency = 2
        
        # Initialize builder
        self.builder = TheoryBuilder(
            self.config,
            checkpoint_dir=str(self.checkpoint_dir),
            log_dir=str(self.log_dir)
        )
    
    def tearDown(self):
        # Clean up temporary directories
        shutil.rmtree(self.test_dir)
    
    def test_initialization(self):
        self.assertIsInstance(self.builder.knowledge_graph, KnowledgeGraph)
        self.assertIsInstance(self.builder.concept_maker, PatternBasedConceptMaker)
        self.assertIsInstance(self.builder.conjecturer, PatternBasedConjecturer)
        self.assertIsInstance(self.builder.provers[0], LLMProver)
        self.assertIsInstance(self.builder.provers[1], Z3Prover)
    
    def test_checkpoint_saving(self):
        # Save a checkpoint
        self.builder._save_checkpoint()
        
        # Check that checkpoint file was created
        checkpoints = list(self.checkpoint_dir.glob("*.pkl"))
        self.assertEqual(len(checkpoints), 1)
    
    def test_checkpoint_loading(self):
        # Save a checkpoint
        checkpoint_path = self.checkpoint_dir / "test_checkpoint.pkl"
        self.builder._save_checkpoint(checkpoint_path)
        
        # Create new builder and load checkpoint
        new_builder = TheoryBuilder(self.config)
        new_builder.load_checkpoint(checkpoint_path)
        
        # Check that state was restored
        self.assertEqual(new_builder.iteration, self.builder.iteration)
        self.assertEqual(
            len(new_builder.knowledge_graph.graph.nodes()),
            len(self.builder.knowledge_graph.graph.nodes())
        )

if __name__ == "__main__":
    unittest.main() 