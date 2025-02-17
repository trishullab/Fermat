from typing import List, Optional, Any, Dict
from pathlib import Path
import pickle
import signal
import sys
from datetime import datetime
import hydra
from omegaconf import DictConfig

from frame.knowledge_base.knowledge_graph import KnowledgeGraph
from frame.concept_synthesizer.concept_maker import BaseConceptMaker, PatternBasedConceptMaker
from frame.conjecturer.conjecturer import BaseConjecturer, PatternBasedConjecturer
from frame.provers.base_prover import BaseProver
from frame.provers.llm_prover import LLMProver
from frame.provers.z3_prover import Z3Prover
from frame.measures.interestingness import Interestingness, Utility, Novelty, Difficulty
from frame.utils.logging import TheoryLogger

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    builder = TheoryBuilder(cfg)
    builder.explore()

class TheoryBuilder:
    """Coordinates the mathematical theory exploration process."""
    
    def __init__(self,
                 config: DictConfig,
                 checkpoint_dir: Optional[str] = None,
                 log_dir: Optional[str] = None):
        """
        Initialize the theory builder.
        
        Args:
            config: Hydra configuration object
            checkpoint_dir: Directory for saving checkpoints
            log_dir: Directory for saving logs
        """
        # Store configuration
        self.config = config
        
        # Set up logging
        self.logger = TheoryLogger(
            name="theory_builder",
            log_dir=log_dir
        )
        
        # Set up checkpoint directory
        if checkpoint_dir is None:
            checkpoint_dir = Path(__file__).parent.parent / "checkpoints"
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize knowledge base
        self.knowledge_graph = KnowledgeGraph()
        
        # Initialize components
        self.concept_maker = PatternBasedConceptMaker(
            self.knowledge_graph,
            []  # TODO: Add rules
        )
        
        self.conjecturer = PatternBasedConjecturer(
            self.knowledge_graph
        )
        
        self.provers = [
            LLMProver(),
            Z3Prover()
        ]
        
        self.interestingness_measures = [
            Utility(self.knowledge_graph),
            Novelty(self.knowledge_graph),
            Difficulty(self.knowledge_graph)
        ]
        
        # Set up graceful shutdown
        signal.signal(signal.SIGINT, self._handle_interrupt)
        signal.signal(signal.SIGTERM, self._handle_interrupt)
        
        # Exploration state
        self.iteration = 0
        self.running = False
    
    def explore(self, 
                seed_concepts: Optional[List[str]] = None,
                max_iterations: Optional[int] = None) -> None:
        """
        Run the theory exploration process.
        
        Args:
            seed_concepts: List of concept IDs to start from
            max_iterations: Maximum number of iterations
        """
        if max_iterations is None:
            max_iterations = self.config.exploration.max_iterations
        
        self.running = True
        self.logger.info("Starting theory exploration")
        
        try:
            while self.running and self.iteration < max_iterations:
                self.logger.info(f"Starting iteration {self.iteration}")
                
                # Generate new concepts
                new_concepts = self._generate_concepts(seed_concepts)
                self.logger.info(f"Generated {len(new_concepts)} new concepts")
                
                # Generate conjectures
                conjectures = self._generate_conjectures(new_concepts)
                self.logger.info(f"Generated {len(conjectures)} conjectures")
                
                # Try to prove conjectures
                for conjecture in conjectures:
                    self._attempt_proof(conjecture)
                
                # Checkpoint if needed
                if self.iteration % self.config.exploration.checkpoint_frequency == 0:
                    self._save_checkpoint()
                
                self.iteration += 1
                
        except Exception as e:
            self.logger.error(f"Error during exploration: {e}")
            self._save_checkpoint()
            raise
    
    def _generate_concepts(self, seed_concepts: Optional[List[str]] = None) -> List[str]:
        """Generate new concepts and add them to the knowledge graph."""
        concepts = self.concept_maker.generate_concepts(
            seed_concepts or [],
            max_concepts=self.config.concept_synthesis.max_concepts_per_iteration
        )
        
        # Filter by interestingness
        interesting_concepts = []
        for concept in concepts:
            scores = [
                measure.score_concept(concept.concept)
                for measure in self.interestingness_measures
            ]
            avg_score = sum(s.score for s in scores) / len(scores)
            
            if avg_score >= self.config.exploration.min_interestingness_score:
                concept_id = self.knowledge_graph.add_concept(concept.concept)
                interesting_concepts.append(concept_id)
                
                self.logger.log_concept(
                    concept_id,
                    concept.concept.name,
                    {"score": avg_score, **concept.metadata}
                )
        
        return interesting_concepts
    
    def _generate_conjectures(self, concept_ids: List[str]) -> List[str]:
        """Generate conjectures about the given concepts."""
        conjectures = self.conjecturer.generate_conjectures(
            concept_ids,
            max_conjectures=self.config.conjecturer.max_conjectures_per_iteration
        )
        
        # Filter by interestingness
        interesting_conjectures = []
        for conjecture in conjectures:
            scores = [
                measure.score_conjecture(conjecture.conjecture)
                for measure in self.interestingness_measures
            ]
            avg_score = sum(s.score for s in scores) / len(scores)
            
            if avg_score >= self.config.exploration.min_interestingness_score:
                conjecture_id = self.knowledge_graph.add_conjecture(
                    conjecture.conjecture,
                    conjecture.related_concepts
                )
                interesting_conjectures.append(conjecture_id)
                
                self.logger.log_conjecture(
                    conjecture_id,
                    str(conjecture.conjecture.statement),
                    {"score": avg_score, **conjecture.metadata}
                )
        
        return interesting_conjectures
    
    def _attempt_proof(self, conjecture_id: str) -> None:
        """Try to prove a conjecture using available provers."""
        conjecture = self.knowledge_graph.graph.nodes[conjecture_id]["data"]
        
        for prover in self.provers:
            for _ in range(self.config.prover.max_proof_attempts):
                result = prover.prove(conjecture.statement)
                
                self.logger.log_proof_attempt(
                    conjecture_id,
                    prover.__class__.__name__,
                    result.is_proven,
                    {"confidence": result.confidence}
                )
                
                if result.is_proven:
                    self.knowledge_graph.update_conjecture_status(
                        conjecture_id,
                        "proven",
                        proof=result.proof_object
                    )
                    return
                elif result.counterexample is not None:
                    self.knowledge_graph.update_conjecture_status(
                        conjecture_id,
                        "disproven",
                        counterexample=result.counterexample
                    )
                    return
    
    def _save_checkpoint(self) -> None:
        """Save current state to checkpoint."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{timestamp}.pkl"
        
        state = {
            "knowledge_graph": self.knowledge_graph,
            "iteration": self.iteration,
            "config": self.config
        }
        
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(state, f)
        
        self.logger.log_checkpoint(
            str(checkpoint_path),
            {
                "iteration": self.iteration,
                "num_concepts": len([
                    n for n in self.knowledge_graph.graph.nodes()
                    if n.startswith("concept_")
                ]),
                "num_conjectures": len([
                    n for n in self.knowledge_graph.graph.nodes()
                    if n.startswith("conjecture_")
                ])
            }
        )
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load state from checkpoint."""
        with open(checkpoint_path, 'rb') as f:
            state = pickle.load(f)
        
        self.knowledge_graph = state["knowledge_graph"]
        self.iteration = state["iteration"]
        self.config = state["config"]
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
    
    def _handle_interrupt(self, signum, frame):
        """Handle interrupt signal by saving checkpoint and stopping."""
        self.logger.info("Received interrupt signal")
        self.running = False
        self._save_checkpoint()
        sys.exit(0)
