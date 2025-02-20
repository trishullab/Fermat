import unittest
from frame.measures.interestingness import Utility, Novelty, Difficulty, InterestingnessScore
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, ConceptNode, ConjectureNode
from frame.knowledge_base.logical_formula import (
    Variable, VariableTerm, AtomicFormula, QuantifiedFormula, QuantifierType
)

class TestInterestingness(unittest.TestCase):
    def setUp(self):
        self.kg = KnowledgeGraph()
        
        # Create test concept
        x = Variable("x", "Int")
        formula = QuantifiedFormula(
            QuantifierType.FORALL,
            x,
            AtomicFormula("is_even", [VariableTerm(x)])
        )
        
        self.concept = ConceptNode(
            name="even_number",
            definition=formula,
            examples=[2, 4, 6],
            metadata={"domain": "arithmetic"}
        )
        
        # Create test conjecture
        self.conjecture = ConjectureNode(
            statement=formula,  # Using same formula for simplicity
            status="unproven",
            metadata={"difficulty": "medium"}
        )
        
        # Initialize measures
        self.utility = Utility(self.kg)
        self.novelty = Novelty(self.kg)
        self.difficulty = Difficulty(self.kg)
    
    def test_utility_scoring(self):
        score = self.utility.score_concept(self.concept)
        self.assertIsInstance(score, InterestingnessScore)
        self.assertTrue(0 <= score.value <= 1)
        
        score = self.utility.score_conjecture(self.conjecture)
        self.assertIsInstance(score, InterestingnessScore)
        self.assertTrue(0 <= score.value <= 1)
    
    def test_novelty_scoring(self):
        score = self.novelty.score_concept(self.concept)
        self.assertIsInstance(score, InterestingnessScore)
        self.assertTrue(0 <= score.value <= 1)
        
        score = self.novelty.score_conjecture(self.conjecture)
        self.assertIsInstance(score, InterestingnessScore)
        self.assertTrue(0 <= score.value <= 1)
    
    def test_difficulty_scoring(self):
        score = self.difficulty.score_concept(self.concept)
        self.assertIsInstance(score, InterestingnessScore)
        self.assertTrue(0 <= score.value <= 1)
        
        score = self.difficulty.score_conjecture(self.conjecture)
        self.assertIsInstance(score, InterestingnessScore)
        self.assertTrue(0 <= score.value <= 1)

if __name__ == "__main__":
    unittest.main() 