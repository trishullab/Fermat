import unittest
from frame.conjecturer.conjecturer import (
    PatternBasedConjecturer, ExampleBasedConjecturer, MLBasedConjecturer,
    ConjectureResult
)
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, ConceptNode
from frame.knowledge_base.logical_formula import (
    Variable, VariableTerm, AtomicFormula, QuantifiedFormula, QuantifierType
)

class TestConjecturer(unittest.TestCase):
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
        
        self.concept_id = self.kg.add_concept(self.concept)
    
    def test_pattern_based_conjecturer(self):
        conjecturer = PatternBasedConjecturer(self.kg)
        results = conjecturer.generate_conjectures([self.concept_id])
        
        self.assertIsInstance(results, list)
        for result in results:
            self.assertIsInstance(result, ConjectureResult)
            self.assertTrue(0 <= result.confidence <= 1)
    
    def test_example_based_conjecturer(self):
        conjecturer = ExampleBasedConjecturer(self.kg)
        results = conjecturer.generate_conjectures([self.concept_id])
        
        self.assertIsInstance(results, list)
        for result in results:
            self.assertIsInstance(result, ConjectureResult)
            self.assertTrue(0 <= result.confidence <= 1)
    
    def test_ml_based_conjecturer(self):
        conjecturer = MLBasedConjecturer(self.kg, "dummy_model_path")
        results = conjecturer.generate_conjectures([self.concept_id])
        
        self.assertIsInstance(results, list)
        for result in results:
            self.assertIsInstance(result, ConjectureResult)
            self.assertTrue(0 <= result.confidence <= 1)

if __name__ == "__main__":
    unittest.main() 