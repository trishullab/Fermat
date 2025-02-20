import unittest
from frame.concept_synthesizer.concept_maker import (
    PatternBasedConceptMaker, ExampleBasedConceptMaker, MLBasedConceptMaker,
    ConceptResult
)
from frame.concept_synthesizer.rules import Rule
from frame.knowledge_base.knowledge_graph import KnowledgeGraph, ConceptNode
from frame.knowledge_base.logical_formula import (
    Variable, VariableTerm, AtomicFormula, QuantifiedFormula, QuantifierType
)

class MockRule(Rule):
    """Mock rule for testing."""
    def apply(self, formulas):
        x = Variable("x", "Int")
        return [
            AtomicFormula("is_even", [VariableTerm(x)])
        ]

class TestConceptMaker(unittest.TestCase):
    def setUp(self):
        self.kg = KnowledgeGraph()
        self.rules = [MockRule()]
        
        # Create a test concept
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
    
    def test_pattern_based_maker(self):
        maker = PatternBasedConceptMaker(self.kg, self.rules)
        results = maker.generate_concepts([self.concept_id])
        
        self.assertIsInstance(results, list)
        for result in results:
            self.assertIsInstance(result, ConceptResult)
            self.assertTrue(0 <= result.confidence <= 1)
    
    def test_example_based_maker(self):
        maker = ExampleBasedConceptMaker(self.kg, self.rules)
        results = maker.generate_concepts([self.concept_id])
        
        self.assertIsInstance(results, list)
        for result in results:
            self.assertIsInstance(result, ConceptResult)
            self.assertTrue(0 <= result.confidence <= 1)
    
    def test_ml_based_maker(self):
        maker = MLBasedConceptMaker(self.kg, self.rules, "dummy_model_path")
        results = maker.generate_concepts([self.concept_id])
        
        self.assertIsInstance(results, list)
        for result in results:
            self.assertIsInstance(result, ConceptResult)
            self.assertTrue(0 <= result.confidence <= 1)

if __name__ == "__main__":
    unittest.main() 