import unittest
from frame.knowledge_base.knowledge_graph import (
    KnowledgeGraph, ConceptNode, ConjectureNode, NodeType
)
from frame.knowledge_base.logical_formula import (
    Variable, VariableTerm, AtomicFormula, ConnectiveFormula,
    QuantifiedFormula, FunctionTerm, Constant, ConstantTerm,
    ConnectiveType, QuantifierType
)

class TestKnowledgeGraph(unittest.TestCase):
    def setUp(self):
        self.kg = KnowledgeGraph()
        
        # Create a concept for testing
        x = Variable("x", "Int")
        self.even_def = QuantifiedFormula(
            QuantifierType.FORALL,
            x,
            AtomicFormula("is_even", [VariableTerm(x)])
        )
        
        self.concept = ConceptNode(
            name="even_number",
            definition=self.even_def,
            examples=[2, 4, 6],
            metadata={"domain": "arithmetic"}
        )
        
    def test_add_concept(self):
        concept_id = self.kg.add_concept(self.concept)
        self.assertTrue(self.kg.graph.has_node(concept_id))
        self.assertEqual(
            self.kg.graph.nodes[concept_id]["type"],
            NodeType.CONCEPT
        )
        
    def test_add_conjecture(self):
        concept_id = self.kg.add_concept(self.concept)
        
        # Create a conjecture about even numbers
        x = Variable("x", "Int")
        conjecture_formula = QuantifiedFormula(
            QuantifierType.FORALL,
            x,
            ConnectiveFormula(
                ConnectiveType.IMPLIES,
                [
                    AtomicFormula("is_even", [VariableTerm(x)]),
                    AtomicFormula("is_even", [
                        FunctionTerm("multiply", [
                            VariableTerm(x),
                            VariableTerm(x)
                        ])
                    ])
                ]
            )
        )
        
        conjecture = ConjectureNode(
            statement=conjecture_formula,
            status="unproven",
            metadata={"difficulty": "medium"}
        )
        
        conjecture_id = self.kg.add_conjecture(
            conjecture,
            related_nodes=[(concept_id, "uses_concept")]
        )
        
        self.assertTrue(self.kg.graph.has_node(conjecture_id))
        self.assertTrue(self.kg.graph.has_edge(conjecture_id, concept_id))
        
    def test_update_conjecture_status(self):
        concept_id = self.kg.add_concept(self.concept)
        conjecture = ConjectureNode(
            statement=self.even_def,  # Using same formula for simplicity
            status="unproven"
        )
        conjecture_id = self.kg.add_conjecture(
            conjecture,
            related_nodes=[(concept_id, "uses_concept")]
        )
        
        # Mark as proven
        proof = "Proof by induction..."  # Dummy proof
        self.kg.update_conjecture_status(
            conjecture_id,
            "proven",
            proof=proof
        )
        
        # Check that theorem node was created
        theorem_id = conjecture_id.replace("conjecture", "theorem")
        self.assertTrue(self.kg.graph.has_node(theorem_id))
        self.assertEqual(
            self.kg.graph.nodes[theorem_id]["type"],
            NodeType.THEOREM
        )

if __name__ == "__main__":
    unittest.main() 