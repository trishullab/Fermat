import unittest
from frame.knowledge_base.logical_formula import (
    Variable, Term, VariableTerm, ConstantTerm, 
    FunctionTerm, AtomicFormula, ConnectiveFormula,
    QuantifiedFormula, Constant, ConnectiveType, QuantifierType
)

class TestLogicalFormula(unittest.TestCase):
    def setUp(self):
        self.x = Variable("x", "Int")
        self.y = Variable("y", "Int")
        self.zero = Constant(0, "Int")
        self.one = Constant(1, "Int")
        
    def test_atomic_formula(self):
        # Test creation of atomic formula
        formula = AtomicFormula(
            "equals",
            [VariableTerm(self.x), ConstantTerm(self.zero)]
        )
        self.assertEqual(str(formula), "equals(x, 0)")
        
    def test_connective_formula(self):
        # Test creation of connective formula
        left = AtomicFormula("equals", [VariableTerm(self.x), ConstantTerm(self.zero)])
        right = AtomicFormula("equals", [VariableTerm(self.y), ConstantTerm(self.one)])
        formula = ConnectiveFormula(ConnectiveType.AND, [left, right])
        self.assertEqual(str(formula), "(equals(x, 0) ∧ equals(y, 1))")
        
    def test_quantified_formula(self):
        # Test creation of quantified formula
        subformula = AtomicFormula("equals", [VariableTerm(self.x), ConstantTerm(self.zero)])
        formula = QuantifiedFormula(QuantifierType.FORALL, self.x, subformula)
        self.assertEqual(str(formula), "∀x:Int. equals(x, 0)")

if __name__ == "__main__":
    unittest.main() 