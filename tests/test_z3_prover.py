import unittest
from frame.provers.z3_prover import Z3Prover
from frame.knowledge_base.logical_formula import (
    Variable, VariableTerm, AtomicFormula, ConnectiveFormula,
    QuantifiedFormula, FunctionTerm, Constant, ConstantTerm,
    ConnectiveType, QuantifierType
)

class TestZ3Prover(unittest.TestCase):
    def setUp(self):
        self.prover = Z3Prover()
        
    def test_simple_arithmetic(self):
        # Create a simple conjecture: ∀x:Int. x + 0 = x
        x = Variable("x", "Int")
        zero = Constant(0, "Int")
        
        conjecture = QuantifiedFormula(
            QuantifierType.FORALL,
            x,
            AtomicFormula("equals", [
                FunctionTerm("plus", [VariableTerm(x), ConstantTerm(zero)]),
                VariableTerm(x)
            ])
        )
        
        result = self.prover.prove(conjecture)
        self.assertTrue(result.is_proven)
        
    def test_timeout(self):
        # Test with a very short timeout
        prover = Z3Prover(timeout=1)  # 1ms timeout
        
        # Create a complex conjecture that should timeout
        x = Variable("x", "Int")
        conjecture = QuantifiedFormula(
            QuantifierType.FORALL,
            x,
            AtomicFormula("collatz_terminates", [VariableTerm(x)])
        )
        
        result = prover.prove(conjecture)
        self.assertFalse(result.is_proven)

if __name__ == "__main__":
    unittest.main() 