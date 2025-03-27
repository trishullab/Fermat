import unittest
import z3
import cvc5.pythonic as cvc5
from enum import Enum
from threading import Thread

class Solver(Enum):
    Z3 = 1
    CVC5 = 2

class Nat(object):
    def __init__(self, solver):
        if solver == Solver.Z3:
            self.solver_module = z3
            self.solver = self.solver_module.Solver()
        elif solver == Solver.CVC5:
            self.solver_module = cvc5
            self.solver = self.solver_module.Solver()
        else:
            raise ValueError("Unknown solver")
        datatype = self.solver_module.Datatype('Nat')
        datatype.declare('O')
        datatype.declare('succ', ('pred', datatype))
        self.type = datatype.create()
        self._init_add()
        self._init_sub()  # Initialize subtraction

    def succ(self, x):
        return self.type.succ(x)
    
    @property
    def O(self):
        return self.type.O
    
    # Addition: a thin wrapper around the internal add function.
    def add(self, x, y):
        return self.add_func(x, y)
    
    # Subtraction: a thin wrapper around the internal sub function.
    def sub(self, x, y):
        return self.sub_func(x, y)
    
    def _init_add(self):
        # Define addition recursively.
        if self.solver_module.__name__ == "z3":
            self.add_func = self.solver_module.RecFunction('add', self.type, self.type, self.type)
            a = self.solver_module.FreshConst(self.type)
            b = self.solver_module.FreshConst(self.type)
            self.solver_module.RecAddDefinition(
                self.add_func, 
                [a, b],
                self.solver_module.If(
                    a == self.type.O,
                    b,
                    self.type.succ(self.add_func(self.type.pred(a), b))
                )
            )
        else:
            self.add_func = self.solver_module.Function('add', self.type, self.type, self.type)
            a = self.solver_module.FreshConst(self.type)
            b = self.solver_module.FreshConst(self.type)
            axiom = self.solver_module.ForAll(
                [a, b],
                self.add_func(a, b) ==
                    self.solver_module.If(
                        a == self.type.O,
                        b,
                        self.type.succ(self.add_func(self.type.pred(a), b))
                    )
            )
            self.solver.add(axiom)
    
    def _init_sub(self):
        # Define subtraction (monus) recursively:
        #   sub(x, O) = x
        #   sub(O, succ(y)) = O
        #   sub(succ(x), succ(y)) = sub(x, y)
        if self.solver_module.__name__ == "z3":
            self.sub_func = self.solver_module.RecFunction('sub', self.type, self.type, self.type)
            x = self.solver_module.FreshConst(self.type)
            y = self.solver_module.FreshConst(self.type)
            self.solver_module.RecAddDefinition(
                self.sub_func, 
                [x, y],
                self.solver_module.If(
                    y == self.type.O,
                    x,
                    self.solver_module.If(
                        x == self.type.O,
                        self.type.O,
                        self.sub_func(self.type.pred(x), self.type.pred(y))
                    )
                )
            )
        else:
            self.sub_func = self.solver_module.Function('sub', self.type, self.type, self.type)
            x = self.solver_module.FreshConst(self.type)
            y = self.solver_module.FreshConst(self.type)
            axiom = self.solver_module.ForAll(
                [x, y],
                self.sub_func(x, y) ==
                    self.solver_module.If(
                        y == self.type.O,
                        x,
                        self.solver_module.If(
                            x == self.type.O,
                            self.type.O,
                            self.sub_func(self.type.pred(x), self.type.pred(y))
                        )
                    )
            )
            self.solver.add(axiom)

class SolverUtils(object):
    @staticmethod
    def prove(solver_type, theorem, solver_instance=None, timeout=None):
        if solver_type == Solver.Z3:
            solver = z3.Solver()
            if timeout is not None:
                solver.set(timeout=timeout)
            solver.add(z3.Not(theorem))
            result = solver.check()
            return result == z3.unsat
        elif solver_type == Solver.CVC5:
            # Use provided solver instance if available (with axioms already added)
            if solver_instance is None:
                s = cvc5.Solver()
            else:
                s = solver_instance
            s.push()  # Save current state.
            if isinstance(theorem, list):
                for t in theorem[:-1]:
                    s.add(t)
                theorem = theorem[-1]
            s.add(cvc5.Not(theorem))
            result = s.check()
            s.pop()
            return str(result) == "unsat"
        else:
            raise ValueError("Unknown solver")

class TestNat(unittest.TestCase):
    def test_nat_definition_using_Int_on_z3(self):
        # Using Z3's built-in Int theory, these properties are decidable.
        nat_x = z3.Int('x')
        zero = z3.IntVal(0)
        basic_theorems = [
            z3.If(nat_x >= 0, nat_x + zero == nat_x, True),  # x + 0 = x
            z3.If(nat_x >= 0, zero + nat_x == nat_x, True),    # 0 + x = x
            z3.Implies(nat_x >= 0, nat_x + zero == nat_x),  # x + 0 = x
            z3.Implies(nat_x >= 0, zero + nat_x == nat_x),  # 0 + x = x
        ]
        for basic_theorem in basic_theorems:
            self.assertTrue(SolverUtils.prove(Solver.Z3, basic_theorem))
        not_theorems = [
            z3.If(nat_x >= 0, (nat_x - 1) + 1 == nat_x, True),  # (x - 1) + 1 = x
        ]
        for not_theorem in not_theorems:
            self.assertTrue(SolverUtils.prove(Solver.Z3, not_theorem))
            # ^ Ideally, this should be False, but Z3's Int theory is not aware of the natural numbers.
    
    def test_nat_definition_using_Int_on_cvc5(self):
        # Using CVC5's built-in Int theory, these properties are decidable.
        nat_x = cvc5.Int('x')
        zero = cvc5.IntVal(0)
        basic_theorems = [
            [nat_x >= 0, nat_x + zero == nat_x],  # x + 0 = x
            [nat_x >= 0, zero + nat_x == nat_x],  # 0 + x = x
            cvc5.Implies(nat_x >= 0, nat_x + zero == nat_x),  # x + 0 = x
            cvc5.Implies(nat_x >= 0, zero + nat_x == nat_x),  # 0 + x = x
            cvc5.If(nat_x >= 0, nat_x + zero == nat_x, True),  # x + 0 = x
            cvc5.If(nat_x >= 0, zero + nat_x == nat_x, True),  # 0 + x = x
        ]
        for basic_theorem in basic_theorems:
            self.assertTrue(SolverUtils.prove(Solver.CVC5, basic_theorem))
        not_theorems = [
            cvc5.ForAll([nat_x], cvc5.If(nat_x >= 0, (nat_x - 1) + 1 == nat_x, True)), # (x - 1) + 1 = x
            cvc5.If(nat_x >= 0, (nat_x - 1) + 1 == nat_x, True),  # (x - 1) + 1 = x
        ]
        for not_theorem in not_theorems:
            self.assertTrue(SolverUtils.prove(Solver.CVC5, not_theorem))
    
    def test_nat_definition_on_z3(self):
        nat = Nat(Solver.Z3)
        nat_x = z3.Const('x', nat.type)
        # Test basic addition and subtraction properties.
        one = nat.succ(nat.O)
        tests = [
            nat.add(nat.O, nat.O) == nat.O,                   # 0 + 0 = 0
            nat.add(nat.O, one) == one,                         # 0 + 1 = 1
            nat.add(one, nat.O) == one,                         # 1 + 0 = 1
            nat.add(one, one) == nat.succ(one),                 # 1 + 1 = 2 (represented as succ(1))
            nat.add(nat.O, nat_x) == nat_x,                     # 0 + x = x
            
            nat.sub(one, nat.O) == one,                         # 1 - 0 = 1
            nat.sub(one, one) == nat.O,                         # 1 - 1 = 0
            nat.sub(nat.O, one) == nat.O,                       # 0 - 1 = 0 (truncated subtraction)
            nat.sub(nat_x, nat.O) == nat_x,                     # x - 0 = x
        ]
        not_theorems = [
            nat.add(nat.sub(nat_x, one), one) == nat_x,         # (x - 1) + 1 = x
        ]
        for prop in tests:
            self.assertTrue(SolverUtils.prove(Solver.Z3, prop))
        for prop in not_theorems:
            self.assertFalse(SolverUtils.prove(Solver.Z3, prop))
        unprovable_due_to_timeouts = [
            nat.add(nat_x, nat.O) == nat_x,                     # x + 0 = x
        ]
        for prop in unprovable_due_to_timeouts:
            self.assertFalse(SolverUtils.prove(Solver.Z3, prop, timeout=1200))
            # ^ Ideally, this should be True, but the inductive proof is too complex for Z3.

    def test_nat_definition_on_cvc5(self):
        nat = Nat(Solver.CVC5)
        one = nat.succ(nat.O)
        nat_x = cvc5.Const('x', nat.type)
        # For CVC5, use the existing solver instance (with axioms already added).
        tests = [
            nat.add(nat.O, nat.O) == nat.O,                   # 0 + 0 = 0
            nat.add(nat.O, one) == one,                         # 0 + 1 = 1
            nat.add(one, nat.O) == one,                         # 1 + 0 = 1
            nat.add(one, one) == nat.succ(one),                 # 1 + 1 = 2
            nat.add(nat.O, nat_x) == nat_x,                     # 0 + x = x
            
            nat.sub(one, nat.O) == one,                         # 1 - 0 = 1
            nat.sub(one, one) == nat.O,                         # 1 - 1 = 0
            nat.sub(nat.O, one) == nat.O,                       # 0 - 1 = 0
            nat.sub(nat_x, nat.O) == nat_x,                     # x - 0 = x
        ]
        for prop in tests:
            self.assertTrue(SolverUtils.prove(Solver.CVC5, prop, solver_instance=nat.solver))
        not_theorems = [
            nat.add(nat.sub(nat_x, one), one) == nat_x,         # (x - 1) + 1 = x
        ]
        for prop in not_theorems:
            self.assertFalse(SolverUtils.prove(Solver.CVC5, prop, solver_instance=nat.solver))
        unprovable_due_to_timeouts = [
            nat.add(nat_x, nat.O) == nat_x,                     # x + 0 = x
        ]
        # \/ For some reason, the timeout doesn't work as expected with CVC5.
        # for prop in unprovable_due_to_timeouts:
        #     thread = Thread(target=SolverUtils.prove, args=(Solver.CVC5, prop), kwargs={"solver_instance": nat.solver, "timeout": 1200})
        #     thread.start()
        #     try:
        #         thread.join(timeout=1200)
        #         if not thread.is_alive():
        #             self.assertFalse(thread.result)
        #             # ^ Ideally, this should be True, but the inductive proof is too complex for CVC5.
        #         else:
        #             thread.terminate()
        #     except:
        #         pass

if __name__ == '__main__':
    unittest.main()
