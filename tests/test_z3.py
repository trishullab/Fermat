import unittest
import time
from frame.tools.z3_dsl import Z3Program

class TestZ3Program(unittest.TestCase):
    def tryProve(self, code):
        print('='*50)
        print("Code:")        
        print(code)
        print('-'*50)
        start_time = time.time()
        program = Z3Program.from_code(code)
        run_result = program.run()
        end_time = time.time()
        print("Execution Time:", end_time - start_time)
        print("Proved:", run_result.proved)
        print("Counter Example:", run_result.counter_example)
        print("Timed Out:", run_result.timed_out)
        print(f"SMT2 Code:\n{run_result.smt2}")
        print("=" * 50)
        return run_result

    def assertProved(self, code):
        run_result = self.tryProve(code)
        self.assertTrue(run_result.proved)

    def assertNotProved(self, code):
        run_result = self.tryProve(code)
        self.assertFalse(run_result.proved)
        self.assertIsNotNone(run_result.counter_example)

    def test1(self):
        # Test case 1: Simple expression
        code = """
            params 0;
            bounded params 1;
            ReturnExpr None;
            ReturnPred Exists([b_0], 2 + b_0 == 3);
        """
        self.assertProved(code)


    def test2(self):
        # Test case 2: Function with parameters
        code = """
            params 0;
            bounded params 0;
            f_0 := Func(
                params 0;
                bounded params 0;
                ReturnExpr 1;
                ReturnPred None;
            );
            f_1 := Func(
                params 0;
                bounded params 0;
                ReturnExpr 2;
                ReturnPred None;
            );
            ReturnExpr None;
            ReturnPred f_0() + f_1() == 3;
        """
        self.assertProved(code)
    
    def test3(self):
        code = """
            params 0;
            bounded params 2;
            p_0 := Pred(
                params 1;
                bounded params 0;
                ReturnExpr None;
                ReturnPred x_0 >= 0;
            );
            ReturnExpr None;
            ReturnPred ForAll([b_0, b_1],
                Implies(
                p_0(x_0=b_0), 
                p_0(x_0=b_1), 
                p_0(x_0=b_0 + b_1)) 
            );
        """
        self.assertProved(code)


if __name__ == "__main__":
    unittest.main()