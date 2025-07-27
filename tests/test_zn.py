#!/usr/bin/env python3

import unittest
from frame.tools.z3_dsl import Z3Program
from frame.tools.target_language import ZnTargetLanguage




class TestZnTargetLanguage(unittest.TestCase):
    
    def test_z3_field(self):
        """Test Z_3 finite field operations"""
        # Create Z_3 target language (elements: {0, 1, 2})
        z3_lang = ZnTargetLanguage(3)
        
        # Test: 1 + 2 == 0 in Z_3 (since (1+2) mod 3 = 0)
        dsl_code = """
            params 0;
            bounded params 0;
            ReturnExpr None;
            ReturnPred 1 + 2 == 0;
        """
        
        program = Z3Program.from_code(dsl_code, z3_lang)
        result = program.run()
        
        self.assertTrue(result.proved)
        self.assertIsNone(result.counter_example)
        self.assertIn("zn_add", result.smt2)
        self.assertIn("define-fun zn_add", result.smt2)

    def test_z5_field(self):
        """Test Z_5 finite field operations"""
        # Create Z_5 target language (elements: {0, 1, 2, 3, 4})
        z5_lang = ZnTargetLanguage(5)
        
        # Test: 3 * 2 == 1 in Z_5 (since (3*2) mod 5 = 1)
        dsl_code = """
            params 0;
            bounded params 0;
            ReturnExpr None;
            ReturnPred 3 * 2 == 1;
        """
        
        program = Z3Program.from_code(dsl_code, z5_lang)
        result = program.run()
        
        self.assertTrue(result.proved)
        self.assertIsNone(result.counter_example)
        self.assertIn("zn_mul", result.smt2)
        self.assertIn("define-fun zn_mul", result.smt2)

    def test_z7_prime_field_division(self):
        """Test Z_7 prime field with division"""
        # Create Z_7 target language (prime field, supports division)
        z7_lang = ZnTargetLanguage(7)
        
        # Test: 6 / 2 == 3 in Z_7 (since 6 * inv(2) mod 7 = 6 * 4 mod 7 = 3)
        dsl_code = """
            params 0;
            bounded params 0;
            ReturnExpr None;
            ReturnPred 6 / 2 == 3;
        """
        
        program = Z3Program.from_code(dsl_code, z7_lang)
        result = program.run()
        
        self.assertTrue(result.proved)
        self.assertIsNone(result.counter_example)
        self.assertIn("zn_div", result.smt2)
        self.assertIn("define-fun zn_div", result.smt2)
        self.assertIn("define-fun zn_inv", result.smt2)

    def test_z6_composite_field(self):
        """Test Z_6 composite field (no division)"""
        # Create Z_6 target language (composite field, no division)
        z6_lang = ZnTargetLanguage(6)
        
        # Test: 2 * 3 == 0 in Z_6 (since (2*3) mod 6 = 0)
        dsl_code = """
            params 0;
            bounded params 0;
            ReturnExpr None;
            ReturnPred 2 * 3 == 0;
        """
        
        program = Z3Program.from_code(dsl_code, z6_lang)
        result = program.run()
        
        self.assertTrue(result.proved)
        self.assertIsNone(result.counter_example)
        self.assertIn("zn_mul", result.smt2)
        self.assertIn("define-fun zn_mul", result.smt2)
        # Should not have division for composite fields
        self.assertNotIn("zn_div", result.smt2)
        self.assertIn("Note: Division not supported for non-prime modulus 6", result.smt2)

    def test_zn_primality_check(self):
        """Test primality checking in ZnTargetLanguage"""
        z3_lang = ZnTargetLanguage(3)
        z5_lang = ZnTargetLanguage(5)
        z6_lang = ZnTargetLanguage(6)
        z7_lang = ZnTargetLanguage(7)
        
        self.assertTrue(z3_lang.is_prime)
        self.assertTrue(z5_lang.is_prime)
        self.assertFalse(z6_lang.is_prime)
        self.assertTrue(z7_lang.is_prime)

    def test_z3_multiplicative_inverses(self):
        """Test that every non-zero element in Z_3 has a multiplicative inverse"""
        z3_lang = ZnTargetLanguage(3)
        
        # Test: 1 * 1 == 1 (1 is its own inverse)
        dsl_code1 = """
            params 0;
            bounded params 0;
            ReturnExpr None;
            ReturnPred 1 * 1 == 1;
        """
        program1 = Z3Program.from_code(dsl_code1, z3_lang)
        result1 = program1.run()
        self.assertTrue(result1.proved)
        
        # Test: 2 * 2 == 1 (2 is its own inverse in Z_3)
        dsl_code2 = """
            params 0;
            bounded params 0;
            ReturnExpr None;
            ReturnPred 2 * 2 == 1;
        """
        program2 = Z3Program.from_code(dsl_code2, z3_lang)
        result2 = program2.run()
        self.assertTrue(result2.proved)

    def test_z3_additive_inverses(self):
        """Test additive inverses in Z_3"""
        z3_lang = ZnTargetLanguage(3)
        
        # Test: 1 + 2 == 0 (1 and 2 are additive inverses in Z_3)
        dsl_code = """
            params 0;
            bounded params 2;
            ReturnExpr None;
            ReturnPred ForAll([b_0], Exists([b_1], b_0 + b_1 == 0));
        """
        program = Z3Program.from_code(dsl_code, z3_lang)
        generated_code = program.smt2()
        print("Generated SMT2 Code for Additive Inverses in Z_3:")
        print(generated_code)  # For debugging purposes
        result = program.run()
        self.assertTrue(result.proved, "Additive inverses should hold in Z_3")
    
    def test_z3_multiplicative_inverses_z3(self):
        """Test multiplicative inverses in Z_3"""
        z3_lang = ZnTargetLanguage(3)
        dsl_code = """
            params 0;
            bounded params 2;
            ReturnExpr None;
            ReturnPred ForAll([b_0], Implies(b_0 != 0, Exists([b_1], b_0 * b_1 == 1)));
        """
        program = Z3Program.from_code(dsl_code, z3_lang)
        generated_code = program.smt2()
        print("Generated SMT2 Code for Multiplicative Inverses in Z_3:")
        print(generated_code)
        result = program.run()
        self.assertTrue(result.proved, "Multiplicative inverses should hold in Z_3")        


    def test_z5_multiplicative_inverses(self):
        """Test multiplicative inverses in Z_5"""
        z5_lang = ZnTargetLanguage(5)
        
        # Test all non-zero elements have inverses
        inverse_pairs = [(1, 1), (2, 3), (3, 2), (4, 4)]
        
        for a, a_inv in inverse_pairs:
            dsl_code = f"""
                params 0;
                bounded params 0;
                ReturnExpr None;
                ReturnPred {a} * {a_inv} == 1;
            """
            program = Z3Program.from_code(dsl_code, z5_lang)
            result = program.run()
            self.assertTrue(result.proved, f"{a} * {a_inv} should equal 1 in Z_5")

    def test_invalid_zn(self):
        """Test invalid Z_n values"""
        with self.assertRaises(ValueError):
            ZnTargetLanguage(1)
        
        with self.assertRaises(ValueError):
            ZnTargetLanguage(0)
        
        with self.assertRaises(ValueError):
            ZnTargetLanguage(-1)


if __name__ == "__main__":
    unittest.main()