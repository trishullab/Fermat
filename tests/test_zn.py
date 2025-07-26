#!/usr/bin/env python3

import pytest
from frame.tools.z3_dsl import Z3Program
from frame.tools.target_language import ZnTargetLanguage


def test_z3_field():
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
    
    assert result.proved == True
    assert result.counter_example is None
    assert "zn_add" in result.smt2
    assert "define-fun zn_add" in result.smt2


def test_z5_field():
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
    
    assert result.proved == True
    assert result.counter_example is None
    assert "zn_mul" in result.smt2
    assert "define-fun zn_mul" in result.smt2


def test_z7_prime_field_division():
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
    
    assert result.proved == True
    assert result.counter_example is None
    assert "zn_div" in result.smt2
    assert "define-fun zn_div" in result.smt2
    assert "define-fun zn_inv" in result.smt2


def test_z6_composite_field():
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
    
    assert result.proved == True
    assert result.counter_example is None
    assert "zn_mul" in result.smt2
    assert "define-fun zn_mul" in result.smt2
    # Should not have division for composite fields
    assert "zn_div" not in result.smt2
    assert "Note: Division not supported for non-prime modulus 6" in result.smt2


def test_zn_primality_check():
    """Test primality checking in ZnTargetLanguage"""
    z3_lang = ZnTargetLanguage(3)
    z5_lang = ZnTargetLanguage(5)
    z6_lang = ZnTargetLanguage(6)
    z7_lang = ZnTargetLanguage(7)
    
    assert z3_lang.is_prime == True
    assert z5_lang.is_prime == True
    assert z6_lang.is_prime == False
    assert z7_lang.is_prime == True


def test_zn_quantified_expressions():
    """Test quantified expressions with Z_n constraints"""
    z3_lang = ZnTargetLanguage(3)
    
    # Test: Exists x in Z_3 such that x + 1 == 2 (x = 1)
    dsl_code = """
        params 0;
        bounded params 1;
        ReturnExpr None;
        ReturnPred Exists([b_0], b_0 + 1 == 2);
    """
    
    program = Z3Program.from_code(dsl_code, z3_lang)
    result = program.run()
    
    assert result.proved == True
    assert result.counter_example is None
    # Check that variables are constrained to [0, 2] in Z_3
    assert "(< b_0 3)" in result.smt2
    assert "(<= 0 b_0)" in result.smt2


def test_invalid_zn():
    """Test invalid Z_n values"""
    with pytest.raises(ValueError, match="Modulus n must be greater than 1"):
        ZnTargetLanguage(1)
    
    with pytest.raises(ValueError, match="Modulus n must be greater than 1"):
        ZnTargetLanguage(0)
    
    with pytest.raises(ValueError, match="Modulus n must be greater than 1"):
        ZnTargetLanguage(-1)