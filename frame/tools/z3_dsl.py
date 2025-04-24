import typing
import copy
import os
from frame.tools.grammar import Grammar
from frame.tools.z3_helper import Z3PythonicTranslation
from collections import namedtuple
from abc import ABC, abstractmethod


class Z3ComposableDslParseNode(ABC):
    def __init__(self):
        self._children : typing.List[typing.Optional['Z3ComposableDslParseNode']] = []
        self.parent = None

    @property
    def children(self) -> typing.List[typing.Optional['Z3ComposableDslParseNode']]:
        return copy.copy(self._children)

    def add_child(self, child: 'Z3ComposableDslParseNode'):
        assert isinstance(child, Z3ComposableDslParseNode) or child is None
        self._children.append(child)
        if child is not None:
            child.parent = self
    
    @abstractmethod
    def to_z3(self, **var_map) -> str:
        pass

    @abstractmethod
    def bind(self, **var_map) -> str:
        pass

    def __str__(self):
        return self.to_z3()
    
    def __repr__(self):
        return self.__str__()

def flatten_parse_node(node, 
    accumulator: list=[], 
    flattening_pred: typing.Callable[[Z3ComposableDslParseNode], bool] = lambda x: isinstance(x, Z3ComposableDslParseNode) and len(x.children) == 0,
    ):
    # Change it to a heap based approach to avoid recursion limit
    if isinstance(node, Z3ComposableDslParseNode):
        for child in node.children:
            if isinstance(child, Z3ComposableDslParseNode):
                flatten_parse_node(child, accumulator, flattening_pred)
            else:
                accumulator.append(child)
        if flattening_pred(node):
            accumulator.append(node)
    else:
        accumulator.append(node)

class SingleNode(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        assert len(self._children) == 1, "Compiler Bug: Invalid single node"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid single node"
        return self._children[0].to_z3(**var_map)

    def bind(self, **var_map) -> str:
        assert len(self._children) == 1, "Compiler Bug: Invalid single node"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid single node"
        return self._children[0].bind(**var_map)

class LeafNode(Z3ComposableDslParseNode):
    def __init__(self, value: typing.Union[str, int], is_bounded: bool = False):
        super().__init__()
        assert len(self._children) == 0, "Leaf node should not have any children"
        assert isinstance(value, (str, int)), "Value should be a string or an integer"
        assert value is not None, "Value should not be None"
        self.value = value
        self.is_bounded = is_bounded
        if isinstance(value, int):
            self.is_bounded = True
    
    def add_child(self, child):
        raise Exception("Compiler Bug: Leaf node should not have any children")

    def to_z3(self, **var_map) -> str:
        return self.bind(**var_map)
    
    def bind(self, **var_map) -> str:
        if self.is_bounded:
            return self.value
        if isinstance(self.value, str):
            return var_map.get(self.value, self.value)
        else:
            raise Exception("Compiler Bug: Non-bounded leaf node should be a string")

class ArithExpr(SingleNode):
    pass

class LogicalExpr(SingleNode):
    pass

class ExprSequence(Z3ComposableDslParseNode):
    def __init__(self):
        super().__init__()
        assert len(self._children) == 0, "ExprSequence should not have any children"
        self._join_operator = ","
    
    def gather_expr(self):
        exprs = []
        flatten_parse_node(self, exprs, lambda x: isinstance(x, ArithExpr) or isinstance(x, LogicalExpr))
        assert len(exprs) > 0, "Compiler Bug: Invalid logical sequence"
        assert all(isinstance(expr, Z3ComposableDslParseNode) for expr in exprs), "Compiler Bug: Invalid logical sequence"
        # Filter all nodes which are ','
        exprs = [expr for expr in exprs if not isinstance(expr, LeafNode) or expr.value != ","]
        assert len(exprs) > 0, "Compiler Bug: Invalid logical sequence"
        return exprs

    def to_z3(self, **var_map):
        exprs = self.gather_expr()
        assert len(exprs) > 0, "Compiler Bug: Invalid logical sequence"
        exprs_mapped = [expr.to_z3(**var_map) for expr in exprs]
        exprs_mapped.reverse()
        final_expr = exprs_mapped[0]
        for expr_map in exprs_mapped[1:]:
            final_expr = f"({self._join_operator} {expr_map} {final_expr})"
        return final_expr
        # return ", ".join([expr.to_z3(**var_map) for expr in exprs])
    
    def bind(self, **var_map):
        exprs = self.gather_expr()
        assert len(exprs) > 0, "Compiler Bug: Invalid logical sequence"
        exprs_mapped = [expr.bind(**var_map) for expr in exprs]
        exprs_mapped.reverse()
        final_expr = exprs_mapped[0]
        for expr_map in exprs_mapped[1:]:
            final_expr = f"({self._join_operator} {expr_map} {final_expr})"
        return final_expr
        # return ", ".join([expr.bind(**var_map) for expr in exprs])

class BinOp(Z3ComposableDslParseNode):
    def __init__(self, op: str):
        super().__init__()
        assert len(self._children) == 0, "BinOp should not have any children"
        assert isinstance(op, str), "Operator should be a string"
        assert op is not None, "Operator should not be None"
        self.op = op

    def gather_children(self):
        children = self.children
        assert len(children) > 0, "Compiler Bug: Invalid binop"
        assert all(isinstance(child, Z3ComposableDslParseNode) for child in children), "Compiler Bug: Invalid binop"
        # Filter all nodes which are op
        children = [child for child in children if isinstance(child, ArithExpr) or isinstance(child, LogicalExpr)]
        assert len(children) == 2, "Compiler Bug: Invalid binop"
        return children

    def to_z3(self, **var_map) -> str:
        children = self.gather_children()
        assert isinstance(children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid binop"
        assert isinstance(children[1], Z3ComposableDslParseNode), "Compiler Bug: Invalid binop"
        return f"({self.op} {children[0].to_z3(**var_map)} {children[1].to_z3(**var_map)})"
        # return f"{children[0].to_z3(**var_map)} {self.op} {children[1].to_z3(**var_map)}"
    
    def bind(self, **var_map) -> str:
        children = self.gather_children()
        assert isinstance(children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid binop"
        assert isinstance(children[1], Z3ComposableDslParseNode), "Compiler Bug: Invalid binop"
        return f"({self.op} {children[0].bind(**var_map)} {children[1].bind(**var_map)})"
        # return f"{children[0].bind(**var_map)} {self.op} {children[1].bind(**var_map)}"

class LogicalExprSequence(ExprSequence):
    def gather_expr(self):
        result = super().gather_expr()
        assert all(isinstance(expr, LogicalExpr) for expr in result), "Compiler Bug: Invalid logical sequence"
        return result

class LogicalExprOp(BinOp):
    def __init__(self, op: str):
        super().__init__(op)
        assert op in ["==", ">", "<", ">=", "<=", "==", "!="], f"Compiler Bug: Invalid logical operator {op}"
        self.op = op
    
    def gather_children(self):
        result = super().gather_children()
        assert all(isinstance(child, (ArithExpr, LeafNode)) for child in result), "Compiler Bug: Invalid logical sequence"
        return result

class ArithExprOp(BinOp):
    def __init__(self, op: str):
        super().__init__(op)
        assert op in ["+", "-", "*", "/", "%"], f"Compiler Bug: Invalid arith operator {op}"
        self.op = op
    
    def gather_children(self):
        result = super().gather_children()
        assert all(isinstance(child, (ArithExpr, LeafNode)) for child in result), "Compiler Bug: Invalid arith sequence"
        return result

class LogicalExprBoolean(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        assert len(self._children) == 4, "Compiler Bug: Invalid logical expr"
        logical_seq_node = self._children[2]
        assert isinstance(logical_seq_node, LogicalExprSequence), f"Compiler Bug: Logical expr should have a LogicalExprSequence, but got {type(logical_seq_node)}"
        op_type = self._children[0]
        assert isinstance(op_type, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(op_type)}"
        assert op_type.value in ["And", "Or", "Implies"], f"Compiler Bug: Logical expr should be And, Or or Implies, but got {op_type.value}"
        join_operator = None
        if op_type.value == "And":
            join_operator = "and"
        elif op_type.value == "Or":
            join_operator = "or"
        elif op_type.value == "Implies":
            join_operator = "=>"
        logical_seq_node._join_operator = join_operator
        sequence_z3 = logical_seq_node.to_z3(**var_map)
        return f"{op_type.value}({sequence_z3})"
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 4, "Compiler Bug: Invalid logical expr"
        logical_seq_node = self._children[2]
        assert isinstance(logical_seq_node, LogicalExprSequence), f"Compiler Bug: Logical expr should have a LogicalExprSequence, but got {type(logical_seq_node)}"
        op_type = self._children[0]
        assert isinstance(op_type, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(op_type)}"
        assert op_type.value in ["And", "Or", "Implies"], f"Compiler Bug: Logical expr should be And, Or or Implies, but got {op_type.value}"
        join_operator = None
        if op_type.value == "And":
            join_operator = "and"
        elif op_type.value == "Or":
            join_operator = "or"
        elif op_type.value == "Implies":
            join_operator = "=>"
        logical_seq_node._join_operator = join_operator
        sequence_z3 = logical_seq_node.bind(**var_map)
        return f"{op_type.value}({sequence_z3})"

class LogicalExprNot(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        assert len(self._children) == 4, "Compiler Bug: Invalid logical expr"
        logical_expr_node = self._children[2]
        if isinstance(logical_expr_node, LogicalExpr):
            return f"Not({logical_expr_node.to_z3(**var_map)})"
        else:
            var_node = self._children[2]
            assert isinstance(var_node, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(var_node)}"
            return f"Not({var_node.to_z3(**var_map)})"
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 4, "Compiler Bug: Invalid logical expr"
        logical_expr_node = self._children[2]
        if isinstance(logical_expr_node, LogicalExpr):
            return f"Not({logical_expr_node.bind(**var_map)})"
        else:
            var_node = self._children[2]
            assert isinstance(var_node, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(var_node)}"
            return f"Not({var_node.bind(**var_map)})"

class LogicalExprIsMember(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        assert len(self._children) == 6, "Compiler Bug: Invalid logical expr"
        node = self._children[2]
        if isinstance(node, ArithExpr):
            return f"IsMember({node.to_z3(**var_map)}, NatSet)"
        else:
            assert isinstance(node, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(node)}"
            return f"IsMember({node.to_z3(**var_map)}, NatSet)"
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 6, "Compiler Bug: Invalid logical expr"
        node = self._children[2]
        if isinstance(node, ArithExpr):
            return f"IsMember({node.bind(**var_map)}, NatSet)"
        else:
            assert isinstance(node, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(node)}"
            return f"IsMember({node.bind(**var_map)}, NatSet)"

class LogicalExprQuantifier(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        assert len(self._children) == 6, "Compiler Bug: Invalid logical expr"
        quant_node = self._children[0]
        assert isinstance(quant_node, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(quant_node)}"
        assert quant_node.value in ["ForAll", "Exists"], f"Compiler Bug: Logical expr should be ForAll or Exists, but got {quant_node.value}"
        var_node = self._children[2]
        assert isinstance(var_node, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(var_node)}"
        var = var_node.value
        logical_expr_node = self._children[4]
        assert isinstance(logical_expr_node, LogicalExpr), f"Compiler Bug: Logical expr should have a LogicalExpr, but got {type(logical_expr_node)}"
        child_type = quant_node.value
        nat_sat_bool = "=>" if child_type == "ForAll" else "and"
        # Make sure that the var is bounded
        if var_node.value in var_map:
            raise Exception(f"Runtime Error: Variable named \"{var_node.value}\" is not a free variable, as it used in {quant_node.value} quantifier, and cannot be bounded via the variable map")
        # Check if the parent is a Z3Program
        nat_sat_bool_expr = f"({nat_sat_bool} (>= {var} 0) ({logical_expr_node.to_z3(**var_map)}))" 
        if self.parent is not None and self.parent.parent is not None:
            grand_parent: Z3Program = self.parent.parent
            assert isinstance(grand_parent, Z3Program), f"Compiler Bug: Logical expr parent should be a Z3Program, but got {type(self.parent)}"
            assert len(grand_parent.children) == 7, f"Compiler Bug: Z3 program should have 7 children, but got {len(grand_parent.children)}"
            # Make sure that the var is bounded is declared
            if var not in grand_parent.declarations[1]:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not declared to be bounded, and hence cannot used with {child_type} quantifier")
            if var not in grand_parent.declarations[0]:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not declared to be a variable, and hence cannot used in the program")
            return f"({child_type} ({var} Int) {nat_sat_bool_expr})"
        return f"({child_type} ({var} Int) {nat_sat_bool_expr})"
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 6, "Compiler Bug: Invalid logical expr"
        quant_node = self._children[0]
        assert isinstance(quant_node, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(quant_node)}"
        assert quant_node.value in ["ForAll", "Exists"], f"Compiler Bug: Logical expr should be ForAll or Exists, but got {quant_node.value}"
        var_node = self._children[2]
        assert isinstance(var_node, LeafNode), f"Compiler Bug: Logical expr should have a LeafNode, but got {type(var_node)}"
        var = var_node.value
        logical_expr_node = self._children[4]
        assert isinstance(logical_expr_node, LogicalExpr), f"Compiler Bug: Logical expr should have a LogicalExpr, but got {type(logical_expr_node)}"
        child_type = quant_node.value
        nat_sat_bool = "=>" if child_type == "ForAll" else "and"
        # Make sure that the var is bounded
        if var_node.value in var_map:
            raise Exception(f"Runtime Error: Variable named \"{var_node.value}\" is not a free variable, as it used in {quant_node.value} quantifier, and cannot be bounded via the variable map")
        # Check if the parent is a Z3Program
        nat_sat_bool_expr = f"({nat_sat_bool} (>= {var} 0) ({logical_expr_node.bind(**var_map)}))"
        if self.parent is not None and self.parent.parent is not None:
            grand_parent: Z3Program = self.parent.parent
            assert isinstance(grand_parent, Z3Program), f"Compiler Bug: Logical expr parent should be a Z3Program, but got {type(self.parent)}"
            assert len(grand_parent.children) == 7, f"Compiler Bug: Z3 program should have 7 children, but got {len(grand_parent.children)}"
            # Make sure that the var is bounded is declared
            if var not in grand_parent.declarations[1]:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not declared to be bounded, and hence cannot used with {child_type} quantifier")
            if var not in grand_parent.declarations[0]:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not declared to be a variable, and hence cannot used in the program")
            return f"({child_type} ({var} Int) {nat_sat_bool_expr})"
        return f"({child_type} ({var} Int) {nat_sat_bool_expr})"

class ArithExprCompund(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        assert len(self._children) == 3, "Compiler Bug: Invalid arith expr"
        open_paren = self._children[0]
        assert isinstance(open_paren, LeafNode), f"Compiler Bug: Arith expr should have a LeafNode, but got {type(open_paren)}"
        assert open_paren.value == "(", f"Compiler Bug: Arith expr should have a (, but got {open_paren.value}"
        close_paren = self._children[2]
        assert isinstance(close_paren, LeafNode), f"Compiler Bug: Arith expr should have a LeafNode, but got {type(close_paren)}"
        assert close_paren.value == ")", f"Compiler Bug: Arith expr should have a ), but got {close_paren.value}"
        arith_expr_node = self._children[1]
        assert isinstance(arith_expr_node, ArithExpr), f"Compiler Bug: Arith expr should have a ArithExpr, but got {type(arith_expr_node)}"
        return f"({arith_expr_node.to_z3(**var_map)})"

    def bind(self, **var_map) -> str:
        assert len(self._children) == 3, "Compiler Bug: Invalid arith expr"
        open_paren = self._children[0]
        assert isinstance(open_paren, LeafNode), f"Compiler Bug: Arith expr should have a LeafNode, but got {type(open_paren)}"
        assert open_paren.value == "(", f"Compiler Bug: Arith expr should have a (, but got {open_paren.value}"
        close_paren = self._children[2]
        assert isinstance(close_paren, LeafNode), f"Compiler Bug: Arith expr should have a LeafNode, but got {type(close_paren)}"
        assert close_paren.value == ")", f"Compiler Bug: Arith expr should have a ), but got {close_paren.value}"
        arith_expr_node = self._children[1]
        assert isinstance(arith_expr_node, ArithExpr), f"Compiler Bug: Arith expr should have a ArithExpr, but got {type(arith_expr_node)}"
        return f"({arith_expr_node.bind(**var_map)})"

class Expr(SingleNode):
    pass

class ArithExprSimple(SingleNode):
    pass

class LogicalExprTrueFalse(SingleNode):
    pass

class ReturnQuantifierLogicalExpr(SingleNode):
    pass

class VarSequence(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        return self.bind(**var_map)

    def bind(self, **var_map) -> str:
        assert len(self._children) == 3 or len(self._children) == 1, "Compiler Bug: Invalid var sequence"
        variables = []
        flatten_parse_node(self, variables)
        assert len(variables) > 0, "Compiler Bug: Invalid var sequence"
        assert all(isinstance(var, LeafNode) for var in variables), "Compiler Bug: Invalid var sequence"
        for key in var_map:
            if key not in variables:
                raise Exception(f"Runtime Error: Variable named \"{key}\" not found in var sequence")
        return ""

class VarDeclaration(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        return self.bind(**var_map)
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 3, "Compiler Bug: Invalid var declaration"
        # Return the expr
        assert isinstance(self._children[0], LeafNode), f"Compiler Bug: Var declaration should have a LeafNode, but got {type(self._children[0])}"
        assert isinstance(self._children[2], LeafNode), f"Compiler Bug: Var declaration should have a LeafNode, but got {type(self._children[2])}"
        var_seq_node = self._children[1]
        assert isinstance(var_seq_node, VarSequence), f"Compiler Bug: Var declaration should have a VarSequence, but got {type(var_seq_node)}"
        return var_seq_node.bind(**var_map)

    def get_declarations(self):
        """
        Get the declarations from the var declaration node.
        Returns a list of variable declarations
        """
        assert len(self._children) == 3, "Compiler Bug: Invalid var declaration"
        var_seq_node = self._children[1]
        assert isinstance(var_seq_node, VarSequence), f"Compiler Bug: Var declaration should have a VarSequence, but got {type(var_seq_node)}"
        variables = []
        flatten_parse_node(var_seq_node, variables)
        assert len(variables) > 0, "Compiler Bug: Invalid var declaration"
        assert all(isinstance(var, LeafNode) for var in variables), "Compiler Bug: Invalid var declaration"
        return variables

class BoundedVarDeclaration(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        return self.bind(**var_map)
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 4, "Compiler Bug: Invalid bounded var declaration"
        assert isinstance(self._children[0], LeafNode), f"Compiler Bug: Bounded var declaration should have a LeafNode, but got {type(self._children[0])}"
        assert isinstance(self._children[1], LeafNode), f"Compiler Bug: Bounded var declaration should have a LeafNode, but got {type(self._children[1])}"
        assert isinstance(self._children[3], LeafNode), f"Compiler Bug: Bounded var declaration should have a LeafNode, but got {type(self._children[2])}"
        var_seq_node = self._children[2]
        assert isinstance(var_seq_node, VarSequence), f"Compiler Bug: Bounded var declaration should have a VarSequence, but got {type(var_seq_node)}"
        bounded_vars = []
        flatten_parse_node(var_seq_node, bounded_vars)
        assert len(bounded_vars) > 0, "Compiler Bug: Invalid bounded var declaration"
        assert all(isinstance(var, LeafNode) for var in bounded_vars), "Compiler Bug: Invalid bounded var declaration"
        for key in var_map:
            if key in bounded_vars:
                raise Exception(f"Runtime Error: Variable named \"{key}\" is a bounded variable, and cannot be used in the expression")
        return ""
    
    def get_declarations(self):
        """
        Get the declarations from the bounded var declaration node.
        Returns a list of bounded variable declarations
        """
        assert len(self._children) == 4, "Compiler Bug: Invalid bounded var declaration"
        var_seq_node = self._children[2]
        assert isinstance(var_seq_node, VarSequence), f"Compiler Bug: Bounded var declaration should have a VarSequence, but got {type(var_seq_node)}"
        bounded_vars = []
        flatten_parse_node(var_seq_node, bounded_vars)
        assert len(bounded_vars) > 0, "Compiler Bug: Invalid bounded var declaration"
        assert all(isinstance(var, LeafNode) for var in bounded_vars), "Compiler Bug: Invalid bounded var declaration"
        return bounded_vars

class Declarations(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        return self.bind(**var_map)
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 1 or len(self._children) == 2, "Compiler Bug: Invalid declarations"
        var_decl_node = self._children[0]
        assert isinstance(var_decl_node, VarDeclaration), f"Compiler Bug: Declarations should have a VarDeclaration, but got {type(var_decl_node)}"
        if len(self._children) == 2:
            bounded_var_decl_node = self._children[1]
            assert isinstance(bounded_var_decl_node, BoundedVarDeclaration), f"Compiler Bug: Declarations should have a BoundedVarDeclaration, but got {type(bounded_var_decl_node)}"
        else:
            bounded_var_decl_node = None
        var_decl = var_decl_node.bind(**var_map)
        if bounded_var_decl_node is not None:
            bounded_var_decl = bounded_var_decl_node.bind(**var_map)
        else:
            bounded_var_decl = ""
        return ""
    
    def get_declarations(self) -> typing.Tuple[typing.List[LeafNode], typing.List[LeafNode], typing.List[LeafNode], typing.List[LeafNode]]:
        """
        Get the declarations from the declarations node.
        Returns a tuple of two lists:
        - The first list contains the variable declarations
        - The second list contains the bounded variable declarations
        """
        assert len(self._children) == 1 or len(self._children) == 2, "Compiler Bug: Invalid declarations"
        var_decl_node = self._children[0]
        assert isinstance(var_decl_node, VarDeclaration), f"Compiler Bug: Declarations should have a VarDeclaration, but got {type(var_decl_node)}"
        if len(self._children) == 2:
            bounded_var_decl_node = self._children[1]
            assert isinstance(bounded_var_decl_node, BoundedVarDeclaration), f"Compiler Bug: Declarations should have a BoundedVarDeclaration, but got {type(bounded_var_decl_node)}"
        else:
            bounded_var_decl_node = None
        var_decl = var_decl_node.get_declarations()
        if bounded_var_decl_node is not None:
            bounded_var_decl = bounded_var_decl_node.get_declarations()
        else:
            bounded_var_decl = []
        pred_decl = []
        func_decl = []
        return var_decl, bounded_var_decl, pred_decl, func_decl
    
    def get_sub_programs_in_order(self) -> typing.List['Z3Program']:
        pass

class Z3Program(Z3ComposableDslParseNode):
    def __init__(self):
        super().__init__()
        self.declarations = {
            "vars": [],
            "bounded_vars": [],
            "predicates": [],
            "functions": []
        }

    def to_z3(self, **var_map) -> str:
        assert len(self._children) == 7, "Compiler Bug: Invalid Z3 program"
        # Return the expr
        assert isinstance(self._children[0], Declarations), f"Compiler Bug: Z3 program should have a Declarations, but got {type(self._children[0])}"
        var_decl = self._children[0].to_z3(**var_map)
        declarations = self._children[0].get_declarations()
        self.declarations = [[], []]
        self.declarations[0] = [decl.value for decl in declarations[0] if isinstance(decl, LeafNode) and decl.value != ',']
        self.declarations[1] = [decl.value for decl in declarations[1] if isinstance(decl, LeafNode) and decl.value != ',']
        assert isinstance(self._children[5], ReturnQuantifierLogicalExpr), f"Compiler Bug: Z3 program should have a ReturnQuantifierLogicalExpr, but got {type(self._children[5])}"
        return self._children[5].to_z3(**var_map)
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 7, "Compiler Bug: Invalid Z3 program"
        # Return the expr
        assert isinstance(self._children[0], Declarations), f"Compiler Bug: Z3 program should have a Declarations, but got {type(self._children[0])}"
        var_decl = self._children[0].bind(**var_map)
        declarations = self._children[0].get_declarations()
        self.declarations = [[], []]
        self.declarations[0] = [decl.value for decl in declarations[0] if isinstance(decl, LeafNode) and decl.value != ',']
        self.declarations[1] = [decl.value for decl in declarations[1] if isinstance(decl, LeafNode) and decl.value != ',']
        assert isinstance(self._children[2], Expr), f"Compiler Bug: Z3 program should have an Expr, but got {type(self._children[2])}"
        return self._children[2].bind(**var_map)


class SpecialQuantifierLogicalExpr(Z3ComposableDslParseNode):
    def to_z3(self, **var_map) -> str:
        assert len(self._children) == 6 or len(self._children) == 1, "Compiler Bug: Invalid special quantifier logical expr"
        if len(self._children) == 1:
            this_node = self._children[0]
            assert isinstance(this_node, LeafNode), f"Compiler Bug: Special quantifier logical expr should have a LeafNode, but got {type(this_node)}"
            assert this_node.value == "This", f"Compiler Bug: Special quantifier logical expr should be this, but got {this_node.value}"
            var_node = None
            var = None
        else:
            var_node = self._children[2]
            assert isinstance(var_node, LeafNode), f"Compiler Bug: Special quantifier logical expr should have a LeafNode, but got {type(var_node)}"
            var = self._children[2].to_z3(**var_map)
        assert self.parent is not None and self.parent.parent is not None, "Compiler Bug: Special quantifier logical expr parent should not be None"
        grand_parent: Z3Program = self.parent.parent
        assert isinstance(grand_parent, Z3Program), f"Compiler Bug: Special quantifier logical expr parent should be a Z3Program, but got {type(self.parent)}"
        assert len(grand_parent.children) == 7, f"Compiler Bug: Z3 program should have 7 children, but got {len(grand_parent.children)}"
        expr = grand_parent.children[2]
        assert isinstance(expr, Expr), f"Compiler Bug: Special quantifier logical expr parent should be an Expr, but got {type(expr)}"
        if var is not None:
            quant_node = self._children[0]
            assert isinstance(quant_node, LeafNode), f"Compiler Bug: Special quantifier logical expr should be a LeafNode, but got {type(self._children[0])}"
            child_type = quant_node.value
            assert child_type in ["ForAll", "Exists"], f"Compiler Bug: Special quantifier logical expr should be ForAll or Exists, but got {child_type}"
            nat_sat_bool = "=>" if child_type == "ForAll" else "and"
            # Make sure that the var is bounded
            if var_node.value in var_map:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not a free variable, as it used in {child_type} quantifier, and cannot be bounded via the variable map")
            # Make sure that the var is bounded is declared
            if var not in grand_parent.declarations[1]:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not declared to be bounded, and hence cannot used with {child_type} quantifier")
            if var not in grand_parent.declarations[0]:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not declared to be a variable, and hence cannot used in the program")
            child_type = "forall" if child_type == "ForAll" else "exists"
            nat_sat_bool_expr = f"({nat_sat_bool} (>= {var} 0) ({expr.to_z3(**var_map)}))"            
            return f"({child_type} ({var} Int) {nat_sat_bool_expr})"
            # return f"{child_type}([{var}], {nat_sat_bool}({var} >= 0, {expr.to_z3(**var_map)}))"
        else:
            return expr.to_z3(**var_map)
    
    def bind(self, **var_map) -> str:
        assert len(self._children) == 6 or len(self._children) == 1, "Compiler Bug: Invalid special quantifier logical expr"
        if len(self._children) == 1:
            this_node = self._children[0]
            assert isinstance(this_node, LeafNode), f"Compiler Bug: Special quantifier logical expr should have a LeafNode, but got {type(this_node)}"
            assert this_node.value == "This", f"Compiler Bug: Special quantifier logical expr should be this, but got {this_node.value}"
            var_node = None
            var = None
        else:
            var_node = self._children[2]
            assert isinstance(var_node, LeafNode), f"Compiler Bug: Special quantifier logical expr should have a LeafNode, but got {type(var_node)}"
            var = self._children[2].to_z3(**var_map)
        assert self.parent is not None and self.parent.parent is not None, "Compiler Bug: Special quantifier logical expr parent should not be None"
        var = self._children[2].bind(**var_map)
        grand_parent: Z3Program = self.parent.parent
        assert isinstance(grand_parent, Z3Program), f"Compiler Bug: Special quantifier logical expr parent should be a Z3Program, but got {type(self.parent)}"
        assert len(grand_parent.children) == 7, f"Compiler Bug: Z3 program should have 7 children, but got {len(grand_parent.children)}"
        expr = grand_parent.children[2]
        assert isinstance(expr, Expr), f"Compiler Bug: Special quantifier logical expr parent should be an Expr, but got {type(expr)}"
        if var is not None:
            quant_node = self._children[0]
            assert isinstance(quant_node, LeafNode), f"Compiler Bug: Special quantifier logical expr should be a LeafNode, but got {type(self._children[0])}"
            child_type = quant_node.value
            assert child_type in ["ForAll", "Exists"], f"Compiler Bug: Special quantifier logical expr should be ForAll or Exists, but got {child_type}"
            nat_sat_bool = "=>" if child_type == "ForAll" else "and"
            if var_node.value in var_map:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not a free variable, as it used in {child_type} quantifier, and cannot be bounded via the variable map")
            # Make sure that the var is bounded is declared
            if var not in grand_parent.declarations[1]:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not declared to be bounded, and hence cannot used with {child_type} quantifier")
            if var not in grand_parent.declarations[0]:
                raise Exception(f"Runtime Error: Variable named \"{var}\" is not declared to be a variable, and hence cannot used in the program")
            child_type = "forall" if child_type == "ForAll" else "exists"
            nat_sat_bool_expr = f"({nat_sat_bool} (>= {var} 0) ({expr.to_z3(**var_map)}))"            
            return f"({child_type} ({var} Int) {nat_sat_bool_expr})"
            # return f"{child_type}([{var}], {nat_sat_bool}({var} >= 0, {expr.bind(**var_map)}))"
        else:
            return expr.bind(**var_map)

def parse(nodes, cls, keywords, raise_exception_on_keyword = False) -> Z3ComposableDslParseNode:
    """
    Parse the nodes and return the result.
    """
    if isinstance(nodes, list):
        result = []
        for node in nodes:
            if isinstance(node, (str, int)):
                if node in keywords:
                    result.append(LeafNode(node, is_bounded=True))
                else:
                    result.append(LeafNode(node))
            elif isinstance(node, Z3ComposableDslParseNode):
                result.append(node)
            else:
                raise Exception(f"Compiler Bug: Invalid node type {type(node)}")
        cls_obj: Z3ComposableDslParseNode = cls()
        assert isinstance(cls_obj, Z3ComposableDslParseNode), f"Compiler Bug: Invalid node type {type(cls_obj)}"
        for node in result:
            assert isinstance(node, Z3ComposableDslParseNode), f"Compiler Bug: Invalid node type {type(node)}"
            cls_obj.add_child(node)
        return cls_obj
    elif isinstance(nodes, str):
        if nodes in keywords:
            if raise_exception_on_keyword:
                raise Exception(f"Runtime Error: Keyword \"{nodes}\" is not allowed in this context")
            return LeafNode(nodes, is_bounded=True)
        else:
            return LeafNode(nodes)
    elif isinstance(nodes, int):
        return LeafNode(nodes)
    else:
        assert isinstance(nodes, Z3ComposableDslParseNode), f"Compiler Bug: Invalid node type {type(nodes)}"
        return nodes

class Z3ComposableDsl(Grammar):
    Z3Result = namedtuple(
        "Z3Result",
        [
            "proved",
            "counter_example",
            "timed_out",
            "constraints",
            "expr",
        ],
    )

    grammar_path = os.path.join(os.path.dirname(__file__), "z3_dsl.grammar")
    keywords = [
        "Exec",
        "Return",
        ";",
        "'" "And",
        "Or",
        "Implies",
        "ForAll",
        "Exists",
        "NatSet",
        "NatVar",
        "Nat",
        "IsMember",
        "Not",
        "Param",
        "z3_dsl_nat_var_",
        "z3_pythonic_dsl_solver",
        "z3_pythonic_dsl_nat_var_counter",
        "z3_pythonic_dsl_nat_var_prefix",
        "z3_pythonic_dsl_variable_map",
        "z3_pythonic_dsl_nat_set",
        "z3_pythonic_dsl_result",
        "local_",
        "promoted_",
        "Call",
        "call",
        "True",
        "False",
        "true",
        "false",
        "Int",
        "int",
        "Bool",
        "bool",
        "Bounded",
        "None",
        "This",
        "this",
        "(",
        ")",
        ","
    ]            

    def __init__(self):
        with open(Z3ComposableDsl.grammar_path, "r") as f:
            grammar = f.read()
        super(Z3ComposableDsl, self).__init__(
            grammar, Z3ComposableDsl.keywords
        )


    def get_action(self, inp=None):
        actions = {
            "Prog": lambda _, nodes: parse(nodes, Z3Program, Z3ComposableDsl.keywords),
            "Declarations": lambda _, nodes: parse(nodes, Declarations, Z3ComposableDsl.keywords),
            "Expr": lambda _, nodes: parse(nodes, Expr, Z3ComposableDsl.keywords),
            "ReturnQuantifierLogicalExpr": lambda _, nodes: parse(nodes, ReturnQuantifierLogicalExpr, Z3ComposableDsl.keywords),
            "SpecialQuantifierLogicalExpr": lambda _, nodes: parse(nodes, SpecialQuantifierLogicalExpr, Z3ComposableDsl.keywords),
            "ArithExpr": lambda _, nodes: parse(nodes, ArithExpr, Z3ComposableDsl.keywords),
            "ArithExprSimple": lambda _, nodes: parse(nodes, ArithExprSimple, Z3ComposableDsl.keywords),
            "ArithExprOp": lambda _, nodes: parse(nodes, lambda: ArithExprOp(nodes[1]), Z3ComposableDsl.keywords),
            "ArithExprCompound": lambda _, nodes: parse(nodes, ArithExprCompund, Z3ComposableDsl.keywords),
            "LogicalExpr": lambda _, nodes: parse(nodes, LogicalExpr, Z3ComposableDsl.keywords),
            "LogicalExprOp": lambda _, nodes: parse(nodes, lambda: LogicalExprOp(nodes[1]), Z3ComposableDsl.keywords),
            "LogicalExprQuantifier": lambda _, nodes: parse(nodes, LogicalExprQuantifier, Z3ComposableDsl.keywords),
            "LogicalExprBoolean": lambda _, nodes: parse(nodes, LogicalExprBoolean, Z3ComposableDsl.keywords),
            "LogicalExprNot": lambda _, nodes: parse(nodes, LogicalExprNot, Z3ComposableDsl.keywords),
            "LogicalExprIsMember": lambda _, nodes: parse(nodes, LogicalExprIsMember, Z3ComposableDsl.keywords),
            "LogicalExprTrueFalse": lambda _, nodes: parse(nodes, LogicalExprTrueFalse, Z3ComposableDsl.keywords),
            "VarDeclaration": lambda _, nodes: parse(nodes, VarDeclaration, Z3ComposableDsl.keywords),
            "BoundedVarDeclaration": lambda _, nodes: parse(nodes, BoundedVarDeclaration, Z3ComposableDsl.keywords),
            "VarSeq": lambda _, nodes: parse(nodes, VarSequence, Z3ComposableDsl.keywords),
            "LogicalSeq": lambda _, nodes: parse(nodes, LogicalExprSequence, Z3ComposableDsl.keywords),
            "var": lambda _, nodes: parse(nodes, None, Z3ComposableDsl.keywords, raise_exception_on_keyword=True),
            "num": lambda _, nodes: parse(nodes, None, Z3ComposableDsl.keywords, raise_exception_on_keyword=True)
        }
        return actions

    def interpret_result(self, result: Z3Program) -> Z3Result:
        pythonic_dsl = Z3PythonicTranslation()
        final_expr = result.to_z3()
        found, counter_example = pythonic_dsl.prove("", final_expr)
        return Z3ComposableDsl.Z3Result(
            proved=found,
            counter_example=counter_example,
            timed_out=False,
            constraints=[],
            expr=final_expr
        )
    
    def parse(self, code: str) -> Z3ComposableDslParseNode:
        actions = self.get_action()
        parser = self._get_parser(actions)
        result = parser.parse(code)
        return result

    def run(self, code: str) -> Z3Result:
        result = self.parse(code)
        return self.interpret_result(result)


if __name__ == "__main__":
    program = """
params 1;
bounded params 1;
ReturnExpr None;
ReturnPred Exists([b_0], 2 + b_0 == x_0);
"""
    grammar = Z3ComposableDsl()
    result = grammar.compile(program)
    print(result)
    program = """
params 1;
bounded params 1;
f_1 := Func(
    params 1;
    bounded params 1;
    ReturnExpr None;
    ReturnPred Exists([b_0], 2 + b_0 == x_0);
);
l_1 := f_1();
ReturnExpr None;
ReturnPred Not(l_1);
"""
    result = grammar.compile(program)
    print(result)
    program = """
params 2;
bounded params 2;
f_1 := Func(
    params 1;
    bounded params 0;
    ReturnExpr 2*x_0;
    ReturnPred True;
);
f_2 := Func(
    params 0;
    bounded params 0;
    ReturnExpr 4;
    ReturnPred True;
);
l_0 := f_2();
l_1 := f_1(x_0=l_0);
ReturnExpr None;
ReturnPred Exists([b_0, b_1], b_0 + b_1 == l_1);
"""
    result = grammar.compile(program)
    print(result)
    # parsed_program = grammar.parse(program)
    # print(parsed_program)
    # # Run the program
    # result = grammar.run(program)
    # print(result)
#     program1 = """
# params {f.params()}
# p_1 := Pred({f.dsl()})
# f_1 := Func({f.dsl()})
# ReturnExpr Not(f_1())
# Return Not(p_1(x_1=x_1, x_2=x_3, x_3=x_3))
# """
#     program3 = """
# params 0
# ReturnExpr 2
# Return 2
# """
#     program4 = """
# params {f.params() - 1}
# v_1 := Func({constant.dsl()})
# f_1 := Func({some_computable_concept.dsl()})
# ReturnExpr f_1(x_{idx}=v_1(),  .......)
# Return f_1(..) == v_1
# """
# # f (a,b,c,d,e,f,g,h,i)
# # match_idxs = [2,3,4]
# # ->
# # g (a,b,_,f,g,h,i)
#     program4 = """
# params {f.params() - len(idxs) + 1}
# f_1 := Func({some_computable_concept.dsl()})
# ReturnExpr f_1(x_{idx_1}=x_{last_idx}, x_{idx_2}=x_{last_idx})
# Return f_1(..) == v_1
# """
#     program4 = """
# params {f.params() - len(idxs) + 1}
# f_1 := Func({some_computable_concept.dsl()})
# ReturnExpr f_1(x_{idx_1}=x_{last_idx}, x_{idx_2}=x_{last_idx})
# Return f_1(..) == v_1
# """

# # Given P(x₁,…,xₙ), Q(y₁,…,yₘ), and indices i₁,…,iₘ:

# #     R(unquantified args) := ∀ xᵢ₁, …, xᵢₘ, P(x₁,…,xₙ) ⇒ Q(xᵢ₁,…,xᵢₘ)

#     program5 = """
# params {p_1.params() - len(idxs)};
# bounded params {len(idx)};
# p_1 := Pred({some_pred_concept.dsl()})
# p_2 := Pred({some_pred_concept.dsl()})
# ReturnExpr None
# Return ForAll(b_1, ForAll(b_2, ...
#   Implies(p_1(<right-seq-1>), p_2(<right-seq-2>))
# ))
# """
# f1: takes n args, outputs 1 thing
# f2: takes m args
# output_to_input_map : dict , assume len(dict.keys)
# [1: 0, m: 0]
# computing f2 \circ f1
#     program6 = """
# params {f_1.params() + f_2.params() - len(idxs)};
# f_1 := Func({some_pred_concept.dsl()})
# f_2 := Func({some_pred_concept.dsl()})
# ReturnExpr f_2(x_{n+1} = f_1(), x_)
# Return ForAll(b_1, ForAll(b_2, ...
#   Implies(p_1(<right-seq-1>), p_2(<right-seq-2>))
# ))
# """
#     # Note: If the subprogram has less # of args, only match default as long as you can
#     # x_i matches the i-th parameter
#     # Unless specified otherwise

# # isproperdivisor[d,n]

# # n -> |{d| d is a proper divisor of n}|
# program7 = """
# params {f_1.params() + f_2.params() - len(idxs)};
# bounded params 1
# p_1 := Pred({some_pred_concept.dsl()})
# s_1 := Set(Exists(b_1, p_1(x_{idx}=b_1)))
# """
# # Exists(b_2, b_2 != b_1 and p_1(x_{idx}=b_1))