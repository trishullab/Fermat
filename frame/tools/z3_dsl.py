import typing
import copy
import os
from parglare.parser import LRStackNode
from frame.tools.grammar import Grammar
from frame.tools.z3_runtime import Z3DslRuntime
from collections import namedtuple
from abc import ABC, abstractmethod

Z3DslRunResult = namedtuple(
    "Z3DslRunResult",
    [
        "proved",
        "counter_example",
        "timed_out",
        "smt2" 
    ],
)

def get_error_code_str(context: LRStackNode):
    error_context = context.input_str[max(0, context.start_position-10):context.end_position+10]
    error_code_str = context.input_str[context.start_position:context.end_position]
    return f"\"{error_context}\" at \"{error_code_str}\""

class Z3ComposableDslParseNode(ABC):
    def __init__(self):
        self._children : typing.List[typing.Optional['Z3ComposableDslParseNode']] = []
        self.parent = None
        self._program_code = None

    @property
    def children(self) -> typing.List[typing.Optional['Z3ComposableDslParseNode']]:
        return copy.copy(self._children)

    def add_child(self, child: 'Z3ComposableDslParseNode'):
        assert isinstance(child, Z3ComposableDslParseNode) or child is None
        self._children.append(child)
        if child is not None:
            child.parent = self

    def dsl(self) -> str:
        return self._program_code
    
    def smt2(self) -> str:
        return self.dsl()

    def __str__(self):
        return self.dsl()
    
    def __repr__(self):
        return self.__str__()

    @property
    def params(self) -> int:
        return 0

    def run() -> Z3DslRunResult:
        raise NotImplementedError("This method should be implemented in the subclass")

    @abstractmethod
    def parse(context, nodes):
        pass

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
    def parse(context: LRStackNode, nodes) -> 'SingleNode':
        if isinstance(nodes, list):
            assert len(nodes) == 1, "Compiler Bug: Invalid single node"
            assert isinstance(nodes[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid single node"
            single_node = SingleNode()
            single_node._program_code = context.input_str[context.start_position:context.end_position]
            single_node.add_child(nodes[0])
            return single_node
        elif isinstance(nodes, Z3ComposableDslParseNode):
            single_node = SingleNode()
            single_node._program_code = context.input_str[context.start_position:context.end_position]
            single_node.add_child(nodes)
            return single_node
        else:
            raise Exception("Compiler Bug: Invalid single node")

    @property
    def params(self) -> int:
        return self._children[0].params

class LeafNode(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'LeafNode':
        if isinstance(nodes, (str, int)):
            if isinstance(nodes, str):
                if nodes.startswith("b") or nodes.startswith("l"):
                    is_bounded = True
                elif nodes.startswith("x"):
                    is_bounded = False
                else:
                    raise Exception(f"User Error: Unexpected variable name at {get_error_code_str(context)}")
                leaf_node = LeafNode(nodes, is_bounded)
                leaf_node._program_code = context.input_str[context.start_position:context.end_position]
                return leaf_node
        else:
            raise Exception("Compiler Bug: Invalid leaf node")

    def __init__(self, value: typing.Union[str, int], is_bounded: bool = False):
        super().__init__()
        assert len(self._children) == 0, "Leaf node should not have any children"
        assert isinstance(value, (str, int)), "Value should be a string or an integer"
        assert value is not None, "Value should not be None"
        self.value = value
        self.is_bounded = is_bounded
        if isinstance(value, int):
            self.is_bounded = True
    
    @property
    def params(self) -> int:
        return 0

    def add_child(self, child):
        raise Exception("Compiler Bug: Leaf node should not have any children")

class UnboundedParams(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'UnboundedParams':
        assert isinstance(nodes, list), "Compiler Bug: Invalid unbounded params"
        assert len(nodes) == 2, "Compiler Bug: Invalid unbounded params"
        number_of_params = nodes[1]
        assert isinstance(number_of_params, LeafNode), "Compiler Bug: Invalid unbounded params"
        assert number_of_params.is_bounded, "Compiler Bug: Invalid unbounded params"
        assert isinstance(number_of_params.value, int), "Compiler Bug: Invalid number of params"
        unbounded_params = UnboundedParams(number_of_params.value)
        unbounded_params._program_code = context.input_str[context.start_position:context.end_position]
        return unbounded_params
    
    def __init__(self, number_of_params: int):
        super().__init__()
        assert len(self._children) == 0, "Unbounded params should not have any children"
        assert isinstance(number_of_params, int), "Compiler Bug: Number of params should be an integer"
        assert number_of_params >= 0, "Compiler Bug: Number of params should be greater than or equal to 0"
        self._number_of_params = number_of_params
    
    @property
    def params(self) -> int:
        return self._number_of_params
    
    def add_child(self, child):
        raise Exception("Compiler Bug: Unbounded params should not have any children")

class BoundedParams(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'BoundedParams':
        assert isinstance(nodes, list), "Compiler Bug: Invalid bounded params"
        assert len(nodes) == 3, "Compiler Bug: Invalid bounded params"
        number_of_params = nodes[2]
        assert isinstance(number_of_params, LeafNode), "Compiler Bug: Invalid bounded params"
        assert number_of_params.is_bounded, "Compiler Bug: Invalid bounded params"
        assert isinstance(number_of_params.value, int), "Compiler Bug: Invalid number of params"
        bounded_params = BoundedParams(number_of_params.value)
        bounded_params._program_code = context.input_str[context.start_position:context.end_position]
        return bounded_params
    
    def __init__(self, number_of_params: int):
        super().__init__()
        assert len(self._children) == 0, "Bounded params should not have any children"
        assert isinstance(number_of_params, int), "Compiler Bug: Number of params should be an integer"
        assert number_of_params >= 0, "Compiler Bug: Number of params should be greater than or equal to 0"
        self._number_of_params = number_of_params
    
    @property
    def params(self) -> int:
        return self._number_of_params
    
    def add_child(self, child):
        raise Exception("Compiler Bug: Bounded params should not have any children")

class FunctionDeclarations(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'FunctionDeclarations':
        if isinstance(nodes, list):
            if len(nodes) == 0:
                return None
            assert len(nodes) == 2, "Compiler Bug: Invalid function declaration"
            assert isinstance(nodes[0], FunctionDeclaration), "Compiler Bug: Invalid function declaration"
            function_declarations = FunctionDeclarations()
            function_declarations._program_code = context.input_str[context.start_position:context.end_position]
            function_declarations.add_child(nodes[0])
            if isinstance(nodes[1], FunctionDeclarations):
                function_declarations.add_child(nodes[1])
            return function_declarations
        elif isinstance(nodes, FunctionDeclaration):
            function_declarations = FunctionDeclarations()
            function_declarations._program_code = context.input_str[context.start_position:context.end_position]
            function_declarations.add_child(nodes)
            return function_declarations
        else:
            raise Exception("Compiler Bug: Invalid function declaration")

class PredicateDeclarations(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'PredicateDeclarations':
        if isinstance(nodes, list):
            if len(nodes) == 0:
                return None
            assert len(nodes) == 2, "Compiler Bug: Invalid predicate declaration"
            assert isinstance(nodes[0], PredicateDeclaration), "Compiler Bug: Invalid predicate declaration"
            predicate_declarations = PredicateDeclarations()
            predicate_declarations._program_code = context.input_str[context.start_position:context.end_position]
            predicate_declarations.add_child(nodes[0])
            if isinstance(nodes[1], PredicateDeclarations):
                predicate_declarations.add_child(nodes[1])
            return predicate_declarations
        elif isinstance(nodes, PredicateDeclaration):
            predicate_declarations = PredicateDeclarations()
            predicate_declarations._program_code = context.input_str[context.start_position:context.end_position]
            predicate_declarations.add_child(nodes)
            return predicate_declarations
        else:
            raise Exception("Compiler Bug: Invalid predicate declaration")

class Expr(SingleNode):
    pass

class PredExpr(Z3ComposableDslParseNode):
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

class PredicateDeclaration(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'PredicateDeclaration':
        assert isinstance(nodes, list), "Compiler Bug: Invalid predicate declaration"
        assert len(nodes) == 7, "Compiler Bug: Invalid predicate declaration"
        assert isinstance(nodes[2], LeafNode), "Compiler Bug: Invalid predicate declaration"
        assert nodes[2].value == "Pred", "Compiler Bug: Invalid predicate declaration"
        predicate_name = nodes[0]
        assert isinstance(predicate_name, LeafNode), "Compiler Bug: Invalid predicate declaration"
        assert isinstance(nodes[4], Z3Program), "Compiler Bug: Invalid predicate declaration"
        pred_decl = PredicateDeclaration(predicate_name.value, nodes[4])
        pred_decl._program_code = context.input_str[context.start_position:context.end_position]
        return pred_decl
    
    def __init__(self, predicate_name: str, program: 'Z3Program'):
        super().__init__()
        assert len(self._children) == 0, "Predicate declaration should not have any children"
        assert isinstance(predicate_name, str), "Compiler Bug: Predicate name should be a string"
        assert isinstance(program, Z3Program), "Compiler Bug: Predicate declaration should have a Z3Program"
        assert predicate_name is not None, "Compiler Bug: Predicate name should not be None"
        assert predicate_name.startswith("p") and predicate_name[2:].isdigit(), "Compiler Bug: Predicate name should start with p and followed by digits"
        self.predicate_name = predicate_name
        self.sub_program = program

class FunctionDeclaration(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'FunctionDeclaration':
        assert isinstance(nodes, list), "Compiler Bug: Invalid function declaration"
        assert len(nodes) == 7, "Compiler Bug: Invalid function declaration"
        assert isinstance(nodes[2], LeafNode), "Compiler Bug: Invalid function declaration"
        assert nodes[2].value == "Func", "Compiler Bug: Invalid function declaration"
        function_name = nodes[0]
        assert isinstance(function_name, LeafNode), "Compiler Bug: Invalid function declaration"
        assert isinstance(nodes[4], Z3Program), "Compiler Bug: Invalid function declaration"
        func_decl = FunctionDeclaration(function_name.value, nodes[4])
        func_decl._program_code = context.input_str[context.start_position:context.end_position]
        return func_decl
    
    def __init__(self, function_name: str, program: 'Z3Program'):
        super().__init__()
        assert len(self._children) == 0, "Function declaration should not have any children"
        assert isinstance(function_name, str), "Compiler Bug: Function name should be a string"
        assert isinstance(program, Z3Program), "Compiler Bug: Function declaration should have a Z3Program"
        assert function_name is not None, "Compiler Bug: Function name should not be None"
        assert function_name.startswith("f") and function_name[2:].isdigit(), "Compiler Bug: Function name should start with f and followed by digits"
        self.function_name = function_name
        self.sub_program = program

class ArithExprSimple(SingleNode):
    pass

class ArithExpr(SingleNode):
    pass

class ArithExprFunc(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'ArithExprFunc':
        assert isinstance(nodes, list), "Compiler Bug: Invalid arith expr func"
        assert len(nodes) == 3, "Compiler Bug: Invalid arith expr func"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid arith expr func"
        variable_name = nodes[0].value
        assert isinstance(variable_name, str), "Compiler Bug: Invalid arith expr func"
        assert variable_name.startswith("f"), "Compiler Bug: Invalid arith expr func"
        assert variable_name[2:].isdigit(), "Compiler Bug: Invalid arith expr func"
        assert isinstance(nodes[2], ArithBindSeq), "Compiler Bug: Invalid arith expr func"
        arith_expr_func = ArithExprFunc(variable_name, nodes[2])
        arith_expr_func._program_code = context.input_str[context.start_position:context.end_position]
        return arith_expr_func
    
    def __init__(self, variable_name: str, bind_seq: 'ArithBindSeq'):
        super().__init__()
        assert len(self._children) == 0, "ArithExprFunc should not have any children"
        self.variable_name = variable_name
        self.bind_seq = bind_seq

class BinOp(Z3ComposableDslParseNode):
    def __init__(self, op: str):
        super().__init__()
        assert len(self._children) == 0, "BinOp should not have any children"
        assert isinstance(op, str), "Operator should be a string"
        assert op is not None, "Operator should not be None"
        self.op = op

class ArithExprOp(BinOp):
    def parse(context: LRStackNode, nodes) -> 'ArithExprOp':
        assert isinstance(nodes, list), "Compiler Bug: Invalid arith expr op"
        assert len(nodes) == 3, "Compiler Bug: Invalid arith expr op"
        assert isinstance(nodes[0], ArithExpr), "Compiler Bug: Invalid arith expr op"
        assert isinstance(nodes[2], ArithExpr), "Compiler Bug: Invalid arith expr op"
        assert isinstance(nodes[1], LeafNode), "Compiler Bug: Invalid arith expr op"
        ops_available = ["+", "-", "*", "/", "%", "^"]
        assert nodes[1].value in ops_available, f"Compiler Bug: Invalid arith operator {nodes[1].value}"
        arith_expr_op = ArithExprOp(nodes[1].value)
        arith_expr_op._program_code = context.input_str[context.start_position:context.end_position]
        arith_expr_op.add_child(nodes[1])
        arith_expr_op.add_child(nodes[0])
        arith_expr_op.add_child(nodes[2])
        return arith_expr_op
    
    def __init__(self, op: str):
        super().__init__(op)
        assert op in ["+", "-", "*", "/", "%", "^"], f"Compiler Bug: Invalid arith operator {op}"
        self.op = op

class ArithExprCompund(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'ArithExprCompund':
        assert isinstance(nodes, list), "Compiler Bug: Invalid arith expr compound"
        assert len(nodes) == 3, "Compiler Bug: Invalid arith expr compound"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid arith expr compound"
        assert isinstance(nodes[1], ArithExpr), "Compiler Bug: Invalid arith expr compound"
        assert isinstance(nodes[2], LeafNode), "Compiler Bug: Invalid arith expr compound"
        assert nodes[0].value == '(', "Compiler Bug: Invalid arith expr compound"
        assert nodes[2].value == ')', "Compiler Bug: Invalid arith expr compound"
        expr = ArithExprCompund()
        expr._program_code = context.input_str[context.start_position:context.end_position]
        expr.add_child(nodes[1])
        return expr

class LogicalExpr(SingleNode):
    pass

class LogicalExprOp(BinOp):
    def parse(context: LRStackNode, nodes) -> 'LogicalExprOp':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical expr op"
        assert len(nodes) == 3, "Compiler Bug: Invalid logical expr op"
        assert isinstance(nodes[0], LogicalExpr), "Compiler Bug: Invalid logical expr op"
        assert isinstance(nodes[2], LogicalExpr), "Compiler Bug: Invalid logical expr op"
        assert isinstance(nodes[1], LeafNode), "Compiler Bug: Invalid logical expr op"
        ops_available = ["==", ">", "<", ">=", "<=", "==", "!="]
        assert nodes[1].value in ops_available, f"Compiler Bug: Invalid logical operator {nodes[1].value}"
        logical_expr_op = LogicalExprOp(nodes[1].value)
        logical_expr_op._program_code = context.input_str[context.start_position:context.end_position]
        logical_expr_op.add_child(nodes[1])
        logical_expr_op.add_child(nodes[0])
        logical_expr_op.add_child(nodes[2])
        return logical_expr_op

    def __init__(self, op: str):
        super().__init__(op)
        assert op in ["==", ">", "<", ">=", "<=", "==", "!="], f"Compiler Bug: Invalid logical operator {op}"
        self.op = op

class LogicalExprQuantifier(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'LogicalExprQuantifier':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical expr quantifier"
        assert len(nodes) == 8, "Compiler Bug: Invalid logical expr quantifier"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid logical expr quantifier"
        assert nodes[0].value in ["ForAll", "Exists"], f"Compiler Bug: Invalid logical expr quantifier {nodes[0].value}"
        assert isinstance(nodes[6], LogicalExpr), "Compiler Bug: Invalid logical expr quantifier"
        assert isinstance(nodes[3], BoundedVarSeq), "Compiler Bug: Invalid logical expr quantifier"
        logical_expr_quantifier = LogicalExprQuantifier()
        logical_expr_quantifier._program_code = context.input_str[context.start_position:context.end_position]
        logical_expr_quantifier.add_child(nodes[0])
        logical_expr_quantifier.add_child(nodes[3])
        logical_expr_quantifier.add_child(nodes[6])
        return logical_expr_quantifier

class LogicalExprBoolean(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'LogicalExprBoolean':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical expr boolean"
        assert len(nodes) == 4, "Compiler Bug: Invalid logical expr boolean"
        logical_seq_node = nodes[2]
        assert isinstance(logical_seq_node, LogicalExprSequence), "Compiler Bug: Invalid logical expr boolean"
        op_type = nodes[0]
        assert isinstance(op_type, LeafNode), "Compiler Bug: Invalid logical expr boolean"
        assert op_type.value in ["And", "Or", "Implies"], f"Compiler Bug: Invalid logical expr boolean {op_type.value}"
        logical_expr_boolean = LogicalExprBoolean()
        logical_expr_boolean._program_code = context.input_str[context.start_position:context.end_position]
        logical_expr_boolean.add_child(op_type)
        for child in logical_seq_node.children:
            logical_expr_boolean.add_child(child)
        return logical_expr_boolean

class LogicalExprNot(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'LogicalExprNot':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical expr not"
        assert len(nodes) == 3, "Compiler Bug: Invalid logical expr not"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid logical expr not"
        assert nodes[0].value == "Not", "Compiler Bug: Invalid logical expr not"
        logical_expr_not = LogicalExprNot()
        logical_expr_not._program_code = context.input_str[context.start_position:context.end_position]
        logical_expr_not.add_child(nodes[0])
        logical_expr_not.add_child(nodes[2])
        return logical_expr_not

class LogicalExprIsMember(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'LogicalExprIsMember':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical expr is member"
        assert len(nodes) == 3, "Compiler Bug: Invalid logical expr is member"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid logical expr is member"
        assert nodes[0].value == "IsMember", "Compiler Bug: Invalid logical expr is member"
        logical_expr_is_member = LogicalExprIsMember()
        logical_expr_is_member._program_code = context.input_str[context.start_position:context.end_position]
        logical_expr_is_member.add_child(nodes[0])
        logical_expr_is_member.add_child(nodes[2])
        return logical_expr_is_member

class LogicalExprTrueFalse(SingleNode):
    pass

class LogicalExprPred(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'LogicalExprPred':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical expr pred"
        assert len(nodes) == 3, "Compiler Bug: Invalid logical expr pred"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid logical expr pred"
        variable_name = nodes[0].value
        assert isinstance(variable_name, str), "Compiler Bug: Invalid logical expr pred"
        assert variable_name.startswith("p"), "Compiler Bug: Invalid logical expr pred"
        assert variable_name[2:].isdigit(), "Compiler Bug: Invalid logical expr pred"
        assert isinstance(nodes[2], ArithBindSeq), "Compiler Bug: Invalid logical expr pred"
        logical_expr_pred = LogicalExprPred(variable_name, nodes[2])
        logical_expr_pred._program_code = context.input_str[context.start_position:context.end_position]
        return logical_expr_pred
    
    def __init__(self, variable_name: str, bind_seq: 'ArithBindSeq'):
        super().__init__()
        assert len(self._children) == 0, "LogicalExprPred should not have any children"
        self.variable_name = variable_name
        self.bind_seq = bind_seq

class BoundedVarSeq(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'BoundedVarSeq':
        assert isinstance(nodes, list), "Compiler Bug: Invalid bounded var seq"
        assert len(nodes) == 1 or len(nodes) == 3, "Compiler Bug: Invalid bounded var seq"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid bounded var seq"
        assert nodes[0].is_bounded, "Compiler Bug: Invalid bounded var seq"
        assert isinstance(nodes[0].value, str), "Compiler Bug: Invalid bounded var seq"
        assert nodes[0].value.startswith("b") and nodes[0].value[2:].isdigit(), "Compiler Bug: Invalid bounded var seq"
        if len(nodes) == 1:
            bounded_var_seq = BoundedVarSeq()
            bounded_var_seq._program_code = context.input_str[context.start_position:context.end_position]
            bounded_var_seq.add_child(nodes[0])
            return bounded_var_seq
        elif len(nodes) == 3:
            bounded_var_seq = BoundedVarSeq()
            bounded_var_seq._program_code = context.input_str[context.start_position:context.end_position]
            bounded_var_seq.add_child(nodes[0])
            for child in nodes[2].children:
                bounded_var_seq.add_child(child)
            return bounded_var_seq
        else:
            raise Exception("Compiler Bug: Invalid bounded var seq")
    
    def __init__(self):
        super().__init__()
        assert len(self._children) == 0, "BoundedVarSeq should not have any children"

class LogicalSeq(Z3ComposableDslParseNode):
    def gather_expr(self):
        result = super().gather_expr()
        assert all(isinstance(expr, LogicalExpr) for expr in result), "Compiler Bug: Invalid logical sequence"
        return result

class ArithVar(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'ArithVar':
        assert isinstance(nodes, list), "Compiler Bug: Invalid arith var"
        assert len(nodes) == 1, "Compiler Bug: Invalid arith var"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid arith var"
        variable_name = nodes[0].value
        assert isinstance(variable_name, str), "Compiler Bug: Invalid arith var"
        assert variable_name.startswith("x"), "Compiler Bug: Invalid arith var"
        assert variable_name[2:].isdigit(), "Compiler Bug: Invalid arith var"
        arith_var = ArithVar(variable_name)
        arith_var._program_code = context.input_str[context.start_position:context.end_position]
        return arith_var
    
    def __init__(self, variable_name: str):
        super().__init__()
        assert len(self._children) == 0, "ArithVar should not have any children"
        self.variable_name = variable_name

class ArithBind(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'Bind':
        assert isinstance(nodes, list), "Compiler Bug: Invalid bind"
        assert len(nodes) == 3, "Compiler Bug: Invalid bind"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid bind"
        inp_var = nodes[0].value
        if isinstance(nodes[2], ArithExprSimple):
            bind = Bind(inp_var)
            bind._program_code = context.input_str[context.start_position:context.end_position]
            bind.add_child(nodes[2].children[0])
            return bind
        elif isinstance(nodes[2], LogicalExprPred):
            bind = Bind(inp_var)
            bind._program_code = context.input_str[context.start_position:context.end_position]
            bind.add_child(nodes[2])
            return bind
        else:
            raise Exception("Compiler Bug: Invalid bind")
    
    def __init__(self, inp_var: str):
        super().__init__()
        assert len(self._children) == 0, "Bind should not have any children"
        assert isinstance(inp_var, str), "Compiler Bug: Input variable should be a string"
        assert inp_var is not None, "Compiler Bug: Input variable should not be None"
        assert inp_var.startswith("x") and inp_var[2:].isdigit(), "Compiler Bug: Input variable should start with x and followed by digits"
        self.inp_var = inp_var

class ArithBindSeq(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'BindSeq':
        assert isinstance(nodes, list), "Compiler Bug: Invalid bind seq"
        if len(nodes) == 1:
            assert isinstance(nodes[0], Bind), "Compiler Bug: Invalid bind seq"
            bind_seq = BindSeq()
            bind_seq._program_code = context.input_str[context.start_position:context.end_position]
            bind_seq.add_child(nodes[0])
            return bind_seq
        elif len(nodes) == 3:
            assert isinstance(nodes[0], Bind), "Compiler Bug: Invalid bind seq"
            assert isinstance(nodes[2], BindSeq), "Compiler Bug: Invalid bind seq"
            bind_seq = BindSeq()
            bind_seq._program_code = context.input_str[context.start_position:context.end_position]
            bind_seq.add_child(nodes[0])
            for child in nodes[2].children:
                bind_seq.add_child(child)
            return bind_seq
        else:
            raise Exception("Compiler Bug: Invalid bind seq")
    
    def __init__(self):
        super().__init__()
        assert len(self._children) == 0, "BindSeq should not have any children"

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
            "Prog": Z3Program.parse,
            "UnboundedParams": UnboundedParams.parse,
            "BoundedParams": BoundedParams.parse,
            "FunctionDeclarations": FunctionDeclarations.parse,
            "PredicateDeclarations": PredicateDeclarations.parse,
            "Expr": Expr.parse,
            "PredExpr": PredExpr.parse,
            "PredicateDeclaration": PredicateDeclaration.parse,
            "FunctionDeclaration": FunctionDeclaration.parse,
            "ArithExpr": ArithExpr.parse,
            "ArithExprSimple": ArithExprSimple.parse,
            "ArithExprFunc": ArithExprFunc.parse,
            "ArithExprOp": ArithExprOp.parse,
            "ArithExprCompund": ArithExprCompund.parse,
            "LogicalExpr": LogicalExpr.parse,
            "LogicalExprOp": LogicalExprOp.parse,
            "LogicalExprQuantifier": LogicalExprQuantifier.parse,
            "LogicalExprBoolean": LogicalExprBoolean.parse,
            "LogicalExprNot": LogicalExprNot.parse,
            "LogicalExprIsMember": LogicalExprIsMember.parse,
            "LogicalExprTrueFalse": LogicalExprTrueFalse.parse,
            "LogicalExprPred": LogicalExprPred.parse,
            "BoundedVarSeq": BoundedVarSeq.parse,
            "LogicalSeq": LogicalSeq.parse,
            "ArithVar": ArithVar.parse,
            "ArithBind": ArithBind.parse,
            "ArithBindSeq": ArithBindSeq.parse,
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
p_1 := Pred(
    params 1;
    bounded params 1;
    ReturnExpr None;
    ReturnPred Exists([b_0], 2 + b_0 == x_0);
);
ReturnExpr None;
ReturnPred Not(p_1());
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
ReturnExpr None;
ReturnPred Exists([b_0, b_1], b_0 + b_1 == f_1(x_0=f_2()));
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