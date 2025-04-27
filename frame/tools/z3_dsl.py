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
        self._parent_executable : typing.Optional[Z3Program] = None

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
        raise NotImplementedError("This method should be implemented in the subclass")
    
    def return_pred(self) -> str:
        raise NotImplementedError("This method should be implemented in the subclass")
    
    def return_expr(self) -> str:
        raise NotImplementedError("This method should be implemented in the subclass")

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
    
    def run(self) -> Z3DslRunResult:
        assert len(self._children) == 1, "Compiler Bug: Invalid single node"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid single node"
        return self._children[0].run()
    
    def smt2(self):
        assert len(self._children) == 1, "Compiler Bug: Invalid single node"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid single node"
        return self._children[0].smt2()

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

    def smt2(self) -> str:
        assert len(self._children) == 0, "Leaf node should not have any children"
        if isinstance(self.value, str):
            assert len(self.value) > 0, "Leaf node value should not be empty"
            return self.value
        elif isinstance(self.value, int):
            return str(self.value)
        else:
            raise Exception("Compiler Bug: Invalid leaf node value")

    def return_expr(self) -> str:
        assert len(self._children) == 0, "Leaf node should not have any children"
        if isinstance(self.value, str):
            assert len(self.value) > 0, "Leaf node value should not be empty"
            return self.value
        elif isinstance(self.value, int):
            return str(self.value)
        else:
            raise Exception("Compiler Bug: Invalid leaf node value")
    
    def return_pred(self) -> str:
        assert len(self._children) == 0, "Leaf node should not have any children"
        if isinstance(self.value, str):
            assert len(self.value) > 0, "Leaf node value should not be empty"
            return self.value
        elif isinstance(self.value, int):
            return str(self.value)
        else:
            raise Exception("Compiler Bug: Invalid leaf node value")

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
    
    def smt2(self):
        if len(self._children) == 0:
            return ""
        else:
            fun_decls = []
            for child in self._children:
                assert isinstance(child, FunctionDeclaration), "Compiler Bug: Invalid function declaration"
                assert isinstance(child.sub_program, Z3Program), "Compiler Bug: Invalid function declaration"
                assert isinstance(child.sub_program.name, str), "Compiler Bug: Invalid function declaration"
                fun_name = child.sub_program.name
                sub_program_expr = child.sub_program.return_expr()
                assert isinstance(sub_program_expr, str), "Compiler Bug: Invalid function declaration"
                assert len(sub_program_expr) > 0, "Compiler Bug: Invalid function declaration"
                num_params = child.sub_program.params
                parameter_list = " ".join([f"(x_{idx} Int)" for idx in range(num_params)])
                decl_template = f"(define-fun {fun_name} ({parameter_list}) Int {sub_program_expr})"
                fun_decls.append(decl_template)
            return "\n".join(fun_decls)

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
    
    def smt2(self):
        if len(self._children) == 0:
            return ""
        else:
            pred_decls = []
            for child in self._children:
                assert isinstance(child, PredicateDeclaration), "Compiler Bug: Invalid predicate declaration"
                assert isinstance(child.sub_program, Z3Program), "Compiler Bug: Invalid predicate declaration"
                assert isinstance(child.sub_program.name, str), "Compiler Bug: Invalid predicate declaration"
                pred_name = child.sub_program.name
                sub_program_pred = child.sub_program.return_pred()
                assert isinstance(sub_program_pred, str), "Compiler Bug: Invalid predicate declaration"
                assert len(sub_program_pred) > 0, "Compiler Bug: Invalid predicate declaration"
                num_params = child.sub_program.params
                parameter_list = " ".join([f"(x_{idx} Int)" for idx in range(num_params)])
                decl_template = f"(define-fun {pred_name} ({parameter_list}) Bool {sub_program_pred})"
                pred_decls.append(decl_template)
            return "\n".join(pred_decls)

class Expr(SingleNode):
    def return_expr(self):
        assert len(self._children) == 1, "Compiler Bug: Invalid expr"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid expr"
        if isinstance(self._children[0], LeafNode):
            if self._children[0].value == "None":
                error_code_str = self._children[0]._program_code
                raise Exception("Runtime Error: The arithmetic program {} returns None".format(error_code_str))
        return self._children[0].return_expr()

class PredExpr(SingleNode):
    def return_pred(self):
        assert len(self._children) == 1, "Compiler Bug: Invalid pred expr"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid pred expr"
        if isinstance(self._children[0], LeafNode):
            if self._children[0].value == "None":
                error_code_str = self._children[0]._program_code
                raise Exception("Runtime Error: The predicate program {} returns None".format(error_code_str))
        return self._children[0].return_pred()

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
    def return_expr(self):
        assert len(self._children) == 1, "Compiler Bug: Invalid arith expr simple"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid arith expr simple"
        return self._children[0].return_expr()

class ArithExpr(SingleNode):
    def return_expr(self):
        assert len(self._children) == 1, "Compiler Bug: Invalid arith expr"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid arith expr"
        return self._children[0].return_expr()

class ArithExprFunc(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'ArithExprFunc':
        assert isinstance(nodes, list), "Compiler Bug: Invalid arith expr func"
        assert len(nodes) >= 3 and len(nodes) <= 4, "Compiler Bug: Invalid arith expr func"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid arith expr func"
        variable_name = nodes[0].value
        assert isinstance(variable_name, str), "Compiler Bug: Invalid arith expr func"
        assert variable_name.startswith("f"), "Compiler Bug: Invalid arith expr func"
        assert variable_name[2:].isdigit(), "Compiler Bug: Invalid arith expr func"
        if len(nodes) == 4:
            assert isinstance(nodes[2], ArithBindSeq), "Compiler Bug: Invalid arith expr func"
            arith_expr_func = ArithExprFunc(variable_name, nodes[2])
            arith_expr_func._program_code = context.input_str[context.start_position:context.end_position]
            return arith_expr_func
        else:
            arith_bind_seq = ArithBindSeq()
            arith_expr_func = ArithExprFunc(variable_name, arith_bind_seq)
            arith_expr_func._program_code = context.input_str[context.start_position:context.end_position]
            return arith_expr_func
    
    def __init__(self, variable_name: str, bind_seq: 'ArithBindSeq'):
        super().__init__()
        assert len(self._children) == 0, "ArithExprFunc should not have any children"
        self.variable_name = variable_name
        self.bind_seq = bind_seq

    def return_expr(self):
        assert isinstance(self._parent_executable, Z3Program), "Compiler Bug: Parent executable should be a Z3Program"
        sub_program = self._parent_executable.get_arith_sub_program(self.variable_name)
        assert isinstance(sub_program, Z3Program), "Compiler Bug: Sub program should be a Z3Program"
        assert isinstance(self.bind_seq, ArithBindSeq), "Compiler Bug: Bind seq should be an ArithBindSeq"
        param_index_map = {}
        for child in self.bind_seq.children:
            assert isinstance(child, ArithBind), "Compiler Bug: Bind seq should have ArithBind children"
            param_index = child.param_index
            assert isinstance(param_index, int), "Compiler Bug: Param index should be an integer"
            assert param_index >= 0, "Compiler Bug: Param index should be greater than or equal to 0"
            param_value = child.arith_expr.return_expr()
            param_index_map[param_index] = param_value
        all_param_indexes = list(range(sub_program.params))
        all_param_indexes.sort()
        num_params = sub_program.params
        for param_index in all_param_indexes:
            if param_index >= num_params:
                raise Exception(f"Runtime Error: The arithmetic program {self.variable_name} has no parameter at argument index {param_index}")
        call_params = []
        for index in range(num_params):
            if index not in param_index_map:
                call_params.append(f"x_{index}")
            else:
                call_params.append(f"({param_index_map[index]})")
        call_params_str = " ".join(call_params)
        assert isinstance(sub_program.name, str), "Compiler Bug: Sub program name should be a string"
        assert len(sub_program.name) > 0, "Compiler Bug: Sub program name should not be empty"
        return f"({sub_program.name} {call_params_str})"

class BinOp(Z3ComposableDslParseNode):
    def __init__(self, op: str):
        super().__init__()
        assert len(self._children) == 0, "BinOp should not have any children"
        assert isinstance(op, str), "Operator should be a string"
        assert op is not None, "Operator should not be None"
        self.op = op
    
    def return_expr(self):
        assert len(self._children) == 3, "Compiler Bug: Invalid arith expr op"
        assert isinstance(self._children[0], LeafNode), "Compiler Bug: Invalid arith expr op"
        assert isinstance(self._children[1], Z3ComposableDslParseNode), "Compiler Bug: Invalid arith expr op"
        assert isinstance(self._children[2], Z3ComposableDslParseNode), "Compiler Bug: Invalid arith expr op"
        op = self._children[0].return_expr()
        left_expr = self._children[1].return_expr()
        right_expr = self._children[2].return_expr()
        return f"({op} {left_expr} {right_expr})"
    
    def return_pred(self):
        assert len(self._children) == 3, "Compiler Bug: Invalid arith expr op"
        assert isinstance(self._children[0], LeafNode), "Compiler Bug: Invalid arith expr op"
        assert isinstance(self._children[1], Z3ComposableDslParseNode), "Compiler Bug: Invalid arith expr op"
        assert isinstance(self._children[2], Z3ComposableDslParseNode), "Compiler Bug: Invalid arith expr op"
        op = self._children[0].return_pred()
        left_expr = self._children[1].return_pred()
        right_expr = self._children[2].return_pred()
        return f"({op} {left_expr} {right_expr})"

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
    
    def return_expr(self):
        assert len(self._children) == 1, "Compiler Bug: Invalid arith expr compound"
        assert isinstance(self._children[0], Z3ComposableDslParseNode), "Compiler Bug: Invalid arith expr compound"
        return f"({self._children[0].return_expr()})"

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
    
    def return_pred(self):
        assert len(self._children) == 3, "Compiler Bug: Invalid logical expr quantifier"
        assert isinstance(self._children[0], LeafNode), "Compiler Bug: Invalid logical expr quantifier"
        assert isinstance(self._children[1], BoundedVarSeq), "Compiler Bug: Invalid logical expr quantifier"
        assert isinstance(self._children[2], LogicalExpr), "Compiler Bug: Invalid logical expr quantifier"
        quantifier = self._children[0].return_pred()
        if quantifier == "ForAll":
            quantifier = "forall"
        elif quantifier == "Exists":
            quantifier = "exists"
        else:
            raise Exception(f"Compiler Bug: Invalid logical expr quantifier {quantifier}")
        bounded_vars = []
        bounded_var_seq = self._children[1]
        assert isinstance(bounded_var_seq, BoundedVarSeq), "Compiler Bug: Invalid logical expr quantifier"
        for child in bounded_var_seq.children:
            assert isinstance(child, LeafNode), "Compiler Bug: Invalid logical expr quantifier"
            assert child.is_bounded, "Compiler Bug: Invalid logical expr quantifier"
            assert isinstance(child.value, str), "Compiler Bug: Invalid logical expr quantifier"
            assert child.value.startswith("b") and child.value[2:].isdigit(), "Compiler Bug: Invalid logical expr quantifier"
            bounded_vars.append(child.value)
        bound_vars = " ".join([f"({var} Int)" for var in bounded_vars])
        logical_expr = self._children[2].return_pred()
        return f"({quantifier} ({bound_vars}) {logical_expr})"

class LogicalExprBoolean(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'LogicalExprBoolean':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical expr boolean"
        assert len(nodes) == 4, "Compiler Bug: Invalid logical expr boolean"
        logical_seq_node = nodes[2]
        assert isinstance(logical_seq_node, LogicalSeq), "Compiler Bug: Invalid logical expr boolean"
        op_type = nodes[0]
        assert isinstance(op_type, LeafNode), "Compiler Bug: Invalid logical expr boolean"
        assert op_type.value in ["And", "Or", "Implies"], f"Compiler Bug: Invalid logical expr boolean {op_type.value}"
        logical_expr_boolean = LogicalExprBoolean()
        logical_expr_boolean._program_code = context.input_str[context.start_position:context.end_position]
        logical_expr_boolean.add_child(op_type)
        for child in logical_seq_node.children:
            logical_expr_boolean.add_child(child)
        return logical_expr_boolean
    
    def return_pred(self):
        assert len(self._children) >= 3, "Compiler Bug: Invalid logical expr boolean"
        assert isinstance(self._children[0], LeafNode), "Compiler Bug: Invalid logical expr boolean"
        assert all(isinstance(child, LogicalExpr) for child in self._children[1:]), "Compiler Bug: Invalid logical expr boolean"
        op_type = self._children[0].return_pred()
        if op_type == "And":
            op_type = "and"
        elif op_type == "Or":
            op_type = "or"
        elif op_type == "Implies":
            op_type = "=>"
        else:
            raise Exception(f"Compiler Bug: Invalid logical expr boolean {op_type}")
        logical_exprs = []
        for child in self._children[1:]:
            assert isinstance(child, LogicalExpr), "Compiler Bug: Invalid logical expr boolean"
            logical_expr = child.return_pred()
            logical_exprs.append(logical_expr)
        logical_exprs_str = " ".join(logical_exprs)
        return f"({op_type} {logical_exprs_str})"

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
    
    def return_pred(self):
        assert len(self._children) == 2, "Compiler Bug: Invalid logical expr not"
        assert isinstance(self._children[0], LeafNode), "Compiler Bug: Invalid logical expr not"
        assert isinstance(self._children[1], LogicalExpr), "Compiler Bug: Invalid logical expr not"
        op_type = self._children[0].return_pred()
        if op_type == "Not":
            op_type = "not"
        else:
            raise Exception(f"Compiler Bug: Invalid logical expr not {op_type}")
        logical_expr = self._children[1].return_pred()
        return f"({op_type} {logical_expr})"

class LogicalExprIsMember(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'LogicalExprIsMember':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical expr is member"
        assert len(nodes) == 6, "Compiler Bug: Invalid logical expr is member"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid logical expr is member"
        assert nodes[0].value == "IsMember", "Compiler Bug: Invalid logical expr is member"
        assert isinstance(nodes[2], ArithExpr), "Compiler Bug: Invalid logical expr is member"
        assert isinstance(nodes[4], LeafNode), "Compiler Bug: Invalid logical expr is member"
        assert nodes[4].value == "NatSet", "Compiler Bug: Invalid logical expr is member"
        logical_expr_is_member = LogicalExprIsMember()
        logical_expr_is_member._program_code = context.input_str[context.start_position:context.end_position]
        logical_expr_is_member.add_child(nodes[0])
        logical_expr_is_member.add_child(nodes[2])
        logical_expr_is_member.add_child(nodes[4])
        return logical_expr_is_member
    
    def return_pred(self):
        assert len(self._children) == 3, "Compiler Bug: Invalid logical expr is member"
        assert isinstance(self._children[0], LeafNode), "Compiler Bug: Invalid logical expr is member"
        assert isinstance(self._children[1], ArithExpr), "Compiler Bug: Invalid logical expr is member"
        assert isinstance(self._children[2], LeafNode), "Compiler Bug: Invalid logical expr is member"
        op_type = self._children[0].return_pred()
        return f"({op_type} {self._children[1].return_expr()} {self._children[2].return_pred()})"

class LogicalExprTrueFalse(SingleNode):
    def return_pred(self):
        assert len(self._children) == 1, "Compiler Bug: Invalid logical expr true false"
        assert isinstance(self._children[0], LeafNode), "Compiler Bug: Invalid logical expr true false"
        assert self._children[0].value in ["True", "False"], "Compiler Bug: Invalid logical expr true false"
        if self._children[0].value == "True":
            return "true"
        elif self._children[0].value == "False":
            return "false"
        else:
            raise Exception(f"Compiler Bug: Invalid logical expr true false {self._children[0].value}") 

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
    
    def return_pred(self):
        assert isinstance(self._parent_executable, Z3Program), "Compiler Bug: Parent executable should be a Z3Program"
        sub_program = self._parent_executable.get_pred_sub_program(self.variable_name)
        assert isinstance(sub_program, Z3Program), "Compiler Bug: Sub program should be a Z3Program"
        assert isinstance(self.bind_seq, ArithBindSeq), "Compiler Bug: Bind seq should be an ArithBindSeq"
        param_index_map = {}
        for child in self.bind_seq.children:
            assert isinstance(child, ArithBind), "Compiler Bug: Bind seq should have ArithBind children"
            param_index = child.param_index
            assert isinstance(param_index, int), "Compiler Bug: Param index should be an integer"
            assert param_index >= 0, "Compiler Bug: Param index should be greater than or equal to 0"
            param_value = child.arith_expr.return_expr()
            param_index_map[param_index] = param_value
        all_param_indexes = list(range(sub_program.params))
        all_param_indexes.sort()
        num_params = sub_program.params
        for param_index in all_param_indexes:
            if param_index >= num_params:
                raise Exception(f"Runtime Error: The predicate program {self.variable_name} has no parameter at argument index {param_index}")
        call_params = []
        for index in range(num_params):
            if index not in param_index_map:
                call_params.append(f"x_{index}")
            else:
                call_params.append(f"({param_index_map[index]})")
        call_params_str = " ".join(call_params)
        assert isinstance(sub_program.name, str), "Compiler Bug: Sub program name should be a string"
        assert len(sub_program.name) > 0, "Compiler Bug: Sub program name should not be empty"
        return f"({sub_program.name} {call_params_str})"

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
    def parse(context: LRStackNode, nodes) -> 'LogicalSeq':
        assert isinstance(nodes, list), "Compiler Bug: Invalid logical seq"
        assert len(nodes) == 1 or len(nodes) == 3, "Compiler Bug: Invalid logical seq"
        if len(nodes) == 1:
            assert isinstance(nodes[0], LogicalExpr), "Compiler Bug: Invalid logical seq"
            logical_seq = LogicalSeq()
            logical_seq._program_code = context.input_str[context.start_position:context.end_position]
            logical_seq.add_child(nodes[0])
            return logical_seq
        elif len(nodes) == 3:
            assert isinstance(nodes[0], LogicalExpr), "Compiler Bug: Invalid logical seq"
            assert isinstance(nodes[2], LogicalSeq), "Compiler Bug: Invalid logical seq"
            logical_seq = LogicalSeq()
            logical_seq._program_code = context.input_str[context.start_position:context.end_position]
            logical_seq.add_child(nodes[0])
            for child in nodes[2].children:
                logical_seq.add_child(child)
            return logical_seq
        else:
            raise Exception("Compiler Bug: Invalid logical seq")
    
    def __init__(self):
        super().__init__()
        assert len(self._children) == 0, "LogicalSeq should not have any children"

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
    
    def return_expr(self):
        raise NotImplementedError("return_expr not implemented")

class ArithBind(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'ArithBind':
        assert isinstance(nodes, list), "Compiler Bug: Invalid bind"
        assert len(nodes) == 3, "Compiler Bug: Invalid bind"
        assert isinstance(nodes[0], LeafNode), "Compiler Bug: Invalid bind"
        inp_var = nodes[0].value
        if isinstance(nodes[2], ArithExprSimple):
            bind = ArithBind(inp_var)
            bind._program_code = context.input_str[context.start_position:context.end_position]
            bind.add_child(nodes[2].children[0])
            return bind
        elif isinstance(nodes[2], LogicalExprPred):
            bind = ArithBind(inp_var)
            bind._program_code = context.input_str[context.start_position:context.end_position]
            bind.add_child(nodes[2])
            return bind
        else:
            raise Exception("Compiler Bug: Invalid bind")
    
    def __init__(self, inp_var: str, expr: ArithExpr):
        super().__init__()
        assert len(self._children) == 0, "Bind should not have any children"
        assert isinstance(inp_var, str), "Compiler Bug: Input variable should be a string"
        assert inp_var is not None, "Compiler Bug: Input variable should not be None"
        assert inp_var.startswith("x") and inp_var[2:].isdigit(), "Compiler Bug: Input variable should start with x and followed by digits"
        self.param_name = inp_var
        self.param_index = int(inp_var[2:])
        self.arith_expr = expr

class ArithBindSeq(Z3ComposableDslParseNode):
    def parse(context: LRStackNode, nodes) -> 'ArithBindSeq':
        assert isinstance(nodes, list), "Compiler Bug: Invalid bind seq"
        if len(nodes) == 1:
            assert isinstance(nodes[0], ArithBindSeq), "Compiler Bug: Invalid bind seq"
            bind_seq = ArithBindSeq()
            bind_seq._program_code = context.input_str[context.start_position:context.end_position]
            bind_seq.add_child(nodes[0])
            return bind_seq
        elif len(nodes) == 3:
            assert isinstance(nodes[0], ArithBind), "Compiler Bug: Invalid bind seq"
            assert isinstance(nodes[2], ArithBindSeq), "Compiler Bug: Invalid bind seq"
            bind_seq = ArithBindSeq()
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
    def parse(context: LRStackNode, nodes) -> 'Z3Program':
        raise NotImplementedError("parse not implemented")
    
    def __init__(self):
        super().__init__()
        self.name = None
        self.declarations = {
            "vars": [],
            "bounded_vars": [],
            "predicates": [],
            "functions": []
        }
    
    def get_arith_sub_program(self, variable_name: str) -> 'Z3Program':
        raise NotImplementedError("get_arith_sub_program not implemented")
    
    def get_predicate_sub_program(self, variable_name: str) -> 'Z3Program':
        raise NotImplementedError("get_predicate_sub_program not implemented")

    def return_pred(self):
        raise NotImplementedError("return_pred not implemented")
    
    def return_expr(self):
        raise NotImplementedError("return_expr not implemented")
    
    def smt2(self):
        raise NotImplementedError("smt2 not implemented")
    
    def run(self):
        raise NotImplementedError("run not implemented")
    
    def dsl(self):
        raise NotImplementedError("dsl not implemented")
    
    @property
    def params(self):
        raise NotImplementedError("params not implemented")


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