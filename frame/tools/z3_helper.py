import typing
from z3 import *
from parglare import Parser
from frame.tools.grammar import Grammar
from collections import OrderedDict, namedtuple


class Z3PythonicDSL(object):
    def __init__(self):
        self._base_template = """
z3_pythonic_dsl_solver = Solver()
z3_pythonic_dsl_variable_map = {}
z3_pythonic_dsl_nat_var_prefix = "z3_dsl_nat_var_"
z3_pythonic_dsl_nat_var_counter = 0
z3_pythonic_dsl_nat_set = SetSort(IntSort())
NatSet = Const('z3_pythonic_dsl_nat_set', z3_pythonic_dsl_nat_set)
x = Int(z3_pythonic_dsl_nat_var_prefix + '_x')
z3_pythonic_dsl_solver.add(ForAll(x, And(Implies(IsMember(x, NatSet), x >= 0),Implies(x >= 0, IsMember(x, NatSet)))))

def NatVar():
    global z3_pythonic_dsl_solver
    global z3_pythonic_dsl_nat_var_counter
    global z3_pythonic_dsl_nat_var_prefix
    n = Int(z3_pythonic_dsl_nat_var_prefix + str(z3_pythonic_dsl_nat_var_counter))
    z3_pythonic_dsl_solver.add(n >= 0)
    z3_pythonic_dsl_nat_var_counter += 1
    return n

def Nat(name):
    global z3_pythonic_dsl_variable_map
    global z3_pythonic_dsl_solver
    if name in z3_pythonic_dsl_variable_map:
        return z3_pythonic_dsl_variable_map[name]
    n = Int(name)
    z3_pythonic_dsl_solver.add(n >= 0)
    z3_pythonic_dsl_variable_map[name] = n
    return n

"""
        self._prove_template = """
if timeout is not None:
    z3_pythonic_dsl_solver.set(timeout=timeout)
z3_pythonic_dsl_solver.add(Not({}))
z3_pythonic_dsl_result = z3_pythonic_dsl_solver.check()
"""

    def prove(self, contraints, theorem, timeout=None):
        full_code = self._base_template + contraints + self._prove_template.format(theorem)
        z3_pythonic_dsl_result = None
        exec_locals = {
            "timeout": timeout,
            "z3_pythonic_dsl_result": z3_pythonic_dsl_result
        }
        exec(full_code, globals(), exec_locals)
        return exec_locals["z3_pythonic_dsl_result"] == z3.unsat


class Z3TranslationGrammar(Grammar):
    Z3TranslationGrammarResult = namedtuple("Z3TranslationGrammarResult", ["is_logical", "is_arith", "proved", "timed_out", "constraints","expr"])
    class Ctx:
        def __init__(self):
            # self.variables_to_id: typing.Dict[str, str] = {}
            # self.id_to_variables: typing.Dict[str, str] = {}
            # self.simple_id_to_var_name: typing.OrderedDict[int, str] = {}
            self.simple_id_to_var_id: typing.OrderedDict[int, str] = {}
            self.var_id_to_simple_id: typing.OrderedDict[str, int] = {}
            self.var_count = 0
            self.main_var_id : typing.Optional[str] = None
            self.logical_expr : typing.Callable[[Z3TranslationGrammar.Ctx], str] = None
            self.arith_expr : typing.Callable[[Z3TranslationGrammar.Ctx], str] = None
            self.declarations: typing.OrderedDict[str, typing.Callable[[Z3TranslationGrammar.Ctx], str]] = {}

    grammar = """
Prog: 
    LogicalProg
|   ArithProg;

LogicalProg:
    Declarations Return LogicalExpr;

ArithProg:
    Declarations Return ArithExpr;

Declarations:
    Declaration Declarations
|   EMPTY;

ArithExpr:
  num
| var
| ArithExpr '+' ArithExpr {left, 1}
| ArithExpr '-' ArithExpr {left, 1}
| ArithExpr '*' ArithExpr {left, 2}
| ArithExpr '/' ArithExpr {left, 2}
| ArithExpr '%' ArithExpr {left, 3}
| '('ArithExpr')';

Declaration:
   var ':=' NatVar '(' ')' EndLine
|  var ':=' Nat '(' Quote ArithExpr Quote ')' EndLine
|  var ':=' ArithExpr EndLine
|  var ':=' Exec'(' Prog ')' EndLine;

LogicalExpr:
    ArithExpr '==' ArithExpr {left, 1}
|   ArithExpr '!=' ArithExpr {left, 1}
|   ArithExpr '>' ArithExpr  {left, 1}
|   ArithExpr '<' ArithExpr  {left, 1}
|   ArithExpr '>=' ArithExpr {left, 1}
|   ArithExpr '<=' ArithExpr {left, 1}
|  'And' '(' LogicalExpr ',' LogicalExpr ')'
|  'Or' '(' LogicalExpr ',' LogicalExpr ')'
|  'Implies' '(' LogicalExpr ',' LogicalExpr ')'
|  'ForAll' '(' var ',' LogicalExpr ')'
|  'Exists' '(' var ',' LogicalExpr ')'
|  'IsMember' '(' ArithExpr ',' NatSet ')'
|  'Not' '(' LogicalExpr ')';

terminals
NatSet: "NatSet";
NatVar: "NatVar";
EndLine: ";";
Nat: "Nat";
Exec: "Exec";
Quote: "'";
Return: "return";
var: /[a-zA-Z_][a-zA-Z0-9_]*/;
num: /[-]*[0-9]+/;
"""
    keywords = [
        "Exec", "Return", ";", "'"
        "And", "Or", "Implies", "ForAll", "Exists",
        "NatSet", "NatVar", "Nat", "IsMember", "Not", 
        "z3_dsl_nat_var_", 
        "z3_pythonic_dsl_solver", 
        "z3_pythonic_dsl_nat_var_counter",
        "z3_pythonic_dsl_nat_var_prefix",
        "z3_pythonic_dsl_variable_map",
        "z3_pythonic_dsl_nat_set",
        "z3_pythonic_dsl_result",
        "local_",
        "promoted_"
    ]

    def __init__(self):
        super(Z3TranslationGrammar, self).__init__(Z3TranslationGrammar.grammar, Z3TranslationGrammar.keywords)

    def _parse_prog(self, nodes, context:  Ctx) -> Ctx:
        new_context = nodes[0]
        assert isinstance(new_context, Z3TranslationGrammar.Ctx)
        assert new_context.logical_expr is not None or new_context.arith_expr is not None
        vars_in_scope = set(new_context.var_id_to_simple_id.keys())
        declarations_in_prog = set(new_context.declarations.keys())
        # All variables in the program should be declared
        for var in vars_in_scope:
            if var not in declarations_in_prog:
                raise ValueError(f"Error: Variable '{var}' is used but not declared.")
        if new_context.logical_expr is not None:
            assert new_context.arith_expr is None
            return new_context
        elif new_context.arith_expr is not None:
            assert new_context.logical_expr is None
            return new_context
        else:
            raise Exception("Something went wrong in parsing both logical and arithmetic expressions are None")
    
    def _parse_arith_prog(self, nodes, context:  Ctx) -> Ctx:
        assert len(nodes) == 3
        new_context = nodes[0]
        assert isinstance(new_context, Z3TranslationGrammar.Ctx)
        assert new_context.logical_expr is None
        new_context.arith_expr = nodes[2]
        return new_context
    
    def _parse_logical_prog(self, nodes, context: Ctx) -> Ctx:
        assert len(nodes) == 3
        new_context = nodes[0]
        assert isinstance(new_context, Z3TranslationGrammar.Ctx)
        assert new_context.arith_expr is None
        new_context.logical_expr = nodes[2]
        return new_context
    
    def _parse_logical_expr(self, nodes, context: Ctx) -> typing.Callable[[Ctx], str]:
        assert len(nodes) == 3 or len(nodes) == 4 or len(nodes) == 6
        if len(nodes) == 3:
            assert nodes[1] in ["==", "!=", ">", "<", ">=", "<="]
            return lambda ctx: f"({nodes[0](ctx)} {nodes[1]} {nodes[2](ctx)})"
        elif len(nodes) == 4:
            assert nodes[0] == "Not"
            return lambda ctx: f"Not({nodes[2](ctx)})"
        elif len(nodes) == 6:
            assert nodes[0] in ["And", "Or", "Implies"]
            return lambda ctx: f"({nodes[0]}({nodes[2](ctx)}, {nodes[4](ctx)}))"
        else:
            raise ValueError(f"Invalid logical expression: {nodes}")

    def _parse_arith_expr(self, nodes, context) -> typing.Callable[[Ctx], str]:
        if len(nodes) == 1:
            node = nodes[0]
            if isinstance(node, typing.Tuple):
                assert len(node) == 2
                assert isinstance(node[0], int), f"Variable should have an integer id: {nodes}"
                assert isinstance(node[1], typing.Callable), f"Variable should have a callable id: {nodes}"
                return lambda ctx: node[1](ctx)
            else:
                assert isinstance(node, int), f"Invalid arithmetic expression: {nodes}"
                return lambda ctx: str(node)
        elif len(nodes) == 3:
            if  nodes[0] == "(" and nodes[2] == ")":
                if isinstance(nodes[1], str) or isinstance(nodes[1], int):
                    return lambda ctx: str(nodes[1])
                else:
                    return lambda ctx: f"({nodes[1](ctx)})"
            else:
                left = nodes[0]
                right = nodes[2]
                return lambda ctx: f"({left(ctx)} {nodes[1]} {right(ctx)})"
        else:
            raise ValueError(f"Invalid arithmetic expression: {nodes}")

    def _parse_declaration(self, nodes, context:  Ctx) -> typing.Tuple[Ctx, typing.Callable[[Ctx], str]]:
        assert len(nodes) >= 3
        assert isinstance(nodes[0], tuple)
        assert len(nodes[0]) == 2
        var_id_int, var_id_map = nodes[0]
        assert isinstance(var_id_int, int)
        assert isinstance(var_id_map, typing.Callable)
        assert var_id_int < context.var_count
        var_id_str = var_id_map(context)
        assert nodes[1] == ":="
        # Declare the variable in a brand new context
        new_context = Z3TranslationGrammar.Ctx()
        new_context.simple_id_to_var_id[var_id_int] = var_id_str
        new_context.var_id_to_simple_id[var_id_str] = var_id_int
        new_context.main_var_id = var_id_str
        if nodes[2] == "NatVar":
            return new_context, lambda ctx: f"{var_id_map(ctx)} = NatVar()"
        elif nodes[2] == "Nat":
            assert len(nodes) == 9
            arith_expr = nodes[5]
            return new_context, lambda ctx: f"{var_id_map(ctx)} = Nat('{arith_expr(ctx)}')"
        elif nodes[2] == "Exec":
            partial_prog = nodes[4]
            assert isinstance(partial_prog, Z3TranslationGrammar.Ctx)
            # Add declaration for the current variable
            declarations_in_partial_prog = set(partial_prog.declarations.keys())
            for var in declarations_in_partial_prog:
                simple_id_in_partial_prog = partial_prog.var_id_to_simple_id[var]
                new_var_id_str = var
                if var == var_id_str:
                    # Rename the declared variable in the partial program
                    new_var_id_str = f"promoted_{var}"
                new_context.simple_id_to_var_id[simple_id_in_partial_prog] = new_var_id_str
                new_context.var_id_to_simple_id[new_var_id_str] = simple_id_in_partial_prog
                # NOTE: context is the global context, and does not have the variable in scope
                # Hence no one to one mapping from var_id_str to simple_id
                context.simple_id_to_var_id[simple_id_in_partial_prog] = new_var_id_str
            if partial_prog.logical_expr is not None:
                assert partial_prog.arith_expr is None, f"Error: Partial program has both logical and arithmetic expressions."
                return new_context, lambda ctx: f"{var_id_map(ctx)} = {partial_prog.logical_expr(ctx)}"
            elif partial_prog.arith_expr is not None:
                assert partial_prog.logical_expr is None, f"Error: Partial program has both logical and arithmetic expressions."
                return new_context, lambda ctx: f"{var_id_map(ctx)} = {partial_prog.arith_expr(ctx)}"
            else:
                raise ValueError("Error: Invalid partial program: both logical and arithmetic expressions are None")
        else:
            # This is an arithmetic expression
            return new_context, lambda ctx: f"{var_id_map(ctx)} = {nodes[2](ctx)}"

    def flatten_list_recursively(self, lst):
        # Change it to a heap based approach to avoid recursion limit
        if isinstance(lst, list):
            return [item for sublist in lst for item in self.flatten_list_recursively(sublist)]
        else:
            return [lst]

    def _parse_declarations(self, nodes, context:  Ctx) -> typing.Optional[Ctx]:
        if isinstance(nodes, list):
            if len(nodes) == 0:
                return None
            # Flatten the list of nodes
            nodes = self.flatten_list_recursively(nodes)
            assert all(isinstance(node, typing.Tuple) or isinstance(node, Z3TranslationGrammar.Ctx) or node is None for node in nodes)
            # Filter out None values
            nodes = [node for node in nodes if node is not None]
            var_in_scope_set = set()
            vars_in_scope : typing.List[str] = []
            var_contexts : typing.List[Z3TranslationGrammar.Ctx] = []
            var_declarations : typing.List[typing.Callable[[Z3TranslationGrammar.Ctx], str]] = []
            for node in nodes:
                if isinstance(node, tuple):
                    assert len(node) == 2
                    new_context = node[0]
                    assert isinstance(new_context, Z3TranslationGrammar.Ctx)
                    declaration = node[1]
                    assert isinstance(declaration, typing.Callable)
                elif isinstance(node, Z3TranslationGrammar.Ctx):
                    new_context = node
                    assert isinstance(new_context, Z3TranslationGrammar.Ctx)
                    declaration = None
                else:
                    raise ValueError(f"Invalid declaration: {node}")
                var_str_id = new_context.main_var_id
                assert isinstance(var_str_id, str), f"Invalid variable id: {var_str_id}"
                if var_str_id in var_in_scope_set:
                    raise ValueError(f"Error: Variable '{var_str_id}' is declared multiple times in the same scope.")
                else:
                    var_in_scope_set.add(var_str_id)
                    vars_in_scope.append(var_str_id)
                    var_contexts.append(new_context)
                    var_declarations.append(declaration)
            merged_context = Z3TranslationGrammar.Ctx()
            for var_str_id, prog_context, declaration in zip(vars_in_scope, var_contexts, var_declarations):
                simple_var_id = prog_context.var_id_to_simple_id[var_str_id]
                new_var_str_id = var_str_id
                if var_str_id not in merged_context.simple_id_to_var_id:
                    new_var_str_id = var_str_id
                else:
                    new_var_str_id = f"local_{var_str_id}"
                if declaration is not None:
                    merged_context.declarations[new_var_str_id] = declaration
                else:
                    merged_context.declarations[new_var_str_id] = prog_context.declarations[var_str_id]
                merged_context.simple_id_to_var_id[simple_var_id] = new_var_str_id
                merged_context.var_id_to_simple_id[new_var_str_id] = simple_var_id
                merged_context.var_count += 1
                # NOTE: context is the global context, and does not have the variable in scope
                # Hence no one to one mapping from var_id_str to simple_id
                context.simple_id_to_var_id[simple_var_id] = new_var_str_id
                if merged_context.main_var_id is None:
                    merged_context.main_var_id = new_var_str_id
            return merged_context
        else:
            raise ValueError(f"Invalid declaration: {nodes}")
                
    def _parse_var(self, nodes, context:  Ctx) -> typing.Tuple[int, typing.Callable[[Ctx], str]]:
        assert len(nodes) == 1
        var_name = str(nodes[0]).strip()
        if var_name in Z3TranslationGrammar.keywords:
            raise ValueError(f"Error: A keyword '{var_name}' cannot be used as a variable name.")
        if any(var_name.startswith(keyword) for keyword in Z3TranslationGrammar.keywords):
            raise ValueError(f"Error: A variable name '{var_name}' cannot have a keyword as a prefix.")
        simple_id = context.var_count
        context.var_count += 1
        context.simple_id_to_var_id[simple_id] = var_name
        # Check if the variable is already declared
        return simple_id, lambda _: context.simple_id_to_var_id[simple_id]

    def get_action(self, inp=None):
        ctx = Z3TranslationGrammar.Ctx()
        actions = {
            "Prog": lambda _, nodes: self._parse_prog(nodes, ctx),
            "LogicalProg": lambda _, nodes: self._parse_logical_prog(nodes, ctx),
            "ArithProg": lambda _, nodes: self._parse_arith_prog(nodes, ctx),
            "Declarations": lambda _, nodes: self._parse_declarations(nodes, ctx),
            "Declaration": lambda _, nodes: self._parse_declaration(nodes, ctx),
            "LogicalExpr": lambda _, nodes: self._parse_logical_expr(nodes, ctx),
            "ArithExpr": lambda _, nodes: self._parse_arith_expr(nodes, ctx),
            "var": lambda _, nodes: self._parse_var(nodes, ctx),
            "num": lambda _, nodes: int(nodes[0])
        }
        return actions
    
    def interpret_result(self, result) -> Z3TranslationGrammarResult:
        assert isinstance(result, Z3TranslationGrammar.Ctx), f"Result must be a Z3.Ctx object. Got {type(result)}"
        constraints = "\n".join([dec(result) for dec in result.declarations.values()])
        expr = result.logical_expr if result.logical_expr is not None else result.arith_expr
        if expr is not None:
            expr = expr(result)
        else:
            raise Exception("Error: Something wrong in the grammar. No expression found.")
        if result.logical_expr is not None:
            z3_dsl = Z3PythonicDSL()
            return Z3TranslationGrammar.Z3TranslationGrammarResult(
                is_logical=True,
                is_arith=False,
                proved=z3_dsl.prove(constraints, expr),
                timed_out=False,
                constraints=constraints,
                expr=expr
            )
        elif result.arith_expr is not None:
            z3_dsl = Z3PythonicDSL()
            return Z3TranslationGrammar.Z3TranslationGrammarResult(
                is_logical=False,
                is_arith=True,
                proved=False,
                timed_out=False,
                constraints=constraints,
                expr=expr
            )
        else:
            raise ValueError("Error: Something wrong in the grammar. No expression found.")

    def run(self, code: str) -> Z3TranslationGrammarResult:
        return super().run(code, None)

if __name__ == "__main__":
    programs = [
# """
# x := NatVar();
# y := NatVar();
# return x + y >= 0
# """,
# """
# x := NatVar();
# y := Exec(
#     x := NatVar();
#     return 2*x
# );
# return ((2*x + y) % 2) == 0
# """,
# """
# x := NatVar();
# y := NatVar();
# return x * y
# """,
"""
y := Exec(
   x := NatVar();
   return x + 1
);
x := Exec(
   x := Nat('y');
   return x + 1
);
return x == y + 2
"""
    ]
    grammar = Z3TranslationGrammar()
    for program in programs:
        compile_result = grammar.compile(program)
        run_result = grammar.run(program)
        contraints = run_result.constraints
        expr = run_result.expr
        print(f"Program:\n {program}")
        print(f"Z3 Low level:\n{contraints}\n{expr}")
        print(f"Expression Type: {'Logical' if run_result.is_logical else 'Arithmetic'}")
        print("Proof:" + f"{'found' if run_result.proved else 'failed'}")


    z3_dsl = Z3PythonicDSL()
    constraints = """
x = Nat("x")
y = Nat("y")
"""
    theorem = "x + y >= 0"
    print(z3_dsl.prove(constraints, theorem))
    constraints = """
x = NatVar() # This is a variable and locally scoped
y = NatVar() # This is a variable and locally scoped
z = Nat("z") # This is globally scoped
z_x_plus_y = z == x + y
"""
    theorem = "Implies(z_x_plus_y, Implies(y + x + z == 2*z, z - x - y == 0))"
    print(z3_dsl.prove(constraints, theorem))
    theorem = "IsMember(1, NatSet)"
    print(z3_dsl.prove(constraints, theorem))
    theorem = "IsMember(0, NatSet)"
    print(z3_dsl.prove(constraints, theorem))
    theorem = "IsMember(-1, NatSet)"
    print(z3_dsl.prove(constraints, theorem))
    theorem = "IsMember(-2, NatSet)"
    print(z3_dsl.prove(constraints, theorem))
    constraints = f"""
x = NatVar()
y = NatVar()
"""
    print(z3_dsl.prove(constraints, "x + y == y + x"))
    