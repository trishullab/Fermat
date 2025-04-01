from z3 import *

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
z3_pythonic_dsl_solver.add(ForAll(x, Implies(IsMember(x, NatSet), x >= 0)))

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

if __name__ == "__main__":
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
    theorem = "Implies(Implies(z_x_plus_y, y + x + z == 2*z), z - x - y == z)"
    print(z3_dsl.prove(constraints, theorem))
    theorem = "Not(IsMember(-1, NatSet))"
    print(z3_dsl.prove(constraints, theorem))