import z3

class Z3PythonicDSL(object):
    def __init__(self):
        self._base_template = """
z3_pythonic_dsl_solver = z3.Solver()

z3_pythonic_dsl_variable_map = {}

def Nat(name):
    global z3_pythonic_dsl_variable_map
    global z3_pythonic_dsl_solver
    if name in z3_pythonic_dsl_variable_map:
        return z3_pythonic_dsl_variable_map[name]
    n = z3.Int(name)
    z3_pythonic_dsl_solver.add(n >= 0)
    z3_pythonic_dsl_variable_map[name] = n
    return n

"""
        self._prove_template = """
if timeout is not None:
    z3_pythonic_dsl_solver.set(timeout=timeout)
z3_pythonic_dsl_solver.add(z3.Not({}))
z3_pythonic_dsl_result = z3_pythonic_dsl_solver.check()
"""

    def prove(self, contraints, theorem, timeout=None):
        full_code = self._base_template + contraints + self._prove_template.format(theorem)
        exec_locals = {
            "timeout": timeout
        }
        exec_globals = {
            "z3": z3,
            "z3_pythonic_dsl_result": None
        }
        exec(full_code, exec_globals, exec_locals)
        return exec_locals["z3_pythonic_dsl_result"] == z3.unsat

if __name__ == "__main__":
    z3_dsl = Z3PythonicDSL()
    theorem = z3.Bool("theorem")
    contraints = """
x = Nat("x")
y = Nat("y")
"""
    theorem = "x + y < 0"
    print(z3_dsl.prove(contraints, theorem))
