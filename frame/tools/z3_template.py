from frame.tools.z3_dsl import Z3Program

def _format_args(args):
    """Return a comma-separated string like 'x_0=a, x_1=b, …' for the given arguments."""
    return ", ".join(f"x_{i}={arg}" for i, arg in enumerate(args))


class Z3Template:
    """A template for Z3 programs."""
    def __init__(self, code: str, *args):
        self.code = code
        try:
            self.program = Z3Program.from_code(code)
        except Exception as e:
            print(f"Error parsing Z3 code: {e}")
            raise Exception(f"Error parsing Z3 code: {e}\nCode:\n{code}")
        self.args = args

    def __str__(self):
        return self.code

    def set_args(self, *args):
        """Set the arguments for the Z3 program."""
        self.args = args

    def run(self):
        """Run the Z3 program with the given arguments. Can only be run on predicates."""
        code = f"""
            params 0;
            bounded params 0;
            p_0 := Pred(
            {self.program.dsl()}
            );
            ReturnExpr None;
            ReturnPred p_0({_format_args([str(arg.to_z3()) for arg in self.args])});
        """
        return Z3Program.from_code(code).run()

