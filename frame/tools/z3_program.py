from string import Template
from frame.tools.z3_helper import Z3ComposableDsl

class Z3Program: 
    def __init__(self, program, **kwargs): 
        self.program = program
        self.kwargs = kwargs
    
    def __str__(self): 
        z3_kwargs = {}
        for k, v in self.kwargs.items():
            if isinstance(v, tuple) and hasattr(v[0], 'to_z3'):
                obj, args = v[0], v[1:]
                z3_kwargs[k] = obj.to_z3(*args)
            elif hasattr(v, 'to_z3'):
                z3_kwargs[k] = v.to_z3()
            else:
                z3_kwargs[k] = v
        return Template(self.program).substitute(**z3_kwargs)
    
    def __call__(self): 
        return Z3ComposableDsl().run(self.__str__())