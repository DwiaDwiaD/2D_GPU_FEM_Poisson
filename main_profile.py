import main
import numpy as np

"""
This implementation supports multiple FEM solution strategies:

- Assembled vs Matrix-Free formulations
- Multiple Algorithms (MatrixFree, Naive Stencil, Grid Stencil, etc)
- Multiple iterative solvers (CG, Jacobi)
- Backend abstraction (CPU, GPU)

The goal is to enable direct performance and scalability comparisons.
"""

# only execute this when run as a script, not when imported
if __name__ == "__main__":
    RUN = main.RUN
    
    # ----- SETUP -----
    # Please change this region to Run what you need
    s  = lambda x,y: np.zeros_like(x)
    gD = lambda x,y: np.sin(np.pi*x)+np.sin(np.pi*y)
    gN = lambda x,y: np.zeros_like(x)
    desc = "sin_pi_x_plus_sin_pi_y"
    plot = True
    
    def dirichlet(i, j, m):
        return (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) |
            ((i == m//2) & (j == m//2))
        )
    
    def case(m):
        case = {
            "m"                 : m ,
            "s"                 : s ,
            "gD"                : gD ,
            "gN"                : gN ,
            "desc"              : desc ,
            "dirichlet_mask"    : dirichlet
        }
        return case
    
    methods = ["MatrixFree", "MatrixFree"] # What methods do you wish to RUN??
    backend = {
        "Assembled"     : "CPU",
        "MatrixFree"    : "GPU(warp)" #cupy also available
    }
    
    solve_type = {
        "Assembled"     : "Jacobi",
        "MatrixFree"    : "MultiGrid"
    }
    # -------------------
    
    print("\n\n----- FEM Method Comparison Benchmark -----\n")
    
    results = {}
    m = int(input("\n\nPlease Enter m (MUST be 2**integer): "))
    
    # -------------------
    
    print("# ----- PROFILING -----")
    for method in methods:
        # m must be of the form 2**k for MultiGrid!!!
        
        U, time = RUN(
            case(m),
            backend=backend[method],
            method=method,
            solve_type=solve_type[method],
            plot=plot
        )
        
        results[method] = (U, time)
    
    print("\nNOTE: methods run - ", methods)
    print("Please look at SETUP for more info")