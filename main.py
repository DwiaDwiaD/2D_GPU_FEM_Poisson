import os
import matFree
import assembled
import numpy as np
from datetime import datetime

"""
This implementation supports multiple FEM solution strategies:

- Assembled vs Matrix-Free formulations
- Multiple Algorithms (MatrixFree, Naive Stencil, Grid Stencil, etc)
- Multiple iterative solvers (CG, Jacobi)
- Backend abstraction (CPU, GPU)

The goal is to enable direct performance and scalability comparisons.
"""

def RUN(case, method, backend="CPU", solve_type="Jacobi", plot=True):
    
    if method == "Assembled":
        return assembled.solve_poisson(case, backend=backend,
                                        solve_type=solve_type, plot=plot)
    
    elif method == "MatrixFree":
        return matFree.solve_poisson(case, backend=backend,
                                        solve_type=solve_type, plot=plot)
    
    else:
        raise ValueError(f"Invalid method '{method}'"
                            "Valid methods : Assembled, MatrixFree")


# only execute this when run as a script, not when imported
if __name__ == "__main__":
    
    # ----- SETUP -----
    # Please change this region to Run what you need
    s  = lambda x,y: np.zeros_like(x)
    gD = lambda x,y: np.sin(np.pi*x)+np.sin(np.pi*y)
    gN = lambda x,y: np.zeros_like(x)
    desc = "sin_pi_x_plus_sin_pi_y"
    plot = False
    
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
    
    speedups = []
    methods = ["Assembled", "MatrixFree", "MatrixFree"] # methods[0] must ALWAYS be Assembled !!!/whichever you wish to compare against
    backend = {
        "Assembled"     : "CPU",
        "MatrixFree"    : "GPU(warp)"
    }
    
    solve_type = {
        "Assembled"     : "Jacobi",
        "MatrixFree"    : "MultiGrid"
    }
    
    k = np.arange(14) # Please change it to whatever values you'd like!
    M = 2**k
    # -------------------
    
    # ----- Benchmark Sweep -----
    
    for method in methods:
        
        # ----- WARM UP -----
        
        print("\n\n----- WARM UP -----\n")
        m = 64 # random m chosen for WARM UP
        
        U, time = RUN(
            case(m),
            backend=backend[method],
            method=method,
            solve_type=solve_type[method],
            plot=plot
        )
        # -------------------
    
    print("\n\n----- FEM Method Comparison Benchmark -----\n")
    
    for m in M:
        results = {}
        for method in methods:
            # m must be of the form 2**k for MultiGrid!!!
            
            results[method] = (RUN(
                                case(m),
                                backend=backend[method],
                                method=method,
                                solve_type=solve_type[method],
                                plot=plot
                            ))
            
            # ----- Error computation -----
            
            U_a, time_a = results[methods[0]]
            U_m, time_m = results[method]
            
            diff = U_a - U_m
            
            max_err = np.max(np.abs(diff))
            l2_err  = np.linalg.norm(diff)
            rel_err = l2_err / np.linalg.norm(U_a)
            tspeedup= time_a["ttot"] / time_m["ttot"]
            speedups.append(tspeedup)
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # ----- Write rows (one per method) -----
            
            filename = f"Docs/results/results_{backend[method][:3]}.csv"
            
            write_header = not os.path.exists(filename)
            
            with open(filename, "a") as f:
                
                # ----- Header (only once) -----
                if write_header:
                    f.write(
                        "timestamp,m,backend,method,solver,"
                        "tsetup,tneuman,tassem,tdirich,tsolve,ttot,"
                        "max_err,l2_err,rel_err\n"
                    )
                solver = solve_type[method]
                
                f.write(
                    f"{timestamp},{m},{backend[method]},{method},{solver},"
                    f"{time['tsetup']},{time['tneuman']},{time['tassem']},"
                    f"{time['tdirich']},{time['tsolve']},{time['ttot']},"
                    f"{max_err},{l2_err},{rel_err}\n"
                )
            
                # ----- Console output (clean) -----
                print(f"\nm = {m}")
                print("max error :", max_err)
                print("L2 error  :", l2_err)
                print("rel error :", rel_err)
                print("tspeedup  :", tspeedup)
            
            if methods[0]!= method:
                filename2 = f"Docs/results/results_speedup.csv"
                
                write_header2 = not os.path.exists(filename2)
                
                with open(filename2, "a") as f2:
                    
                    # ----- Header (only once) -----
                    if write_header2:
                        f2.write(
                            "timestamp,backend_1,backend_2,solve_type_1,"
                            "solve_type_2,m,speedups\n"
                        )
                    
                    f2.write(
                        f"{timestamp},{backend[methods[0]]},{backend[method]},{solve_type[methods[0]]},"
                        f"{solve_type[method]},{m},{tspeedup}\n"
                    )