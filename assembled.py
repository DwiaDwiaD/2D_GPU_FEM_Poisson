import numpy as np
import time

# importing modules
import mesh as mesh_module
import post as post_module
import solver as solver_module
import bc as bc_module
import shape as shape_module
import fem as fem_module

def solve_poisson(case, backend="CPU", solve_type="Jacobi", plot=True):
    """
    Solves -Δu = s on the unit square [0,1]x[0,1]
    using Q1 (bilinear) finite elements on an m x m grid.
    
    Assumes every non-Dirichlet boundary is Neumann.
    
    Parameters
    ----------
    m : number of elements per direction
    s : source term function s(x,y)
    gD : Dirichlet boundary function
    gN : Neumann boundary flux function
    dirichlet_mask : function that returns True on Dirichlet boundary
    neumann_mask : (currently unused, Neumann bc is applied everywhere else)
    """

    # -------------------------------------------------
    # Mesh definition
    # -------------------------------------------------
    
    m   = case["m"]
    s   = case["s"]
    gD  = case["gD"]
    gN  = case["gN"]
    method = "Assembled"
    name = method + ", " + solve_type + ", " + f"m = {m}"
    # method = case["method"] # method = {Assembled/MatrixFree}
    fig_name = case["desc"]
    dirichlet_mask = case["dirichlet_mask"]
    
    
    t0 = time.time()
    mesh=mesh_module.UniformMesh2D(m)
    
    m=mesh.m
    xs = mesh.xs  # x-coordinates of nodes
    ys = mesh.ys  # y-coordinates of nodes


    # -------------------------------------------------
    # Reference element setup
    # -------------------------------------------------
    shape=shape_module.RefElement()
    t1 = time.time()


    # -------------------------------------------------
    # Element loop
    # -------------------------------------------------
    
    Neumann=bc_module.NeumannBoundary(gN,shape,mesh)
    t2 = time.time()


    # -------------------------------------------------
    # Global stiffness matrix & load vector
    # -------------------------------------------------
    
    if backend == "CPU":
        K,F=fem_module.assemble_poisson(mesh,s,shape,Neumann)
    
    elif backend in ("GPU(cupy)" , "GPU(warp)") :
        Ke, F = fem_module.assemble_load_fast(mesh, s, shape, backend, Neumann=Neumann)
        K = fem_module.assemble_K_fast(mesh, shape, Ke)
    
    else:
        raise ValueError("ERROR : backend value WRONG!!! \n"
                                "Linear solvers must be used only with CPU, or GPU." 
                                "\nValid options : \"CPU\", \"GPU(cupy)\", \"GPU(warp)\"")
    
    # -------------------------------------------------
    
    t3 = time.time()


    # -------------------------------------------------
    # Dirichlet boundary conditions (strong imposition)
    # -------------------------------------------------
    
    Dirichlet=bc_module.DirichletBoundary(mesh,backend)
    dirichlet=Dirichlet.convert_dirichlet(dirichlet_mask)
    U,free=Dirichlet.dirichlet_poisson_2d(dirichlet,K,F,gD)
    
    t4 = time.time()


    # -------------------------------------------------
    # Solvers
    # -------------------------------------------------
    
    # Solve reduced system
    Kff = K[free, :][:, free]
    Ff = F[free]
    
    solver=solver_module.LinearSolvers(backend)
    
    # if backend == "CPU":
    # ----- Direct Solver -----
    
    if solve_type=="Direct":
        Ufree=solver.dir_solve(Kff,Ff)
    
    # -------------------------
    
    # ------- CG Solver -------
    
    elif solve_type=="CGonly":
        Ufree=solver.cg_solve(Kff,Ff)
    
    # -------------------------
    
    # ----- Jacobi Solver -----
    
    elif solve_type=="Jacobi":
        Ufree=solver.jbp_solve(Kff,Ff)
    
    # -------------------------
    
    else:
        print("ERROR: You haven't specified a valid solve_type for ASSEMBLED method!!!")
        raise ValueError(
            f"Invalid solve_type '{solve_type}'. "
            "Valid options: Direct, CGonly, Jacobi. "
            "(Yes, this matters)"
        )
    
    U[free] = Ufree
    Ugrid = U.reshape((m + 1, m + 1))
    t5 = time.time()


    tsetup  = round(t1-t0, 8)
    tneuman = round(t2-t1, 8)
    tassem  = round(t3-t2, 8)
    tdirich = round(t4-t3, 8)
    tsolve  = round(t5-t4, 8)
    ttot    = round(t5-t0, 8)
    
    timeVals = {
        "tsetup"    : tsetup,
        "tneuman"   : tneuman,
        "tassem"    : tassem,
        "tdirich"   : tdirich,
        "tsolve"    : tsolve,
        "ttot"      : ttot
    }
    
    print(f"Mesh resolution {m}*{m}\n"
        f"process        time\n" 
        f"tsetup      {tsetup:.6f}\n"
        f"tneuman     {tneuman:.6f}\n"
        f"tassem      {tassem:.6f}\n" 
        f"tdirich     {tdirich:.6f}\n" 
        f"tsolve      {tsolve:.6f}\n" 
        f"ttot        {ttot:.6f}\n")

    # -------------------------------------------------
    # Plotting
    # -------------------------------------------------
    
    post=post_module.PostPoisson2D(Ugrid,xs,ys,fig_name,name)
    if plot:
        post.plot_poisson_2d()
        
    return Ugrid, timeVals




if __name__ == "__main__":
    # only execute this when run as a script, not when imported
    
    s   = lambda x, y: np.zeros_like(x)
    gD  = lambda x, y: np.sin(np.pi*x)+np.sin(np.pi*y)
    gN  = lambda x, y: np.zeros_like(x)
    desc = "sin_pi_x_plus_sin_pi_y"
    
    plot = False
    backend = "GPU(cupy)"# Valid options : "CPU", "GPU(cupy)"
    
    dirichlet = lambda j, i, m: (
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
    
    solve_type="Jacobi"     # Valid Options : "Direct", "Jacobi", "CGonly"
    
    for m in [5,10,20,50,100,200,400,800,1600]:
        
        Ugrid_assembled, timeVals = solve_poisson(case(m),backend=backend, 
                                        solve_type=solve_type, plot=plot)
        
        
        Ugrid_assembled, timeVals = solve_poisson(case(m),backend="CPU", 
                                        solve_type=solve_type, plot=plot)
        
