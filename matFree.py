import numpy as np
import cupy as cp
import time

# importing modules
import mesh as mesh_module
import bc as bc_module
import shape as shape_module
import fem as fem_module
import solver_matFree
import post as post_module


def solve_poisson(case, backend="CPU", 
                    solve_type="StencilGridSplit", plot=True):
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
    method="MatrixFree"
    name = method + ", " + solve_type + ", " + f"m = {m}"
    fig_name = case["desc"]
    dirichlet_mask = case["dirichlet_mask"]
    
    
    
    t0 = time.time()
    mesh=mesh_module.UniformMesh2D(m)
    
    m=mesh.m
    xs = mesh.xs  # x-coordinates of nodes
    ys = mesh.ys  # y-coordinates of nodes
    node=mesh.node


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
        Ke, F = fem_module.assemble_load(mesh,s,shape,Neumann)
    
    elif backend in ("GPU(cupy)", "GPU(warp)") :
        Ke, F = fem_module.assemble_load_fast(mesh, s, shape, backend, Neumann=Neumann)
    
    else:
        raise ValueError("ERROR : backend value WRONG!!! \n"
                                "Linear solvers must be used only with CPU, or GPU." 
                                "\nValid options : \"CPU\", \"GPU(cupy)\", \"GPU(warp)\"")
    
    # -------------------------------------------------
    
    t3 = time.time()


    # -------------------------------------------------
    # Dirichlet boundary conditions (strong imposition)
    # -------------------------------------------------
    
    Dirichlet = bc_module.DirichletBoundary(mesh,backend)
    tsconvert = time.time()
    dirichlet = Dirichlet.convert_dirichlet(dirichlet_mask)
    tpconvert = time.time()
    U,free = Dirichlet.dirichlet_poisson_2d_matFree(dirichlet,gD)
    
    t4 = time.time()
    print(f"\n convert time : {tpconvert-tsconvert:.6f}\n")
    print(f"\n dirichl time : {t4-tpconvert:.6f}\n")


    # -------------------------------------------------
    # Solvers
    # -------------------------------------------------
    solver=solver_matFree.MatrixFreeSolvers(mesh, backend)
    
    # ----- Jacobi PCG -----
    
    if solve_type == "Jacobi":
        F -= solver.apply_K(m, U, Ke, np.zeros_like(U))
        Ff = F[free]
        diag = solver.build_diag(m,Ke)
        diag_free = diag[free]
        M_inv = 1.0/diag_free
        Ufree = solver.pcg_matrixfree(Ke, Ff, free, M_inv)
        U[free] = Ufree
    
    # ----------------------
    
    # ----- CG Only -----
    
    elif solve_type == "CGonly":
        F -= solver.apply_K(m, U, Ke, np.zeros_like(U))
        Ff = F[free]
        Ufree = solver.cg_matrixfree(Ke, Ff, free)
        U[free] = Ufree
    
    # ----------------------
    
    # ----- Stencil -----
    
    elif solve_type == "Stencil":
        F -= solver.apply_stencil(dirichlet, m, U, np.zeros_like(U))
        Ff = F[free]
        Ufree = solver.stencil_matrixfree(Ff, free, dirichlet)
        U[free] = Ufree
    
    # ----------------------
    
    # ----- Stencil Grid -----
    
    elif solve_type == "StencilGrid":
        F -= solver.apply_stencil(dirichlet, m, U, np.zeros_like(U))
        Ufree = solver.stencil_matrixfree_grid(F, dirichlet)
        U[free] = Ufree[free]
    
    # ----------------------
    
    # ----- Stencil Grid Split -----
    
    elif solve_type == "StencilGridSplit":
        F -= solver.apply_stencil(dirichlet, m, U, np.zeros_like(U))
        Ufree = solver.stencil_matrixfree_grid_split(F, dirichlet)
        U[free] = Ufree[free]
    
    # ----------------------
    
    # ----- Stencil Grid Ghost -----
    # NOTE: This ONLY works if all edges == Dirichlet
    
    elif solve_type == "StencilGridGhost":
        print("NOTE: This ONLY works if all edges == Dirichlet")
        F -= solver.apply_stencil(dirichlet, m, U, np.zeros_like(U))
        U = solver.stencil_matrixfree_grid_ghost(F, dirichlet)
    
    # ----------------------
    
    # ----- MultiGrid -----
    # NOTE: This ONLY works if m == 2**k, where k is an integer

    elif solve_type == "MultiGrid":
        mg = solver_matFree.GPUMultigrid(m, backend)
        
        # LIFTING (Modify RHS internally: F_interior = F - A_boundary * gD)
        n = m + 1
        Ug = cp.asarray(U.reshape(n, n), dtype=cp.float32) # Contains Dirichlet values
        Fg = cp.asarray(F.reshape(n, n), dtype=cp.float32)
        maskg = cp.asarray(dirichlet.reshape(n, n), dtype=cp.bool_)
        AU_temp = cp.zeros_like(Ug)

        # Compute A * g. Note: apply_stencil handles the Dirichlet rows via mask.
        mg.apply_stencil(m, Ug, AU_temp, maskg)
        
        # Subtract boundary contribution from RHS
        Fg -= AU_temp 
        F_adjusted = cp.asnumpy(Fg).reshape(-1)

        g_homog = np.zeros_like(U)
        U_solved_flat = mg.solve_multigrid(F_adjusted, dirichlet, g_homog, max_cycles=50, tol=5e-2)
        
        U[free] = U_solved_flat[free]
    # ----------------------
    
    else:
        print("ERROR: You haven't specified a valid solve_type for MATRIX FREE method!!!")
        raise ValueError(
            f"Invalid solve_type '{solve_type}'. "
            '''Valid options: Jacobi, CGonly, Stencil,
            StencilGrid, StencilGridSplit, StencilGridGhost, MultiGrid.'''
            "(Yes, this matters)"
        )
    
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
    import assembled
    
    s   = lambda x, y: np.zeros_like(x)
    gD  = lambda x, y: np.sin(np.pi*x)+np.sin(np.pi*y)
    gN  = lambda x, y: np.zeros_like(x)
    desc = "sin_pi_x_plus_sin_pi_y"
    
    plot = False
    backend = "GPU(warp)" # Valid options : "CPU", "GPU(cupy)", "GPU(warp)"
    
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
    
    ts = []
    
    
    Ugrid_assembled, timeVals_a = assembled.solve_poisson(case(16), backend="CPU",
                                                solve_type="Jacobi", plot=plot)
    
    Ugrid_matFree, timeVals_m = solve_poisson(case(16), backend=backend,
                    solve_type="MultiGrid", plot=plot)
    
    k = np.arange(14)
    M = 2**k
    print("----------------")
    print("\n\nMultiGrid+Stencil(GPU(warp))")
    for m in M:
        solve_type_assembled    = "Jacobi" # Choose what you wish
        solve_type_matFree      = "MultiGrid" # Choose what you wish
        
        Ugrid_assembled, timeVals_a = assembled.solve_poisson(case(m), backend="CPU",
                                                    solve_type=solve_type_assembled, plot=plot)
        
        Ugrid_matFree, timeVals_m = solve_poisson(case(m), backend="GPU(warp)",
                        solve_type=solve_type_matFree, plot=plot)
        # print("Ugrid_assembled-Ugrid_matFree \n",Ugrid_assembled-Ugrid_matFree)
        
        t = timeVals_a["ttot"]/timeVals_m["ttot"]
        ts.append(t)
        
        print("\n\ntimeVals_a/timeVals_m[ttot]: ", t, "\n\n")
        print("max(abs(Ugrid_assembled-Ugrid_matFree)) :",np.max(np.abs(Ugrid_assembled-Ugrid_matFree)))
        norm = abs(np.linalg.norm(Ugrid_assembled-Ugrid_matFree))
        print("||U_assembled - U_matFree|| = ", norm)
        print("percentageErr = ",np.linalg.norm(Ugrid_assembled - Ugrid_matFree) / np.linalg.norm(Ugrid_assembled))
    
    print(f"{ts}")
    