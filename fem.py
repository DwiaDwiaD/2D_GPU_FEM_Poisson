import numpy as np
import cupy as cp
import warp as wp
import cupyx.scipy.sparse as cpsp
import scipy.sparse as sp
import kernels
import time

def compute_element_matrix(mesh, shape):
    
    Ke = np.zeros((4,4))
    partial_Fe = np.zeros((2,2,4))
    detJ = (mesh.h/2)**2

    # Interior integration
    for k, xi in enumerate(shape.gp):
        for l, eta in enumerate(shape.gp):
            for a, (sx,sy) in enumerate(shape.signs):
                Na = shape.N(sx,sy,xi,eta)
                dNa = shape.dN(sx,sy,xi,eta)*(2/mesh.h)
                partial_Fe[k,l,a] = Na*detJ
                for b,(tx,ty) in enumerate(shape.signs):
                    dNb = shape.dN(tx,ty,xi,eta)*(2/mesh.h)
                    Ke[a,b] += dNa @ dNb * detJ
    
    return Ke, partial_Fe

def assemble_poisson(mesh, s, shape, Neumann=None):
    """
    mesh      : mesh object
    s         : source function
    shape     : object holding N, dN, gp, signs
    Neumann   : optional NeumannBoundary object (or function)
    """
    n_nodes = mesh.n_nodes
    F = np.zeros(n_nodes)
    

    Ke, partial_Fe = compute_element_matrix(mesh, shape)
    Fe = np.zeros(4)

    # done to reduce expensive cross-file function call
    m = mesh.m
    gp = shape.gp
    h = mesh.h
    hby2 = h/2
    node = mesh.node 
    
    rows = np.empty(16*m**2, dtype=int)
    cols = np.empty(16*m**2, dtype=int)
    valsK = np.empty(16*m**2)
    idx = 0

    for e in range(m**2):
            ex = e%m
            ey = e//m
            nodes = [node(ex,ey),
                        node(ex+1,ey),
                        node(ex+1,ey+1),
                        node(ex,ey+1)]
            
            Fe[:] = 0 # making sure to zero out the matrix before new step

            # Interior integration
            x0 = ex*h
            y0 = ey*h
            for k, xi in enumerate(gp):
                for l, eta in enumerate(gp):
                    x = x0 + (1+xi)*hby2
                    y = y0 + (1+eta)*hby2
                    
                    Fe += s(x,y)*partial_Fe[k,l]

            # Optional Neumann
            if Neumann is not None:
                Neumann.neumann_poisson_2d(Fe, ex, ey)

            # Assemble into global
            for a,A in enumerate(nodes):
                F[A] += Fe[a]
                for b,B in enumerate(nodes):
                    rows[idx] = A
                    cols[idx] = B
                    valsK[idx] = Ke[a,b]
                    idx += 1

    K = sp.coo_matrix((valsK,(rows,cols)), shape=(n_nodes,n_nodes)).tocsr()
    return K,F

def assemble_load(mesh, s, shape, Neumann=None):
    """
    mesh      : mesh object
    s         : source function
    shape     : object holding N, dN, gp, signs
    Neumann   : optional NeumannBoundary object (or function)
    """
    n_nodes = mesh.n_nodes
    F = np.zeros(n_nodes)
    

    Ke, partial_Fe = compute_element_matrix(mesh, shape)
    Fe = np.zeros(4)

    # done to reduce expensive cross-file function call
    m = mesh.m
    gp = shape.gp
    h = mesh.h
    hby2 = h/2
    node = mesh.node 

    for e in range(m**2):
        ex = e%m
        ey = e//m
        nodes = [node(ex,ey),
                    node(ex+1,ey),
                    node(ex+1,ey+1),
                    node(ex,ey+1)]
        
        Fe[:] = 0 # making sure to zero out the matrix before new step

        # Interior integration
        x0 = ex*h
        y0 = ey*h
        for k, xi in enumerate(gp):
            for l, eta in enumerate(gp):
                x = x0 + (1+xi)*hby2
                y = y0 + (1+eta)*hby2
                
                Fe += s(x,y)*partial_Fe[k,l]

        # Optional Neumann
        if Neumann is not None:
            Neumann.neumann_poisson_2d(Fe, ex, ey)

        # Assemble into global
        for a,A in enumerate(nodes):
            F[A] += Fe[a]
    
    return Ke, F

def compute_Fe_all(mesh, s, shape, EX, EY):
    m = mesh.m
    h = mesh.h
    h2 = h / 2

    Ke, partial_Fe = compute_element_matrix(mesh, shape)
    # Ke = cp.asarray(Ke)
    partial_Fe = cp.asarray(partial_Fe)

    x0 = EX * h
    y0 = EY * h

    Fe = cp.zeros((m, m, 4))

    for k, xi in enumerate(shape.gp):
        for l, eta in enumerate(shape.gp):
            x = x0 + (1 + xi) * h2
            y = y0 + (1 + eta) * h2

            val = s(x, y)
            if cp.isscalar(val):
                val = cp.full_like(x, val)  # MUST be vectorized

            Fe += val[..., None] * partial_Fe[k,l]

    return Fe, Ke

def assemble_F_from_Fe(mesh, Fe, EX, EY):
    m = mesh.m
    n_nodes = (m+1)*(m+1)

    F = cp.zeros(n_nodes)

    n0 = EY*(m+1) + EX
    n1 = n0 + 1
    n3 = n0 + (m+1)
    n2 = n3 + 1

    F[n0] += Fe[EX, EY, 0]
    F[n1] += Fe[EX, EY, 1]
    F[n2] += Fe[EX, EY, 2]
    F[n3] += Fe[EX, EY, 3]

    return F

def apply_neumann(F, mesh, Neumann):
    m = mesh.m

    if Neumann is None:
        return

    Fe = np.zeros(4)
    boundary_F = np.zeros(mesh.n_nodes)

    for ex in range(m):
        for ey in range(m):

            Fe[:] = 0

            nodes = [mesh.node(ex,ey),
                    mesh.node(ex+1,ey),
                    mesh.node(ex+1,ey+1),
                    mesh.node(ex,ey+1)]

            Neumann.neumann_poisson_2d(Fe, ex, ey)

            for a,A in enumerate(nodes):
                boundary_F[A] += Fe[a]

    F += cp.asarray(boundary_F)

def assemble_load_fast_cupy(mesh, s, shape, Neumann=None):
    m = mesh.m
    h = mesh.h
    ex = cp.arange(m)
    ey = cp.arange(m)
    
    EX, EY = cp.meshgrid(ex, ey, indexing='ij')
    Fe, Ke = compute_Fe_all(mesh, s, shape, EX, EY)

    F = assemble_F_from_Fe(mesh, Fe, EX, EY)

    if Neumann is not None:
        apply_neumann(F, mesh, Neumann)

    return Ke, cp.asnumpy(F)

def assemble_load_fast_warp(mesh, s, shape, Neumann=None):
    m = mesh.m
    h = mesh.h
    h2 = h / 2.0
    Ke, partial_Fe_np = compute_element_matrix(mesh, shape)
    
    # --- 1. PRE-COMPUTE SOURCE VALUES ---
    # Create 1D Gauss point coordinates for the elements
    ex = cp.arange(m)
    ey = cp.arange(m)
    gp = cp.array(shape.gp) # e.g., [-0.577..., 0.577...]
    
    # Calculate global X and Y for all Gauss points
    # Shape of X_1d / Y_1d becomes (m, 2)
    X_1d = ex[:, None] * h + (1.0 + gp[None, :]) * h2
    Y_1d = ey[:, None] * h + (1.0 + gp[None, :]) * h2
    
    # Broadcast to full 4D grids: shape (m, m, 2, 2)
    X_grid = cp.broadcast_to(X_1d[:, None, :, None], (m, m, 2, 2))
    Y_grid = cp.broadcast_to(Y_1d[None, :, None, :], (m, m, 2, 2))
    
    # Evaluate user's arbitrary source function in one shot
    S_values_cp = s(X_grid, Y_grid)
    if cp.isscalar(S_values_cp):
        S_values_cp = cp.full((m, m, 2, 2), S_values_cp, dtype=cp.float32)
    else:
        S_values_cp = S_values_cp.astype(cp.float32)

    # --- 2. ZERO-COPY TRANSFER TO WARP ---
    S_values_wp = wp.array(data=S_values_cp, copy=False)
    partial_Fe_wp = wp.array(data=cp.asarray(partial_Fe_np, dtype=cp.float32), copy=False)
    
    n_nodes = (m + 1) * (m + 1)
    F_cp = cp.zeros(n_nodes, dtype=cp.float32)
    F_wp = wp.array(data=F_cp, copy=False)

    # --- 3. EXECUTE ASSEMBLY KERNEL ---
    wp.launch(
        kernels.assemble_load_precomputed_kernel,
        dim=(m, m),
        inputs=[F_wp, partial_Fe_wp, S_values_wp, m]
    )
    
    # Apply Neumann if it exists (ideally, you'd vectorize this too!)
    if Neumann is not None:
        apply_neumann(F_cp, mesh, Neumann)

    return Ke, cp.asnumpy(F_cp)

def assemble_load_fast(mesh, s, shape, backend, Neumann=None):
    if backend == "GPU(cupy)":
        return assemble_load_fast_cupy(mesh, s, shape, Neumann=Neumann)
    
    elif backend == "GPU(warp)":
        return assemble_load_fast_warp(mesh, s, shape, Neumann=Neumann)

def build_connectivity(mesh):
    m = mesh.m

    ex = np.arange(m)
    ey = np.arange(m)
    EX, EY = np.meshgrid(ex, ey, indexing='ij')

    n0 = EY*(m+1) + EX
    n1 = n0 + 1
    n3 = n0 + (m+1)
    n2 = n3 + 1

    conn = np.stack([n0, n1, n2, n3], axis=-1)  # (m,m,4)

    return conn.reshape(-1, 4)  # (ne,4)

def build_coo_pattern(conn):
    # conn: (ne, 4)

    rows = np.repeat(conn, 4, axis=1)   # (ne,16)
    cols = np.tile(conn, (1,4))         # (ne,16)

    return rows.ravel(), cols.ravel()

def build_vals(Ke, ne):
    return np.tile(Ke.ravel(), ne)

def assemble_K_fast(mesh, shape, Ke):
    n_nodes = mesh.n_nodes
    ne = mesh.m * mesh.m

    # Ke, _ = compute_element_matrix(mesh, shape)

    conn = build_connectivity(mesh)
    rows, cols = build_coo_pattern(conn)
    vals = build_vals(Ke, ne)

    K = cpsp.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()

    return K.get()

def build_connectivity(mesh):
    m = mesh.m
    ex = cp.arange(m, dtype=cp.int32)
    ey = cp.arange(m, dtype=cp.int32)
    EX, EY = cp.meshgrid(ex, ey, indexing='ij')
    n0 = EY*(m+1) + EX
    n1 = n0 + 1
    n3 = n0 + (m+1)
    n2 = n3 + 1
    conn = cp.stack([n0, n1, n2, n3], axis=-1)
    return cp.reshape(conn, (-1, 4))

def build_coo_pattern(conn):
    # conn: (ne, 4)

    rows = cp.repeat(conn, 4, axis=1)   # (ne,16)
    cols = cp.tile(conn, (1,4))         # (ne,16)

    return cp.array(cp.ravel(rows), dtype=cp.int32), cp.array(cp.ravel(cols), dtype=cp.int32)

def build_vals(Ke, ne):
    return cp.tile(cp.ravel(Ke), ne)

def assemble_K_fast(mesh, shape, Ke):
    n_nodes = mesh.n_nodes
    ne = mesh.m * mesh.m

    # Ke, _ = compute_element_matrix(mesh, shape)
    Ke = cp.asarray(Ke)

    conn = build_connectivity(mesh)
    rows, cols = build_coo_pattern(conn)
    vals = build_vals(Ke, ne)

    K = cpsp.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()

    return K.get()