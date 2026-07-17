import numpy as np
import cupy as cp
import warp as wp
import kernels
import numba


class GPUMultigrid:
    def __init__(self, m, backend):
        self.m = m
        self.backend = backend

    # ---------------------------

    def apply_stencil(self, m, U, AU, mask):
        """Matrix-free operator application on GPU."""
        # ---- INTERIOR ----
        AU[1:m, 1:m] = ((8.0/3.0)*U[1:m, 1:m]
            - (1.0/3.0)*(
                U[0:m-1, 1:m] + U[2:m+1, 1:m] +
                U[1:m, 0:m-1] + U[1:m, 2:m+1] +
                U[0:m-1, 0:m-1] + U[2:m+1, 0:m-1] +
                U[0:m-1, 2:m+1] + U[2:m+1, 2:m+1]
            ))

        # ---- EDGES ----
        AU[0, 1:m] = ((4.0/3.0)*U[0, 1:m] - (1.0/6.0)*(U[0, 0:m-1] + U[0, 2:m+1]) - (1.0/3.0)*(U[1, 1:m] + U[1, 0:m-1] + U[1, 2:m+1]))
        AU[m, 1:m] = ((4.0/3.0)*U[m, 1:m] - (1.0/6.0)*(U[m, 0:m-1] + U[m, 2:m+1]) - (1.0/3.0)*(U[m-1, 1:m] + U[m-1, 0:m-1] + U[m-1, 2:m+1]))
        AU[1:m, 0] = ((4.0/3.0)*U[1:m, 0] - (1.0/6.0)*(U[0:m-1, 0] + U[2:m+1, 0]) - (1.0/3.0)*(U[1:m, 1] + U[0:m-1, 1] + U[2:m+1, 1]))
        AU[1:m, m] = ((4.0/3.0)*U[1:m, m] - (1.0/6.0)*(U[0:m-1, m] + U[2:m+1, m]) - (1.0/3.0)*(U[1:m, m-1] + U[0:m-1, m-1] + U[2:m+1, m-1]))

        # ---- CORNERS ----
        AU[0, 0] = (2.0/3.0)*U[0, 0] - (1.0/6.0)*(U[1, 0] + U[0, 1]) - (1.0/3.0)*U[1, 1]
        AU[m, 0] = (2.0/3.0)*U[m, 0] - (1.0/6.0)*(U[m-1, 0] + U[m, 1]) - (1.0/3.0)*U[m-1, 1]
        AU[0, m] = (2.0/3.0)*U[0, m] - (1.0/6.0)*(U[1, m] + U[0, m-1]) - (1.0/3.0)*U[1, m-1]
        AU[m, m] = (2.0/3.0)*U[m, m] - (1.0/6.0)*(U[m-1, m] + U[m, m-1]) - (1.0/3.0)*U[m-1, m-1]

        # Enforce Dirichlet identity rows
        AU[mask] = U[mask]

    def smooth_jacobi_cupy(self, m, U, F, mask, g, AU, omega=0.8, iters=4):
        for _ in range(iters):
            self.apply_stencil(m, U, AU, mask)
            R = F - AU
            Dinv = 3.0 / 8.0 
            U += omega * Dinv * R
            U[mask] = g[mask]

    def compute_residual_cupy(self, m, U, F, R, mask):
        self.apply_stencil(m, U, R, mask)
        R[:] = F - R
        R[mask] = 0.0

    def restrict_cupy(self, Rf):
        nc = (Rf.shape[0] + 1) // 2
        Rc = cp.zeros((nc, nc), dtype=Rf.dtype)
        Rc += Rf[::2, ::2]
        Rc[:-1, :] += 0.5 * Rf[1::2, ::2]; Rc[1:, :] += 0.5 * Rf[1::2, ::2]
        Rc[:, :-1] += 0.5 * Rf[::2, 1::2]; Rc[:, 1:] += 0.5 * Rf[::2, 1::2]
        Rc[:-1, :-1] += 0.25 * Rf[1::2, 1::2]; Rc[1:, :-1] += 0.25 * Rf[1::2, 1::2]
        Rc[:-1, 1:] += 0.25 * Rf[1::2, 1::2]; Rc[1:, 1:] += 0.25 * Rf[1::2, 1::2]
        return Rc

    def prolong_cupy(self, Uc):
        nc = Uc.shape[0]
        nf = 2*(nc-1) + 1
        Uf = cp.zeros((nf, nf), dtype=Uc.dtype)
        Uf[::2, ::2] = Uc
        Uf[1::2, ::2] = 0.5*(Uc[:-1, :] + Uc[1:, :])
        Uf[::2, 1::2] = 0.5*(Uc[:, :-1] + Uc[:, 1:])
        Uf[1::2, 1::2] = 0.25*(Uc[:-1, :-1] + Uc[1:, :-1] + Uc[:-1, 1:] + Uc[1:, 1:])
        return Uf

    def v_cycle_cupy(self, levels, l):
        lvl = levels[l]
        if lvl["m"] <= 4:
            self.smooth_jacobi_cupy(lvl["m"], lvl["U"], lvl["F"], lvl["mask"], lvl["g"], lvl["AU"], iters=30)
            return

        self.smooth_jacobi_cupy(lvl["m"], lvl["U"], lvl["F"], lvl["mask"], lvl["g"], lvl["AU"], iters=4)
        self.compute_residual_cupy(lvl["m"], lvl["U"], lvl["F"], lvl["R"], lvl["mask"])

        coarse = levels[l+1]
        coarse["F"][:] = self.restrict_cupy(lvl["R"])
        coarse["F"][coarse["mask"]] = 0.0
        coarse["U"].fill(0.0)

        self.v_cycle_cupy(levels, l+1)

        corr = self.prolong_cupy(coarse["U"])
        corr[lvl["mask"]] = 0.0
        lvl["U"] += corr
        self.smooth_jacobi_cupy(lvl["m"], lvl["U"], lvl["F"], lvl["mask"], lvl["g"], lvl["AU"], iters=4)

    def build_levels_cupy(self, F0, mask0, g0):
        levels = []
        curr_F, curr_mask, curr_g = F0, mask0, g0
        curr_m = curr_F.shape[0] - 1
        while True:
            levels.append({
                "m": curr_m, "U": cp.zeros_like(curr_F), "F": curr_F.copy(),
                "R": cp.zeros_like(curr_F), "mask": curr_mask, "g": curr_g, "AU": cp.zeros_like(curr_F)
            })
            if curr_m <= 4: break
            curr_mask = curr_mask[::2, ::2].copy()
            curr_g = curr_g[::2, ::2].copy()
            curr_m //= 2
            curr_F = cp.zeros((curr_m+1, curr_m+1), dtype=F0.dtype)
        return levels

    # ---------------------------

    def build_levels_warp(self, F_np, mask_np, g_np):
        """Downsample on CPU during initialization, upload to Warp natively."""
        levels = []
        curr_m = F_np.shape[0] - 1
        
        while True:
            n = curr_m + 1
            # Push to Warp directly
            levels.append({
                "m": curr_m,
                "U": wp.zeros((n, n), dtype=wp.float32, device="cuda"),
                "U_new": wp.zeros((n, n), dtype=wp.float32, device="cuda"),
                "F": wp.array(F_np, dtype=wp.float32, device="cuda"),
                "R": wp.zeros((n, n), dtype=wp.float32, device="cuda"),
                "mask": wp.array(mask_np, dtype=wp.bool, device="cuda"),
                "g": wp.array(g_np, dtype=wp.float32, device="cuda")
            })
            if curr_m <= 4: break
            
            # Subsample arrays on CPU for the next level
            mask_np = mask_np[::2, ::2].copy()
            g_np = g_np[::2, ::2].copy()
            curr_m //= 2
            F_np = np.zeros((curr_m + 1, curr_m + 1), dtype=np.float32)
            
        return levels

    def smooth_jacobi_warp(self, lvl, iters=4, omega=0.8):
        for _ in range(iters):
            wp.launch(
                kernels.jacobi_stencil_kernel,
                dim=(lvl["m"] + 1, lvl["m"] + 1),
                inputs=[lvl["U"], lvl["F"], lvl["mask"], lvl["g"], lvl["U_new"], lvl["m"], omega]
            )
            # Swap Warp array references correctly
            lvl["U"], lvl["U_new"] = lvl["U_new"], lvl["U"]

    def v_cycle_warp(self, levels, l):
        lvl = levels[l]
        if lvl["m"] <= 4:
            self.smooth_jacobi_warp(lvl, iters=30)
            return

        # Pre-smooth
        self.smooth_jacobi_warp(lvl, iters=4)
        
        coarse = levels[l+1]
        
        # Fused Compute Residual + Restrict
        wp.launch(
            kernels.restrict_fused_kernel,
            dim=(coarse["m"] + 1, coarse["m"] + 1),
            inputs=[
                lvl["U"], lvl["F"], lvl["mask"], 
                coarse["F"], coarse["mask"], 
                coarse["m"] + 1, lvl["m"]
            ]
        )
        
        coarse["U"].fill_(0.0)

        # Recursion
        self.v_cycle_warp(levels, l+1)

        # Prolong and correct (Adds coarse U directly to fine U)
        wp.launch(
            kernels.prolong_add_kernel,
            dim=(lvl["m"] + 1, lvl["m"] + 1),
            inputs=[coarse["U"], lvl["U"], lvl["mask"], lvl["m"] + 1]
        )
        
        # Post-smooth
        self.smooth_jacobi_warp(lvl, iters=4)

    def solve_multigrid(self, F_cpu, dirichlet_cpu, g_cpu, max_cycles=50, tol = 5e-2): # Tolerance ~ 5%
        n = self.m + 1
        
        if self.backend == "GPU(warp)":
            # Ingest cleanly from CPU
            F_np = F_cpu.reshape(n, n).astype(np.float32)
            mask_np = dirichlet_cpu.reshape(n, n).astype(bool)
            g_np = g_cpu.reshape(n, n).astype(np.float32)

            levels = self.build_levels_warp(F_np, mask_np, g_np)
            lvl = levels[0]
            
            for _ in range(max_cycles):
                self.v_cycle_warp(levels, 0)
                
                wp.launch(
                    kernels.compute_residual_kernel,
                    dim=(lvl["m"] + 1, lvl["m"] + 1),
                    inputs=[lvl["U"], lvl["F"], lvl["mask"], lvl["R"], lvl["m"]]
                )
                res_norm = cp.linalg.norm(cp.asarray(lvl["R"], copy=False))
                
                if res_norm < tol:
                    print(f"\nNumber of cycles: {_}, residual: {res_norm}\n")
                    
                    break
            
            # Return cleanly to CPU
            return levels[0]["U"].numpy().reshape(-1)
        
        elif self.backend == "GPU(cupy)":    
            """Entry point: Handles CPU -> GPU -> CPU."""
            n = self.m + 1
            Fg = cp.asarray(F_cpu.reshape(n, n), dtype=cp.float32)
            maskg = cp.asarray(dirichlet_cpu.reshape(n, n), dtype=cp.bool_)
            gg = cp.asarray(g_cpu.reshape(n, n), dtype=cp.float32)

            levels = self.build_levels_cupy(Fg, maskg, gg)
            lvl = levels[0]
            
            for _ in range(max_cycles):
                self.v_cycle_cupy(levels, 0)
                
                self.compute_residual_cupy(lvl["m"], lvl["U"], lvl["F"], lvl["R"], lvl["mask"])
                res_norm = cp.linalg.norm(lvl["R"])
                
                if res_norm < tol:
                    print(f"\nNumber of cycles: {_}, residual: {res_norm}\n")
                    
                    break
            
            # Return cleanly to CPU
            return cp.asnumpy(levels[0]["U"]).reshape(-1)



class MatrixFreeSolvers:
    def __init__(self, mesh, backend):
        self.mesh = mesh
        self.backend = backend

    def apply_K(self, m, u, Ke, y):
        @numba.njit
        def apply_K(m, u, Ke, y):
            y[:] = 0
            stride = m + 1

            k0 = Ke[0]
            k1 = Ke[1]
            k2 = Ke[2]
            k3 = Ke[3]

            for e in range(m*m):

                ex = e % m
                ey = e // m

                n0 = ey*stride + ex
                n1 = n0 + 1
                n3 = n0 + stride
                n2 = n3 + 1

                u0 = u[n0]
                u1 = u[n1]
                u2 = u[n2]
                u3 = u[n3]

                y[n0] += k0[0]*u0 + k0[1]*u1 + k0[2]*u2 + k0[3]*u3
                y[n1] += k1[0]*u0 + k1[1]*u1 + k1[2]*u2 + k1[3]*u3
                y[n2] += k2[0]*u0 + k2[1]*u1 + k2[2]*u2 + k2[3]*u3
                y[n3] += k3[0]*u0 + k3[1]*u1 + k3[2]*u2 + k3[3]*u3
            
            return y
        return apply_K(m, u, Ke, y)

    @staticmethod
    @numba.njit
    def build_diag(m, Ke):
        stride = m + 1

        diag = np.zeros(stride**2)

        for e in range(m*m):

            ex = e % m
            ey = e // m

            n0 = ey*stride + ex
            n1 = n0 + 1
            n3 = n0 + stride
            n2 = n3 + 1

            diag[n0] += Ke[0,0]
            diag[n1] += Ke[1,1]
            diag[n2] += Ke[2,2]
            diag[n3] += Ke[3,3]

        return diag

    @staticmethod
    @numba.njit
    def apply_K_free(m, p, Ke, free, u_full, y):
        # rebuild full vector
        u_full[:] = 0.0
        for i in range(len(free)):
            u_full[free[i]] = p[i]

        y[:] = 0.0
        stride = m + 1

        for e in range(m*m):

            ex = e % m
            ey = e // m

            n0 = ey*stride + ex
            n1 = n0 + 1
            n3 = n0 + stride
            n2 = n3 + 1

            u0 = u_full[n0]
            u1 = u_full[n1]
            u2 = u_full[n2]
            u3 = u_full[n3]

            v0 = Ke[0,0]*u0 + Ke[0,1]*u1 + Ke[0,2]*u2 + Ke[0,3]*u3
            v1 = Ke[1,0]*u0 + Ke[1,1]*u1 + Ke[1,2]*u2 + Ke[1,3]*u3
            v2 = Ke[2,0]*u0 + Ke[2,1]*u1 + Ke[2,2]*u2 + Ke[2,3]*u3
            v3 = Ke[3,0]*u0 + Ke[3,1]*u1 + Ke[3,2]*u2 + Ke[3,3]*u3

            y[n0] += v0
            y[n1] += v1
            y[n2] += v2
            y[n3] += v3

        return y[free]

    def cg_matrixfree(self, Ke, Ff, free):
        m = self.mesh.m
        max_iter = 5000
        tol = 1e-8

        n = len(free)

        x = np.zeros(n)
        r = Ff.copy()
        p = r.copy()

        u_full = np.zeros(self.mesh.n_nodes)
        y = np.zeros(self.mesh.n_nodes)

        rs_old = r @ r

        for _ in range(max_iter):

            Ap = self.apply_K_free(m, p, Ke, free, u_full, y)

            alpha = rs_old / (p @ Ap)

            x += alpha * p
            r -= alpha * Ap

            rs_new = r @ r
            if np.sqrt(rs_new) < tol:
                break

            p = r + (rs_new/rs_old)*p
            rs_old = rs_new

        return x

    def pcg_matrixfree(self, Ke, Ff, free, M_inv):
        m = self.mesh.m
        max_iter = 5000
        tol = 1e-8

        n = len(free)

        x = np.zeros(n)
        r = Ff.copy()

        z = M_inv * r
        p = z.copy()

        u_full = np.zeros(self.mesh.n_nodes)
        y = np.zeros(self.mesh.n_nodes)

        rz_old = r @ z

        for _ in range(max_iter):

            Ap = self.apply_K_free(m, p, Ke, free, u_full, y)

            alpha = rz_old / (p @ Ap)

            x += alpha * p
            r -= alpha * Ap

            z = M_inv * r

            rz_new = r @ z

            if rz_new < tol**2:
                break

            beta = rz_new / rz_old

            p = z + beta * p

            rz_old = rz_new

        return x

    # ---------------------------
    # ----- STENCIL METHODS -----
    # ---------------------------


    @staticmethod
    @numba.njit
    def apply_stencil(dirichlet, m, u, y):

        stride = m + 1

        for n in range(len(u)):

            if dirichlet[n]:
                continue

            i = n % stride
            j = n // stride

            acc = (8.0/3.0) * u[n]

            for dj in (-1,0,1):
                for di in (-1,0,1):

                    if di == 0 and dj == 0:
                        continue

                    ni = i + di
                    nj = j + dj

                    if ni < 0 or ni > m or nj < 0 or nj > m:
                        continue

                    nb = nj*stride + ni

                    acc -= (1/3) * u[nb]

            y[n] = acc

        return y

    @staticmethod
    @numba.njit
    def build_neighbor_maps(mesh_n_nodes, free, stride):
        node_to_free = -np.ones(mesh_n_nodes, dtype=np.int32)

        for k in range(free.shape[0]):
            node_to_free[free[k]] = k

        west  = -np.ones(free.shape[0], dtype=np.int32)
        east  = -np.ones(free.shape[0], dtype=np.int32)
        south = -np.ones(free.shape[0], dtype=np.int32)
        north = -np.ones(free.shape[0], dtype=np.int32)

        sw = -np.ones(free.shape[0], dtype=np.int32)
        se = -np.ones(free.shape[0], dtype=np.int32)
        nw = -np.ones(free.shape[0], dtype=np.int32)
        ne = -np.ones(free.shape[0], dtype=np.int32)

        for k in range(free.shape[0]):

            n = free[k]

            nb = n - 1
            if nb >= 0:
                west[k] = node_to_free[nb]

            nb = n + 1
            if nb < mesh_n_nodes:
                east[k] = node_to_free[nb]

            nb = n - stride
            if nb >= 0:
                south[k] = node_to_free[nb]

            nb = n + stride
            if nb < mesh_n_nodes:
                north[k] = node_to_free[nb]

            nb = n - stride - 1
            if nb >= 0:
                sw[k] = node_to_free[nb]

            nb = n - stride + 1
            if nb >= 0 and nb < mesh_n_nodes:
                se[k] = node_to_free[nb]

            nb = n + stride - 1
            if nb < mesh_n_nodes:
                nw[k] = node_to_free[nb]

            nb = n + stride + 1
            if nb < mesh_n_nodes:
                ne[k] = node_to_free[nb]

        return west, east, south, north, sw, se, nw, ne


    @staticmethod
    @numba.njit(parallel=True, fastmath=True)
    def apply_stencil_free(m, dirichlet, p, free,
                        west, east, south, north,
                        sw, se, nw, ne, I, J, y):

        stride = m + 1
        # y[:] = 0.0

        for k in numba.prange(p.shape[0]):

            n = free[k]
            if dirichlet[n]:
                continue

            i = I[k] # n % stride
            j = J[k] # n // stride

            acc = 0
            pk = p[k]

            # ---------- SW quadrant ----------
            if i > 0 and j > 0:

                acc += (2/3) * pk

                jnb = south[k]
                if jnb != -1:
                    acc -= (1/6) * p[jnb]

                jnb = west[k]
                if jnb != -1:
                    acc -= (1/6) * p[jnb]

                jnb = sw[k]
                if jnb != -1:
                    acc -= (1/3) * p[jnb]

            # ---------- SE quadrant ----------
            if i < m and j > 0:

                acc += (2/3) * pk

                jnb = south[k]
                if jnb != -1:
                    acc -= (1/6) * p[jnb]

                jnb = east[k]
                if jnb != -1:
                    acc -= (1/6) * p[jnb]

                jnb = se[k]
                if jnb != -1:
                    acc -= (1/3) * p[jnb]

            # ---------- NW quadrant ----------
            if i > 0 and j < m:

                acc += (2/3) * pk

                jnb = north[k]
                if jnb != -1:
                    acc -= (1/6) * p[jnb]

                jnb = west[k]
                if jnb != -1:
                    acc -= (1/6) * p[jnb]

                jnb = nw[k]
                if jnb != -1:
                    acc -= (1/3) * p[jnb]

            # ---------- NE quadrant ----------
            if i < m and j < m:

                acc += (2/3) * pk

                jnb = north[k]
                if jnb != -1:
                    acc -= (1/6) * p[jnb]

                jnb = east[k]
                if jnb != -1:
                    acc -= (1/6) * p[jnb]

                jnb = ne[k]
                if jnb != -1:
                    acc -= (1/3) * p[jnb]

            y[k] = acc

        return y 

    def stencil_matrixfree(self, Ff, free, dirichlet):
        m = self.mesh.m
        stride = m + 1
        max_iter = 5000
        tol = 1e-8

        n = len(free)

        x = np.zeros(n)
        r = Ff.copy()
        p = r.copy()
        y = np.zeros(len(free))

        rs_old = r @ r
        west, east, south, north, sw, se, nw, ne = self.build_neighbor_maps(self.mesh.n_nodes, free, stride)
        I = free % stride
        J = free // stride

        for _ in range(max_iter):

            Ap = self.apply_stencil_free(m, dirichlet, p, free,
                            west, east, south, north,
                            sw, se, nw, ne, I, J, y)

            alpha = rs_old / (p @ Ap)

            x += alpha * p
            r -= alpha * Ap

            rs_new = r @ r
            if rs_new < tol**2:
                break

            p = r + (rs_new/rs_old)*p
            rs_old = rs_new

        return x


    @staticmethod
    @numba.njit
    def apply_stencil_ghost(m, U, Y):
        
        # U shape = (m+3, m+3)
        # Y shape = (m+3, m+3)

        for j in range(1, m+2):
            for i in range(1, m+2):

                Y[i,j] = (
                    (8.0/3.0) * U[i,j]

                    - (1/3) * (
                        U[i-1,j] + U[i+1,j] +
                        U[i,j-1] + U[i,j+1]
                    )

                    - (1/3) * (
                        U[i-1,j-1] + U[i+1,j-1] +
                        U[i-1,j+1] + U[i+1,j+1]
                    )
                )

    def stencil_matrixfree_grid_ghost(self, F, dirichlet):

        m = self.mesh.m
        n = m + 1

        max_iter = 5000
        tol = 1e-8

        # ---- reshape ONCE ----
        Fg = F.reshape((n, n))
        dirg = dirichlet.reshape((n, n))

        X = np.zeros((n, n))
        R = Fg.copy()
        P = R.copy()

        # enforce Dirichlet
        R[dirg] = 0.0
        P[dirg] = 0.0

        # padded grid
        U = np.zeros((m+3, m+3))
        Y = np.zeros((m+3, m+3))
        

        rs_old = np.sum(R * R)

        for _ in range(max_iter):

            U[1:m+2, 1:m+2] = P
            self.apply_stencil_ghost(m, U, Y)
            AP = Y[1:m+2, 1:m+2]

            denom = np.sum(P * AP)

            if denom == 0:
                break

            alpha = rs_old / denom

            X += alpha * P
            R -= alpha * AP

            # enforce Dirichlet EVERY iteration
            R[dirg] = 0.0

            rs_new = np.sum(R * R)
            if rs_new < tol**2:
                break

            P = R + (rs_new / rs_old) * P

            # enforce Dirichlet again
            P[dirg] = 0.0

            rs_old = rs_new
        
        # self.apply_stencil_grid_interior.parallel_diagnostics(level=4)
        return X.reshape(-1)   # or just return X if you want


    @staticmethod
    @numba.njit(parallel=True, fastmath=True)
    def apply_stencil_grid(m, P, AP):
        """
        P, AP: shape (m+1, m+1)
        """

        for j in numba.prange(m+1):
            for i in range(m+1):

                acc = 0.0
                pk = P[i, j]

                # ---- INTERIOR ----
                if 0 < i < m and 0 < j < m:
                    acc = (8.0/3.0) * pk

                    acc -= (1.0/3.0) * (
                        P[i-1,j] + P[i+1,j] +
                        P[i,j-1] + P[i,j+1] +
                        P[i-1,j-1] + P[i+1,j-1] +
                        P[i-1,j+1] + P[i+1,j+1]
                    )

                # ---- EDGE ----
                elif (i == 0 and 0 < j < m):
                    acc = (4.0/3.0) * pk

                    acc -= (1.0/6.0) * (P[i,j-1] + P[i,j+1])
                    acc -= (1.0/3.0) * (
                        P[i+1,j] +
                        P[i+1,j-1] + P[i+1,j+1]
                    )

                elif (i == m and 0 < j < m):
                    acc = (4.0/3.0) * pk

                    acc -= (1.0/6.0) * (P[i,j-1] + P[i,j+1])
                    acc -= (1.0/3.0) * (
                        P[i-1,j] +
                        P[i-1,j-1] + P[i-1,j+1]
                    )

                elif (j == 0 and 0 < i < m):
                    acc = (4.0/3.0) * pk

                    acc -= (1.0/6.0) * (P[i-1,j] + P[i+1,j])
                    acc -= (1.0/3.0) * (
                        P[i,j+1] +
                        P[i-1,j+1] + P[i+1,j+1]
                    )

                elif (j == m and 0 < i < m):
                    acc = (4.0/3.0) * pk

                    acc -= (1.0/6.0) * (P[i-1,j] + P[i+1,j])
                    acc -= (1.0/3.0) * (
                        P[i,j-1] +
                        P[i-1,j-1] + P[i+1,j-1]
                    )

                # ---- CORNERS ----
                elif (i == 0 and j == 0):
                    acc = (2.0/3.0) * pk
                    acc -= (1.0/6.0) * (P[i+1,j] + P[i,j+1])
                    acc -= (1.0/3.0) * P[i+1,j+1]

                elif (i == m and j == 0):
                    acc = (2.0/3.0) * pk
                    acc -= (1.0/6.0) * (P[i-1,j] + P[i,j+1])
                    acc -= (1.0/3.0) * P[i-1,j+1]

                elif (i == 0 and j == m):
                    acc = (2.0/3.0) * pk
                    acc -= (1.0/6.0) * (P[i+1,j] + P[i,j-1])
                    acc -= (1.0/3.0) * P[i+1,j-1]

                elif (i == m and j == m):
                    acc = (2.0/3.0) * pk
                    acc -= (1.0/6.0) * (P[i-1,j] + P[i,j-1])
                    acc -= (1.0/3.0) * P[i-1,j-1]

                AP[i, j] = acc
        
        return AP

    def stencil_matrixfree_grid(self, F, dirichlet): 
        m = self.mesh.m 
        n = m + 1
        max_iter = 5000 
        tol = 1e-8 

        # ---- reshape ONCE ---- 
        Fg = F.reshape((n, n)) 
        dirg = dirichlet.reshape((n, n)) 
        X = np.zeros((n, n)) 
        R = Fg.copy() 
        P = R.copy() 
        AP = np.zeros((n, n)) 

        # enforce Dirichlet 
        R[dirg] = 0.0 
        P[dirg] = 0.0 
        rs_old = np.sum(R * R) 
        for _ in range(max_iter): 
            self.apply_stencil_grid(m, P, AP) 
            denom = np.sum(P * AP) 
            if denom == 0: 
                break 
            alpha = rs_old / denom 
            X += alpha * P 
            R -= alpha * AP 
            
            # enforce Dirichlet EVERY iteration 
            R[dirg] = 0.0 
            rs_new = np.sum(R * R) 
            if rs_new < tol**2: 
                break 
            P = R + (rs_new / rs_old) * P 
            # enforce Dirichlet again 
            P[dirg] = 0.0 
            rs_old = rs_new
        
        return X.reshape(-1) # or just return X if you want


    @staticmethod
    @numba.njit(parallel=True, fastmath=True)
    def apply_stencil_grid_interior(m, P, AP):
        """
        P, AP: shape (m+1, m+1)
        """

        for idx in numba.prange((m-1)**2):

            i = idx % (m-1) + 1
            j = idx // (m-1) + 1
            
            acc = 0.0

            # ---- INTERIOR ----
            acc = (8.0/3.0) * P[i, j]

            acc -= (1.0/3.0) * (
                P[i-1,j] + P[i+1,j] +
                P[i,j-1] + P[i,j+1] +
                P[i-1,j-1] + P[i+1,j-1] +
                P[i-1,j+1] + P[i+1,j+1]
            )

            AP[i, j] = acc

    @staticmethod
    @numba.njit(parallel=True, fastmath=True)
    def apply_stencil_grid_exterior(m, P, AP):
        """
        P, AP: shape (m+1, m+1)
        """

        # ---- EDGEs ----

        for j in numba.prange(1,m):
            
            acc = 0.0
            
            acc = (4.0/3.0) * P[0, j]
            
            acc -= (1.0/6.0) * (P[0,j-1] + P[0,j+1])
            acc -= (1.0/3.0) * (
                P[1,j] +
                P[1,j-1] + P[1,j+1]
            )
            
            AP[0, j] = acc

            acc = 0.0
            
            acc = (4.0/3.0) * P[m,j]
            
            acc -= (1.0/6.0) * (P[m,j-1] + P[m,j+1])
            acc -= (1.0/3.0) * (
                P[m-1,j] +
                P[m-1,j-1] + P[m-1,j+1]
            )
            
            AP[m, j] = acc

        for i in numba.prange(1,m):
            
            acc = 0.0
            
            acc = (4.0/3.0) * P[i, 0]
            
            
            acc -= (1.0/6.0) * (P[i-1,0] + P[i+1,0])
            acc -= (1.0/3.0) * (
                P[i,1] +
                P[i-1,1] + P[i+1,1]
            )
            AP[i, 0] = acc

            acc = 0.0
            
            acc = (4.0/3.0) * P[i,m]
            
            acc -= (1.0/6.0) * (P[i-1,m] + P[i+1,m])
            acc -= (1.0/3.0) * (
                P[i,m-1] +
                P[i-1,m-1] + P[i+1,m-1]
            )
            
            AP[i, m] = acc

        # ---- CORNERS ----
        for i in (0,m):
            for j in (0,m):
                acc = 0.0
                pk = P[i,j]
                
                if (i == 0 and j == 0):
                    acc = (2.0/3.0) * pk
                    acc -= (1.0/6.0) * (P[i+1,j] + P[i,j+1])
                    acc -= (1.0/3.0) * P[i+1,j+1]

                elif (i == m and j == 0):
                    acc = (2.0/3.0) * pk
                    acc -= (1.0/6.0) * (P[i-1,j] + P[i,j+1])
                    acc -= (1.0/3.0) * P[i-1,j+1]

                elif (i == 0 and j == m):
                    acc = (2.0/3.0) * pk
                    acc -= (1.0/6.0) * (P[i+1,j] + P[i,j-1])
                    acc -= (1.0/3.0) * P[i+1,j-1]

                elif (i == m and j == m):
                    acc = (2.0/3.0) * pk
                    acc -= (1.0/6.0) * (P[i-1,j] + P[i,j-1])
                    acc -= (1.0/3.0) * P[i-1,j-1]
                
                AP[i, j] = acc
        
        return AP

    def apply_stencil_grid_split(self,m,P,AP):
        self.apply_stencil_grid_interior(m,P,AP)
        
        self.apply_stencil_grid_exterior(m,P,AP)

        return AP

    @staticmethod
    def apply_stencil_grid_cupy(m,P,AP):
        
        # ---- INTERIOR ----
        
        AP[1:m, 1:m] = ((8.0/3.0) * P[1:m, 1:m] 
                        - (1.0/3.0) * (
                            P[0:m-1,1:m] + P[2:m+1,1:m] +
                            P[1:m,0:m-1] + P[1:m,2:m+1] +
                            P[0:m-1,0:m-1] + P[2:m+1,0:m-1] +
                            P[0:m-1,2:m+1] + P[2:m+1,2:m+1]
                        )
        )
        
        # ---- EDGES ----
        
        AP[0, 1:m] = ((4.0/3.0) * P[0, 1:m] 
                    -(1.0/6.0) * (P[0,0:m-1] + P[0,2:m+1])
                    -(1.0/3.0) * (
                        P[1,1:m] +
                        P[1,0:m-1] + P[1,2:m+1]
                    )
        )
        
        AP[m, 1:m] = ((4.0/3.0) * P[m, 1:m] 
                    -(1.0/6.0) * (P[m,0:m-1] + P[m,2:m+1])
                    -(1.0/3.0) * (
                        P[m-1,1:m] +
                        P[m-1,0:m-1] + P[m-1,2:m+1]
                    )
        )
        
        
        AP[1:m, 0] = ((4.0/3.0) * P[1:m, 0] 
                    -(1.0/6.0) * (P[0:m-1,0] + P[2:m+1,0])
                    -(1.0/3.0) * (
                        P[1:m,1] +
                        P[0:m-1,1] + P[2:m+1,1]
                    )
        )
        
        AP[1:m, m] = ((4.0/3.0) * P[1:m, m] 
                    -(1.0/6.0) * (P[0:m-1,m] + P[2:m+1,m])
                    -(1.0/3.0) * (
                        P[1:m,m-1] +
                        P[0:m-1,m-1] + P[2:m+1,m-1]
                    )
        )

        # ---- CORNERS ----
        
        AP[0,0] = ((2.0/3.0) * P[0,0] 
                   - (1.0/6.0) * (P[1,0] + P[0,1])
                   - (1.0/3.0) * P[1,1])
        
        AP[m,0] = ((2.0/3.0) * P[m,0] 
                   - (1.0/6.0) * (P[m-1,0] + P[m,1])
                   - (1.0/3.0) * P[m-1,1])
        
        AP[0,m] = ((2.0/3.0) * P[0,m] 
                   - (1.0/6.0) * (P[1,m] + P[0,m-1])
                   - (1.0/3.0) * P[1,m-1])
        
        AP[m,m] = ((2.0/3.0) * P[m,m] 
                   - (1.0/6.0) * (P[m-1,m] + P[m,m-1])
                   - (1.0/3.0) * P[m-1,m-1])
        
        return AP


    @staticmethod
    @numba.njit(parallel=True, fastmath=True)
    def apply_stencil_fused(m, P, AP):


        # ---- INTERIOR ----
        
        for idx in numba.prange((m-1)**2):

            i = idx % (m-1) + 1
            j = idx // (m-1) + 1
            acc = 0.0
            pk = P[i, j]

            acc = (8.0/3.0) * pk
            acc -= (1.0/3.0) * (
                P[i-1,j] + P[i+1,j] +
                P[i,j-1] + P[i,j+1] +
                P[i-1,j-1] + P[i+1,j-1] +
                P[i-1,j+1] + P[i+1,j+1]
            )
            AP[i, j] = acc
        
        # ------------------

        # ---- EDGES ----
        
        for i in numba.prange(1,m): 
            AP[i, 0] = ((4.0/3.0) * P[i, 0] 
                        -(1.0/6.0) * (P[i-1,0] + P[i+1,0])
                        -(1.0/3.0) * (
                            P[i,1] +
                            P[i-1,1] + P[i+1,1]
                        )
            )
            
            AP[i, m] = ((4.0/3.0) * P[i, m] 
                        -(1.0/6.0) * (P[i-1,m] + P[i+1,m])
                        -(1.0/3.0) * (
                            P[i,m-1] +
                            P[i-1,m-1] + P[i+1,m-1]
                        )
            )
    
        for j in numba.prange(1,m): # since only 1 update is needed over all j
            AP[0, j] = ((4.0/3.0) * P[0, j] 
                        -(1.0/6.0) * (P[0,j-1] + P[0,j+1])
                        -(1.0/3.0) * (
                            P[1,j] +
                            P[1,j-1] + P[1,j+1]
                        )
            )
            
            AP[m, j] = ((4.0/3.0) * P[m, j] 
                        -(1.0/6.0) * (P[m,j-1] + P[m,j+1])
                        -(1.0/3.0) * (
                            P[m-1,j] +
                            P[m-1,j-1] + P[m-1,j+1]
                        )
            )
        
        # ---------------

        # ---- CORNERS ----
        
        AP[0,0] = ((2.0/3.0) * P[0,0] 
                - (1.0/6.0) * (P[1,0] + P[0,1])
                - (1.0/3.0) * P[1,1])
        
        AP[m,0] = ((2.0/3.0) * P[m,0] 
                - (1.0/6.0) * (P[m-1,0] + P[m,1])
                - (1.0/3.0) * P[m-1,1])
        
        AP[0,m] = ((2.0/3.0) * P[0,m] 
                - (1.0/6.0) * (P[1,m] + P[0,m-1])
                - (1.0/3.0) * P[1,m-1])
        
        AP[m,m] = ((2.0/3.0) * P[m,m] 
                - (1.0/6.0) * (P[m-1,m] + P[m,m-1])
                - (1.0/3.0) * P[m-1,m-1])
        
        # -----------------
        
        return AP

    def stencil_matrixfree_grid_split(self, F, dirichlet):

        m = self.mesh.m
        n = m + 1

        max_iter = 5000
        tol = 1e-8

        # ---- reshape ONCE ----
        Fg = F.reshape((n, n))
        dirg = dirichlet.reshape((n, n))

        X = np.zeros((n, n))
        R = Fg.copy()
        P = R.copy()
        AP = np.empty((n, n))

        # enforce Dirichlet
        R[dirg] = 0.0
        P[dirg] = 0.0

        
        if self.backend in ("GPU(cupy)", "GPU(warp)"):
            print(self.backend)
            if self.backend == "GPU(warp)": print("WARP not valid for the chosen method, running CUPY")
            X = cp.asarray(X)
            R = cp.asarray(R)
            P = cp.asarray(P)
            AP = cp.asarray(AP)
            dirg = cp.asarray(dirg)
            rs_old = cp.sum(R * R)
            for _ in range(max_iter):
                
                self.apply_stencil_grid_cupy(m, P, AP)
                
                denom = cp.sum(P * AP)
                if denom.item() == 0:
                    break
                
                alpha = rs_old / denom
                
                X += alpha * P
                R -= alpha * AP
                
                R[dirg] = 0.0
                
                rs_new = cp.sum(R * R)
                if rs_new.item() < tol**2:
                    break
                
                P *= (rs_new / rs_old)
                P += R
                P[dirg] = 0.0
                rs_old = rs_new
            
            return cp.asnumpy(X).reshape(-1)
        
        
        elif self.backend == "CPU":
            rs_old = np.sum(R * R)
            for _ in range(max_iter):
                # self.apply_stencil_grid_split(m, P, AP)
                # self.apply_stencil_grid_uni(m, P, AP)
                self.apply_stencil_fused(m,P,AP)
                denom = np.sum(P * AP)
                
                if denom == 0:
                    break
                
                alpha = rs_old / denom
                
                X += alpha * P
                R -= alpha * AP
                
                # enforce Dirichlet EVERY iteration
                R[dirg] = 0.0
                
                rs_new = np.sum(R * R)
                if rs_new < tol**2:
                    break
                
                P = R + (rs_new / rs_old) * P
                
                # enforce Dirichlet again
                P[dirg] = 0.0
                rs_old = rs_new
            
            # self.apply_stencil_grid_interior.parallel_diagnostics(level=4)
            return X.reshape(-1)   # or just return X if you want
