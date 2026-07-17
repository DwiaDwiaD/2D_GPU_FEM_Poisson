import numpy as np

class NeumannBoundary:
    
    def __init__(self,gN,shape,mesh):
        self.mesh=mesh
        self.gN=gN
        self.shape=shape
    
    def neumann_poisson_2d(self,Fe,ex,ey):
        gp = self.shape.gp
        m = self.mesh.m
        h = self.mesh.h
        signs = self.shape.signs
        N = self.shape.N
        gN = self.gN
        # Bottom edge
        if ey == 0:
            for xi in gp:
                eta = -1
                xg = (ex + 0.5 + 0.5 * xi) * h
                yg = 0
                q = gN(xg, yg)

                for a in [0, 1]:
                    sx, sy = signs[a]
                    Fe[a] += q * N(sx, sy, xi, eta) * (h / 2)

        # Right edge
        if ex == m - 1:
            for eta in gp:
                xi = 1
                xg = 1
                yg = (ey + 0.5 + 0.5 * eta) * h
                q = gN(xg, yg)

                for a in [1, 2]:
                    sx, sy = signs[a]
                    Fe[a] += q * N(sx, sy, xi, eta) * (h / 2)

        # Top edge
        if ey == m - 1:
            for xi in gp:
                eta = 1
                xg = (ex + 0.5 + 0.5 * xi) * h
                yg = 1
                q = gN(xg, yg)

                for a in [2, 3]:
                    sx, sy = signs[a]
                    Fe[a] += q * N(sx, sy, xi, eta) * (h / 2)

        # Left edge
        if ex == 0:
            for eta in gp:
                xi = -1
                xg = 0
                yg = (ey + 0.5 + 0.5 * eta) * h
                q = gN(xg, yg)

                for a in [0, 3]:
                    sx, sy = signs[a]
                    Fe[a] += q * N(sx, sy, xi, eta) * (h / 2)
        
        # return Fe # this return is not necessary
    

class DirichletBoundary:
    
    def __init__(self,mesh,backend):
        self.mesh=mesh
        self.backend=backend
    
    def convert_dirichlet(self, dirichlet_mask):
        stride = self.mesh.m + 1
        n_nodes = self.mesh.n_nodes
        if self.backend == "CPU":
            
            xs = np.arange(stride)
            ys = np.arange(stride)
            
            I,J = np.meshgrid(xs, ys, indexing='ij')
        
        elif self.backend in ("GPU(cupy)", "GPU(warp)"):
            
            xs = np.arange(stride)
            ys = np.arange(stride)
            
            I,J = np.meshgrid(xs, ys, indexing='ij')
        
        mask = dirichlet_mask(I,J,self.mesh.m)
        
        return mask.reshape(-1)
    
    def dirichlet_poisson_2d(self,dirichlet,K,F,gD):
        n_nodes = self.mesh.n_nodes
        stride = self.mesh.m + 1
        xs = self.mesh.xs
        ys = self.mesh.ys
        
        U = np.zeros(n_nodes)
        
        # 1. Get the indices where dirichlet is True
        fixed = np.where(dirichlet)[0]
        
        # 2. Map 1D indices to 2D grid coordinates
        i = fixed % stride
        j = fixed // stride
        
        # 3. Evaluate gD
        # (Assuming gD can accept numpy arrays; if not, wrap it: np.vectorize(gD)(xs[i], ys[j]))
        U[fixed] = gD(xs[i], ys[j])
        
        # 4. Get free nodes
        free = np.where(~dirichlet)[0]
        
        # Apply lifting
        F -= K @ U
        
        return U, free
    
    def dirichlet_poisson_2d_matFree(self, dirichlet, gD):
        n_nodes = self.mesh.n_nodes
        stride = self.mesh.m + 1
        xs = self.mesh.xs
        ys = self.mesh.ys

        U = np.zeros(n_nodes)
        
        # 1. Get the indices where dirichlet is True
        fixed = np.where(dirichlet)[0]
        
        # 2. Map 1D indices to 2D grid coordinates
        i = fixed % stride
        j = fixed // stride
        
        # 3. Evaluate gD
        # (Assuming gD can accept numpy arrays; if not, wrap it: np.vectorize(gD)(xs[i], ys[j]))
        U[fixed] = gD(xs[i], ys[j])
        
        # 4. Get free nodes
        free = np.where(~dirichlet)[0]
        
        return U, free