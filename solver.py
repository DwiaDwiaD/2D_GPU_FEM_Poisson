import cupy as cp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import cupyx.scipy.sparse as cpsp
import cupyx.scipy.sparse.linalg as cpspla

class LinearSolvers:
    
    def __init__(self, backend):
        self.backend = backend
        
        # if backend != ("CPU" or "GPU(cupy)"): 
        #     raise ValueError("ERROR : backend value WRONG!!! \n"
        #                         "Linear solvers must be used only with CPU, or CuPy." 
        #                         "\nValid options : \"CPU\", \"GPU(cupy)\"")
        pass
    
    def dir_solve(self, Kff, Ff):
        # using direct solver
        if self.backend in ("GPU(cupy)", "GPU(warp)"):
            Ufree = cpspla.spsolve(cpsp.csr_matrix(Kff), cp.asarray(Ff))
            return cp.asnumpy(Ufree)
        
        elif self.backend == "CPU":
            Ufree = spla.spsolve(Kff, Ff)
            return Ufree
        
    
    def cg_solve(self, Kff, Ff):
        # using conjugate gradient solver, w/o Jacobi pre-conditioner
        
        if self.backend in ("GPU(cupy)", "GPU(warp)"):
            Ufree, info = cpspla.cg(cpsp.csr_matrix(Kff), cp.asarray(Ff), rtol=1e-8, maxiter=5000)
            
            if info > 0:
                print(f"CG did not converge after {info} iterations")
            elif info < 0:
                print("Illegal input or breakdown")
            
            return cp.asnumpy(Ufree)
        
        elif self.backend == "CPU":
            Ufree, info = spla.cg(Kff, Ff, rtol=1e-8, maxiter=5000)
            
            if info > 0:
                print(f"CG did not converge after {info} iterations")
            elif info < 0:
                print("Illegal input or breakdown")
            
            return Ufree
    
    def jbp_solve(self, Kff, Ff):
        # using Jacobi pre-conditioner & conjugate gradient solver
        
        if self.backend in ("GPU(cupy)", "GPU(warp)"):
            diag = cp.asarray(Kff.diagonal())
            inv_diag = 1.0 / diag

            M = cpspla.LinearOperator(
                Kff.shape,
                matvec=lambda x: inv_diag * x
            )

            # --- Conjugate Gradient ---
            Ufree, info = cpspla.cg(cpsp.csr_matrix(Kff), cp.asarray(Ff), 
                                    M=M, rtol=1e-8, maxiter=5000)

            if info > 0:
                print(f"CG did not converge after {info} iterations")
            elif info < 0:
                print("Illegal input or breakdown")
            
            return cp.asnumpy(Ufree)


        elif self.backend == "CPU":
            diag = Kff.diagonal()
            inv_diag = 1.0 / diag
            
            M = spla.LinearOperator(
                Kff.shape,
                matvec=lambda x: inv_diag * x
            )

            # --- Conjugate Gradient ---
            Ufree, info = spla.cg(Kff, Ff, M=M, rtol=1e-8, maxiter=5000)

            if info > 0:
                print(f"CG did not converge after {info} iterations")
            elif info < 0:
                print("Illegal input or breakdown")
            
            return Ufree
