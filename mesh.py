import numpy as np

class UniformMesh2D:
    def __init__(self,m):
        # m here is no. of elements each side(on a uniform square mesh)
        self.m=m #just defining m
        self.h=1/m #defining element size h
        self.n_nodes=(m+1)*(m+1) # defining no. of nodes nn
        self.xs = np.linspace(0,1,m+1)
        self.ys = np.linspace(0,1,m+1)
        
    
    def node(self,i,j):
        return int(j*(self.m + 1) + i)


