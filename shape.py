import numpy as np

class RefElement:
    
    def __init__(self):
        # 2-point Gauss quadrature (exact for cubic polynomials)
        self.gp = [-1 / np.sqrt(3), 1 / np.sqrt(3)]

        # Signs defining the four bilinear shape functions
        # (corresponding to the four corners of the reference square)
        self.signs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        

    # Shape function on reference element [-1,1]²
    def N(self,sx, sy, xi, eta):
        return 0.25 * (1 + sx * xi) * (1 + sy * eta)

    # Gradient of shape function with respect to (xi, eta)
    def dN(self,sx, sy, xi, eta):
        return np.array([
            0.25 * sx * (1 + sy * eta),   # ∂N/∂xi
            0.25 * sy * (1 + sx * xi)     # ∂N/∂eta
        ])

