import numpy as np
import matplotlib.pyplot as plt
import os


class PostPoisson2D:
    def __init__(self, u_grid, xs, ys, fig_name=None, name="Solution"):
        self.u_grid = u_grid
        self.xs = xs
        self.ys = ys
        self.fig_name = fig_name
        self.name = name

    def plot_poisson_2d(self, plot_3d=True):
        os.makedirs("Pics", exist_ok=True)

        X, Y = np.meshgrid(self.xs, self.ys)
        vmin, vmax = self.u_grid.min(), self.u_grid.max()
        tag = self.fig_name if self.fig_name else "field"

        # 2D contour
        plt.figure()
        plt.contourf(X, Y, self.u_grid, 30, vmin=vmin, vmax=vmax)
        plt.colorbar()
        plt.title(self.name)
        plt.savefig(f"Pics/2D_{tag}_{self.name}.png", dpi=300)
        plt.show()
        plt.close()

        if plot_3d:
            fig = plt.figure()
            ax = fig.add_subplot(projection='3d')
            surf = ax.plot_surface(X, Y, self.u_grid,
                                    cmap="viridis",
                                    vmin=vmin, vmax=vmax)
            fig.colorbar(surf, shrink=0.6)
            plt.savefig(f"Pics/2D_3D_{tag}_{self.name}.png", dpi=300)
            plt.show()
            plt.close()
