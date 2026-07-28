# GPU-Accelerated 2D FEM Poisson Solver

**Python • CuPy • Warp • FEM • Multigrid • Matrix-Free**

*An exploration of progressively optimized finite element solvers, from **assembled sparse methods** to **matrix-free stencil operators** and **geometric multigrid**, with CPU/GPU performance comparisons.*

---

## Results

- GPU-accelerated matrix-free Multigrid implementation using Warp & CuPy
- **O(N) scaling** on structured grids (Multigrid)
- Measured up to **4600× speedup** relative to the optimized CPU sparse implementation (SciPy Jacobi CG).
- Peak Kernel throughput: ≈ **1.1 TFLOPS** (Jacobi Stencil) and ≈ **625 GFLOPS** (Atomic Assembly).
- Solves grids up to 16,384 × 16,384 (**~268 million nodes**)

---

## Computational Scaling

The Warp Multigrid implementation demonstrates near-linear O(N) scaling.

<p align="center">
  <img src="Docs/images/scaling.png" width="700">
</p>

---

## GPU Speedup

Measured GPU Multigrid speedup relative to the optimized CPU assembled sparse solver (SciPy Jacobi-preconditioned CG).

<p align="center">
  <img src="Docs/images/NvsSpeedups.png" width="700">
</p>

---

## Example Solution

The solver supports arbitrary Dirichlet constraints and Neumann boundary conditions.

<p align="center">
  <img src="Docs/images/solution.png" width="700">
</p>

---

## Key Features

- Uniform 2D mesh generation (`UniformMesh2D`)
- Q1 (bilinear) finite elements
- CPU (NumPy/SciPy) and GPU (CuPy/Warp) backends
- Multiple solver options:
    - Assembled Sparse
    - Classic MatrixFree
    - 9-point Stencil (4 variants)
    - MultiGrid (uses Stencil)
- Post-processing and plotting (`PostPoisson2D`)
- Support for arbitrary Dirichlet masks (creases, internal constraints, points)
- Automatic Neumann conditions
- Manufactured solution tests for verification (`man_tests.py`)

---

## Requirements

- Python 3.10+
- Packages:
  ```bash
  pip install numpy scipy matplotlib numba cupy warp-lang
  ```

---

## Quick Start

Run the benchmark/example driver:
```bash
python main.py
```

(OR)

```bash
python main_profile.py
```
to execute a single profiled run.

Custom problems can be defined by specifying the source term, boundary conditions, and Dirichlet mask.
See `main.py`, `assembled.py`, `matFree.py`, or `man_tests.py` for examples.

---

## Solver Evolution

The implementation evolved from assembled sparse methods to progressively optimized matrix-free and Multigrid formulations.

<p align="center">
  <img src="Docs/images/algorithmEvolution.jpg" width="700">
</p>

---

## Module Architecture

<p align="center">
  <img src="Docs/images/codeStructure.jpg" width="700">
</p>

---

## Project Structure

```text
2D_FEM/
│
├── main.py             # Benchmarking and example usage
├── main_profile.py     # Single Run, CLI input(Helper Script)
|
├── assembled.py        # Assembled sparse matrix-based solver
├── matFree.py          # Matrix-free solver implementation(s)
|
├── mesh.py             # Mesh generation
├── shape.py            # Reference element with shape functions
├── fem.py              # Assembly routines for Poisson
├── bc.py               # Dirichlet and Neumann boundary conditions
|
├── solver.py           # Linear solvers (direct, CG, Jacobi-preconditioned CG)
├── solver_matFree.py   # MatrixFree solvers(stencil, CG, Jacobi-preconditioned CG, multi-grid)
├── kernels.py          # Warp kernels(used by solver_matFree)
|
├── post.py             # Post-processing and plotting
├── man_tests.py        # Manufactured solution test cases
└── README.md
```
---

## Verification
- `man_tests.py` contains **25 manufactured cases** for verification.

- Run tests with:
```bash
python man_tests.py
```
to execute the complete verification suite.

---

## Project Scope

This project was originally developed as a course project for **IDC606 (High Performance Computing)** at IIT Kanpur under Prof. M. K. Verma.

The primary objective was to investigate high-performance implementations of finite element methods on modern GPUs, rather than to develop a production-ready general-purpose FEM package.
Consequently, the implementation focuses on the Poisson equation on structured quadrilateral meshes while exploring multiple solver strategies, including assembled sparse methods, matrix-free formulations, stencil-based operators, and Multigrid acceleration.

The codebase is modular and intended as a platform for experimentation and further extension rather than a complete finite element framework.

This was completed as an individual project over a semester.

---

## Performance Notes
- Matrix-free methods significantly outperform assembled approaches for large grids.
- Speedup increases with mesh resolution due to elimination of global matrix assembly.
- Experiments were conducted on a consumer-grade GPU (RTX 3050, 4GB VRAM) as well as workstation GPU (RTX 6000).

Since the solver is memory-bandwidth bound, performance is limited by memory throughput rather than compute capability.
Therefore, GPUs with higher memory bandwidth (e.g., data-center GPUs) could achieve better absolute performance, although the relative speedup trends are expected to remain similar.

The `Docs/` directory contains the project report, presentation, benchmark results, and additional performance analysis.

---

## Notes
- Dirichlet masks can be enforced on arbitrary node(s), Neumann BC is automatically enforced on free boundary edges.
- Benchmark results in `main.py` are automatically logged into '.csv' files, along with timestamps and time-breakdown for convenience.
- Speedup data is limited to N <= 4096^2, timing CPU was prohibitively expensive post this m (t>2000s).
