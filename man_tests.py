import main
import numpy as np
import scipy.special as special

# --------------------------------------------------
# Manufactured cases for testing
# --------------------------------------------------
def manufactured_cases(m):
    """Return a list of test cases as dictionaries"""
    tol = 1e-12
    cases = []
    # Case 0: Poisson mixed BC: u = x
    cases.append({
        "m": m,
        "s": lambda x, y: np.zeros_like(x),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: 1.0 if np.isclose(x, 1.0) else 0.0,
        "dirichlet_mask": lambda j, i, m: (i == 0),
        "desc": "Poisson mixed BC: u = x"
    })
    # Case 1: Laplace with sin(pi x)+sin(pi y)
    cases.append({
        "m": m,
        "s": lambda x, y: np.zeros_like(x),
        "gD": lambda x, y: np.sin(np.pi*x) + np.sin(np.pi*y),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Laplace sin(pi x)+sin(pi y)"
    })

    # Case 2: Poisson with x^2 + y^2
    cases.append({
        "m": m,
        "s": lambda x, y: np.zeros_like(x) - 4,
        "gD": lambda x, y: x**2 + y**2,
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Poisson x^2+y^2"
    })

    # Case 3: Mid-line Dirichlet crease
    cases.append({
        "m": m,
        "s": lambda x, y: np.zeros_like(x),
        "gD": lambda x, y: np.sin(np.pi*x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) |
            (i == m//2)
        ),
        "desc": "Mid-line Dirichlet crease"
    })

    # Case 4: Gaussian source
    cases.append({
        "m": m,
        "s": lambda x, y: np.exp(-100*((x-0.5)**2+(y-0.5)**2)),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Gaussian source"
    })

    # Case 5: Gaussian solution
    alpha = 20
    cases.append({
        "m": m,
        "s" : lambda x,y: (
            (4*alpha - 4*alpha**2*((x-0.5)**2 + (y-0.5)**2))
            * np.exp(-alpha*((x-0.5)**2 + (y-0.5)**2))
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Gaussian solution"
    })

    # Case 6: Bessel ripple solution
    k = 25  # frequency of ripples (increase for more rings)

    cases.append({
        "m": m,
        "s": lambda x, y: (
            k**2 * special.j0(
                k * np.sqrt((x-0.5)**2 + (y-0.5)**2)
            )
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Bessel ripple solution"
    })

    # Case 7: Bessel source (Poisson smoothing test)
    k = 25  # ripple frequency

    cases.append({
        "m": m,
        "s": lambda x, y: (
            special.j0(
                k * np.sqrt((x-0.5)**2 + (y-0.5)**2)
            )
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Bessel source"
    })

    # Case 8: Square eigenmode
    n = 3
    m_mode = 2

    cases.append({
        "m": m,
        "s": lambda x, y: (
            (np.pi**2 * (n**2 + m_mode**2)) *
            np.sin(n*np.pi*x) *
            np.sin(m_mode*np.pi*y)
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Square eigenmode"
    })

    # Case 9: Saddle
    cases.append({
        "m": m,
        "s": lambda x, y: np.zeros_like(x),
        "gD": lambda x, y: x*(1-x) - y*(1-y),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Saddle solution"
    })

    # Case 10: Two Gaussians
    alpha = 50

    cases.append({
        "m": m,
        "s": lambda x, y: (
            np.exp(-alpha*((x-0.3)**2 + (y-0.5)**2))
            - np.exp(-alpha*((x-0.7)**2 + (y-0.5)**2))
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Two Gaussian charges"
    })

    # Case 11: Ring source
    cases.append({
        "m": m,
        "s": lambda x, y: (
            np.exp(-200*(np.sqrt((x-0.5)**2 + (y-0.5)**2) - 0.3)**2)
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Ring source"
    })

    # Case 12: Ring with negative core
    cases.append({
        "m": m,
        "s": lambda x, y: (
            np.exp(-200*(np.sqrt((x-0.5)**2 + (y-0.5)**2) - 0.3)**2)
            - 1.2*np.exp(-200*((x-0.5)**2 + (y-0.5)**2))
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Ring with negative core"
    })

    # Case 13: Swirl source
    cases.append({
        "m": m,
        "s": lambda x, y: (
            (x-0.5)*(y-0.5) *
            np.exp(-40*((x-0.5)**2 + (y-0.5)**2))
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Swirl source"
    })

    # Case 14: Dipole
    alpha = 150

    cases.append({
        "m": m,
        "s": lambda x, y: (
            np.exp(-alpha*((x-0.45)**2 + (y-0.5)**2))
            - np.exp(-alpha*((x-0.55)**2 + (y-0.5)**2))
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Dipole"
    })

    # Case 15: Quadrupole
    alpha = 200

    cases.append({
        "m": m,
        "s": lambda x, y: (
            np.exp(-alpha*((x-0.45)**2 + (y-0.45)**2))
            - np.exp(-alpha*((x-0.55)**2 + (y-0.45)**2))
            - np.exp(-alpha*((x-0.45)**2 + (y-0.55)**2))
            + np.exp(-alpha*((x-0.55)**2 + (y-0.55)**2))
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Quadrupole"
    })

    # Case 16: Off-center swirl
    cases.append({
        "m": m,
        "s": lambda x, y: (
            (x-0.3)*(y-0.6) *
            np.exp(-80*((x-0.3)**2 + (y-0.6)**2))
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Off-center swirl"
    })

    # Case 17: High-frequency checkerboard
    n = 6
    m_mode = 5

    cases.append({
        "m": m,
        "s": lambda x, y: (
            np.sin(n*np.pi*x) *
            np.sin(m_mode*np.pi*y)
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": "Checkerboard forcing"
    })

    # Case 18: Random smooth field
    field_in = np.random.randint(100)

    rng = np.random.default_rng(field_in)
    coeffs = rng.standard_normal((5,5))

    def random_source(x, y):
        val = 0
        for i in range(1,6):
            for j in range(1,6):
                val += coeffs[i-1,j-1] * np.sin(i*np.pi*x) * np.sin(j*np.pi*y)
        return val

    cases.append({
        "m": m,
        "s": random_source,
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": f"Random smooth field {field_in}"
    })

    # Case 19: Enhanced smooth random field
    field_in = np.random.randint(1000)
    rng = np.random.default_rng(field_in)

    N_modes = 6  # still lightweight

    coeffs = np.zeros((N_modes, N_modes))
    for i in range(1, N_modes+1):
        for j in range(1, N_modes+1):
            # gentler decay = more interesting detail
            coeffs[i-1, j-1] = (
                rng.standard_normal() / np.sqrt(i**2 + j**2)
            )

    def smooth_random(x, y):
        val = 0.0
        for i in range(1, N_modes+1):
            sx = np.sin(i*np.pi*x)
            for j in range(1, N_modes+1):
                val += coeffs[i-1, j-1] * sx * np.sin(j*np.pi*y)
        return val

    cases.append({
        "m": m,
        "s": smooth_random,
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": f"Enhanced smooth field {field_in}"
    })

    # Case 20: Phase-shifted smooth field
    field_in = np.random.randint(1000)
    rng = np.random.default_rng(field_in)

    N_modes = 6  # still fast

    amps = rng.standard_normal((N_modes, N_modes))
    phases_x = rng.uniform(0, 2*np.pi, (N_modes, N_modes))
    phases_y = rng.uniform(0, 2*np.pi, (N_modes, N_modes))

    def phase_field(x, y):
        val = 0.0
        for i in range(1, N_modes+1):
            for j in range(1, N_modes+1):
                decay = 1.0 / np.sqrt(i**2 + j**2)
                val += (
                    decay *
                    amps[i-1, j-1] *
                    np.sin(i*np.pi*x + phases_x[i-1, j-1]) *
                    np.sin(j*np.pi*y + phases_y[i-1, j-1])
                )
        return val

    cases.append({
        "m": m,
        "s": phase_field,
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": f"Phase smooth field {field_in}"
    })

    # Case 21: Near-resonant eigenmode mix
    field_in = np.random.randint(1000)
    rng = np.random.default_rng(field_in)

    modes = [(3,4), (4,3), (5,2), (2,5)]
    weights = rng.standard_normal(len(modes))

    def resonant_mix(x, y):
        val = 0.0
        for k, (i, j) in enumerate(modes):
            val += (
                weights[k] *
                np.sin(i*np.pi*x) *
                np.sin(j*np.pi*y)
            )
        return val

    cases.append({
        "m": m,
        "s": resonant_mix,
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": f"Resonant mix {field_in}"
    })

    # Case 22: Radial interference burst
    field_in = np.random.randint(1000)
    rng = np.random.default_rng(field_in)

    k1 = rng.integers(4,8)
    k2 = rng.integers(6,10)

    def radial_burst(x, y):
        dx = x - 0.5
        dy = y - 0.5
        r = np.sqrt(dx*dx + dy*dy) + 1e-8
        theta = np.arctan2(dy, dx)

        return (
            np.sin(k1*np.pi*r) *
            np.cos(k2*theta) *
            np.exp(-4*r*r)
        )

    cases.append({
        "m": m,
        "s": radial_burst,
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": f"Radial burst {field_in}"
    })

    # Case 23: Clean membrane eigenmode
    n = 5
    m_mode = 7

    cases.append({
        "m": m,
        "s": lambda x, y: (
            (np.pi**2 * (n**2 + m_mode**2)) *
            np.sin(n*np.pi*x) *
            np.sin(m_mode*np.pi*y)
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": f"Eigenmode ({n},{m_mode})"
    })

    # Case 24: Angular drum pattern
    field_in = np.random.randint(1000)
    rng = np.random.default_rng(field_in)

    k = rng.integers(10, 18)
    m_ang = rng.integers(3, 8)

    cases.append({
        "m": m,
        "s": lambda x, y: (
            (k**2) *
            special.j0(
                k * np.sqrt((x-0.5)**2 + (y-0.5)**2)
            ) *
            np.cos(
                m_ang * np.arctan2(y-0.5, x-0.5)
            )
        ),
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": f"Angular drum {field_in}"
    })

    # Case 25: Spiral galaxy burst
    field_in = np.random.randint(1000)
    rng = np.random.default_rng(field_in)

    k_rad = rng.integers(8, 14)
    k_ang = rng.integers(3, 7)
    twist = rng.uniform(2.0, 5.0)

    def spiral_burst(x, y):
        dx = x - 0.5
        dy = y - 0.5
        r = np.sqrt(dx*dx + dy*dy) + 1e-8
        theta = np.arctan2(dy, dx)

        # logarithmic spiral modulation
        spiral_phase = theta + twist * np.log(r + 1e-6)

        return (
            np.sin(k_rad * np.pi * r + spiral_phase) *
            np.cos(k_ang * spiral_phase) *
            np.exp(-4*r*r)
        )

    cases.append({
        "m": m,
        "s": spiral_burst,
        "gD": lambda x, y: np.zeros_like(x),
        "gN": lambda x, y: np.zeros_like(x),
        "dirichlet_mask": lambda j, i, m: (
            (i == 0) | (i == m) |
            (j == m) | (j == 0) 
        ),
        "desc": f"Spiral burst {field_in}"
    })

    return cases

# --------------------------------------------------
# Loop over test cases
# --------------------------------------------------
if __name__ == "__main__":
    
        case = manufactured_cases(512)[2]
    # for case in cases:
        method = "MatrixFree"
        backend = "GPU(warp)"
        plot = True
        
        print(f"\n\n\tmethod: {method} \n\tbackend: {backend} \n\tRunning test: {case['desc']}")
        
        Ugrid, time = main.RUN(case, method=method, backend=backend, 
                                solve_type="MultiGrid", plot=plot)
        