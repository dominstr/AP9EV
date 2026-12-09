import numpy as np

VARIANTS = {
    "V1: w=0.8->0.3, c=2.0, Star": {
        "w_start": 0.8,
        "w_end": 0.3,
        "c1": 2.0,
        "c2": 2.0,
        "topology": "star"
    },
    "V2: w=0.7, c=1.49618, Star": {
        "w_start": 0.7,
        "w_end": 0.7,
        "c1": 1.49618,
        "c2": 1.49618,
        "topology": "star"
    },
    "V3: w=0.7, c=1.49618, Ring N=3": {
        "w_start": 0.7,
        "w_end": 0.7,
        "c1": 1.49618,
        "c2": 1.49618,
        "topology": "ring",
        "neighborhood_size": 3
    }
}

def pso(
        func,
        dimension: int,
        bounds: tuple[float, float],
        population_size: int = 40,
        max_fes: int = 20000,
        optimum: float = 0.0,
        w_start: float = 0.7,
        w_end: float = 0.7,
        c1: float = 1.49618,
        c2: float = 1.49618,
        topology: str = "star",
        neighborhood_size: int = 3,
        stop_tol: float = 1e-8
) -> dict:
    rng = np.random.default_rng()
    bounds_array = np.asarray(bounds, dtype=float)
    if bounds_array.ndim == 1 and bounds_array.shape[0] == 2:
        lower_bound = np.full(dimension, bounds_array[0], dtype=float)
        upper_bound = np.full(dimension, bounds_array[1], dtype=float)
    else:
        lower_bound = bounds_array[:, 0]
        upper_bound = bounds_array[:, 1]
    v_max = 0.2 * (upper_bound - lower_bound)

    X = rng.uniform(lower_bound, upper_bound, size=(population_size, dimension))
    V = np.zeros((population_size, dimension), dtype=float)

    p_best = X.copy()
    p_best_values = np.empty(population_size, dtype=float)

    fes = 0
    g_best = None
    g_best_val = np.inf
    best_error = np.inf
    history = []

    def evaluate(x):
        nonlocal fes, g_best, g_best_val, best_error
        if fes >= max_fes or best_error < stop_tol:
            return np.inf
        val = float(func(x))
        fes += 1
        err = abs(val - optimum)
        if err < best_error:
            best_error = err
        if val < g_best_val:
            g_best_val = val
            g_best = x.copy()
        history.append((fes, best_error))
        return val

    for i in range(population_size):
        if fes >= max_fes or best_error < stop_tol:
            break
        p_best_values[i] = evaluate(X[i])

    ring_neighbors = {}
    if topology == "ring":
        for i in range(population_size):
            nbrs = []
            for offset in range(-neighborhood_size, neighborhood_size + 1):
                idx = (i + offset) % population_size
                if idx not in nbrs:
                    nbrs.append(idx)
            ring_neighbors[i] = nbrs

    while fes < max_fes and best_error >= stop_tol:
        progress = min(fes / max_fes, 1.0)
        w = w_start - (w_start - w_end) * progress

        for i in range(population_size):
            if fes >= max_fes or best_error < stop_tol:
                break

            if topology == "star":
                social_best = g_best if g_best is not None else p_best[i]
            elif topology == "ring":
                nbrs = ring_neighbors[i]
                local_best_idx = nbrs[int(np.argmin(p_best_values[nbrs]))]
                social_best = p_best[local_best_idx]
            else:
                raise ValueError(f"Unknown topology: {topology}")

            r1 = rng.random(dimension)
            r2 = rng.random(dimension)

            V[i] = w * V[i] + c1 * r1 * (p_best[i] - X[i]) + c2 * r2 * (social_best - X[i])
            V[i] = np.clip(V[i], -v_max, v_max)

            X[i] = np.clip(X[i] + V[i], lower_bound, upper_bound)

            val = evaluate(X[i])
            if val < p_best_values[i]:
                p_best[i] = X[i].copy()
                p_best_values[i] = val

    return {
        "best_x": g_best,
        "best_fitness": g_best_val,
        "best_error": best_error,
        "fes": fes,
        "history": history,
    }