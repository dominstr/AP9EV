import numpy as np
import matplotlib.pyplot as plt

def sphere(x: np.ndarray) -> float:
    return float(np.sum(x ** 2))


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2))


def rastrigin(x: np.ndarray) -> float:
    d = len(x)
    return float(10.0 * d + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


EXPERIMENTS = {
    "Sphere":     {"func": sphere,     "bounds": (-100.0, 100.0), "opt": 0.0},
    "Rosenbrock": {"func": rosenbrock, "bounds": (-30.0, 30.0),   "opt": 0.0},
    "Rastrigin":  {"func": rastrigin,  "bounds": (-5.12, 5.12),   "opt": 0.0}
}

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
        dim: int,
        bounds: tuple[float, float],
        pop_size: int = 40,
        max_fes: int = 20000,
        w_start: float = 0.7,
        w_end: float = 0.7,
        c1: float = 1.49618,
        c2: float = 1.49618,
        topology: str = "star",
        neighborhood_size: int = 3
) -> dict:
    rng = np.random.default_rng()
    lower_bound, upper_bound = bounds
    v_max = 0.2 * (upper_bound - lower_bound)

    X = rng.uniform(lower_bound, upper_bound, size=(pop_size, dim))
    V = np.zeros((pop_size, dim), dtype=float)

    p_best = X.copy()
    p_best_values = np.empty(pop_size, dtype=float)

    fes = 0
    for i in range(pop_size):
        if fes >= max_fes:
            p_best_values[i] = np.inf
            continue
        p_best_values[i] = func(X[i])
        fes += 1

    best_idx = int(np.argmin(p_best_values))
    g_best = p_best[best_idx].copy()
    g_best_val = float(p_best_values[best_idx])

    history = [(fes, g_best_val)]

    out_of_bounds_skips = 0
    total_steps = 0
    max_safety_steps = max_fes * 10

    while fes < max_fes and total_steps < max_safety_steps:
        total_steps +=  1

        progress = min(fes / max_fes, 1.0)
        w = w_start - (w_start - w_end) * progress

        for i in range(pop_size):
            if fes >= max_fes:
                break

            if topology == "star":
                social_best = g_best
            elif topology == "ring":
                neighbors = []

                for offset in range(-neighborhood_size, neighborhood_size + 1):
                    neighbor_idx = (i + offset) % pop_size
                    if neighbor_idx not in neighbors:
                        neighbors.append(neighbor_idx)

                local_best_idx = neighbors[int(np.argmin(p_best_values[neighbors]))]
                social_best = p_best[local_best_idx]
            else:
                raise ValueError(f"Unknown topology: {topology}")

            r1 = rng.random(dim)
            r2 = rng.random(dim)

            V[i] = (w * V[i] + c1 * r1 * (p_best[i] - X[i]) + c2 * r2 * (social_best - X[i]))
            V[i] = np.clip(V[i], -v_max, v_max)

            X[i] = X[i] + V[i]

            if np.all((X[i] >= lower_bound) & (X[i] <= upper_bound)):
                val = func(X[i])
                fes += 1

                if val < p_best_values[i]:
                    p_best[i] = X[i].copy()
                    p_best_values[i] = val

                    if val < g_best_val:
                        g_best = X[i].copy()
                        g_best_val = float(val)
            else:
                out_of_bounds_skips += 1

        history.append((fes, g_best_val))

    return {
        "best_fitness": g_best_val,
        "best": g_best,
        "fes": fes,
        "oob_skips": out_of_bounds_skips,
        "history": history
    }

if __name__ == "__main__":
    DIMENSIONS = 10
    POPULATION_SIZE = 40
    MAX_FES = 20000
    RUNS = 30

    fes_grid = np.linspace(POPULATION_SIZE, MAX_FES, 200)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for ax, (experiment, config) in zip(axes, EXPERIMENTS.items()):
        print("=" * 100)
        print(f"Test function: {experiment} | Bounds: {config['bounds']} | Optimal value: {config['opt']}")
        print("-" * 100)
        print(f"{'Variant':<32} | {'Min':>11} | {'Median':>11} | {'Avg':>11} | {'Std.':>11}")
        print("-" * 100)

        for var_name, var_params in VARIANTS.items():
            results = []
            curves = []

            for _ in range(RUNS):
                out = pso(
                    func=config["func"],
                    dim=DIMENSIONS,
                    bounds=config["bounds"],
                    pop_size=POPULATION_SIZE,
                    max_fes=MAX_FES,
                    **var_params
                )
                results.append(out["best_fitness"])
                h = np.array(out["history"])
                curves.append(np.interp(fes_grid, h[:, 0], h[:, 1]))

            arr = np.array(results)
            print(
                f"{var_name:<32} | "
                f"{np.min(arr):>11.3e} | "
                f"{np.median(arr):>11.3e} | "
                f"{np.mean(arr):>11.3e} | "
                f"{np.std(arr):>11.3e}"
            )

            ax.plot(fes_grid, np.median(curves, axis=0), label=var_name)

        print()
        ax.set_yscale("log")
        ax.set_title(experiment)
        ax.set_xlabel("FES")
        ax.set_ylabel("f(x)")
        ax.set_xticks([0, 5000, 10000, 15000, 20000])
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("convergence.png", dpi=150)
    plt.show()

