import time
import numpy as np
import matplotlib.pyplot as plt

from genetic_algorithm_real import genetic_algorithm
from differential_evolution import differential_evolution
from pso import pso, VARIANTS as pso_variants
from soma import soma

def rastrigin(x: np.ndarray) -> float:
    return float(10.0 * len(x) + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))


# Volitelně: posunutý Rastrigin s nenulovým optimem (ověřuje práci s parametrem `optimum`)
SHIFTED_OPT = 100.0


def shifted_rastrigin(x: np.ndarray) -> float:
    z = x - 1.0
    return float(10.0 * len(z) + np.sum(z**2 - 10.0 * np.cos(2.0 * np.pi * z)) + SHIFTED_OPT)

# Sjednocený registr všech testovaných variant
ALGORITHMS = {
    "GA Real (Gaussian)": lambda f, d, b, mf, opt: genetic_algorithm(
        mode="Gaussian",
        evaluations=mf,
        fitness_function=f,
        bounds_min=b[0],
        bounds_max=b[1],
        dimension=d,
        population_size=20,
        elitism_percentage=0.1,
        p_mutation=0.1,
        sigma=0.5,
        optimum=opt,
        stop_tol=1e-8,
    ),
    "GA Real (Uniform)": lambda f, d, b, mf, opt: genetic_algorithm(
        mode="Uniform",
        evaluations=mf,
        fitness_function=f,
        bounds_min=b[0],
        bounds_max=b[1],
        dimension=d,
        population_size=20,
        elitism_percentage=0.1,
        p_mutation=0.1,
        optimum=opt,
        stop_tol=1e-8,
    ),
    "DE rand/1": lambda f, d, b, mf, opt: differential_evolution(
        func=f,
        dimension=d,
        bounds=b,
        population_size=20,
        max_fes=mf,
        optimum=opt,
        variant="rand1",
        stop_tol=1e-8,
    ),
    "DE best/1": lambda f, d, b, mf, opt: differential_evolution(
        func=f,
        dimension=d,
        bounds=b,
        population_size=20,
        max_fes=mf,
        optimum=opt,
        variant="best1",
        stop_tol=1e-8,
    ),
    "DE jDE": lambda f, d, b, mf, opt: differential_evolution(
        func=f,
        dimension=d,
        bounds=b,
        population_size=20,
        max_fes=mf,
        optimum=opt,
        variant="jDE",
        stop_tol=1e-8,
    ),
    "SOMA All-To-Best": lambda f, d, b, mf, opt: soma(
        func=f,
        dimension=d,
        bounds=b,
        population_size=15,
        max_fes=mf,
        optimum=opt,
        strategy="all_to_best",
        stop_tol=1e-8,
    ),
    "SOMA All-To-Random": lambda f, d, b, mf, opt: soma(
        func=f,
        dimension=d,
        bounds=b,
        population_size=15,
        max_fes=mf,
        optimum=opt,
        strategy="all_to_random",
        stop_tol=1e-8,
    ),
    "SOMA All-To-All": lambda f, d, b, mf, opt: soma(
        func=f,
        dimension=d,
        bounds=b,
        population_size=8,
        max_fes=mf,
        optimum=opt,
        strategy="all_to_all",
        stop_tol=1e-8,
    ),
}

for pso_name, cfg in pso_variants.items():
    ALGORITHMS[f"PSO {pso_name}"] = lambda f, d, b, mf, opt, c=cfg: pso(
        func=f,
        dimension=d,
        bounds=b,
        population_size=20,
        max_fes=mf,
        optimum=opt,
        stop_tol=1e-8,
        **c,
    )

def test_rastrigin(dim=10, max_fes=20_000, shifted=False, plot=True):
    func = shifted_rastrigin if shifted else rastrigin
    opt = SHIFTED_OPT if shifted else 0.0
    bounds = (-5.12, 5.12)
    title = f"Shifted Rastrigin (opt={opt})" if shifted else "Rastrigin (opt=0.0)"

    print(f"\n=== {title} | D={dim} | max_fes={max_fes} ===")
    print(f"{'Algoritmus':<34} | {'FES':>6} | {'Chyba':>10} | {'Čas [s]':>7} | Stav")
    print("-" * 77)

    if plot:
        plt.figure(figsize=(11, 6))

    for name, runner in ALGORITHMS.items():
        t0 = time.perf_counter()
        res = runner(func, dim, bounds, max_fes, opt)
        dt = time.perf_counter() - t0

        assert 1 <= res["fes"] <= max_fes, f"{name}: FES mimo limit"
        assert len(res["history"]) == res["fes"], f"{name}: nesedí délka history"
        assert np.isfinite(res["best_error"]) and res["best_error"] >= 0.0

        status = "EARLY (<1e-8)" if res["best_error"] < 1e-8 else "MAX_FES"
        print(f"{name:<34} | {res['fes']:>6} | {res['best_error']:>10.3e} | {dt:>7.3f} | {status}")

        if plot:
            hist = np.array(res["history"])  # sloupec 0 = FES, sloupec 1 = best_error
            fes_x = hist[:, 0]
            # Ošetření nuly pro logaritmické měřítko osy Y
            err_y = np.maximum(hist[:, 1], 1e-12)
            plt.plot(fes_x, err_y, label=name, linewidth=1.6)

    if plot:
        plt.yscale("log")
        plt.axhline(1e-8, color="black", linestyle="--", linewidth=1, label="Práh zastavení (1e-8)")
        plt.title(f"Konvergence – {title} (D={dim})")
        plt.xlabel("Počet ohodnocení účelové funkce (FES)")
        plt.ylabel("Chyba |f(x) - f(x*)| (log)")
        plt.grid(True, which="both", linestyle=":", alpha=0.6)
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    test_rastrigin(dim=10, max_fes=20_000, shifted=False)

    # 2. Posunutý Rastrigin s nenulovým optimem (ověřuje abs(val - optimum))
    test_rastrigin(dim=5, max_fes=20_000, shifted=True)