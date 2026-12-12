import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from GNBG_instances import GNBG
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
from matplotlib.ticker import LogLocator, LogFormatterMathtext

from genetic_algorithm_real import genetic_algorithm
from differential_evolution import differential_evolution
from pso import pso, VARIANTS as pso_variants
from soma import soma

BASE_DIR = Path(__file__).resolve().parent

ALG_STYLE = {
    "GA Real (Gaussian)": ("#FFAA00", "-"),
    "GA Real (Uniform)": ("#664306", ":"),
    "DE rand/1": ("#77bbdd", "-"),
    "DE best/1": ("#3080c5", ":"),
    "DE jDE": ("#213b93", "--"),
    "SOMA All-To-Best": ("#94E38A", "-"),
    "SOMA All-To-Random": ("#2AB051", ":"),
    "SOMA All-To-All": ("#25E80C", "--"),
    "PSO V1: w=0.8->0.3, c=2.0, Star": ("#D45378", "-"),
    "PSO V2: w=0.7, c=1.49618, Star": ("#C72626", ":"),
    "PSO V3: w=0.7, c=1.49618, Ring N=3": ("#FF0000", "--"),
}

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
        sigma=0.05 * (b[1] - b[0]),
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

def load_gnbg_mat(func_id: int):
    mat_path = BASE_DIR / f"f{func_id}.mat"
    if not mat_path.exists():
        raise FileNotFoundError(f"Nenalezen soubor {mat_path}")

    max_fes = 500_000 if func_id <= 15 else 1_000_000
    gnbg_tmp = loadmat(mat_path)["GNBG"]

    acc_thresh = float(np.array([item[0] for item in gnbg_tmp["AcceptanceThreshold"].flatten()])[0, 0])
    dim = int(np.array([item[0] for item in gnbg_tmp["Dimension"].flatten()])[0, 0])
    comp_num = int(np.array([item[0] for item in gnbg_tmp["o"].flatten()])[0, 0])
    min_coord = np.array([item[0] for item in gnbg_tmp["MinCoordinate"].flatten()])[0, 0]
    max_coord = np.array([item[0] for item in gnbg_tmp["MaxCoordinate"].flatten()])[0, 0]
    comp_min_pos = np.array(gnbg_tmp["Component_MinimumPosition"][0, 0])
    comp_sigma = np.array(gnbg_tmp["ComponentSigma"][0, 0], dtype=np.float64)
    comp_h = np.array(gnbg_tmp["Component_H"][0, 0])
    mu = np.array(gnbg_tmp["Mu"][0, 0])
    omega = np.array(gnbg_tmp["Omega"][0, 0])
    lam = np.array(gnbg_tmp["lambda"][0, 0])
    rot_matrix = np.array(gnbg_tmp["RotationMatrix"][0, 0])
    optimum = float(np.array([item[0] for item in gnbg_tmp["OptimumValue"].flatten()])[0, 0])
    opt_pos = np.array(gnbg_tmp["OptimumPosition"][0, 0])

    lb = float(np.min(min_coord))
    ub = float(np.max(max_coord))

    def make_evaluator():
        inst = GNBG(
            max_fes, acc_thresh, dim, comp_num,
            min_coord, max_coord, comp_min_pos, comp_sigma,
            comp_h, mu, omega, lam, rot_matrix, optimum, opt_pos,
        )

        def evaluate(x: np.ndarray) -> float:
            vec = np.asarray(x, dtype=np.float64).reshape(1, -1)
            return float(inst.fitness(vec)[0])

        return evaluate

    return {
        "func_id": func_id,
        "dim": dim,
        "bounds": (lb, ub),
        "optimum": optimum,
        "max_fes": max_fes,
        "make_evaluator": make_evaluator,
    }

def _safe_alg_name(alg_name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in alg_name)

def _run_one_task(task: tuple) -> dict:
    func_id, alg_name, r, grid_points = task
    np.random.seed(10_000 * func_id + 100 * r + (abs(hash(alg_name)) % 97))

    prob = load_gnbg_mat(func_id)
    eval_fn = prob["make_evaluator"]()
    fes_grid = np.linspace(1, prob["max_fes"], grid_points)

    t0 = time.perf_counter()
    res = ALGORITHMS[alg_name](eval_fn, prob["dim"], prob["bounds"], prob["max_fes"], prob["optimum"])
    dt = time.perf_counter() - t0

    hist = np.asarray(res["history"], dtype=float)
    curve = np.interp(fes_grid, hist[:, 0], hist[:, 1], left=hist[0, 1], right=hist[-1, 1])

    return {
        "func_id": func_id,
        "algorithm": alg_name,
        "run": r,
        "best_error": float(res["best_error"]),
        "fes_used": int(res["fes"]),
        "time_sec": round(dt, 3),
        "curve": curve,
    }

def run_benchmark(func_id: int, runs: int = 31, grid_points: int = 500, max_workers: int = 14):
    out_dir = BASE_DIR / "results_gnbg"
    curves_dir = out_dir / "curves"
    curves_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "raw_runs.csv"

    cols = ["func_id", "algorithm", "run", "best_error", "fes_used", "time_sec"]
    if csv_path.exists():
        done_df = pd.read_csv(csv_path)
        done = {
            (int(row.func_id), str(row.algorithm), int(row.run))
            for row in done_df.itertuples(index=False)
            if (curves_dir / f"f{int(row.func_id)}_{_safe_alg_name(str(row.algorithm))}_run{int(row.run)}.npy").exists()
        }
    else:
        pd.DataFrame(columns=cols).to_csv(csv_path, index=False)
        done = set()

    tasks = [
        (func_id, alg_name, r, grid_points)
        for alg_name in ALGORITHMS
        for r in range(runs)
        if (func_id, alg_name, r) not in done
    ]

    print(f"\n=== GNBG-f{func_id} | Done: {len(done)} | Remaining: {len(tasks)} | Workers: {max_workers} ===")

    if tasks:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for item in pool.map(_run_one_task, tasks):
                safe_name = _safe_alg_name(item["algorithm"])
                np.save(curves_dir / f"f{func_id}_{safe_name}_run{item['run']}.npy", item["curve"])
                pd.DataFrame([{k: item[k] for k in cols}]).to_csv(csv_path, mode="a", header=False, index=False)

                print(
                    f"f{func_id} | {item['algorithm']} | run {item['run']+1}/{runs} | "
                    f"err={item['best_error']:.3e} | FES={item['fes_used']} | {item['time_sec']}s",
                    flush=True,
                )

    df = pd.read_csv(csv_path)
    summary_rows = []
    for fid in df["func_id"].unique():
        for alg_name in ALGORITHMS:
            vals = df[(df["func_id"] == fid) & (df["algorithm"] == alg_name)]["best_error"].to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            summary_rows.append({
                "Function": f"GNBG-f{int(fid)}",
                "Algorithm": alg_name,
                "Mean": float(np.mean(vals)),
                "Std.Dev.": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "Median": float(np.median(vals)),
                "Min.": float(np.min(vals)),
                "Max.": float(np.max(vals)),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary_table.csv", index=False)
    print(f"\n=== STATISTICS GNBG-f{func_id} ===")
    print(summary_df[summary_df["Function"] == f"GNBG-f{func_id}"].to_string(index=False))

    prob = load_gnbg_mat(func_id)
    fes_grid = np.linspace(1, prob["max_fes"], grid_points)

    plt.figure(figsize=(11, 6))
    all_curves = []
    for alg_name in ALGORITHMS:
        safe_name = _safe_alg_name(alg_name)
        run_curves = [
            np.load(curves_dir / f"f{func_id}_{safe_name}_run{r}.npy")
            for r in range(runs)
            if (curves_dir / f"f{func_id}_{safe_name}_run{r}.npy").exists()
        ]
        if run_curves:
            mean_curve = np.mean(np.vstack(run_curves), axis=0)
            all_curves.append(mean_curve)

            color, ls = ALG_STYLE.get(alg_name, ("#333333", "-"))
            plt.plot(
                fes_grid,
                np.maximum(mean_curve, 1e-12),
                label=alg_name,
                color=color,
                linestyle=ls,
                linewidth=1.0,
            )

    plt.yscale("log")
    ax = plt.gca()
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=20))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))

    if all_curves:
        stacked = np.vstack(all_curves)
        y_min = min(1e0, max(float(np.min(stacked)) * 0.5, 1e-12))
        y_max = 10 ** np.ceil(np.log10(np.max(stacked)))
        plt.ylim(y_min, y_max)

        if y_min <= 1e-6:
            plt.axhline(1e-8, color="black", linestyle="--", linewidth=0.8, label="Stopping threshold (1e-8)")

    plt.title(f"Mean convergence ({runs} runs) – GNBG-f{func_id}")
    plt.xlabel("Function Evaluations")
    plt.ylabel("Mean Error |f(x_best) - f(x*)| (log)")
    plt.grid(True, which="major", linestyle=":", alpha=0.6)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_dir / f"convergence_f{func_id}.png", dpi=300)
    plt.close()


def line_style_for_alg(alg_name: str):
    if alg_name.startswith("GA"):
        return "-" if "Gaussian" in alg_name else "--"
    if alg_name.startswith("DE"):
        if "rand/1" in alg_name:
            return "-"
        if "best/1" in alg_name:
            return "--"
        return "-."
    if alg_name.startswith("SOMA"):
        if "All-To-Best" in alg_name:
            return "-"
        if "All-To-Random" in alg_name:
            return "--"
        return "-."
    if alg_name.startswith("PSO"):
        if "V1" in alg_name:
            return "-"
        if "V2" in alg_name:
            return "--"
        if "V3" in alg_name:
            return "-."
        return ":"
    return "-"



if __name__ == "__main__":
    run_benchmark(14, runs=1)
    # run_benchmark(15, runs=1)
    # run_benchmark(20, runs=1)