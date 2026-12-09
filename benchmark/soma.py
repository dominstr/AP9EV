import numpy as np
import matplotlib.pyplot as plt


def rastrigin(x: np.ndarray) -> float:
    d = len(x)
    return float(10.0 * d + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


def ackley(x: np.ndarray) -> float:
    d = len(x)
    sum_sq = np.sum(x ** 2)
    sum_cos = np.sum(np.cos(2.0 * np.pi * x))
    return float(-20.0 * np.exp(-0.2 * np.sqrt(sum_sq / d)) - np.exp(sum_cos / d) + 20 + np.e)


def schwefel(x: np.ndarray) -> float:
    d = len(x)
    return float(418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def soma(
        function,
        bounds,
        strategy="all_to_best",
        pop_size=25,
        step=0.3,
        path_length=3.0,
        prt=0.1,
        max_fes=10000,
):
    if strategy not in {"all_to_best", "all_to_all", "all_to_random"}:
        raise ValueError(f"Invalid strategy: {strategy}")

    rng = np.random.default_rng()
    bounds = np.asarray(bounds, dtype=float)
    dim = len(bounds)
    lower_bound, upper_bound = bounds[:, 0], bounds[:, 1]

    fes = 0
    best_x = None
    best_fitness = np.inf
    convergence = []
    pop_history = []

    def evaluate(x):
        nonlocal fes, best_x, best_fitness
        if fes >= max_fes:
            return np.inf
        fit_value = float(function(x))
        fes += 1
        if fit_value < best_fitness:
            best_fitness = fit_value
            best_x = x.copy()
        convergence.append(best_fitness)
        return fit_value

    # Population init
    pop = rng.uniform(lower_bound, upper_bound, size=(pop_size, dim))

    fitness_list = []
    for ind in pop:
        value = evaluate(ind)
        fitness_list.append(value)
    fitness = np.array(fitness_list)

    pop_history.append(pop.copy())

    steps = np.arange(step, path_length + step, step)

    def migrate_towards(start_pos, start_fit, leader_pos):
        local_best_pos = start_pos.copy()
        local_best_fit = start_fit

        for step in steps:
            if fes >= max_fes:
                break

            prt_vector = (rng.random(dim) < prt).astype(float)
            if not np.any(prt_vector):
                prt_vector[rng.integers(0, dim)] = 1.0

            candidate = start_pos + (leader_pos - start_pos) * step * prt_vector

            out =  (candidate < lower_bound) | (candidate > upper_bound)

            if np.any(out):
                candidate[out] = rng.uniform(lower_bound[out], upper_bound[out])

            cand_fit = evaluate(candidate)
            if cand_fit < local_best_fit:
                local_best_fit = cand_fit
                local_best_pos = candidate.copy()

        return local_best_pos, local_best_fit

    # Migration cycles
    migration = 0
    while fes < max_fes:
        if strategy in {"all_to_best", "all_to_random"}:
            if strategy == "all_to_best":
                leader_idx = int(np.argmin(fitness))
            else:
                leader_idx = rng.integers(0, pop_size)
            leader_pos = pop[leader_idx].copy()

            for i in range(pop_size):
                if i == leader_idx or fes >= max_fes:
                    continue
                pop[i], fitness[i] = migrate_towards(pop[i], fitness[i], leader_pos)

        elif strategy == "all_to_all":
            new_pop = pop.copy()
            new_fitness = fitness.copy()

            for i in range(pop_size):
                best_i_pos = pop[i].copy()
                best_i_fit = fitness[i]

                for leader_idx in range(pop_size):
                    if i == leader_idx or fes >= max_fes:
                        continue
                    cand_pos, cand_fit = migrate_towards(pop[i], fitness[i], pop[leader_idx])
                    if cand_fit < best_i_fit:
                        best_i_fit = cand_fit
                        best_i_pos = cand_pos

                new_pop[i] = best_i_pos
                new_fitness[i] = best_i_fit

            pop = new_pop
            fitness = new_fitness

        migration += 1
        pop_history.append(pop.copy())

    return {
        "best_x": best_x,
        "best_fitness": best_fitness,
        "fes": fes,
        "convergence": convergence,
        "pop_history": pop_history
    }

if __name__ == "__main__":
    FUNCTIONS = {
        "Rastrigin": (rastrigin, (-5.12, 5.12)),
        "Ackley": (ackley, (-32.768, 32.768)),
        "Schwefel": (schwefel, (-500, 500)),
    }

    STRATEGIES = {
        "SOMA All-To-Best": ("all_to_best", 25),
        "SOMA All-To-Random": ("all_to_random", 25),
        "SOMA All-To-All": ("all_to_all", 10),
    }
    dim = 10
    max_fes = 30000
    runs = 30
    fes_axis = np.arange(1, max_fes + 1)

    fig, axes = plt.subplots(
        1, len(FUNCTIONS), figsize=(15, 4.5), constrained_layout=True
    )

    for ax, (func_name, (func, domain)) in zip(axes, FUNCTIONS.items()):
        bounds = [domain] * dim

        for label, (strategy, pop_size) in STRATEGIES.items():
            runs_conv = np.zeros((runs, max_fes), dtype=float)

            for run in range(runs):
                res = soma(
                    func,
                    bounds,
                    strategy=strategy,
                    pop_size=pop_size,
                    max_fes=max_fes,
                )
                runs_conv[run] = res["convergence"]

            mean_curve = np.mean(runs_conv, axis=0)
            ax.plot(fes_axis, mean_curve, label=label)

        ax.set_yscale("log")
        ax.set_xlabel("FES")
        ax.set_ylabel("Mean best value f(x)")
        ax.set_title(f"{func_name} (D={dim}, {runs} runs)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.show()