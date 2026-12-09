import numpy as np

strategies = {
    "SOMA All-To-Best": ("all_to_best", 25),
    "SOMA All-To-Random": ("all_to_random", 25),
    "SOMA All-To-All": ("all_to_all", 10),
}

def soma(
        func,
        dimension,
        bounds,
        optimum,
        strategy="all_to_best",
        population_size=25,
        step=0.3,
        path_length=3.0,
        prt=0.1,
        max_fes=10000,
        stop_tol: float = 1e-8
):
    if strategy not in {"all_to_best", "all_to_all", "all_to_random"}:
        raise ValueError(f"Invalid strategy: {strategy}")

    rng = np.random.default_rng()
    bounds_array = np.asarray(bounds, dtype=float)
    if bounds_array.ndim == 1 and bounds_array.shape[0] == 2:
        lower_bound = np.full(dimension, bounds_array[0], dtype=float)
        upper_bound = np.full(dimension, bounds_array[1], dtype=float)
    else:
        lower_bound = bounds_array[:, 0]
        upper_bound = bounds_array[:, 1]

    fes = 0
    best_x = None
    best_fitness = np.inf
    best_error = np.inf
    history = []

    def evaluate(x):
        nonlocal fes, best_x, best_fitness, best_error
        if fes >= max_fes or best_error < stop_tol:
            return np.inf
        fit_value = float(func(x))
        fes += 1
        err = abs(fit_value - optimum)
        if err < best_error:
            best_error = err
        if fit_value < best_fitness:
            best_fitness = fit_value
            best_x = x.copy()
        history.append((fes, best_error))
        return fit_value

    # Population init
    pop = rng.uniform(lower_bound, upper_bound, size=(population_size, dimension))
    fitness = np.full(population_size, np.inf, dtype=float)

    for i in range(population_size):
        if fes >= max_fes or best_error < stop_tol:
            break
        fitness[i] = evaluate(pop[i])

    steps = np.arange(step, path_length + step, step)

    def migrate_towards(start_pos, start_fit, leader_pos):
        local_best_pos = start_pos.copy()
        local_best_fit = start_fit

        for step in steps:
            if fes >= max_fes or best_error < stop_tol:
                break

            prt_vector = (rng.random(dimension) < prt).astype(float)
            if not np.any(prt_vector):
                prt_vector[rng.integers(0, dimension)] = 1.0

            candidate = start_pos + (leader_pos - start_pos) * step * prt_vector
            out = (candidate < lower_bound) | (candidate > upper_bound)
            if np.any(out):
                candidate[out] = rng.uniform(lower_bound[out], upper_bound[out])

            cand_fit = evaluate(candidate)
            if cand_fit < local_best_fit:
                local_best_fit = cand_fit
                local_best_pos = candidate.copy()

        return local_best_pos, local_best_fit

    while fes < max_fes and best_error >= stop_tol:
        if strategy in {"all_to_best", "all_to_random"}:
            if strategy == "all_to_best":
                leader_idx = int(np.argmin(fitness))
            else:
                leader_idx = int(rng.integers(0, population_size))
            leader_pos = pop[leader_idx].copy()

            for i in range(population_size):
                if fes >= max_fes or best_error < stop_tol:
                    break
                if i == leader_idx:
                    continue
                pop[i], fitness[i] = migrate_towards(pop[i], fitness[i], leader_pos)

        elif strategy == "all_to_all":
            new_pop = pop.copy()
            new_fitness = fitness.copy()

            for i in range(population_size):
                if fes >= max_fes or best_error < stop_tol:
                    break
                best_i_pos = pop[i].copy()
                best_i_fit = fitness[i]

                for leader_idx in range(population_size):
                    if fes >= max_fes or best_error < stop_tol:
                        break
                    if i == leader_idx:
                        continue
                    cand_pos, cand_fit = migrate_towards(pop[i], fitness[i], pop[leader_idx])
                    if cand_fit < best_i_fit:
                        best_i_fit = cand_fit
                        best_i_pos = cand_pos

                new_pop[i] = best_i_pos
                new_fitness[i] = best_i_fit

            pop = new_pop
            fitness = new_fitness

    return {
        "best_x": best_x,
        "best_fitness": best_fitness,
        "best_error": best_error,
        "fes": fes,
        "history": history,
    }