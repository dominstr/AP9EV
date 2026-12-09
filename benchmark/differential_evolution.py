import numpy as np

variants = [
        ('rand1', "Rand/1"),
        ('best1', "Best/1"),
        ('jDE',   "jDE"),
    ]


def differential_evolution(
    func,
    dimension,
    bounds,
    population_size,
    max_fes,
    optimum,
    variant="jDE",
    F=0.5,
    CR=0.9,
    tau1=0.1,
    tau2=0.1,
    stop_tol=1e-8,
):
    bounds_array = np.asarray(bounds, dtype=float)
    if bounds_array.ndim == 1 and bounds_array.shape[0] == 2:
        lower_b = np.full(dimension, bounds_array[0], dtype=float)
        upper_b = np.full(dimension, bounds_array[1], dtype=float)
    else:
        lower_b = bounds_array[:, 0]
        upper_b = bounds_array[:, 1]

    fes = 0
    best_error = np.inf
    best_fitness = np.inf
    best_x = None
    history = []

    def evaluate(x):
        nonlocal fes, best_error, best_fitness, best_x
        if fes >= max_fes or best_error < stop_tol:
            return np.inf
        val = float(func(x))
        fes += 1
        err = abs(val - optimum)
        if err < best_error:
            best_error = err
        if val < best_fitness:
            best_fitness = val
            best_x = x.copy()
        history.append((fes, best_error))
        return val

    # random population
    pop = lower_b + np.random.rand(population_size, dimension) * (upper_b - lower_b)
    fitness = np.full(population_size, np.inf, dtype=float)
    for i, p in enumerate(pop):
        if fes >= max_fes or best_error < stop_tol:
            break
        fitness[i] = evaluate(p)

    # jDE autoadaptation
    jde_F = np.full(population_size, F, dtype=float)
    jde_CR = np.full(population_size, CR, dtype=float)

    while fes < max_fes and best_error >= stop_tol:
        best_idx = int(np.argmin(fitness))
        new_pop, new_fitness = np.copy(pop), np.copy(fitness)

        for i in range(population_size):
            if fes >= max_fes or best_error < stop_tol:
                break

            # parameter adaptation
            if variant == "jDE":
                if np.random.random() < tau1:
                    F_i = 0.1 + np.random.rand() * 0.8
                else:
                    F_i = jde_F[i]

                if np.random.random() < tau2:
                    CR_i = np.random.rand()
                else:
                    CR_i = jde_CR[i]
            else:
                F_i = F
                CR_i = CR

            candidates = [idx for idx in range(population_size) if idx != i]

            if variant == "best1":
                r1, r2 = np.random.choice(candidates, 2, replace=False)
                v_i = pop[best_idx] + F_i * (pop[r1] - pop[r2])
            elif variant in {"rand1", "jDE"}:
                r1, r2, r3 = np.random.choice(candidates, 3, replace=False)
                v_i = pop[r1] + F_i * (pop[r2] - pop[r3])
            else:
                raise ValueError(f"Unknown DE variant: {variant}")

            # crossover
            j_rand = np.random.randint(0, dimension)
            cross_mask = np.random.rand(dimension) < CR_i
            cross_mask[j_rand] = True
            u_i = np.where(cross_mask, v_i, pop[i])
            u_i = np.clip(u_i, lower_b, upper_b)

            # selection
            f_u = evaluate(u_i)
            if f_u <= fitness[i]:
                new_pop[i] = u_i
                new_fitness[i] = f_u
                if variant == "jDE":
                    jde_F[i] = F_i
                    jde_CR[i] = CR_i

        pop = new_pop
        fitness = new_fitness

    return {
        "best_x": best_x,
        "best_fitness": best_fitness,
        "best_error": best_error,
        "fes": fes,
        "history": history,
    }