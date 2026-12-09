import numpy as np
import struct


def bits_to_ieee754(bits_32, bounds_min, bounds_max):
    byte_str = np.packbits(bits_32).tobytes()
    try:
        value = struct.unpack("!f", byte_str)[0]
        if np.isnan(value) or np.isinf(value):
            return np.random.uniform(bounds_min, bounds_max)
        return float(value)
    except:
        return np.random.uniform(bounds_min, bounds_max)


def bits_to_fixed_point(bits_32):
    byte_str = np.packbits(bits_32).tobytes()
    signed_int = struct.unpack("!i", byte_str)[0]

    value = signed_int / 65536.0

    return float(value)

def bits_to_bcd(bits_32):
    sign_value = np.packbits(bits_32[:4])[0] >> 4
    is_negative = (sign_value >= 8)

    digits = []

    for i in range(1, 8):
        nibble = bits_32[i * 4 : (i + 1) * 4]
        digit_value = np.packbits(nibble)[0] >> 4
        if digit_value > 9:
            digit_value = 9
        digits.append(str(digit_value))

    num_str = "".join(digits[:4]) + "." + "".join(digits[4:])
    value = float(num_str)

    if is_negative:
        return -value
    else:
        return value

def decode_chromosome(chromosome_320, dimension, mode, bounds_min, bounds_max):
    decoded_vector = []

    for D in range(dimension):
        bits_32 = chromosome_320[D * 32 : (D + 1) * 32]

        if mode == "IEEE754":
            value = bits_to_ieee754(bits_32, bounds_min, bounds_max)
        elif mode == "Fixed_point":
            value = bits_to_fixed_point(bits_32)
        else:
            value = bits_to_bcd(bits_32)

        if value < bounds_min:
            value = bounds_min
        if value > bounds_max:
            value = bounds_max

        decoded_vector.append(value)

    return np.array(decoded_vector)

def rank_selection(sorted_population, population_size):
    ranks = np.arange(population_size, 0, -1)
    probabilities = ranks / np.sum(ranks)
    random_indices = np.random.choice(population_size, 2, p=probabilities)

    return sorted_population[random_indices[0]].copy(), sorted_population[random_indices[1]].copy()


def single_point_crossover(parent1, parent2):
    crossover_point = np.random.randint(1, len(parent1))
    child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
    child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])

    return child1, child2

def mutate_binary(individual):
    mutated = individual.copy()
    p_mutation = 1 / len(mutated)

    for i in range(len(mutated)):
        if np.random.rand() <p_mutation:
            mutated[i] = 1 -mutated[i]
    return mutated

def mutate_real_gaussian(individual, bounds_min, bounds_max, p_mutation=0.1, sigma=0.5):
    mutated = individual.copy()
    for i in range(len(mutated)):
        if np.random.rand() < p_mutation:
            mutated[i] += np.random.normal(0, sigma)
            if mutated[i] > bounds_max:
                mutated[i] = bounds_max
            if mutated[i] < bounds_min:
                mutated[i] = bounds_min
    return mutated

def mutate_real_uniform(individual, bounds_min, bounds_max, p_mutation=0.1):
    mutated = individual.copy()
    for i in range(len(mutated)):
        if np.random.rand() < p_mutation:
            mutated[i] = np.random.uniform(bounds_min, bounds_max)

    return mutated


def genetic_algorithm(
        mode,
        evaluations,
        fitness_function,
        bounds_min,
        bounds_max,
        dimension,
        population_size,
        elitism_percentage,
        optimum,
        p_mutation=0.1,
        sigma=0.5,
        stop_tol=1e-8
):
    if mode in ["IEEE754", "Fixed_point", "BCD"]:
        is_binary = True
    elif mode in ["Gaussian", "Uniform"]:
        is_binary = False
    else:
        raise ValueError(f"Unsupported GA mode: {mode}")

    fes = 0
    best_fitness = np.inf
    best_error = np.inf
    best_x = None
    best_fitness_history = []
    error_history = []

    def evaluate_chromosome(chrom):
        nonlocal fes, best_fitness, best_error, best_x
        if fes >= evaluations or best_error < stop_tol:
            return np.inf

        real_x = decode_chromosome(chrom, dimension, mode, bounds_min, bounds_max) if is_binary else chrom
        fit = float(fitness_function(real_x))
        fes += 1

        err = abs(fit - optimum)
        if err < best_error:
            best_error = err
        if fit < best_fitness:
            best_fitness = fit
            best_x = real_x.copy()

        best_fitness_history.append(best_fitness)
        error_history.append((fes, best_error))
        return fit

    if is_binary:
        population = np.random.randint(0, 2, size=(population_size, dimension * 32))
    else:
        population = np.random.uniform(bounds_min, bounds_max, size=(population_size, dimension))

    fitness_values = np.full(population_size, np.inf, dtype=float)
    for i in range(population_size):
        if fes >= evaluations or best_error < stop_tol:
            break
        fitness_values[i] = evaluate_chromosome(population[i])

    elites_count = max(1, int(population_size * elitism_percentage))


    while fes < evaluations and best_error >= stop_tol:
        sorted_indices = np.argsort(fitness_values)
        sorted_fitness = fitness_values[sorted_indices]
        sorted_population = population[sorted_indices]

        # Elitism
        new_population = [ind.copy() for ind in sorted_population[:elites_count]]

        # Doplnění populace
        while len(new_population) < population_size:
            parent1, parent2 = rank_selection(sorted_population, population_size)
            child1, child2 = single_point_crossover(parent1, parent2)

            if is_binary:
                child1 = mutate_binary(child1)
                child2 = mutate_binary(child2)
            else:
                if mode == "Gaussian":
                    child1 = mutate_real_gaussian(child1, bounds_min, bounds_max, p_mutation=p_mutation, sigma=sigma)
                    child2 = mutate_real_gaussian(child2, bounds_min, bounds_max, p_mutation=p_mutation, sigma=sigma)
                else:
                    child1 = mutate_real_uniform(child1, bounds_min, bounds_max, p_mutation=p_mutation)
                    child2 = mutate_real_uniform(child2, bounds_min, bounds_max, p_mutation=p_mutation)

            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)

        population = np.array(new_population)

        new_fitness = np.full(population_size, np.inf, dtype=float)
        new_fitness[:elites_count] = sorted_fitness[:elites_count]

        for i in range(elites_count, population_size):
            if fes >= evaluations or best_error < stop_tol:
                break
            new_fitness[i] = evaluate_chromosome(population[i])

        fitness_values = new_fitness

    return {
        "best_x": best_x,
        "best_fitness": best_fitness,
        "best_error": best_error,
        "fes": fes,
        "history": error_history,
        "fitness_history": best_fitness_history,
    }
