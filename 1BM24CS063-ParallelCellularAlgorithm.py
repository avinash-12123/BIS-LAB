
import numpy as np
import random
from concurrent.futures import ProcessPoolExecutor

NUM_TASKS = 30
NUM_PROCESSORS = 4

GRID_ROWS = 4
GRID_COLS = 4

POPULATION_SIZE = GRID_ROWS * GRID_COLS
GENERATIONS = 100

MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8


task_loads = np.random.randint(
    10, 100, NUM_TASKS
)

processor_speeds = np.array([1.0, 1.2, 1.5, 2.0])

def evaluate(solution):

    processor_load = np.zeros(NUM_PROCESSORS)

    for task in range(NUM_TASKS):

        processor = solution[task]

        execution_time = (
            task_loads[task] /
            processor_speeds[processor]
        )

        processor_load[processor] += execution_time

    makespan = np.max(processor_load)

    average_load = np.mean(processor_load)

    imbalance = np.std(processor_load)

    fitness = makespan + 0.05 * imbalance

    return fitness


def initialize_population():

    population = []

    for _ in range(POPULATION_SIZE):

        solution = np.random.randint(
            0,
            NUM_PROCESSORS,
            NUM_TASKS
        )

        population.append(solution)

    return population


def get_neighbors(index):

    row = index // GRID_COLS
    col = index % GRID_COLS

    neighbors = []

    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:

            if dr == 0 and dc == 0:
                continue

            r = (row + dr) % GRID_ROWS
            c = (col + dc) % GRID_COLS

            neighbors.append(
                r * GRID_COLS + c
            )

    return neighbors


def selection(population, fitness, neighbors):

    candidates = random.sample(
        neighbors,
        2
    )

    best = min(
        candidates,
        key=lambda i: fitness[i]
    )

    return population[best]


def crossover(parent1, parent2):

    if random.random() > CROSSOVER_RATE:
        return parent1.copy()

    mask = np.random.rand(NUM_TASKS) < 0.5

    child = np.where(
        mask,
        parent1,
        parent2
    )

    return child

def mutation(solution):

    for i in range(NUM_TASKS):

        if random.random() < MUTATION_RATE:

            solution[i] = random.randint(
                0,
                NUM_PROCESSORS - 1
            )

    return solution

def evolve_cell(args):

    index, population, fitness = args

    neighbors = get_neighbors(index)

    parent1 = selection(
        population,
        fitness,
        neighbors
    )

    parent2 = selection(
        population,
        fitness,
        neighbors
    )

    child = crossover(
        parent1,
        parent2
    )

    child = mutation(child)

    child_fitness = evaluate(child)

    # Replace current cell if better
    if child_fitness < fitness[index]:

        return index, child, child_fitness

    return index, population[index], fitness[index]

def parallel_cellular_algorithm():

    population = initialize_population()

    fitness = [
        evaluate(solution)
        for solution in population
    ]

    best_history = []

    with ProcessPoolExecutor() as executor:

        for generation in range(GENERATIONS):

            
            tasks = [
                (i, population, fitness)
                for i in range(POPULATION_SIZE)
            ]

            results = list(
                executor.map(
                    evolve_cell,
                    tasks
                )
            )

           
            for index, child, child_fitness in results:

                population[index] = child
                fitness[index] = child_fitness

            best_fitness = min(fitness)

            best_history.append(best_fitness)

            print(
                f"Generation {generation + 1}: "
                f"Best Fitness = {best_fitness:.4f}"
            )

    best_index = np.argmin(fitness)

    best_solution = population[best_index]

    return best_solution, fitness[best_index], best_history


def display_results(solution):

    processor_load = np.zeros(NUM_PROCESSORS)

    print("\nFINAL TASK ALLOCATION")
    print("-----------------------------")

    for task in range(NUM_TASKS):

        processor = solution[task]

        execution_time = (
            task_loads[task] /
            processor_speeds[processor]
        )

        processor_load[processor] += execution_time

        print(
            f"Task {task + 1}: "
            f"Processor {processor + 1}"
        )

    print("\nPROCESSOR LOADS")
    print("-----------------------------")

    for i in range(NUM_PROCESSORS):

        print(
            f"Processor {i + 1}: "
            f"{processor_load[i]:.2f}"
        )

    print(
        "\nMaximum completion time:",
        round(np.max(processor_load), 2)
    )

    print(
        "Load imbalance (standard deviation):",
        round(np.std(processor_load), 2)
    )




if __name__ == "__main__":

    best_solution, best_fitness, history = (
        parallel_cellular_algorithm()
    )

    print("\nBEST FITNESS:", best_fitness)

    display_results(best_solution)
