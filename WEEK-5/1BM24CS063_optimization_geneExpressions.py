

import random
import math

NUM_TASKS = 30
NUM_PROCESSORS = 4

POPULATION_SIZE = 50
GENERATIONS = 100

CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1

ALPHA = 0.8
BETA = 0.2

random.seed(42)

task_loads = [
    random.randint(10, 100)
    for _ in range(NUM_TASKS)
]

processor_speeds = [1.0, 1.2, 1.5, 2.0]


FUNCTIONS = ["+", "-", "*", "/", "min", "max"]

TERMINALS = [
    "T",       # Task load
    "S",       # Processor speed
    "L",       # Current processor load
    "1", "2", "3", "4", "5"
]

HEAD_LENGTH = 8
TAIL_LENGTH = HEAD_LENGTH * 2 + 1

CHROMOSOME_LENGTH = HEAD_LENGTH + TAIL_LENGTH

GENE_LENGTH = CHROMOSOME_LENGTH


def create_chromosome():

    chromosome = []

    for i in range(GENE_LENGTH):

        if i < HEAD_LENGTH:

            symbol = random.choice(
                FUNCTIONS + TERMINALS
            )

        else:

            symbol = random.choice(TERMINALS)

        chromosome.append(symbol)

    return chromosome


def create_population():

    return [
        create_chromosome()
        for _ in range(POPULATION_SIZE)
    ]


def decode_expression(chromosome):

    tokens = []

    for symbol in chromosome:

        if symbol in FUNCTIONS:

            tokens.append(symbol)

        else:

            tokens.append(symbol)

    return tokens


def evaluate_expression(tokens, task, speed, load):

    variables = {
        "T": task,
        "S": speed,
        "L": load,
        "1": 1.0,
        "2": 2.0,
        "3": 3.0,
        "4": 4.0,
        "5": 5.0
    }

    def parse(index):

        if index >= len(tokens):
            return 1.0, index

        symbol = tokens[index]

        if symbol in variables:

            return variables[symbol], index + 1

        if symbol in FUNCTIONS:

            left, next_index = parse(index + 1)

            right, next_index = parse(next_index)

            if symbol == "+":
                result = left + right

            elif symbol == "-":
                result = left - right

            elif symbol == "*":
                result = left * right

            elif symbol == "/":

                if abs(right) < 0.000001:
                    result = left
                else:
                    result = left / right

            elif symbol == "min":
                result = min(left, right)

            elif symbol == "max":
                result = max(left, right)

            return result, next_index

        return 1.0, index + 1

    try:

        result, _ = parse(0)

        if not math.isfinite(result):
            return 1e9

        return max(-1e9, min(result, 1e9))

    except (ValueError, OverflowError, ZeroDivisionError):

        return 1e9


def allocate_tasks(chromosome):

    tokens = decode_expression(chromosome)

    processor_load = [
        0.0 for _ in range(NUM_PROCESSORS)
    ]

    allocation = []

    for task in task_loads:

        scores = []

        for p in range(NUM_PROCESSORS):

            score = evaluate_expression(
                tokens,
                float(task),
                processor_speeds[p],
                processor_load[p]
            )

            scores.append(score)

        selected = scores.index(min(scores))

        allocation.append(selected)

        execution_time = (
            task / processor_speeds[selected]
        )

        processor_load[selected] += execution_time

    return allocation, processor_load


def fitness_function(chromosome):

    allocation, loads = allocate_tasks(chromosome)

    makespan = max(loads)

    average = sum(loads) / NUM_PROCESSORS

    variance = sum(
        (load - average) ** 2
        for load in loads
    ) / NUM_PROCESSORS

    imbalance = math.sqrt(variance)

    fitness = (
        ALPHA * makespan +
        BETA * imbalance
    )

    return fitness


def selection(population):

    candidates = random.sample(
        population,
        3
    )

    best = min(
        candidates,
        key=fitness_function
    )

    return best[:]


def crossover(parent1, parent2):

    child1 = parent1[:]
    child2 = parent2[:]

    if random.random() < CROSSOVER_RATE:

        point = random.randint(
            1,
            GENE_LENGTH - 1
        )

        child1 = (
            parent1[:point] +
            parent2[point:]
        )

        child2 = (
            parent2[:point] +
            parent1[point:]
        )

    return child1, child2


def mutation(chromosome):

    for i in range(GENE_LENGTH):

        if random.random() < MUTATION_RATE:

            if i < HEAD_LENGTH:

                chromosome[i] = random.choice(
                    FUNCTIONS + TERMINALS
                )

            else:

                chromosome[i] = random.choice(
                    TERMINALS
                )

    return chromosome


def run_gep():

    population = create_population()

    best_history = []

    best_chromosome = None

    best_fitness = float("inf")

    for generation in range(GENERATIONS):

        population.sort(
            key=fitness_function
        )

        current_best = population[0]

        current_fitness = fitness_function(
            current_best
        )

        if current_fitness < best_fitness:

            best_fitness = current_fitness

            best_chromosome = current_best[:]

        best_history.append(best_fitness)

        print(
            "Generation:",
            generation + 1,
            "Best Fitness:",
            round(best_fitness, 4)
        )

        new_population = []

        
        new_population.append(
            best_chromosome[:]
        )

        while len(new_population) < POPULATION_SIZE:

            parent1 = selection(population)

            parent2 = selection(population)

            child1, child2 = crossover(
                parent1,
                parent2
            )

            child1 = mutation(child1)

            child2 = mutation(child2)

            new_population.append(child1)

            if len(new_population) < POPULATION_SIZE:

                new_population.append(child2)

        population = new_population

    return best_chromosome, best_history



if __name__ == "__main__":

    print("GENE EXPRESSION PROGRAMMING")
    print("LOAD BALANCING OPTIMIZATION")
    print("--------------------------------")

    best, history = run_gep()

    allocation, loads = allocate_tasks(best)

    print("\nBEST CHROMOSOME:")
    print(best)

    print("\nTASK ALLOCATION:")
    print("--------------------------------")

    for i, processor in enumerate(allocation):

        print(
            "Task",
            i + 1,
            "-> Processor",
            processor + 1
        )

    print("\nPROCESSOR LOADS:")
    print("--------------------------------")

    for i, load in enumerate(loads):

        print(
            "Processor",
            i + 1,
            ":",
            round(load, 2)
        )

    average = sum(loads) / NUM_PROCESSORS

    imbalance = math.sqrt(
        sum(
            (load - average) ** 2
            for load in loads
        ) / NUM_PROCESSORS
    )

    print("\nFINAL PERFORMANCE:")
    print("--------------------------------")

    print(
        "Maximum Completion Time:",
        round(max(loads), 2)
    )

    print(
        "Average Processor Load:",
        round(average, 2)
    )

    print(
        "Load Imbalance:",
        round(imbalance, 2)
    )

    print(
        "Best Fitness:",
        round(fitness_function(best), 4)
    )

    print("\nOPTIMIZATION COMPLETED")
