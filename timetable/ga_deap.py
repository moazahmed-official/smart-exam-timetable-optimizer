"""The same Genetic Algorithm as ``ga.py``, built on DEAP.

Selection, crossover, mutation and elite selection are DEAP's own operators.
The generation loop is written here because ``algorithms.eaSimple`` has no
elitism and re-evaluates only the children that changed, which would break the
shared evaluation budget.

DEAP's operators draw from Python's global ``random`` module, so the same seed
does not give the same search path as the NumPy version.
"""

import random
import time

import numpy as np
from deap import base, creator, tools

from .evaluation import evaluate
from .ga import GAConfig, GAResult
from .model import Problem

# Swap probability of each gene once a pair is crossed (same as ga.py).
CROSSOVER_GENE_PROBABILITY = 0.5

# Negative weights mean "minimise"; DEAP compares the two objectives in order.
creator.create("TimetableFitness", base.Fitness, weights=(-1.0, -1.0))
creator.create("TimetableIndividual", list, fitness=creator.TimetableFitness)


def make_toolbox(problem: Problem, config: GAConfig) -> base.Toolbox:
    def random_individual():
        return creator.TimetableIndividual(
            random.randrange(problem.n_gene_values)
            for _ in range(problem.n_exams)
        )

    toolbox = base.Toolbox()
    toolbox.register("individual", random_individual)
    toolbox.register(
        "select", tools.selTournament, tournsize=config.tournament_size
    )
    toolbox.register("mate", tools.cxUniform, indpb=CROSSOVER_GENE_PROBABILITY)
    toolbox.register(
        "mutate",
        tools.mutUniformInt,
        low=0,
        up=problem.n_gene_values - 1,  # inclusive
        indpb=config.mutation_probability,
    )
    return toolbox


def evaluate_individuals(problem: Problem, individuals: list) -> None:
    """Score each individual with the shared objective function."""
    for individual in individuals:
        individual.evaluation = evaluate(problem, individual)
        individual.fitness.values = individual.evaluation.key


def make_offspring(
    toolbox: base.Toolbox, population: list, count: int, config: GAConfig
) -> list:
    """Selection, crossover and mutation: ``count`` unevaluated children."""
    children: list = []
    while len(children) < count:
        # Clone because DEAP's operators modify individuals in place.
        pair = [toolbox.clone(p) for p in toolbox.select(population, 2)]
        if random.random() < config.crossover_probability:
            toolbox.mate(*pair)
        for child in pair:
            toolbox.mutate(child)
            del child.fitness.values
            children.append(child)
    return children[:count]


def _evolve(problem: Problem, config: GAConfig, seed: int) -> GAResult:
    start = time.perf_counter()
    random.seed(seed)
    toolbox = make_toolbox(problem, config)

    population = [toolbox.individual() for _ in range(config.population_size)]
    evaluate_individuals(problem, population)
    evaluation_count = len(population)

    best = toolbox.clone(tools.selBest(population, 1)[0])
    history = [best.evaluation.key]
    first_feasible = 0 if best.evaluation.is_feasible else None

    for generation in range(1, config.generations + 1):
        elites = [
            toolbox.clone(e) for e in tools.selBest(population, config.elites)
        ]
        children = make_offspring(
            toolbox, population, config.population_size - config.elites, config
        )
        evaluate_individuals(problem, children)
        evaluation_count += len(children)
        population = elites + children

        leader = tools.selBest(population, 1)[0]
        history.append(leader.evaluation.key)
        if leader.fitness > best.fitness:  # "greater" means better in DEAP
            best = toolbox.clone(leader)
        if first_feasible is None and best.evaluation.is_feasible:
            first_feasible = generation

    return GAResult(
        seed=seed,
        best_chromosome=np.array(best, dtype=np.int64),
        best=best.evaluation,
        history=history,
        first_feasible_generation=first_feasible,
        evaluations=evaluation_count,
        runtime_seconds=time.perf_counter() - start,
    )


def run_ga_deap(
    problem: Problem, config: GAConfig = GAConfig(), seed: int = 42
) -> GAResult:
    """Run the DEAP GA once, leaving the global random state as it was."""
    state = random.getstate()
    try:
        return _evolve(problem, config, seed)
    finally:
        random.setstate(state)
