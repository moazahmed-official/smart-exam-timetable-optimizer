"""Genetic Algorithm written from scratch with NumPy.

Fitness is ``Evaluation.key = (hard, soft)``, minimised lexicographically.

One generation:
  1. copy the best ``elites`` individuals unchanged;
  2. repeatedly pick two parents by tournament, apply uniform crossover with
     probability ``crossover_probability`` (otherwise copy the parents), then
     mutate each child gene by gene;
  3. evaluate every new child.
The loop stops after exactly ``generations`` generations.
"""

import time
from dataclasses import dataclass

import numpy as np

from .evaluation import Evaluation, evaluate
from .model import Problem


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 80
    generations: int = 200
    tournament_size: int = 3
    crossover_probability: float = 0.8
    mutation_probability: float = 0.05  # per gene
    elites: int = 2

    def __post_init__(self) -> None:
        if self.population_size < 2 or self.generations < 0:
            raise ValueError("need at least 2 individuals and 0 generations")
        if self.tournament_size < 1:
            raise ValueError("tournament size must be at least 1")
        if not 0 <= self.elites < self.population_size:
            raise ValueError("elites must be in [0, population_size)")
        for value in (self.crossover_probability, self.mutation_probability):
            if not 0 <= value <= 1:
                raise ValueError("probabilities must be in [0, 1]")


@dataclass(frozen=True)
class GAResult:
    seed: int
    best_chromosome: np.ndarray
    best: Evaluation
    history: list[tuple[int, int]]  # best (hard, soft); index 0 = initial
    first_feasible_generation: int | None
    evaluations: int
    runtime_seconds: float


def initial_population(
    problem: Problem, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Uniformly random chromosomes, shape (size, n_exams)."""
    return rng.integers(problem.n_gene_values, size=(size, problem.n_exams))


def evaluate_population(
    problem: Problem, population: np.ndarray
) -> list[Evaluation]:
    return [evaluate(problem, chromosome) for chromosome in population]


def fitness_ranks(evaluations: list[Evaluation]) -> np.ndarray:
    """Dense rank of each individual by (hard, soft); 0 is best, ties equal."""
    keys = np.array([evaluation.key for evaluation in evaluations])
    _, ranks = np.unique(keys, axis=0, return_inverse=True)
    return ranks.ravel()


def tournament_select(
    ranks: np.ndarray, size: int, rng: np.random.Generator
) -> int:
    """Index of the best of ``size`` individuals drawn with replacement.

    Among equally fit aspirants the first one drawn wins, which is random.
    """
    aspirants = rng.integers(len(ranks), size=size)
    return int(aspirants[np.argmin(ranks[aspirants])])


def uniform_crossover(
    first: np.ndarray,
    second: np.ndarray,
    probability: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return two new children.

    With the given probability the pair is crossed: each gene position is then
    swapped with probability 0.5. Otherwise the children copy the parents.
    """
    if rng.random() >= probability:
        return first.copy(), second.copy()
    swap = rng.random(first.size) < 0.5
    return np.where(swap, second, first), np.where(swap, first, second)


def mutate(
    chromosome: np.ndarray,
    n_gene_values: int,
    probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a copy with each gene redrawn uniformly with ``probability``.

    The new value may equal the old one.
    """
    redraw = rng.random(chromosome.size) < probability
    fresh = rng.integers(n_gene_values, size=chromosome.size)
    return np.where(redraw, fresh, chromosome)


def make_offspring(
    problem: Problem,
    population: np.ndarray,
    ranks: np.ndarray,
    count: int,
    config: GAConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Selection, crossover and mutation: ``count`` new chromosomes."""
    children: list[np.ndarray] = []
    while len(children) < count:
        first = population[tournament_select(ranks, config.tournament_size, rng)]
        second = population[tournament_select(ranks, config.tournament_size, rng)]
        for child in uniform_crossover(
            first, second, config.crossover_probability, rng
        ):
            children.append(
                mutate(
                    child,
                    problem.n_gene_values,
                    config.mutation_probability,
                    rng,
                )
            )
    return np.array(children[:count])


def run_ga(
    problem: Problem, config: GAConfig = GAConfig(), seed: int = 42
) -> GAResult:
    """Run the GA once. The same arguments give the same search."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)

    population = initial_population(problem, config.population_size, rng)
    evaluations = evaluate_population(problem, population)
    evaluation_count = len(population)
    ranks = fitness_ranks(evaluations)

    best = evaluations[int(np.argmin(ranks))]
    history = [best.key]
    first_feasible = 0 if best.is_feasible else None
    best_chromosome = population[int(np.argmin(ranks))].copy()

    for generation in range(1, config.generations + 1):
        elite = np.argsort(ranks, kind="stable")[: config.elites]
        children = make_offspring(
            problem,
            population,
            ranks,
            config.population_size - config.elites,
            config,
            rng,
        )
        population = np.concatenate([population[elite], children])
        evaluations = [evaluations[i] for i in elite] + evaluate_population(
            problem, children
        )
        evaluation_count += len(children)
        ranks = fitness_ranks(evaluations)

        leader = int(np.argmin(ranks))
        history.append(evaluations[leader].key)
        # Tracked separately so the result is right even with elites=0.
        if evaluations[leader].key < best.key:
            best = evaluations[leader]
            best_chromosome = population[leader].copy()
        if first_feasible is None and best.is_feasible:
            first_feasible = generation

    return GAResult(
        seed=seed,
        best_chromosome=best_chromosome,
        best=best,
        history=history,
        first_feasible_generation=first_feasible,
        evaluations=evaluation_count,
        runtime_seconds=time.perf_counter() - start,
    )
