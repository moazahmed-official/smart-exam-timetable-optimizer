import numpy as np
import pytest

from timetable.evaluation import evaluate
from timetable.ga import (
    GAConfig,
    evaluate_population,
    fitness_ranks,
    initial_population,
    make_offspring,
    mutate,
    run_ga,
    tournament_select,
    uniform_crossover,
)
from timetable.generator import load_problem

SMALL = GAConfig(population_size=20, generations=15)


@pytest.fixture(scope="module")
def problem():
    return load_problem()


def rng(seed=0):
    return np.random.default_rng(seed)


def assert_valid_genes(genes, problem):
    assert np.issubdtype(genes.dtype, np.integer)
    assert genes.min() >= 0 and genes.max() < problem.n_gene_values


def test_initial_population(problem):
    population = initial_population(problem, 80, rng())
    assert population.shape == (80, 20)
    assert_valid_genes(population, problem)
    assert np.array_equal(population, initial_population(problem, 80, rng()))


def test_ranks_put_feasibility_first(tiny):
    population = np.array([[1, 4, 3], [0, 2, 5], [0, 4, 3], [0, 4, 3]])
    evaluations = evaluate_population(tiny, population)
    assert fitness_ranks(evaluations).tolist() == [2, 1, 0, 0]


def test_tournament_prefers_better_individuals():
    ranks = np.array([3, 0, 2, 1])
    generator = rng()
    winners = [tournament_select(ranks, 3, generator) for _ in range(2000)]
    counts = np.bincount(winners, minlength=4)
    assert counts[1] > counts[3] > counts[2] > counts[0]


def test_large_tournament_finds_the_best():
    ranks = np.array([3, 0, 2, 1])
    assert tournament_select(ranks, 200, rng()) == 1


def test_crossover_swaps_genes_position_by_position(problem):
    first, second = initial_population(problem, 2, rng())
    before = first.copy(), second.copy()
    a, b = uniform_crossover(first, second, 1.0, rng(1))
    assert_valid_genes(a, problem)
    assert_valid_genes(b, problem)
    assert np.all(((a == first) & (b == second)) | ((a == second) & (b == first)))
    assert not np.array_equal(a, first) and not np.array_equal(a, second)
    assert np.array_equal(first, before[0]) and np.array_equal(second, before[1])


def test_no_crossover_copies_the_parents(problem):
    first, second = initial_population(problem, 2, rng())
    a, b = uniform_crossover(first, second, 0.0, rng())
    assert np.array_equal(a, first) and np.array_equal(b, second)
    assert not np.shares_memory(a, first)


def test_mutation_keeps_genes_valid(problem):
    original = initial_population(problem, 1, rng())[0]
    assert np.array_equal(mutate(original, 54, 0.0, rng()), original)
    generator = rng()
    for _ in range(200):
        assert_valid_genes(mutate(original, 54, 1.0, generator), problem)


def test_mutation_rate_is_per_gene():
    genes = np.zeros(100_000, dtype=np.int64)
    changed = (mutate(genes, 54, 0.05, rng()) != 0).mean()
    assert changed == pytest.approx(0.05 * 53 / 54, abs=0.004)


def test_offspring_count_and_validity(problem):
    population = initial_population(problem, 10, rng())
    ranks = fitness_ranks(evaluate_population(problem, population))
    children = make_offspring(problem, population, ranks, 7, GAConfig(), rng())
    assert children.shape == (7, 20)
    assert_valid_genes(children, problem)


def test_elitism_never_loses_the_best(problem):
    """With every gene mutated, only elitism can keep a good individual."""
    config = GAConfig(
        population_size=10, generations=30, mutation_probability=1.0, elites=1
    )
    history = run_ga(problem, config, seed=3).history
    assert all(later <= earlier for earlier, later in zip(history, history[1:]))

    without = GAConfig(
        population_size=10, generations=30, mutation_probability=1.0, elites=0
    )
    unprotected = run_ga(problem, without, seed=3).history
    assert any(later > earlier for earlier, later in zip(unprotected, unprotected[1:]))


def test_result_is_consistent(problem):
    result = run_ga(problem, SMALL, seed=42)
    assert result.best == evaluate(problem, result.best_chromosome)
    assert result.best.key == min(result.history)
    assert len(result.history) == SMALL.generations + 1
    assert result.evaluations == 20 + 15 * (20 - 2)
    feasible = [i for i, (hard, _) in enumerate(result.history) if hard == 0]
    assert result.first_feasible_generation == (feasible[0] if feasible else None)
    assert result.runtime_seconds > 0


def test_same_seed_reproduces_the_search(problem):
    first = run_ga(problem, SMALL, seed=5)
    second = run_ga(problem, SMALL, seed=5)
    other = run_ga(problem, SMALL, seed=6)
    assert first.history == second.history
    assert np.array_equal(first.best_chromosome, second.best_chromosome)
    assert not np.array_equal(first.best_chromosome, other.best_chromosome)


def test_solves_the_tiny_problem(tiny):
    result = run_ga(tiny, GAConfig(population_size=30, generations=40), seed=1)
    assert result.best.key == (0, 0)


@pytest.mark.parametrize(
    "bad",
    [{"elites": 80}, {"tournament_size": 0}, {"mutation_probability": 1.5}],
)
def test_config_validation(bad):
    with pytest.raises(ValueError):
        GAConfig(**bad)
