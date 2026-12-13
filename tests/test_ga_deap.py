import random

import numpy as np
import pytest

from timetable import ga_deap
from timetable.evaluation import evaluate
from timetable.ga import GAConfig, evaluate_population, fitness_ranks
from timetable.ga_deap import (
    creator,
    evaluate_individuals,
    make_offspring,
    make_toolbox,
    run_ga_deap,
    tools,
)
from timetable.generator import load_problem

SMALL = GAConfig(population_size=20, generations=15)


@pytest.fixture(scope="module")
def problem():
    return load_problem()


def individuals(*genes):
    return [creator.TimetableIndividual(g) for g in genes]


def assert_valid(individual, problem):
    assert len(individual) == problem.n_exams
    assert all(type(g) is int and 0 <= g < problem.n_gene_values for g in individual)


def test_initial_individuals_are_valid(problem):
    random.seed(0)
    toolbox = make_toolbox(problem, GAConfig())
    for _ in range(200):
        assert_valid(toolbox.individual(), problem)


def test_fitness_order_is_feasibility_first(tiny):
    infeasible_but_spread, crowded, perfect = individuals(
        [1, 4, 3], [0, 2, 5], [0, 4, 3]
    )
    population = [infeasible_but_spread, crowded, perfect]
    evaluate_individuals(tiny, population)
    assert infeasible_but_spread.evaluation.soft < crowded.evaluation.soft
    assert tools.selBest(population, 3) == [perfect, crowded, infeasible_but_spread]


def test_same_objective_and_same_order_as_numpy(problem):
    genes = np.random.default_rng(0).integers(54, size=(50, 20))
    population = individuals(*genes.tolist())
    evaluate_individuals(problem, population)
    for individual, row in zip(population, genes):
        assert individual.evaluation == evaluate(problem, row)
        assert individual.fitness.values == evaluate(problem, row).key
    numpy_order = np.argsort(
        fitness_ranks(evaluate_population(problem, genes)), kind="stable"
    )
    assert tools.selBest(population, 50) == [population[i] for i in numpy_order]


def test_crossover_and_mutation_stay_in_bounds(problem):
    random.seed(1)
    toolbox = make_toolbox(problem, GAConfig(mutation_probability=1.0))
    seen = set()
    for _ in range(500):
        first, second = toolbox.individual(), toolbox.individual()
        before = list(zip(first, second))
        toolbox.mate(first, second)
        assert all(
            sorted(pair) == sorted(after)
            for pair, after in zip(before, zip(first, second))
        )
        toolbox.mutate(first)
        assert_valid(first, problem)
        seen.update(first)
    assert seen == set(range(54))  # both ends of the range are reachable


def test_offspring_do_not_modify_parents(problem):
    random.seed(2)
    config = GAConfig(mutation_probability=1.0)
    toolbox = make_toolbox(problem, config)
    population = [toolbox.individual() for _ in range(10)]
    evaluate_individuals(problem, population)
    before = [list(p) for p in population]
    children = make_offspring(toolbox, population, 7, config)
    assert len(children) == 7
    assert [list(p) for p in population] == before
    assert all(p.fitness.valid for p in population)
    assert not any(c.fitness.valid for c in children)


def test_elitism_never_loses_the_best(problem):
    protected = GAConfig(
        population_size=10, generations=30, mutation_probability=1.0, elites=1
    )
    history = run_ga_deap(problem, protected, seed=3).history
    assert all(later <= earlier for earlier, later in zip(history, history[1:]))

    unprotected = GAConfig(
        population_size=10, generations=30, mutation_probability=1.0, elites=0
    )
    history = run_ga_deap(problem, unprotected, seed=3).history
    assert any(later > earlier for earlier, later in zip(history, history[1:]))


def test_evaluation_budget_counts_real_calls(problem, monkeypatch):
    calls = []

    def counting(*args):
        calls.append(1)
        return evaluate(*args)

    monkeypatch.setattr(ga_deap, "evaluate", counting)
    result = run_ga_deap(problem, GAConfig(), seed=42)
    assert len(calls) == result.evaluations == 80 + 200 * 78 == 15_680


def test_result_is_consistent(problem):
    result = run_ga_deap(problem, SMALL, seed=42)
    assert result.best == evaluate(problem, result.best_chromosome)
    assert result.best.key == min(result.history)
    assert len(result.history) == SMALL.generations + 1
    feasible = [i for i, (hard, _) in enumerate(result.history) if hard == 0]
    assert result.first_feasible_generation == (feasible[0] if feasible else None)


def test_same_seed_reproduces_and_global_random_is_untouched(problem):
    random.seed(123)
    expected = random.random()
    random.seed(123)
    first = run_ga_deap(problem, SMALL, seed=5)
    assert random.random() == expected
    second = run_ga_deap(problem, SMALL, seed=5)
    other = run_ga_deap(problem, SMALL, seed=6)
    assert first.history == second.history
    assert np.array_equal(first.best_chromosome, second.best_chromosome)
    assert not np.array_equal(first.best_chromosome, other.best_chromosome)
