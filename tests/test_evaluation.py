from dataclasses import replace

import numpy as np
import pytest

from timetable.encoding import decode, random_chromosome
from timetable.evaluation import evaluate, min_daily_square_sum
from timetable.generator import load_problem
from timetable.validation import describe_violations, validate_problem

# In the tiny problem: slots 0,1 are day 1 and slots 2,3 are day 2.
# Gene 0 = slot 0 big, 1 = slot 0 small, 2 = slot 1 big, 4 = slot 2 big.


def test_perfect_timetable(tiny):
    result = evaluate(tiny, [0, 4, 3])  # E3 in the small room, slot 1
    assert result.is_feasible
    assert result.key == (0, 0)
    assert describe_violations(tiny, [0, 4, 3]) == []


def test_student_clash_counts_each_student(tiny):
    result = evaluate(tiny, [0, 1, 4])
    assert result.student_clashes == 2
    assert result.room_clashes == 0
    assert result.capacity_violations == 1  # E2 (2 students) in "small"


def test_room_clash_counts_exam_pairs(tiny):
    assert evaluate(tiny, [0, 4, 0]).room_clashes == 1
    assert evaluate(tiny, [0, 0, 0]).room_clashes == 3


def test_capacity_boundary(tiny):
    assert evaluate(tiny, [0, 4, 3]).capacity_violations == 0  # 1 of 1 seat
    assert evaluate(tiny, [1, 4, 3]).capacity_violations == 1  # 2 of 1 seat


def test_soft_penalties(tiny):
    result = evaluate(tiny, [0, 2, 3])  # everything on day 1
    assert result.same_day_pairs == 2  # S1 and S2 sit E1 and E2
    assert result.imbalance == 4  # 3^2 + 0 - (2^2 + 1^2)
    assert result.soft == 1 * 2 + 5 * 4


def test_weights_come_from_the_problem(tiny):
    reweighted = replace(tiny, weight_same_day=10, weight_balance=0)
    assert evaluate(reweighted, [0, 2, 3]).soft == 20


def test_feasibility_comes_before_soft_score(tiny):
    feasible_but_crowded = evaluate(tiny, [0, 2, 5])
    infeasible_but_spread = evaluate(tiny, [1, 4, 3])
    assert feasible_but_crowded.soft > infeasible_but_spread.soft
    assert feasible_but_crowded.key < infeasible_but_spread.key


def test_min_daily_square_sum():
    assert min_daily_square_sum(20, 6) == 4**2 * 2 + 3**2 * 4


def test_vectorised_evaluation_matches_naive_loops():
    """Cross-check on the real instance against a direct reading of the maths."""
    problem = load_problem()
    rng = np.random.default_rng(0)
    for _ in range(25):
        genes = random_chromosome(problem, rng)
        slots, rooms = decode(problem, genes)
        days = slots // problem.slots_per_day
        pairs = [
            (a, b)
            for a in range(problem.n_exams)
            for b in range(a + 1, problem.n_exams)
        ]
        shared = problem.enrollment.T.astype(int) @ problem.enrollment.astype(int)
        result = evaluate(problem, genes)
        assert result.student_clashes == sum(
            shared[a, b] for a, b in pairs if slots[a] == slots[b]
        )
        assert result.same_day_pairs == sum(
            shared[a, b] for a, b in pairs if days[a] == days[b]
        )
        assert result.room_clashes == sum(
            genes[a] == genes[b] for a, b in pairs
        )
        assert result.capacity_violations == sum(
            problem.exam_sizes[e] > problem.room_capacities[rooms[e]]
            for e in range(problem.n_exams)
        )
        assert (result.hard == 0) == (describe_violations(problem, genes) == [])


def test_validation_rejects_an_oversized_exam(tiny):
    with pytest.raises(ValueError, match="does not fit"):
        validate_problem(replace(tiny, room_capacities=np.array([1, 1])))


def test_problem_arrays_are_read_only(tiny):
    with pytest.raises(ValueError):
        tiny.enrollment[0, 0] = False
