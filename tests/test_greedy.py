from dataclasses import replace

import numpy as np
import pytest

from timetable.encoding import decode
from timetable.evaluation import evaluate, min_daily_square_sum
from timetable.generator import load_problem
from timetable.greedy import exam_order, run_greedy, soft_increment
from timetable.model import Problem
from timetable.validation import describe_violations


@pytest.fixture(scope="module")
def problem():
    return load_problem()


def make(enrollment, capacities, days=1, slots=2, ids=None):
    enrollment = np.array(enrollment)
    n_students, n_exams = enrollment.shape
    return Problem(
        exam_ids=ids or tuple(f"E{i + 1}" for i in range(n_exams)),
        student_ids=tuple(f"S{i + 1}" for i in range(n_students)),
        room_ids=tuple(f"R{i + 1}" for i in range(len(capacities))),
        room_capacities=np.array(capacities),
        enrollment=enrollment,
        n_days=days,
        slots_per_day=slots,
    )


def test_same_output_every_time(problem):
    first, second = run_greedy(problem), run_greedy(problem)
    assert first.order == second.order
    assert first.placements == second.placements
    assert first.failure == second.failure


def test_order_is_size_then_id():
    tied = make([[1, 1, 1], [0, 0, 1]], [5], ids=("B", "A", "C"))
    assert exam_order(tied) == [2, 1, 0]  # C has 2 students; then A before B


def test_ties_go_to_the_lowest_slot_then_room():
    result = run_greedy(make([[1]], [5, 5], days=2))
    assert result.placements == {0: 0}


def test_capacity_is_respected():
    result = run_greedy(make([[1], [1]], [1, 5]))
    assert result.placements == {0: 1}  # slot 0, second room


def test_student_conflict_forces_another_slot():
    result = run_greedy(make([[1, 1]], [5, 5]))
    assert decode(make([[1, 1]], [5, 5]), result.chromosome)[0].tolist() == [0, 1]


def test_room_conflict_is_avoided():
    result = run_greedy(make([[1, 0], [0, 1]], [5]))
    assert result.chromosome.tolist() == [0, 1]


def test_soft_increment_by_hand(tiny):
    student_day = np.array([[2, 0], [0, 0], [0, 0]])  # S1 has 2 exams on day 1
    day_load = np.array([2, 0])
    # E1 is taken by S1 and S2: 2 new pairs, load term 2*2+1 = 5, weight 5.
    assert soft_increment(tiny, student_day, day_load, 0, 0) == 2 + 5 * 5
    assert soft_increment(tiny, student_day, day_load, 0, 1) == 0 + 5 * 1


def test_prefers_the_cheaper_day():
    result = run_greedy(make([[1, 1]], [5], days=2))
    assert result.chromosome.tolist() == [0, 2]  # first slot of each day


def test_increments_add_up_to_the_shared_evaluator(problem):
    result = run_greedy(problem)
    assert result.failure is None
    assert result.evaluation == evaluate(problem, result.chromosome)
    baseline = problem.weight_balance * min_daily_square_sum(
        problem.n_exams, problem.n_days
    )
    assert sum(result.increments) - baseline == result.evaluation.soft


def test_real_timetable_is_feasible_and_counted(problem):
    result = run_greedy(problem)
    assert describe_violations(problem, result.chromosome) == []
    assert result.candidates_inspected == 20 * 54
    assert result.fitness_evaluations == 1


@pytest.mark.parametrize(
    "stuck, reason",
    [
        (make([[1, 1]], [5, 5], slots=1), "1 student conflict"),
        (make([[1], [1]], [1], slots=1), "1 room too small"),
        (make([[1, 0], [0, 1]], [5], slots=1), "1 room occupied"),
    ],
)
def test_failure_is_explicit(stuck, reason):
    result = run_greedy(stuck)
    assert result.chromosome is None and result.evaluation is None
    assert result.fitness_evaluations == 0
    assert reason in result.failure


def test_no_backtracking():
    """A choice that was cheapest at the time can block a later exam."""
    # E1 (largest) takes slot 0. E2 is cheapest on day 2 (slot 1). E3 shares a
    # student with both and no third slot exists, although E1 and E2 share
    # nobody and could have used one slot together.
    trap = make(
        [[1, 0, 1], [0, 1, 1], [1, 0, 0], [1, 0, 0], [0, 1, 0]],
        [5, 5],
        days=2,
        slots=1,
    )
    result = run_greedy(trap)
    assert result.failure.startswith("stuck at E3 after placing 2 of 3")
    assert evaluate(trap, [0, 1, 2]).is_feasible


def test_weights_come_from_the_problem():
    base = make([[1, 1]], [5], days=2)
    no_penalty = replace(base, weight_same_day=0, weight_balance=0)
    assert run_greedy(no_penalty).chromosome.tolist() == [0, 1]
