import json
import shutil

import numpy as np

from timetable.evaluation import evaluate
from timetable.generator import (
    DEFAULT_PATH,
    EXAM_PROGRAMME,
    SEED,
    STUDENT_PROGRAMME,
    WITNESS_PATH,
    generate,
    load_problem,
    save_instance,
)


def test_instance_has_the_required_size():
    problem, _ = generate()
    assert (problem.n_exams, problem.n_students) == (20, 200)
    assert (problem.n_days, problem.slots_per_day, problem.n_rooms) == (6, 3, 3)


def test_enrolments_are_within_range():
    problem, _ = generate()
    per_student = problem.enrollment.sum(axis=1)
    assert per_student.min() >= 3 and per_student.max() <= 5
    assert problem.exam_sizes.min() > 0
    assert problem.exam_sizes.max() <= problem.room_capacities.max()


def test_capacity_constraint_is_not_trivial():
    """Some exams must not fit in the smallest room."""
    problem, _ = generate()
    assert np.any(problem.exam_sizes > problem.room_capacities.min())


def test_witness_proves_feasibility():
    for seed in range(20):
        problem, witness = generate(seed)
        assert evaluate(problem, witness).is_feasible, f"seed {seed}"


def test_same_seed_same_instance_and_different_seed_differs():
    first, first_witness = generate(7)
    second, second_witness = generate(7)
    other, _ = generate(8)
    assert np.array_equal(first.enrollment, second.enrollment)
    assert np.array_equal(first_witness, second_witness)
    assert not np.array_equal(first.enrollment, other.enrollment)


def test_committed_file_matches_the_generator(tmp_path):
    problem, witness = generate()
    fresh = tmp_path / "instance.json"
    save_instance(fresh, problem, SEED)
    assert fresh.read_text() == DEFAULT_PATH.read_text()
    assert json.loads(WITNESS_PATH.read_text()) == witness.tolist()


def test_solver_input_carries_no_witness(tmp_path):
    assert "witness" not in DEFAULT_PATH.read_text()
    alone = tmp_path / "instance.json"
    shutil.copy(DEFAULT_PATH, alone)
    assert load_problem(alone).n_exams == 20


def test_students_mostly_take_their_own_programme():
    problem, _ = generate()
    own = STUDENT_PROGRAMME[:, None] == EXAM_PROGRAMME[None, :]
    outside = (problem.enrollment & ~own).sum(axis=1)
    assert outside.max() <= 1  # at most one elective each
    assert 0 < (outside > 0).mean() < 0.2
    assert np.array_equal(np.bincount(EXAM_PROGRAMME), [5, 5, 5, 5])


def test_rooms_restrict_different_exams_differently():
    """Some exams fit only R1, some need R1 or R2, some fit anywhere."""
    problem, _ = generate()
    large, medium, small = problem.room_capacities
    sizes = problem.exam_sizes
    assert np.any((sizes > medium) & (sizes <= large))
    assert np.any((sizes > small) & (sizes <= medium))
    assert np.any(sizes <= small)


def test_load_round_trip():
    problem, _ = generate()
    loaded = load_problem()
    assert loaded.exam_ids == problem.exam_ids
    assert loaded.student_ids == problem.student_ids
    assert np.array_equal(loaded.enrollment, problem.enrollment)
    assert np.array_equal(loaded.room_capacities, problem.room_capacities)
