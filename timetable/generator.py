"""Reproducible synthetic instance with academic programmes.

Enrolment rules:
  * 4 programmes own 5 exams each and have different numbers of students.
  * A student takes 3 to 5 exams, chosen uniformly from their programme.
  * With probability ELECTIVE_PROBABILITY one of those exams is replaced by an
    elective chosen uniformly from the other programmes.

Enrolments are drawn first, without looking at any timetable. A "witness"
timetable is then searched for, which proves that the instance is feasible.
The witness is stored in its own file and solvers must not read it.

Usage:
    python -m timetable.generator      # rewrites the files in data/
"""

import json
from pathlib import Path

import numpy as np

from .encoding import encode
from .model import Problem
from .validation import validate_problem

SEED = 42
PROGRAMME_STUDENTS = (70, 55, 45, 30)
EXAMS_PER_PROGRAMME = 5
EXAMS_PER_STUDENT = (3, 5)  # inclusive range
ELECTIVE_PROBABILITY = 0.10
N_EXAMS = len(PROGRAMME_STUDENTS) * EXAMS_PER_PROGRAMME
N_STUDENTS = sum(PROGRAMME_STUDENTS)
N_DAYS = 6
SLOTS_PER_DAY = 3
ROOM_CAPACITIES = (80, 50, 35)

# 0-based programme index of every exam and every student.
EXAM_PROGRAMME = np.repeat(np.arange(len(PROGRAMME_STUDENTS)), EXAMS_PER_PROGRAMME)
STUDENT_PROGRAMME = np.repeat(np.arange(len(PROGRAMME_STUDENTS)), PROGRAMME_STUDENTS)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PATH = DATA_DIR / "instance.json"
WITNESS_PATH = DATA_DIR / "feasibility_witness.json"


def _enrol(rng: np.random.Generator) -> np.ndarray:
    """Return the (n_students, n_exams) enrolment matrix."""
    enrollment = np.zeros((N_STUDENTS, N_EXAMS), dtype=bool)
    low, high = EXAMS_PER_STUDENT
    for student, programme in enumerate(STUDENT_PROGRAMME):
        load = int(rng.integers(low, high + 1))
        electives = int(rng.random() < ELECTIVE_PROBABILITY)
        own = np.flatnonzero(EXAM_PROGRAMME == programme)
        other = np.flatnonzero(EXAM_PROGRAMME != programme)
        enrollment[student, rng.choice(own, load - electives, replace=False)] = True
        enrollment[student, rng.choice(other, electives, replace=False)] = True
    return enrollment


def _find_witness(
    problem: Problem, rng: np.random.Generator, attempts: int = 200
) -> np.ndarray:
    """Find a timetable without hard violations (soft scores are ignored).

    Exams are placed from largest to smallest into a random admissible
    (slot, room); a dead end restarts the attempt.
    """
    counts = problem.enrollment.astype(np.int64)
    conflicts = counts.T @ counts > 0
    order = np.argsort(-problem.exam_sizes, kind="stable")
    genes = np.arange(problem.n_gene_values)
    slots, rooms = np.divmod(genes, problem.n_rooms)

    for _ in range(attempts):
        chosen = np.full(problem.n_exams, -1)
        for exam in order:
            placed = chosen[chosen >= 0]
            blocked_slots = slots[chosen[(chosen >= 0) & conflicts[exam]]]
            admissible = (
                (problem.room_capacities[rooms] >= problem.exam_sizes[exam])
                & ~np.isin(genes, placed)
                & ~np.isin(slots, blocked_slots)
            )
            if not admissible.any():
                break
            chosen[exam] = rng.choice(genes[admissible])
        else:
            return encode(problem, *np.divmod(chosen, problem.n_rooms))
    raise RuntimeError("could not find a feasible timetable for this instance")


def generate(seed: int = SEED) -> tuple[Problem, np.ndarray]:
    """Return (problem, witness chromosome) for the given seed."""
    rng = np.random.default_rng(seed)
    problem = Problem(
        exam_ids=tuple(f"E{i:02d}" for i in range(1, N_EXAMS + 1)),
        student_ids=tuple(f"S{i:03d}" for i in range(1, N_STUDENTS + 1)),
        room_ids=tuple(f"R{i}" for i in range(1, len(ROOM_CAPACITIES) + 1)),
        room_capacities=np.array(ROOM_CAPACITIES),
        enrollment=_enrol(rng),
        n_days=N_DAYS,
        slots_per_day=SLOTS_PER_DAY,
    )
    validate_problem(problem)
    return problem, _find_witness(problem, rng)


def save_instance(path: Path, problem: Problem, seed: int) -> None:
    """Write the instance (without any timetable) with one record per line."""

    def records(items: list[dict]) -> str:
        return "[\n" + ",\n".join(f"    {json.dumps(i)}" for i in items) + "\n  ]"

    rooms = [
        {"id": room, "capacity": int(capacity)}
        for room, capacity in zip(problem.room_ids, problem.room_capacities)
    ]
    exams = [
        {"id": exam, "programme": f"P{programme + 1}", "students": int(size)}
        for exam, programme, size in zip(
            problem.exam_ids, EXAM_PROGRAMME, problem.exam_sizes
        )
    ]
    students = [
        {
            "id": student,
            "programme": f"P{programme + 1}",
            "exams": [problem.exam_ids[e] for e in np.flatnonzero(row)],
        }
        for student, programme, row in zip(
            problem.student_ids, STUDENT_PROGRAMME, problem.enrollment
        )
    ]
    settings = {
        "seed": seed,
        "n_days": problem.n_days,
        "slots_per_day": problem.slots_per_day,
        "weight_same_day": problem.weight_same_day,
        "weight_balance": problem.weight_balance,
    }
    text = (
        "{\n"
        f'  "settings": {json.dumps(settings)},\n'
        f'  "rooms": {records(rooms)},\n'
        f'  "exams": {records(exams)},\n'
        f'  "students": {records(students)}\n'
        "}\n"
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def load_problem(path: Path = DEFAULT_PATH) -> Problem:
    """Load the instance all methods must use."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    exam_ids = tuple(exam["id"] for exam in data["exams"])
    column = {exam: index for index, exam in enumerate(exam_ids)}
    enrollment = np.zeros((len(data["students"]), len(exam_ids)), dtype=bool)
    for row, student in enumerate(data["students"]):
        enrollment[row, [column[exam] for exam in student["exams"]]] = True

    settings = data["settings"]
    problem = Problem(
        exam_ids=exam_ids,
        student_ids=tuple(student["id"] for student in data["students"]),
        room_ids=tuple(room["id"] for room in data["rooms"]),
        room_capacities=np.array([room["capacity"] for room in data["rooms"]]),
        enrollment=enrollment,
        n_days=settings["n_days"],
        slots_per_day=settings["slots_per_day"],
        weight_same_day=settings["weight_same_day"],
        weight_balance=settings["weight_balance"],
    )
    validate_problem(problem)
    return problem


def main() -> None:
    problem, witness = generate()
    save_instance(DEFAULT_PATH, problem, SEED)
    WITNESS_PATH.write_text(json.dumps(witness.tolist()) + "\n", encoding="utf-8")
    print(
        f"wrote {DEFAULT_PATH}: {problem.n_exams} exams, "
        f"{problem.n_students} students, {int(problem.enrollment.sum())} enrolments"
    )


if __name__ == "__main__":
    main()
