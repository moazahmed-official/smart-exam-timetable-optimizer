"""The single objective function used by every scheduling method."""

from typing import NamedTuple

import numpy as np

from .encoding import decode
from .model import Problem


class Evaluation(NamedTuple):
    """Penalty breakdown of one timetable. All values are integers >= 0."""

    student_clashes: int
    room_clashes: int
    capacity_violations: int
    same_day_pairs: int
    imbalance: int
    soft: int

    @property
    def hard(self) -> int:
        return self.student_clashes + self.room_clashes + self.capacity_violations

    @property
    def is_feasible(self) -> bool:
        return self.hard == 0

    @property
    def key(self) -> tuple[int, int]:
        """Fitness to MINIMIZE, compared lexicographically: (hard, soft).

        A timetable with fewer hard violations is always better, whatever the
        soft scores are.
        """
        return (self.hard, self.soft)


def _pairs(counts: np.ndarray) -> int:
    """Total number of unordered pairs inside groups of the given sizes."""
    return int((counts * (counts - 1) // 2).sum())


def min_daily_square_sum(n_exams: int, n_days: int) -> int:
    """Smallest possible sum of squared daily exam counts."""
    base, extra = divmod(n_exams, n_days)
    return extra * (base + 1) ** 2 + (n_days - extra) * base**2


def evaluate(problem: Problem, chromosome) -> Evaluation:
    """Score a chromosome. Raises ValueError if it is not well formed."""
    slots, rooms = decode(problem, chromosome)
    days = slots // problem.slots_per_day

    # attends[s, t]: number of exams student s has in slot t.
    in_slot = np.eye(problem.n_slots, dtype=np.int64)[slots]
    attends = problem.enrollment.astype(np.int64) @ in_slot
    per_day = attends.reshape(
        problem.n_students, problem.n_days, problem.slots_per_day
    ).sum(axis=2)

    room_use = np.bincount(
        slots * problem.n_rooms + rooms, minlength=problem.n_gene_values
    )
    exams_per_day = np.bincount(days, minlength=problem.n_days)

    same_day = _pairs(per_day)
    imbalance = int((exams_per_day**2).sum()) - min_daily_square_sum(
        problem.n_exams, problem.n_days
    )
    return Evaluation(
        student_clashes=_pairs(attends),
        room_clashes=_pairs(room_use),
        capacity_violations=int(
            (problem.exam_sizes > problem.room_capacities[rooms]).sum()
        ),
        same_day_pairs=same_day,
        imbalance=imbalance,
        soft=problem.weight_same_day * same_day
        + problem.weight_balance * imbalance,
    )
