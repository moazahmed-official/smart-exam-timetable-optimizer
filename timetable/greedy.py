"""Deterministic greedy baseline.

Exams are taken from the largest to the smallest (ties: exam id). Each one is
placed in the (slot, room) that breaks no hard constraint and adds the least
soft penalty (ties: lowest slot, then lowest room). A placed exam is never
moved: there is no backtracking, restart or local search.
"""

import time
from dataclasses import dataclass

import numpy as np

from .evaluation import Evaluation, evaluate
from .model import Problem


@dataclass(frozen=True)
class GreedyResult:
    chromosome: np.ndarray | None  # None if the construction got stuck
    evaluation: Evaluation | None  # shared evaluator, complete timetables only
    order: list[int]  # exam indices in scheduling order
    placements: dict[int, int]  # exam index -> gene, for the exams placed
    increments: list[int]  # soft penalty added by each placement
    candidates_inspected: int
    fitness_evaluations: int
    runtime_seconds: float
    failure: str | None


def exam_order(problem: Problem) -> list[int]:
    """Largest enrolment first; equal sizes by exam id."""
    return sorted(
        range(problem.n_exams),
        key=lambda e: (-int(problem.exam_sizes[e]), problem.exam_ids[e]),
    )


def soft_increment(
    problem: Problem,
    student_day: np.ndarray,
    day_load: np.ndarray,
    exam: int,
    day: int,
) -> int:
    """Soft penalty added by putting ``exam`` on ``day``.

    ``student_day[s, d]`` and ``day_load[d]`` count the exams already placed.
    A student with k exams that day gains k same-day pairs, and the sum of
    squared daily loads grows by (m + 1)^2 - m^2 = 2m + 1.
    """
    same_day = int(student_day[problem.enrollment[:, exam], day].sum())
    balance = 2 * int(day_load[day]) + 1
    return problem.weight_same_day * same_day + problem.weight_balance * balance


def run_greedy(problem: Problem) -> GreedyResult:
    start = time.perf_counter()
    order = exam_order(problem)
    placements: dict[int, int] = {}
    increments: list[int] = []
    inspected = 0
    student_day = np.zeros((problem.n_students, problem.n_days), dtype=np.int64)
    day_load = np.zeros(problem.n_days, dtype=np.int64)
    students_in_slot = np.zeros((problem.n_slots, problem.n_students), dtype=bool)

    for exam in order:
        takes = problem.enrollment[:, exam]
        best_gene, best_cost = None, None
        rejected = {"room too small": 0, "room occupied": 0, "student conflict": 0}

        # Genes ascend by slot, then room, so keeping only strict improvements
        # implements the tie-breaking rule.
        for gene in range(problem.n_gene_values):
            inspected += 1
            slot, room = divmod(gene, problem.n_rooms)
            if problem.exam_sizes[exam] > problem.room_capacities[room]:
                rejected["room too small"] += 1
            elif gene in placements.values():
                rejected["room occupied"] += 1
            elif np.any(students_in_slot[slot] & takes):
                rejected["student conflict"] += 1
            else:
                day = slot // problem.slots_per_day
                cost = soft_increment(problem, student_day, day_load, exam, day)
                if best_cost is None or cost < best_cost:
                    best_gene, best_cost = gene, cost

        if best_gene is None:
            reasons = ", ".join(f"{n} {why}" for why, n in rejected.items())
            return GreedyResult(
                chromosome=None,
                evaluation=None,
                order=order,
                placements=placements,
                increments=increments,
                candidates_inspected=inspected,
                fitness_evaluations=0,
                runtime_seconds=time.perf_counter() - start,
                failure=(
                    f"stuck at {problem.exam_ids[exam]} after placing "
                    f"{len(placements)} of {problem.n_exams} exams: all "
                    f"{problem.n_gene_values} assignments rejected ({reasons})"
                ),
            )

        slot = best_gene // problem.n_rooms
        day = slot // problem.slots_per_day
        placements[exam] = best_gene
        increments.append(best_cost)
        students_in_slot[slot] |= takes
        student_day[:, day] += takes
        day_load[day] += 1

    chromosome = np.array([placements[e] for e in range(problem.n_exams)])
    evaluation = evaluate(problem, chromosome)
    return GreedyResult(
        chromosome=chromosome,
        evaluation=evaluation,
        order=order,
        placements=placements,
        increments=increments,
        candidates_inspected=inspected,
        fitness_evaluations=1,
        runtime_seconds=time.perf_counter() - start,
        failure=None,
    )
