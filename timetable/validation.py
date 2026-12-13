"""Checks on problem instances and readable reports of hard violations."""

import numpy as np

from .encoding import decode
from .model import Problem


def validate_problem(problem: Problem) -> None:
    """Raise ValueError if the instance is inconsistent or obviously unsolvable.

    These are necessary conditions only. Feasibility of the generated instance
    is shown by its witness timetable (see generator.py).
    """
    for name, ids in (
        ("exam", problem.exam_ids),
        ("student", problem.student_ids),
        ("room", problem.room_ids),
    ):
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"{name} ids must be non-empty and unique")
    if problem.enrollment.shape != (problem.n_students, problem.n_exams):
        raise ValueError("enrollment must have shape (n_students, n_exams)")
    if problem.room_capacities.shape != (problem.n_rooms,):
        raise ValueError("one capacity per room is required")
    if problem.n_days < 1 or problem.slots_per_day < 1:
        raise ValueError("there must be at least one day and one slot per day")
    if np.any(problem.room_capacities <= 0):
        raise ValueError("room capacities must be positive")
    if problem.weight_same_day < 0 or problem.weight_balance < 0:
        raise ValueError("soft weights must be non-negative")
    if problem.n_exams > problem.n_gene_values:
        raise ValueError("more exams than available (slot, room) pairs")
    if np.any(problem.exam_sizes > problem.room_capacities.max()):
        raise ValueError("an exam does not fit in any room")
    if np.any(problem.enrollment.sum(axis=1) > problem.n_slots):
        raise ValueError("a student has more exams than there are slots")


def describe_violations(problem: Problem, chromosome) -> list[str]:
    """List every hard-constraint violation in words (empty if feasible)."""
    slots, rooms = decode(problem, chromosome)
    messages = []
    for first in range(problem.n_exams):
        for second in range(first + 1, problem.n_exams):
            if slots[first] != slots[second]:
                continue
            names = f"{problem.exam_ids[first]} and {problem.exam_ids[second]}"
            shared = int(
                (problem.enrollment[:, first] & problem.enrollment[:, second]).sum()
            )
            if shared:
                messages.append(
                    f"student clash: {names} share {shared} student(s) "
                    f"in slot {slots[first]}"
                )
            if rooms[first] == rooms[second]:
                messages.append(
                    f"room clash: {names} both use "
                    f"{problem.room_ids[rooms[first]]} in slot {slots[first]}"
                )
    for exam, room in enumerate(rooms):
        if problem.exam_sizes[exam] > problem.room_capacities[room]:
            messages.append(
                f"capacity: {problem.exam_ids[exam]} has "
                f"{problem.exam_sizes[exam]} students, {problem.room_ids[room]} "
                f"seats {problem.room_capacities[room]}"
            )
    return messages
