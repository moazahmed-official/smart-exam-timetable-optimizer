"""Chromosome encoding: one integer gene per exam.

    gene = slot * n_rooms + room        with 0 <= gene < n_slots * n_rooms
    slot = day * slots_per_day + period

All indices are zero-based.
"""

import numpy as np

from .model import Problem


def check_chromosome(problem: Problem, chromosome) -> np.ndarray:
    """Return the chromosome as an integer array, or raise ValueError.

    A valid chromosome gives every exam exactly one existing slot and room
    (hard constraint 4), so any array accepted here satisfies it.
    """
    genes = np.asarray(chromosome)
    if genes.shape != (problem.n_exams,):
        raise ValueError(
            f"expected {problem.n_exams} genes, got shape {genes.shape}"
        )
    if not np.issubdtype(genes.dtype, np.integer):
        raise ValueError(f"genes must be integers, got dtype {genes.dtype}")
    if genes.min() < 0 or genes.max() >= problem.n_gene_values:
        raise ValueError(
            f"genes must lie in [0, {problem.n_gene_values - 1}]"
        )
    return genes.astype(np.int64)


def decode(problem: Problem, chromosome) -> tuple[np.ndarray, np.ndarray]:
    """Return (slots, rooms) arrays, one entry per exam."""
    genes = check_chromosome(problem, chromosome)
    return np.divmod(genes, problem.n_rooms)


def encode(problem: Problem, slots, rooms) -> np.ndarray:
    """Build a chromosome from per-exam slot and room indices."""
    slots = np.asarray(slots)
    rooms = np.asarray(rooms)
    # Checked separately: an invalid room could otherwise alias another slot.
    if np.any((slots < 0) | (slots >= problem.n_slots)):
        raise ValueError("slot index out of range")
    if np.any((rooms < 0) | (rooms >= problem.n_rooms)):
        raise ValueError("room index out of range")
    return check_chromosome(problem, slots * problem.n_rooms + rooms)


def random_chromosome(problem: Problem, rng: np.random.Generator) -> np.ndarray:
    """Draw every gene uniformly at random (may violate hard constraints)."""
    return rng.integers(problem.n_gene_values, size=problem.n_exams)


def timetable_rows(problem: Problem, chromosome) -> list[dict]:
    """Human-readable schedule, ordered by day, period and room.

    Day and period are 1-based here because this output is for people.
    """
    slots, rooms = decode(problem, chromosome)
    rows = []
    for exam in np.lexsort((rooms, slots)):
        day, period = divmod(int(slots[exam]), problem.slots_per_day)
        room = int(rooms[exam])
        rows.append(
            {
                "exam": problem.exam_ids[exam],
                "day": day + 1,
                "period": period + 1,
                "room": problem.room_ids[room],
                "students": int(problem.exam_sizes[exam]),
                "capacity": int(problem.room_capacities[room]),
            }
        )
    return rows
