"""Problem data model shared by every scheduling method."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Problem:
    """One immutable exam timetabling instance.

    Exams, students and rooms are identified by their index; the string ids
    are only used for reading and reporting.

    Attributes:
        exam_ids: Name of each exam.
        student_ids: Name of each student.
        room_ids: Name of each room.
        room_capacities: Seats per room, shape (n_rooms,).
        enrollment: Boolean matrix (n_students, n_exams); True if enrolled.
        n_days: Number of exam days.
        slots_per_day: Number of time slots in each day.
        weight_same_day: Soft weight of the same-day penalty.
        weight_balance: Soft weight of the daily load imbalance penalty.
    """

    exam_ids: tuple[str, ...]
    student_ids: tuple[str, ...]
    room_ids: tuple[str, ...]
    room_capacities: np.ndarray
    enrollment: np.ndarray
    n_days: int = 6
    slots_per_day: int = 3
    weight_same_day: int = 1
    weight_balance: int = 5
    exam_sizes: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        capacities = np.array(self.room_capacities, dtype=np.int64)
        enrollment = np.array(self.enrollment, dtype=bool)
        sizes = enrollment.sum(axis=0, dtype=np.int64)
        for name, array in (
            ("room_capacities", capacities),
            ("enrollment", enrollment),
            ("exam_sizes", sizes),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def n_exams(self) -> int:
        return len(self.exam_ids)

    @property
    def n_students(self) -> int:
        return len(self.student_ids)

    @property
    def n_rooms(self) -> int:
        return len(self.room_ids)

    @property
    def n_slots(self) -> int:
        return self.n_days * self.slots_per_day

    @property
    def n_gene_values(self) -> int:
        """Number of distinct (slot, room) assignments a gene can take."""
        return self.n_slots * self.n_rooms
