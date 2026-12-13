import numpy as np
import pytest

from timetable.model import Problem


@pytest.fixture
def tiny():
    """3 exams, 3 students, 2 days of 2 slots, 2 rooms (capacities 2 and 1).

    Exam sizes are E1=2, E2=2, E3=1. Genes are slot * 2 + room.
    """
    return Problem(
        exam_ids=("E1", "E2", "E3"),
        student_ids=("S1", "S2", "S3"),
        room_ids=("big", "small"),
        room_capacities=np.array([2, 1]),
        enrollment=np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]]),
        n_days=2,
        slots_per_day=2,
    )
