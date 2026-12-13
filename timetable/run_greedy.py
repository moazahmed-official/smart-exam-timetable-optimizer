"""Run the greedy baseline once and save the result.

Usage:
    python -m timetable.run_greedy
"""

import json

from .encoding import timetable_rows
from .generator import load_problem
from .greedy import GreedyResult, run_greedy
from .model import Problem
from .run_ga import RESULTS_PATH
from .validation import describe_violations

GREEDY_RESULTS_PATH = RESULTS_PATH.with_name("greedy.json")


def as_record(problem: Problem, result: GreedyResult) -> dict:
    complete = result.evaluation is not None
    return {
        "complete": complete,
        "failure": result.failure,
        "feasible": complete and result.evaluation.is_feasible,
        "best_hard": result.evaluation.hard if complete else None,
        "best_soft": result.evaluation.soft if complete else None,
        "breakdown": result.evaluation._asdict() if complete else None,
        "best_chromosome": result.chromosome.tolist() if complete else None,
        "order": [problem.exam_ids[e] for e in result.order],
        "candidates_inspected": result.candidates_inspected,
        "fitness_evaluations": result.fitness_evaluations,
        "runtime_seconds": round(result.runtime_seconds, 4),
    }


def main() -> None:
    problem = load_problem()
    result = run_greedy(problem)

    GREEDY_RESULTS_PATH.parent.mkdir(exist_ok=True)
    record = as_record(problem, result)
    GREEDY_RESULTS_PATH.write_text(json.dumps(record) + "\n", encoding="utf-8")
    print(f"saved {GREEDY_RESULTS_PATH}")

    if result.failure:
        print(f"failed to build a complete feasible timetable: {result.failure}")
        return
    assert describe_violations(problem, result.chromosome) == []
    print(result.evaluation)
    print(
        f"candidates inspected: {result.candidates_inspected}, "
        f"fitness evaluations: {result.fitness_evaluations}, "
        f"seconds: {result.runtime_seconds:.4f}"
    )
    for row in timetable_rows(problem, result.chromosome):
        print(
            f"day {row['day']} period {row['period']} {row['room']}  "
            f"{row['exam']}  {row['students']:2d}/{row['capacity']}"
        )


if __name__ == "__main__":
    main()
