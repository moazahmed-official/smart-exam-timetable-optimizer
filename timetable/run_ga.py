"""Run the NumPy GA with the five experiment seeds and save the results.

Usage:
    python -m timetable.run_ga
"""

import json
from dataclasses import asdict
from pathlib import Path

from .encoding import timetable_rows
from .ga import GAConfig, GAResult, run_ga
from .generator import load_problem
from .validation import describe_violations

SEEDS = (42, 43, 44, 45, 46)
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "ga_numpy.json"


def as_record(result: GAResult) -> dict:
    return {
        "seed": result.seed,
        "best_hard": result.best.hard,
        "best_soft": result.best.soft,
        "feasible": result.best.is_feasible,
        "first_feasible_generation": result.first_feasible_generation,
        "runtime_seconds": round(result.runtime_seconds, 3),
        "evaluations": result.evaluations,
        "breakdown": result.best._asdict(),
        "best_chromosome": result.best_chromosome.tolist(),
        "history": result.history,
    }


def main() -> None:
    problem = load_problem()
    config = GAConfig()
    results = [run_ga(problem, config, seed) for seed in SEEDS]

    print("seed  hard  soft  feasible  first_gen  evals  seconds")
    for r in results:
        print(
            f"{r.seed:4d}  {r.best.hard:4d}  {r.best.soft:4d}  "
            f"{str(r.best.is_feasible):8s}  {str(r.first_feasible_generation):9s}  "
            f"{r.evaluations:5d}  {r.runtime_seconds:7.2f}"
        )
    feasible = [r for r in results if r.best.is_feasible]
    print(f"feasibility rate: {len(feasible)}/{len(results)}")

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    report = {"config": asdict(config), "runs": [as_record(r) for r in results]}
    RESULTS_PATH.write_text(json.dumps(report) + "\n", encoding="utf-8")
    print(f"saved {RESULTS_PATH}")

    if not feasible:
        print("no feasible timetable was found")
        return
    best = min(feasible, key=lambda r: r.best.key)
    assert describe_violations(problem, best.best_chromosome) == []
    print(f"\nbest valid timetable (seed {best.seed}): {best.best}")
    for row in timetable_rows(problem, best.best_chromosome):
        print(
            f"day {row['day']} period {row['period']} {row['room']}  "
            f"{row['exam']}  {row['students']:2d}/{row['capacity']}"
        )


if __name__ == "__main__":
    main()
