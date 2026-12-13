"""Run the DEAP GA with the five experiment seeds and save the results.

Usage:
    python -m timetable.run_ga_deap
"""

import json
from dataclasses import asdict

from .ga import GAConfig
from .ga_deap import run_ga_deap
from .generator import load_problem
from .run_ga import RESULTS_PATH, SEEDS, as_record

DEAP_RESULTS_PATH = RESULTS_PATH.with_name("ga_deap.json")


def main() -> None:
    problem = load_problem()
    config = GAConfig()
    results = [run_ga_deap(problem, config, seed) for seed in SEEDS]

    print("seed  hard  soft  feasible  first_gen  evals  seconds")
    for r in results:
        print(
            f"{r.seed:4d}  {r.best.hard:4d}  {r.best.soft:4d}  "
            f"{str(r.best.is_feasible):8s}  {str(r.first_feasible_generation):9s}  "
            f"{r.evaluations:5d}  {r.runtime_seconds:7.2f}"
        )

    DEAP_RESULTS_PATH.parent.mkdir(exist_ok=True)
    report = {"config": asdict(config), "runs": [as_record(r) for r in results]}
    DEAP_RESULTS_PATH.write_text(json.dumps(report) + "\n", encoding="utf-8")
    print(f"saved {DEAP_RESULTS_PATH}")


if __name__ == "__main__":
    main()
