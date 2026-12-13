"""Side-by-side summary of the saved NumPy and DEAP runs.

Usage:
    python -m timetable.compare    # prints and writes results/comparison.md
"""

import json
from statistics import median

from .run_ga import RESULTS_PATH
from .run_ga_deap import DEAP_RESULTS_PATH

COMPARISON_PATH = RESULTS_PATH.with_name("comparison.md")


def summarise(runs: list[dict]) -> dict[str, str]:
    feasible = [run for run in runs if run["feasible"]]
    soft = [run["best_soft"] for run in feasible]
    first = [run["first_feasible_generation"] for run in feasible]
    seconds = [run["runtime_seconds"] for run in runs]

    def spread(values: list, digits: int = 0) -> str:
        if not values:
            return "n/a"
        return (
            f"{median(values):.{digits}f} "
            f"({min(values):.{digits}f}-{max(values):.{digits}f})"
        )

    return {
        "Feasibility rate": f"{len(feasible)}/{len(runs)}",
        "Best soft penalty (feasible runs)": str(min(soft)) if soft else "n/a",
        "Soft penalty, median (range)": spread(soft),
        "First feasible generation, median (range)": spread(first),
        "Runtime in seconds, median (range)": spread(seconds, 2),
        "Evaluations per run": ", ".join(
            str(n) for n in sorted({run["evaluations"] for run in runs})
        ),
    }


def main() -> None:
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (RESULTS_PATH, DEAP_RESULTS_PATH)
    ]
    numpy_report, deap_report = reports
    seeds = [run["seed"] for run in numpy_report["runs"]]
    if numpy_report["config"] != deap_report["config"] or seeds != [
        run["seed"] for run in deap_report["runs"]
    ]:
        raise ValueError("the two result files used different settings or seeds")

    numpy_summary, deap_summary = (summarise(r["runs"]) for r in reports)
    lines = [
        "# NumPy GA vs DEAP GA",
        "",
        "| Measure | NumPy | DEAP |",
        "|---|---|---|",
        *(
            f"| {name} | {numpy_summary[name]} | {deap_summary[name]} |"
            for name in numpy_summary
        ),
        "",
        "Five seeds per method. The two use different random generators, so "
        "equal seed numbers do not give equal searches. Small differences are "
        "not evidence that one implementation is better.",
    ]
    text = "\n".join(lines) + "\n"
    COMPARISON_PATH.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
