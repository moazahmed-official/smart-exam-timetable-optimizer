"""Side-by-side summary of the saved NumPy GA, DEAP GA and Greedy results.

Nothing is re-run; only the JSON files in results/ are read.

Usage:
    python -m timetable.compare    # prints and writes results/comparison.md
"""

import json
from statistics import median

from .run_ga import RESULTS_PATH
from .run_ga_deap import DEAP_RESULTS_PATH
from .run_greedy import GREEDY_RESULTS_PATH

COMPARISON_PATH = RESULTS_PATH.with_name("comparison.md")
NOT_APPLICABLE = "-"


def load_reports() -> tuple[dict, dict, dict]:
    """Return the NumPy, DEAP and Greedy reports, checking the GAs match."""
    numpy_report, deap_report, greedy = (
        json.loads(path.read_text(encoding="utf-8"))
        for path in (RESULTS_PATH, DEAP_RESULTS_PATH, GREEDY_RESULTS_PATH)
    )
    seeds = [run["seed"] for run in numpy_report["runs"]]
    if numpy_report["config"] != deap_report["config"] or seeds != [
        run["seed"] for run in deap_report["runs"]
    ]:
        raise ValueError("the two GA files used different settings or seeds")
    return numpy_report, deap_report, greedy


def spread(values: list, digits: int = 0) -> str:
    """Median with range; a single value is shown on its own."""
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return (
        f"{median(values):.{digits}f} "
        f"({min(values):.{digits}f}-{max(values):.{digits}f})"
    )


def summarise_ga(runs: list[dict]) -> dict[str, str]:
    feasible = [run for run in runs if run["feasible"]]
    soft = [run["best_soft"] for run in feasible]
    return {
        "Runs": str(len(runs)),
        "Feasible runs": f"{len(feasible)}/{len(runs)}",
        "Hard violations": spread([run["best_hard"] for run in runs]),
        "Soft penalty": spread(soft),
        "Best soft penalty": str(min(soft)) if soft else "n/a",
        "Runtime (seconds)": spread([r["runtime_seconds"] for r in runs], 3),
        "Full timetables scored per run": spread(
            [run["evaluations"] for run in runs[:1]]
        ),
        "Single placements checked": NOT_APPLICABLE,
        "First feasible generation": spread(
            [run["first_feasible_generation"] for run in feasible]
        ),
    }


def summarise_greedy(record: dict) -> dict[str, str]:
    complete = record["complete"]
    soft = str(record["best_soft"]) if complete else "n/a"
    return {
        "Runs": "1 (deterministic)",
        "Feasible runs": "1/1" if record["feasible"] else "0/1",
        "Hard violations": str(record["best_hard"]) if complete else "n/a",
        "Soft penalty": soft,
        "Best soft penalty": soft,
        "Runtime (seconds)": f"{record['runtime_seconds']:.3f}",
        "Full timetables scored per run": str(record["fitness_evaluations"]),
        "Single placements checked": str(record["candidates_inspected"]),
        "First feasible generation": NOT_APPLICABLE,
    }


def main() -> None:
    numpy_report, deap_report, greedy = load_reports()
    columns = (
        summarise_ga(numpy_report["runs"]),
        summarise_ga(deap_report["runs"]),
        summarise_greedy(greedy),
    )
    lines = [
        "# NumPy GA vs DEAP GA vs Greedy",
        "",
        "GA cells are the median over seeds 42-46, with the range in brackets.",
        "",
        "| Measure | NumPy GA | DEAP GA | Greedy |",
        "|---|---|---|---|",
        *(
            f"| {name} | " + " | ".join(column[name] for column in columns) + " |"
            for name in columns[0]
        ),
        "",
        "Scoring a full timetable and checking one placement are different "
        "amounts of work; do not compare those two rows with each other.",
    ]
    text = "\n".join(lines) + "\n"
    COMPARISON_PATH.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
