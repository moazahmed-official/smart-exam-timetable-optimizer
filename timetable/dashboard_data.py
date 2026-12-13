"""Data preparation for the dashboard. No Streamlit code in this module.

Saved results are only read; live runs are returned in memory and never written.
"""

import json
from pathlib import Path

import pandas as pd

from .compare import load_reports, summarise_ga, summarise_greedy
from .encoding import timetable_rows
from .evaluation import Evaluation, evaluate
from .ga import GAConfig, run_ga
from .ga_deap import run_ga_deap
from .generator import DEFAULT_PATH
from .greedy import run_greedy
from .model import Problem
from .run_ga import as_record as ga_record
from .run_greedy import as_record as greedy_record

ALGORITHMS = {"numpy": "NumPy GA", "deap": "DEAP GA", "greedy": "Greedy"}
GA_ALGORITHMS = ("numpy", "deap")


def reports_by_algorithm() -> dict[str, dict]:
    return dict(zip(ALGORITHMS, load_reports()))


def seeds(reports: dict) -> list[int]:
    return [run["seed"] for run in reports["numpy"]["runs"]]


def saved_record(reports: dict, algorithm: str, seed: int | None) -> dict:
    """The stored result of one benchmark run (Greedy has no seed)."""
    if algorithm == "greedy":
        return reports["greedy"]
    for run in reports[algorithm]["runs"]:
        if run["seed"] == seed:
            return run
    raise KeyError(f"no saved {ALGORITHMS[algorithm]} run for seed {seed}")


def run_live(
    problem: Problem, reports: dict, algorithm: str, seed: int | None
) -> dict:
    """Execute the real solver with the benchmark settings."""
    if algorithm == "greedy":
        return greedy_record(problem, run_greedy(problem))
    solver = {"numpy": run_ga, "deap": run_ga_deap}[algorithm]
    config = GAConfig(**reports[algorithm]["config"])
    return ga_record(solver(problem, config, seed))


def check_record(problem: Problem, record: dict) -> Evaluation:
    """Re-score the stored chromosome and make sure it matches the record."""
    evaluation = evaluate(problem, record["best_chromosome"])
    stored = (record["best_hard"], record["best_soft"])
    if evaluation.key != stored:
        raise ValueError(
            f"stored scores {stored} differ from the evaluator's "
            f"{evaluation.key}; the result file does not match this dataset"
        )
    return evaluation


def exam_programmes(path: Path = DEFAULT_PATH) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {exam["id"]: exam["programme"] for exam in data["exams"]}


def schedule_grid(problem: Problem, chromosome) -> list[list[list[dict]]]:
    """grid[day][period] is the list of exams there, ordered by room."""
    grid = [
        [[] for _ in range(problem.slots_per_day)] for _ in range(problem.n_days)
    ]
    for row in timetable_rows(problem, chromosome):
        grid[row["day"] - 1][row["period"] - 1].append(row)
    return grid


def comparison_table(reports: dict) -> pd.DataFrame:
    """One row per measure, one column per algorithm (formatted text)."""
    columns = {
        ALGORITHMS[a]: summarise_ga(reports[a]["runs"]) for a in GA_ALGORITHMS
    }
    columns[ALGORITHMS["greedy"]] = summarise_greedy(reports["greedy"])
    return pd.DataFrame(columns)


def runs_frame(reports: dict) -> pd.DataFrame:
    """One row per saved run of every algorithm."""
    rows = []
    for algorithm, name in ALGORITHMS.items():
        report = reports[algorithm]
        for run in report.get("runs", [report]):
            rows.append(
                {
                    "method": name,
                    "run": f"seed {run['seed']}" if "seed" in run else "single run",
                    "feasible": run["feasible"],
                    "soft": run["best_soft"],
                    "seconds": run["runtime_seconds"],
                }
            )
    return pd.DataFrame(rows)


def convergence_frame(reports: dict, seed: int) -> pd.DataFrame:
    """Best-so-far history of both GAs for one seed.

    ``soft`` is empty while the best timetable still breaks a hard constraint.
    """
    rows = []
    for algorithm in GA_ALGORITHMS:
        history = saved_record(reports, algorithm, seed)["history"]
        for generation, (hard, soft) in enumerate(history):
            rows.append(
                {
                    "method": ALGORITHMS[algorithm],
                    "generation": generation,
                    "hard": hard,
                    "soft": soft if hard == 0 else None,
                }
            )
    return pd.DataFrame(rows)


def conclusions(reports: dict) -> list[str]:
    """Plain statements derived from the saved results."""
    runs = runs_frame(reports)
    ga = runs[runs["method"] != "Greedy"]
    greedy = reports["greedy"]
    statements = [
        f"{int(ga['feasible'].sum())} of {len(ga)} saved GA runs produced a "
        "timetable with no hard violations."
    ]
    if greedy["feasible"] and ga["feasible"].any():
        score = greedy["best_soft"]
        soft = ga[ga["feasible"]]["soft"]
        better, tied = int((soft < score).sum()), int((soft == score).sum())
        statements.append(
            f"Greedy scored a soft penalty of {score}. Of the GA runs, "
            f"{better} scored lower, {tied} matched it and "
            f"{len(soft) - better - tied} finished higher."
        )
        ratio = ga["seconds"].median() / greedy["runtime_seconds"]
        statements.append(
            f"A typical GA run took about {round(ratio, -1):.0f} times as long "
            "as the Greedy run."
        )
    elif not greedy["feasible"]:
        statements.append("Greedy did not reach a feasible timetable.")
    statements.append(
        "This is one synthetic instance with five seeds per GA. The best "
        "possible penalty is unknown, and no method is shown to be superior."
    )
    return statements
