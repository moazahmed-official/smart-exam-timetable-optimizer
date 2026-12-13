"""Convergence chart from the saved GA histories.

Usage:
    python -m timetable.plot    # writes results/convergence.png
"""

from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .compare import load_reports
from .run_ga import RESULTS_PATH

CHART_PATH = RESULTS_PATH.with_name("convergence.png")
# Colour-blind-safe pair; the line style repeats the distinction.
STYLES = {"NumPy GA": ("#257de0", "-"), "DEAP GA": ("#f47230", "--")}
GREY = "#666666"


def main() -> None:
    numpy_report, deap_report, greedy = load_reports()
    reports = {"NumPy GA": numpy_report, "DEAP GA": deap_report}

    figure, (hard_axis, soft_axis) = plt.subplots(
        2, 1, sharex=True, figsize=(9, 7), layout="constrained"
    )
    for name, report in reports.items():
        colour, line = STYLES[name]
        histories = [run["history"] for run in report["runs"]]
        generations = range(len(histories[0]))

        # Thin lines are single seeds, the thick line is the median.
        for history in histories:
            hard_axis.plot(
                generations, [h for h, _ in history],
                color=colour, linestyle=line, linewidth=0.8, alpha=0.35,
            )
            # Soft scores are only shown once a timetable is feasible.
            soft_axis.plot(
                generations, [s if h == 0 else float("nan") for h, s in history],
                color=colour, linestyle=line, linewidth=0.8, alpha=0.35,
            )
        hard_axis.plot(
            generations,
            [median(history[g][0] for history in histories) for g in generations],
            color=colour, linestyle=line, linewidth=2, label=f"{name} (median)",
        )
        # A median over only some seeds would jump as seeds join, so it starts
        # when all five are feasible.
        soft_axis.plot(
            generations,
            [
                median(history[g][1] for history in histories)
                if all(history[g][0] == 0 for history in histories)
                else float("nan")
                for g in generations
            ],
            color=colour, linestyle=line, linewidth=2, label=f"{name} (median)",
        )

    if greedy["feasible"]:
        soft_axis.axhline(
            greedy["best_soft"], color=GREY, linestyle=":", linewidth=2,
            label=f"Greedy final result ({greedy['best_soft']}, no generations)",
        )

    hard_axis.set_title("Hard violations of the best individual (0 = feasible)")
    hard_axis.set_ylabel("violations")
    soft_axis.set_title("Soft penalty, feasible timetables only (log scale)")
    soft_axis.set_ylabel("soft penalty")
    soft_axis.set_yscale("log")
    soft_axis.set_yticks([1, 2, 5, 10, 20, 50, 100, 200])
    soft_axis.yaxis.set_major_formatter("{x:g}")
    soft_axis.set_xlabel("generation")
    for axis in (hard_axis, soft_axis):
        axis.grid(color="#e7e7e7", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)

    figure.savefig(CHART_PATH, dpi=150)
    plt.close(figure)
    print(f"saved {CHART_PATH}")


if __name__ == "__main__":
    main()
