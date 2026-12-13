import json

import numpy as np
import pytest

from timetable import dashboard_data as data
from timetable import dashboard_views as views
from timetable.encoding import decode
from timetable.generator import load_problem
from timetable.run_ga import RESULTS_PATH

SAVED = [("numpy", s) for s in range(42, 47)] + [("deap", s) for s in range(42, 47)]
SAVED.append(("greedy", None))


@pytest.fixture(scope="module")
def problem():
    return load_problem()


@pytest.fixture(scope="module")
def reports():
    return data.reports_by_algorithm()


@pytest.mark.parametrize("algorithm, seed", SAVED)
def test_every_saved_result_decodes_and_matches_the_evaluator(
    problem, reports, algorithm, seed
):
    record = data.saved_record(reports, algorithm, seed)
    result = data.check_record(problem, record)
    assert result.key == (record["best_hard"], record["best_soft"])

    grid = data.schedule_grid(problem, record["best_chromosome"])
    assert len(grid) == 6 and all(len(day) == 3 for day in grid)
    slots, rooms = decode(problem, record["best_chromosome"])
    shown = {
        row["exam"]: (day * 3 + period, row["room"])
        for day, periods in enumerate(grid)
        for period, rows in enumerate(periods)
        for row in rows
    }
    assert shown == {
        exam: (int(slot), problem.room_ids[room])
        for exam, slot, room in zip(problem.exam_ids, slots, rooms)
    }


def test_timetable_html_lists_every_exam_once(problem, reports):
    record = data.saved_record(reports, "greedy", None)
    grid = data.schedule_grid(problem, record["best_chromosome"])
    html = views.timetable_html(grid, data.exam_programmes(), 3)
    for exam in problem.exam_ids:
        assert html.count(f"<b>{exam}</b>") == 1
    empty = sum(not rows for day in grid for rows in day)
    assert html.count("tt-cell tt-free") == empty


def test_stale_results_are_rejected(problem, reports):
    record = dict(data.saved_record(reports, "numpy", 42))
    record["best_soft"] += 1
    with pytest.raises(ValueError, match="does not match"):
        data.check_record(problem, record)


@pytest.mark.parametrize(
    "algorithm, solver", [("numpy", "run_ga"), ("deap", "run_ga_deap"), ("greedy", "run_greedy")]
)
def test_live_run_calls_the_real_solver(
    problem, reports, monkeypatch, algorithm, solver
):
    calls = []
    original = getattr(data, solver)

    def spy(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(data, solver, spy)
    before = {p.name: p.read_bytes() for p in RESULTS_PATH.parent.glob("*.json")}
    seed = None if algorithm == "greedy" else 43
    record = data.run_live(problem, reports, algorithm, seed)

    assert len(calls) == 1
    assert data.check_record(problem, record).is_feasible
    saved = data.saved_record(reports, algorithm, seed)
    assert record["best_chromosome"] == saved["best_chromosome"]
    assert before == {p.name: p.read_bytes() for p in RESULTS_PATH.parent.glob("*.json")}


def test_comparison_values_come_from_the_files(reports):
    table = data.comparison_table(reports)
    runs = data.runs_frame(reports)
    assert len(runs) == 11
    for name, key in (("NumPy GA", "ga_numpy"), ("DEAP GA", "ga_deap")):
        saved = json.loads(RESULTS_PATH.with_name(f"{key}.json").read_text())["runs"]
        soft = [r["best_soft"] for r in saved]
        assert runs[runs["method"] == name]["soft"].tolist() == soft
        assert table.loc["Best soft penalty", name] == str(min(soft))
        assert table.loc["Soft penalty", name].startswith(f"{np.median(soft):.0f}")


def test_convergence_hides_soft_until_feasible(reports):
    frame = data.convergence_frame(reports, 44)
    assert len(frame) == 2 * 201
    assert frame.loc[frame["hard"] > 0, "soft"].isna().all()
    assert frame.loc[frame["hard"] == 0, "soft"].notna().all()


def test_conclusions_follow_the_data(reports):
    changed = json.loads(json.dumps(reports))
    changed["greedy"]["best_soft"] = 50
    assert len(data.conclusions(reports)) == 3
    assert "10 of 10 GA runs scored lower" in data.conclusions(changed)[1][1]
    assert "0 of 10 GA runs scored lower" in data.conclusions(reports)[1][1]
