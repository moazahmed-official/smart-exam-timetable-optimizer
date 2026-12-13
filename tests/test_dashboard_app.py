"""Drive the Streamlit script headlessly with Streamlit's own test runner."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from timetable import dashboard_data as data

APP = str(Path(__file__).resolve().parent.parent / "dashboard.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    return at


def metrics(at):
    return {m.label: m.value for m in at.metric}


def test_every_algorithm_and_seed_shows_its_saved_result(app):
    reports = data.reports_by_algorithm()
    for algorithm in ("numpy", "deap"):
        app.sidebar.radio(key="algorithm").set_value(algorithm).run()
        for seed in data.seeds(reports):
            app.sidebar.selectbox(key="seed").set_value(seed).run()
            assert not app.exception and not app.error
            saved = data.saved_record(reports, algorithm, seed)
            assert metrics(app)["Soft penalty"] == str(saved["best_soft"])
            assert metrics(app)["Hard violations"] == str(saved["best_hard"])


def test_greedy_has_no_seed(app):
    app.sidebar.radio(key="algorithm").set_value("greedy").run()
    assert not app.exception
    assert app.sidebar.selectbox(key="seed").disabled
    assert metrics(app)["Scheduled exams"] == "20/20"


def test_live_run_is_labelled_and_saved_stays_available(app):
    app.sidebar.button[0].click().run()
    assert not app.exception and not app.error
    assert any("same timetable as the saved" in c.value for c in app.caption)
    source = app.session_state["source"]
    assert source == "Live run"

    # Another selection has not been run, so it must show the saved result.
    app.sidebar.selectbox(key="seed").set_value(43).run()
    assert not any("live run" in c.value for c in app.caption)

    app.sidebar.selectbox(key="seed").set_value(42).run()
    assert not app.exception
    assert any("same timetable as the saved" in c.value for c in app.caption)


def test_operator_demonstrations_are_labelled_as_illustrative(app):
    assert any("not a replay of a saved benchmark run" in i.value for i in app.info)
