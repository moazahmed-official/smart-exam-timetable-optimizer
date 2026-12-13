"""Streamlit dashboard for the Smart Exam Timetable Optimizer.

Run with:
    streamlit run dashboard.py
"""

import streamlit as st

from timetable import dashboard_data as data
from timetable import dashboard_views as views
from timetable.generator import load_problem

st.set_page_config(
    page_title="Smart Exam Timetable Optimizer",
    page_icon=":material/calendar_month:",
    layout="wide",
)


# Streamlit's theme has no setting for the space above the main column. If this
# internal test id ever changes, only that spacing reverts to the default.
# The "st-key-..." class is Streamlit's documented hook for a keyed container;
# 768px is where Streamlit starts collapsing the sidebar.
st.html(
    "<style>[data-testid='stMainBlockContainer']{padding-top:3.5rem}"
    "@media (min-width:769px){.st-key-controls_hint{display:none}}</style>"
)


@st.cache_resource
def get_problem():
    return load_problem()


def load_everything():
    try:
        return get_problem(), data.reports_by_algorithm(), data.exam_programmes()
    except FileNotFoundError as error:
        st.error(
            f"A required file is missing: {error.filename}. Run the generator "
            "and the experiment scripts listed in README.md, then reload."
        )
    except (ValueError, KeyError) as error:
        st.error(f"The data or result files could not be read: {error}")
    st.stop()


problem, reports, programmes = load_everything()
config = reports["numpy"]["config"]
live_runs = st.session_state.setdefault("live_runs", {})


# --- Sidebar ------------------------------------------------------------------
with st.sidebar:
    st.header("Controls")
    algorithm = st.radio(
        "Algorithm",
        list(data.ALGORITHMS),
        format_func=data.ALGORITHMS.get,
        key="algorithm",
        captions=["From scratch", "DEAP library", "Deterministic baseline"],
    )
    is_ga = algorithm in data.GA_ALGORITHMS
    chosen_seed = st.selectbox(
        "Random seed",
        data.seeds(reports),
        key="seed",
        disabled=not is_ga,
        help="Each seed gives one reproducible GA search."
        if is_ga
        else "Greedy uses no randomness, so there is no seed.",
    )
    seed = chosen_seed if is_ga else None
    selection = (algorithm, seed)

    if st.button(
        "Run Optimizer",
        type="primary",
        width="stretch",
        icon=":material/play_arrow:",
        help="Executes the selected algorithm now. Saved files are not changed.",
    ):
        label = data.ALGORITHMS[algorithm]
        detail = f", seed {seed}, {config['generations']} generations" if is_ga else ""
        try:
            with st.spinner(f"Running {label}{detail}…"):
                live_runs[selection] = data.run_live(problem, reports, algorithm, seed)
            st.session_state["source"] = "Live run"
        except Exception as error:  # show the reason instead of a traceback
            st.error(f"{label} could not run: {error}")

    st.divider()
    st.caption(
        f"**Instance**  \n{problem.n_exams} exams · {problem.n_students} students  \n"
        f"{problem.n_days} days × {problem.slots_per_day} periods  \n"
        + "Rooms: "
        + ", ".join(
            f"{r} ({c})" for r, c in zip(problem.room_ids, problem.room_capacities)
        )
    )
    st.caption(
        f"**GA settings**  \nPopulation {config['population_size']} · "
        f"{config['generations']} generations  \n"
        f"Tournament {config['tournament_size']} · crossover "
        f"{config['crossover_probability']:.0%}  \nMutation "
        f"{config['mutation_probability']:.0%} per gene · {config['elites']} elites"
    )


# --- Header -------------------------------------------------------------------
st.title("Smart Exam Timetable Optimizer")
st.markdown("Genetic Algorithms for Intelligent Exam Scheduling")
with st.container(key="controls_hint"):
    st.info(
        "Tap **»** at the top left to open **Controls**: algorithm, seed and "
        "Run Optimizer.",
        icon=":material/tune:",
    )
timetable_tab, comparison_tab, explain_tab = st.tabs(
    ["Timetable", "Algorithm Comparison", "How It Works"]
)


# --- Timetable ----------------------------------------------------------------
def show_timetable() -> None:
    record = live_runs.get(selection)
    if record is not None:
        source = st.segmented_control(
            "Result shown",
            ["Saved benchmark", "Live run"],
            key="source",
            required=True,
            default="Live run",
        )
    else:
        source = "Saved benchmark"
    is_live = source == "Live run"
    if not is_live:
        record = data.saved_record(reports, algorithm, seed)

    title = data.ALGORITHMS[algorithm] + (f", seed {seed}" if is_ga else "")
    st.subheader(title)

    with st.container(horizontal=True, gap="small"):
        if is_live:
            st.badge("Live run, just executed", icon=":material/bolt:", color="violet")
        else:
            st.badge("Saved benchmark", icon=":material/bookmark:", color="gray")
        if record["feasible"]:
            st.badge("Feasible", icon=":material/check_circle:", color="green")
        else:
            st.badge("Not feasible", icon=":material/error:", color="red")

    if record["best_chromosome"] is None:
        st.error(
            f"No complete timetable: {record['failure']}. Choose a GA in the "
            "sidebar to compare."
        )
        return
    try:
        result = data.check_record(problem, record)
    except ValueError as error:
        st.error(f"This result cannot be shown: {error}")
        return

    with st.container(horizontal=True, gap="small"):
        st.metric(
            "Hard violations", result.hard, border=True,
            help=f"Student clashes {result.student_clashes}, room clashes "
            f"{result.room_clashes}, rooms too small {result.capacity_violations}. "
            "0 means the timetable is valid.",
        )
        st.metric(
            "Soft penalty", result.soft, border=True,
            help=f"Lower is better. Same-day exam pairs {result.same_day_pairs} "
            f"(weight {problem.weight_same_day}) plus daily imbalance "
            f"{result.imbalance} (weight {problem.weight_balance}).",
        )
        st.metric(
            "Scheduled exams",
            f"{len(record['best_chromosome'])}/{problem.n_exams}", border=True,
        )
        st.metric("Students", f"{problem.n_students:,}", border=True)
        seconds = record["runtime_seconds"]
        st.metric(
            "Runtime",
            f"{seconds * 1000:.0f} ms" if seconds < 0.1 else f"{seconds:.2f} s",
            border=True,
            help="Time of this live execution." if is_live
            else "Time recorded when the benchmark was saved.",
        )

    if result.hard:
        st.warning(
            "This timetable breaks hard constraints and must not be used.",
            icon=":material/warning:",
        )
    if is_live:
        saved = data.saved_record(reports, algorithm, seed)
        same = record["best_chromosome"] == saved["best_chromosome"]
        st.caption(
            "This live run produced the same timetable as the saved benchmark."
            if same
            else "This live run differs from the saved benchmark timetable."
        )

    grid = data.schedule_grid(problem, record["best_chromosome"])
    st.html(views.timetable_html(grid, programmes, problem.slots_per_day))


with timetable_tab:
    show_timetable()


# --- Comparison ---------------------------------------------------------------
with comparison_tab:
    st.subheader("Saved benchmark results")
    insights = data.conclusions(reports)
    for column, (headline, detail) in zip(st.columns(len(insights)), insights):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{headline}**")
            st.caption(detail)
    st.caption(
        "One synthetic instance, five seeds per GA. The best possible penalty is "
        "unknown, and no method is shown to be superior."
    )
    st.html(views.table_html(data.comparison_table(reports)))
    st.caption(
        "GA columns show the median over five seeds, with the range in brackets. "
        "Greedy is deterministic and was measured once. Scoring a whole timetable "
        "and checking a single placement are different amounts of work."
    )

    runs = data.runs_frame(reports)
    left, right = st.columns(2, gap="medium")
    with left.container(border=True):
        st.altair_chart(views.soft_chart(runs), width="stretch", theme=None)
    with right.container(border=True):
        st.altair_chart(views.runtime_chart(runs), width="stretch", theme=None)

    st.subheader("GA convergence")
    plot_seed = st.segmented_control(
        "Seed shown",
        data.seeds(reports),
        key="plot_seed",
        required=True,
        default=data.seeds(reports)[0],
        format_func=lambda s: f"Seed {s}",
    )
    greedy = reports["greedy"]
    charts = views.convergence_charts(
        data.convergence_frame(reports, plot_seed),
        greedy["best_soft"] if greedy["feasible"] else None,
    )
    for chart in charts:
        with st.container(border=True):
            st.altair_chart(chart, width="stretch", theme=None)
    st.caption(
        f"Seed {plot_seed}, best timetable found so far. NumPy is solid, DEAP is "
        "dashed. Equal seeds do not give the two libraries equal searches."
    )


# --- How it works -------------------------------------------------------------
with explain_tab:
    saved = data.saved_record(reports, "numpy", data.seeds(reports)[0])
    best = saved["best_chromosome"]
    example = views.operator_examples(problem, config)

    st.subheader("Hard rules first, then comfort")
    hard, soft = st.columns(2, gap="medium")
    with hard.container(border=True, height="stretch"):
        st.markdown(
            "**Hard constraints: must be zero**\n\n"
            "- No student has two exams in one slot\n"
            "- No room hosts two exams in one slot\n"
            "- The room is big enough\n"
            "- Every exam gets a slot and a room"
        )
    with soft.container(border=True, height="stretch"):
        st.markdown(
            "**Soft penalty: lower is better**\n\n"
            f"- Same-day exam pairs per student, weight {problem.weight_same_day}\n"
            f"- Uneven exam count across days, weight {problem.weight_balance}\n\n"
            "Fitness is the pair **(hard, soft)**. Hard is compared first, so a "
            "good soft score never excuses a broken rule."
        )

    st.subheader("1. Chromosome encoding")
    st.markdown(
        f"One gene per exam, from 0 to {problem.n_gene_values - 1}, naming a "
        "slot and a room. Below is the saved NumPy timetable for seed "
        f"{data.seeds(reports)[0]}."
    )
    st.html(views.genes_html(best, problem.exam_ids))
    st.markdown(views.decode_example(problem, best))

    left, right = st.columns(2, gap="medium")
    with left.container(border=True, height="stretch"):
        st.markdown("**2. Initial population**")
        st.markdown(
            f"{config['population_size']} timetables with completely random genes. "
            "They almost always break hard rules."
        )
    with right.container(border=True, height="stretch"):
        st.markdown("**3. Fitness evaluation**")
        result = data.check_record(problem, saved)
        st.markdown(
            "Each timetable is scored by one shared function. The saved example "
            f"above scores **({result.hard}, {result.soft})**."
        )

    st.info(
        "Sections 4–6 are **reproducible illustrative examples**, not a replay of "
        "a saved benchmark run. They use the NumPy GA's real operators on a fixed "
        "random sample. So that there is something to see, crossover is always "
        "applied and mutation is repeated until a gene changes.",
        icon=":material/science:",
    )

    def example_heading(title: str) -> None:
        st.subheader(title)
        st.badge("Illustrative example", icon=":material/science:", color="gray")

    example_heading("4. Tournament selection")
    st.markdown(
        f"Draw {config['tournament_size']} timetables at random; the best one "
        "becomes a parent."
    )
    for column, (index, hard_count, penalty, won) in zip(
        st.columns(len(example["tournament"])), example["tournament"]
    ):
        with column.container(border=True):
            st.markdown(f"**Timetable {index + 1}**  \nhard {hard_count} · soft {penalty}")
            if won:
                st.badge("Winner", icon=":material/check:", color="blue")
            else:
                st.badge("Not chosen", color="gray")

    example_heading("5. Uniform crossover")
    st.markdown(
        f"With probability {config['crossover_probability']:.0%}, each gene "
        "position is swapped between the two parents with a 50% chance."
    )
    first, second = example["parents"]
    child = example["child"]
    st.caption("Parent A")
    st.html(views.genes_html(first, classes=["a"] * len(first)))
    st.caption("Parent B")
    st.html(views.genes_html(second, classes=["b"] * len(second)))
    st.caption("Child: the colour shows which parent each gene came from")
    st.html(
        views.genes_html(
            child, classes=["a" if c == a else "b" for c, a in zip(child, first)]
        )
    )

    example_heading("6. Mutation")
    st.markdown(
        f"Each gene has a {config['mutation_probability']:.0%} chance of a new "
        "random value. Changed genes in this child are dark."
    )
    st.html(
        views.genes_html(
            example["mutated"],
            problem.exam_ids,
            ["m" if m != c else "" for m, c in zip(example["mutated"], child)],
        )
    )

    st.subheader("7. Elitism")
    elites, population = config["elites"], config["population_size"]
    st.markdown("The best timetables are copied unchanged, so quality never drops.")
    st.html(
        f"{views.STYLE}<div class='tt-bar'>"
        f"<div style='flex:{elites};background:#0F172A;color:#fff;min-width:92px'>"
        f"{elites} elites</div>"
        f"<div style='flex:{population - elites};background:#DBE7FF'>"
        f"{population - elites} new children</div></div>"
    )

    st.subheader("8. Best timetable selection")
    st.markdown(
        f"After {config['generations']} generations the best timetable ever seen "
        f"is returned: {saved['evaluations']:,} timetables scored in total. It "
        f"first became feasible at generation {saved['first_feasible_generation']} "
        "in the saved example."
    )
    with st.container(border=True):
        st.markdown(
            "**The Greedy baseline works differently.** It places the largest "
            "exams first, each in the cheapest slot that breaks no hard rule, and "
            "never moves a placed exam. It has no population or generations."
        )
