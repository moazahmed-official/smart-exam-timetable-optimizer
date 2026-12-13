"""HTML and chart builders for the dashboard (presentation only).

All custom CSS targets class names created here (prefix ``tt-``), never
Streamlit's internal elements.
"""

from html import escape

import altair as alt
import numpy as np
import pandas as pd

from .encoding import decode
from .evaluation import evaluate
from .ga import mutate, tournament_select, uniform_crossover, fitness_ranks
from .model import Problem

NAVY, MUTED, GRID = "#0F172A", "#475569", "#E2E8F0"
METHOD_DOMAIN = ["NumPy GA", "DEAP GA", "Greedy"]
METHOD_COLOURS = ["#2563EB", "#EA580C", "#475569"]
PROGRAMMES = ("P1", "P2", "P3", "P4")

STYLE = """
<style>
.tt-wrap{container-type:inline-size;color:#0F172A}
.tt-legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:0 0 12px;font-size:.85rem;color:#475569}
.tt-key{display:inline-flex;align-items:center;gap:7px}
.tt-swatch{width:12px;height:12px;border-radius:4px;border:1px solid var(--line);background:var(--fill)}
.tt-grid{display:grid;grid-template-columns:72px repeat(var(--periods),minmax(0,1fr));gap:8px}
.tt-head{font-size:.85rem;font-weight:650;color:#475569;padding:0 4px 2px}
.tt-day{display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.92rem;background:#0F172A;color:#fff;border-radius:10px}
.tt-cell{background:#fff;border:1px solid #E2E8F0;border-radius:10px;padding:7px;display:flex;flex-direction:column;gap:6px;min-height:62px}
.tt-cell.tt-free{background:transparent;border-style:dashed;align-items:center;justify-content:center;color:#64748B;font-size:.82rem}
.tt-slotname{display:none;font-size:.78rem;font-weight:650;color:#475569}
.tt-exam{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:2px 8px;background:var(--fill);border:1px solid var(--line);border-radius:8px;padding:5px 9px}
.tt-exam b{font-size:.95rem;font-variant-numeric:tabular-nums}
.tt-exam span{font-size:.8rem;color:#334155;font-variant-numeric:tabular-nums;white-space:nowrap}
.P1{--fill:#E0EAFF;--line:#B3C7FA}.P2{--fill:#DCF5F1;--line:#A3DDD4}
.P3{--fill:#EFE7FD;--line:#D2BEF7}.P4{--fill:#FDF0D5;--line:#F2D594}
@container (max-width:640px){
 .tt-grid{grid-template-columns:minmax(0,1fr)}
 .tt-head{display:none}
 .tt-day{justify-content:flex-start;padding:7px 12px;margin-top:8px}
 .tt-slotname{display:block}
 .tt-cell.tt-free{flex-direction:row;justify-content:space-between;min-height:0}
}
.tt-scroll{overflow-x:auto;container-type:inline-size}
.tt-table{width:100%;border-collapse:separate;border-spacing:0;background:#fff;border:1px solid #E2E8F0;border-radius:12px;font-size:.93rem}
.tt-table th,.tt-table td{padding:10px 14px;text-align:right;border-bottom:1px solid #E2E8F0;font-variant-numeric:tabular-nums}
.tt-table tr:last-child>*{border-bottom:0}
.tt-table th:first-child{text-align:left;font-weight:500;color:#334155}
.tt-table thead th{font-weight:700;color:#0F172A;white-space:nowrap}
.tt-table td span{white-space:nowrap}
.tt-range,.tt-na{color:#64748B;font-size:.88em}
@container (max-width:560px){
 .tt-table{font-size:.82rem}
 .tt-table th,.tt-table td{padding:8px 6px}
 .tt-range{display:block}
}
.tt-genes{display:flex;flex-wrap:wrap;gap:4px}
.tt-gene{min-width:40px;text-align:center;border:1px solid #CBD5E1;border-radius:7px;padding:3px 4px;background:#fff;font-variant-numeric:tabular-nums;line-height:1.25}
.tt-gene small{display:block;font-size:.66rem;color:#64748B}
.tt-gene.a{background:#E0EAFF;border-color:#93B0F5}
.tt-gene.b{background:#FFEDD5;border-color:#F6B87C}
.tt-gene.m{background:#0F172A;border-color:#0F172A;color:#fff}
.tt-gene.m small{color:#CBD5E1}
.tt-rowlabel{font-size:.8rem;font-weight:650;color:#475569;margin:10px 0 4px}
.tt-bar{display:flex;height:34px;border-radius:8px;overflow:hidden;font-size:.82rem;font-weight:650}
.tt-bar div{display:flex;align-items:center;justify-content:center;white-space:nowrap;padding:0 8px}
</style>
"""


def timetable_html(
    grid: list, programmes: dict[str, str], periods: int
) -> str:
    """Day-by-period grid; stacks into day lists when the column is narrow."""
    legend = "".join(
        f'<span class="tt-key"><span class="tt-swatch {p}"></span>Programme {p}</span>'
        for p in PROGRAMMES
    )
    cells = ['<div class="tt-head"></div>']
    cells += [f'<div class="tt-head">Period {p + 1}</div>' for p in range(periods)]
    for day, slots in enumerate(grid, start=1):
        cells.append(f'<div class="tt-day">Day {day}</div>')
        for period, exams in enumerate(slots, start=1):
            name = f'<div class="tt-slotname">Period {period}</div>'
            if not exams:
                cells.append(f'<div class="tt-cell tt-free">{name}<div>Free</div></div>')
                continue
            chips = "".join(
                f'<div class="tt-exam {programmes[e["exam"]]}" '
                f'title="Programme {programmes[e["exam"]]}: {e["students"]} students '
                f'in {escape(e["room"])} ({e["capacity"]} seats)">'
                f'<b>{escape(e["exam"])}</b>'
                f'<span>{escape(e["room"])} · {e["students"]}/{e["capacity"]}</span></div>'
                for e in exams
            )
            cells.append(f'<div class="tt-cell">{name}{chips}</div>')
    return (
        f'{STYLE}<div class="tt-wrap"><div class="tt-legend">{legend}'
        "<span>Each exam shows room and students/seats</span></div>"
        f'<div class="tt-grid" style="--periods:{periods}">{"".join(cells)}</div></div>'
    )


def _cell(value: str) -> str:
    """Keep a median and its bracketed range as two unbreakable pieces."""
    if value == "-":
        return '<span class="tt-na">not applicable</span>'
    main, bracket, rest = value.partition(" (")
    if not bracket:
        return escape(value)
    detail = f"({rest}".replace("-", "–")
    return f"<span>{escape(main)}</span> <span class='tt-range'>{escape(detail)}</span>"


def table_html(table: pd.DataFrame) -> str:
    head = "".join(f'<th scope="col">{escape(c)}</th>' for c in table.columns)
    body = "".join(
        f'<tr><th scope="row">{escape(measure)}</th>'
        + "".join(f"<td>{_cell(str(v))}</td>" for v in row)
        + "</tr>"
        for measure, row in zip(table.index, table.values)
    )
    return (
        f'{STYLE}<div class="tt-scroll"><table class="tt-table"><thead><tr>'
        f'<th scope="col">Measure</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    )


FONT = "'Source Sans', 'Source Sans 3', 'Source Sans Pro', sans-serif"


def _style(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (
        chart.configure(
            background="transparent",
            padding=4,
            font=FONT,
            autosize=alt.AutoSizeParams(type="fit", contains="padding"),
        )
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor=GRID, domainColor=GRID, tickColor=GRID,
            labelColor=MUTED, titleColor=MUTED, labelFontSize=13,
            titleFontSize=13, titleFontWeight="normal",
        )
        .configure_title(color=NAVY, fontSize=16, anchor="start", offset=12)
        .configure_legend(
            orient="top", title=None, labelColor=NAVY, labelFontSize=13
        )
    )


def _method_colour(domain: list[str], legend: bool = True) -> alt.Color:
    colours = [METHOD_COLOURS[METHOD_DOMAIN.index(name)] for name in domain]
    return alt.Color(
        "method:N",
        scale=alt.Scale(domain=domain, range=colours),
        legend=alt.Legend() if legend else None,
    )


def convergence_charts(
    frame: pd.DataFrame, greedy_soft: int | None
) -> tuple[alt.TopLevelMixin, alt.TopLevelMixin]:
    """Hard violations and soft penalty as two separate charts."""
    gas = ["NumPy GA", "DEAP GA"]
    dash = alt.StrokeDash(
        "method:N", scale=alt.Scale(domain=gas, range=[[1, 0], [6, 3]]), legend=None
    )
    x = alt.X(
        "generation:Q",
        title="Generation",
        axis=alt.Axis(values=[0, 50, 100, 150, 200]),
        scale=alt.Scale(domain=[0, int(frame["generation"].max())], nice=False),
    )
    tooltip = ["method:N", "generation:Q", "hard:Q", "soft:Q"]
    base = alt.Chart(frame)
    hard = base.mark_line(strokeWidth=2.5, interpolate="step-after").encode(
        x=x,
        y=alt.Y("hard:Q", title="Violations", axis=alt.Axis(minExtent=36)),
        color=_method_colour(gas),
        strokeDash=dash,
        tooltip=tooltip,
    ).properties(height=220, width="container", title="Hard violations (0 = feasible)")

    soft_values = frame["soft"].dropna()
    low = min([*soft_values, greedy_soft or 1, 1])
    scale = alt.Scale(
        type="log" if low > 0 else "symlog",
        domainMin=1 if low > 0 else 0,
        domainMax=float(max([*soft_values, 100]) * 1.2),
        nice=False,
    )
    soft = base.mark_line(strokeWidth=2.5, interpolate="step-after").encode(
        x=x,
        y=alt.Y(
            "soft:Q",
            title="Penalty (log scale)",
            scale=scale,
            axis=alt.Axis(values=[1, 2, 5, 10, 20, 50, 100, 200], minExtent=36),
        ),
        color=_method_colour(gas, legend=False),
        strokeDash=dash,
        tooltip=tooltip,
    )
    if greedy_soft is not None:
        reference = pd.DataFrame(
            {"soft": [greedy_soft], "label": [f"Greedy result: {greedy_soft}"]}
        )
        rule = alt.Chart(reference).mark_rule(
            color=MUTED, strokeDash=[2, 3], strokeWidth=2
        ).encode(y="soft:Q")
        text = alt.Chart(reference).mark_text(
            align="right", dx=-2, dy=11, color=MUTED, fontSize=13
        ).encode(y="soft:Q", x=alt.value("width"), text="label:N")
        soft = soft + rule + text
    soft = soft.properties(
        height=280, width="container", title="Soft penalty, shown once feasible"
    )
    return _style(hard), _style(soft)


def soft_chart(runs: pd.DataFrame) -> alt.LayerChart:
    """One dot per saved run, spread sideways; a bar marks each median."""
    feasible = runs[runs["feasible"]].copy()
    group = feasible.groupby("method", sort=False)
    feasible["offset"] = group.cumcount() - (group["soft"].transform("size") - 1) / 2
    x = alt.X("method:N", sort=METHOD_DOMAIN, title=None, axis=alt.Axis(labelAngle=0))
    top = max(int(feasible["soft"].max()), 4) + 1 if len(feasible) else 5
    median = alt.Chart(feasible).mark_tick(width=92, thickness=2, color=NAVY).encode(
        x=x,
        y=alt.Y("median(soft):Q"),
        tooltip=[alt.Tooltip("median(soft):Q", title="median")],
    )
    dots = alt.Chart(feasible).mark_circle(size=120, opacity=0.9).encode(
        x=x,
        xOffset=alt.XOffset("offset:Q", scale=alt.Scale(domain=[-3.5, 3.5])),
        y=alt.Y(
            "soft:Q",
            title="Soft penalty (lower is better)",
            scale=alt.Scale(domain=[0, top]),
            axis=alt.Axis(tickMinStep=1),
        ),
        color=_method_colour(METHOD_DOMAIN, legend=False),
        tooltip=["method:N", "run:N", "soft:Q"],
    )
    return _style(
        alt.layer(median, dots).properties(
            height=300, width="container", title="Soft penalty per run (line = median)"
        )
    )


def runtime_chart(runs: pd.DataFrame) -> alt.LayerChart:
    """Median runtime per method on a log scale, labelled with the value."""
    data = runs.groupby("method", sort=False)["seconds"].median().reset_index()
    data["label"] = [
        f"{s * 1000:.0f} ms" if s < 0.1 else f"{s:.2f} s" for s in data["seconds"]
    ]
    y = alt.Y("method:N", sort=METHOD_DOMAIN, title=None)
    x = alt.X(
        "seconds:Q",
        title="Seconds (log scale)",
        scale=alt.Scale(type="log", domain=[0.001, 10]),
        axis=alt.Axis(values=[0.001, 0.01, 0.1, 1, 10], format="~g"),
    )
    base = alt.Chart(data)
    dots = base.mark_circle(size=220, opacity=1).encode(
        x=x, y=y,
        color=_method_colour(METHOD_DOMAIN, legend=False),
        tooltip=["method:N", alt.Tooltip("label:N", title="median runtime")],
    )
    labels = base.mark_text(dy=-17, color=NAVY, fontSize=13, fontWeight="bold").encode(
        x=x, y=y, text="label:N"
    )
    return _style(
        alt.layer(dots, labels).properties(
            height=300, width="container", title="Median runtime"
        )
    )


# --- "How it works" examples, produced by the real operators -----------------


def genes_html(genes, exam_ids=None, classes=None) -> str:
    chips = []
    for i, gene in enumerate(genes):
        label = f"<small>{escape(exam_ids[i])}</small>" if exam_ids else ""
        chips.append(f'<div class="tt-gene {classes[i] if classes else ""}">{label}{int(gene)}</div>')
    return f'{STYLE}<div class="tt-genes">{"".join(chips)}</div>'


def decode_example(problem: Problem, chromosome, exam: int = 0) -> str:
    slots, rooms = decode(problem, chromosome)
    gene, slot = int(chromosome[exam]), int(slots[exam])
    return (
        f"**{problem.exam_ids[exam]} has gene {gene}:** slot {gene} // "
        f"{problem.n_rooms} = {slot}, which is day {slot // problem.slots_per_day + 1}, "
        f"period {slot % problem.slots_per_day + 1}; room {gene} % {problem.n_rooms} "
        f"picks {problem.room_ids[int(rooms[exam])]}."
    )


def operator_examples(problem: Problem, config: dict) -> dict:
    """Small worked examples using the NumPy GA's own operators."""
    rng = np.random.default_rng(7)
    population = rng.integers(
        problem.n_gene_values, size=(config["population_size"], problem.n_exams)
    )
    evaluations = [evaluate(problem, c) for c in population]
    ranks = fitness_ranks(evaluations)

    # Replay the tournament's draw to show who competed.
    state = rng.bit_generator.state
    drawn = rng.integers(len(ranks), size=config["tournament_size"])
    rng.bit_generator.state = state
    winner = tournament_select(ranks, config["tournament_size"], rng)

    first = population[winner]
    second = population[tournament_select(ranks, config["tournament_size"], rng)]
    child, _ = uniform_crossover(first, second, 1.0, rng)
    mutated = mutate(child, problem.n_gene_values, config["mutation_probability"], rng)
    while np.array_equal(mutated, child):
        mutated = mutate(child, problem.n_gene_values, config["mutation_probability"], rng)

    return {
        "tournament": [
            (int(i), evaluations[i].hard, evaluations[i].soft, int(i) == winner)
            for i in drawn
        ],
        "parents": (first, second),
        "child": child,
        "mutated": mutated,
    }
