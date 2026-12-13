# Smart Exam Timetable Optimizer

AI Lab course project: exam timetabling with Genetic Algorithms.

**Status:** Phase 5. The problem, data, evaluation, both GAs, the Greedy
baseline, their comparison and the dashboard are done.

## Dashboard

```bash
.venv/bin/streamlit run dashboard.py
```

It opens at http://localhost:8501 and has three tabs: the timetable, the
algorithm comparison and an explanation of the GA. Saved benchmark results are
shown by default; **Run Optimizer** executes the selected algorithm without
changing any saved file. Screenshots are in `results/screenshots/`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m timetable.generator   # rewrites the files in data/
.venv/bin/python -m timetable.run_ga      # five seeded NumPy GA runs
.venv/bin/python -m timetable.run_ga_deap # five seeded DEAP GA runs
.venv/bin/python -m timetable.run_greedy  # the single Greedy run
.venv/bin/python -m timetable.compare     # writes results/comparison.md
.venv/bin/python -m timetable.plot        # writes results/convergence.png
.venv/bin/python -m pytest
```

## Layout

| Path | Contents |
|---|---|
| `timetable/model.py` | `Problem` data model |
| `timetable/generator.py` | Synthetic data, save and load |
| `timetable/encoding.py` | Chromosome encoding and decoding |
| `timetable/evaluation.py` | The shared objective function |
| `timetable/validation.py` | Instance checks and violation reports |
| `timetable/ga.py` | NumPy Genetic Algorithm |
| `timetable/run_ga.py` | Five-seed experiment |
| `timetable/ga_deap.py`, `timetable/run_ga_deap.py` | The same GA and experiment with DEAP |
| `timetable/greedy.py`, `timetable/run_greedy.py` | Greedy baseline |
| `timetable/compare.py`, `timetable/plot.py` | Three-way table and convergence chart |
| `dashboard.py`, `.streamlit/config.toml` | Streamlit dashboard and its theme |
| `timetable/dashboard_data.py`, `timetable/dashboard_views.py` | Dashboard data and visuals |
| `data/instance.json` | The one instance every method uses (seed 42) |
| `data/feasibility_witness.json` | Proof of feasibility; not a solver input |
| `results/ga_numpy.json`, `results/ga_deap.json` | Results and histories of the GA runs |
| `results/greedy.json` | Greedy timetable and counts |
| `results/comparison.md`, `results/analysis.md` | Comparison table and notes |
| `results/convergence.png` | GA convergence chart |

## Problem formulation

### Sets and data

- Exams `E`, |E| = 20; students `S`, |S| = 200.
- Days `D`, |D| = 6, each with 3 periods, giving slots `T`, |T| = 18.
- Rooms `R`, |R| = 3, with capacities `c = (80, 50, 35)`.
- `a[s,e] = 1` if student `s` takes exam `e`, else 0.
- Exam size `n[e] = sum_s a[s,e]`.

### Decision variables and encoding

A chromosome is a vector `g` of 20 integers, one per exam (gene `i` is exam
`E(i+1)`):

```
g[e] in {0, ..., 53}
slot[e] = g[e] // 3        room[e] = g[e] % 3
day[e]  = slot[e] // 3     period  = slot[e] % 3
g[e]    = slot[e] * 3 + room[e]
```

All indices start at 0. Example: `g = 40` is slot 13, room index 1, that is
day 5, period 2, room R2 when counted from 1. The search space has 54^20
(about 4.4e34) chromosomes.

### Hard constraints

Let `x[s,t]` be the number of exams student `s` has in slot `t`, and `y[t,r]`
the number of exams in room `r` during slot `t`. `C2(k) = k(k-1)/2`.

| | Constraint | Violation count |
|---|---|---|
| H1 | No student has two exams in one slot | `V1 = sum_{s,t} C2(x[s,t])` |
| H2 | No room hosts two exams in one slot | `V2 = sum_{t,r} C2(y[t,r])` |
| H3 | The room is large enough | `V3 = #{e : n[e] > c[room[e]]}` |
| H4 | Every exam has a valid slot and room | enforced by the encoding |

H4 cannot be violated by a well-formed chromosome. A malformed one (wrong
length, non-integer or out of range) raises `ValueError` instead of being
scored.

`hard = V1 + V2 + V3`

### Soft constraints

Let `z[s,d]` be the number of exams student `s` has on day `d`, and `m[d]` the
number of exams on day `d`.

| | Goal | Penalty |
|---|---|---|
| S1 | Few same-day exams per student | `P1 = sum_{s,d} C2(z[s,d])` |
| S2 | Even load across days | `P2 = sum_d m[d]^2 - M` |

`M = 68` is the smallest possible sum of squares for 20 exams on 6 days
(4, 4, 3, 3, 3, 3), so `P2 = 0` means perfectly balanced.

`soft = 1 * P1 + 5 * P2`

The weights are stored in `data/instance.json`, so all methods use the same
ones.

### Objective

```
minimise (hard, soft)   compared lexicographically
```

`A` beats `B` if `A.hard < B.hard`, or the hard counts are equal and
`A.soft < B.soft`. All methods must call `timetable.evaluation.evaluate` and
rank by `Evaluation.key`.

- NumPy GA: sort or compare by `key`.
- DEAP GA: return `key` as the fitness with `weights=(-1.0, -1.0)`. DEAP
  compares weighted fitness tuples lexicographically, which is the same order.
  Use rank-based selection such as tournament, not fitness-proportional.

## Synthetic data

| Programme | Exams | Students | Exam sizes (seed 42) |
|---|---|---|---|
| P1 | E01-E05 | 70 | 52-61 |
| P2 | E06-E10 | 55 | 45-48 |
| P3 | E11-E15 | 45 | 34-40 |
| P4 | E16-E20 | 30 | 19-26 |

- Each student takes 3 to 5 exams, chosen uniformly from their own programme.
- With probability 0.10, one of those exams is replaced by an elective chosen
  uniformly from the other programmes (15 students with seed 42).

Result: 812 enrolments and 86 of 190 exam pairs in conflict (45%): all 40
same-programme pairs and 46 of the 150 cross-programme pairs, the latter caused
by electives and mostly by a single student. Five exams fit only R1, eight need
R1 or R2, and seven fit any room.

Enrolments are drawn without looking at any timetable. Afterwards the generator
searches for a *witness* timetable with no hard violation (largest exam first,
random admissible place, restart on a dead end). It is saved in
`data/feasibility_witness.json` for the tests. **Solvers must not use it**;
`load_problem()` never reads it.

## Genetic Algorithm

| Setting | Value |
|---|---|
| Population | 80, uniformly random |
| Generations | 200 (fixed budget, the only stopping condition) |
| Selection | Tournament of 3, drawn with replacement |
| Crossover | Probability 0.8 per pair; uniform, each gene swapped with probability 0.5 |
| Mutation | Each gene redrawn from 0-53 with probability 0.05 |
| Elitism | 2 best copied unchanged |
| Seeds | 42, 43, 44, 45, 46 |

Every new child is evaluated, even if it equals a parent, and elites are not
re-evaluated: 80 + 200 * 78 = 15,680 evaluations per run.

The DEAP version follows the same rules using `selTournament`, `cxUniform`,
`mutUniformInt` and `selBest`, inside its own loop (`eaSimple` has no elitism
and re-evaluates only changed children). DEAP draws from Python's `random`, so
equal seed numbers give different searches. See `results/comparison.md`.

### Results

| Seed | Hard | Soft | First feasible generation |
|---|---|---|---|
| 42 | 0 | 4 | 26 |
| 43 | 0 | 2 | 18 |
| 44 | 0 | 4 | 30 |
| 45 | 0 | 2 | 14 |
| 46 | 0 | 4 | 21 |

All five runs are feasible; each takes about 1.1 s on the development machine.

## Greedy baseline

1. Sort exams by enrolment, largest first; ties by exam id.
2. For each exam check all 54 (slot, room) pairs and reject those with a small
   room, an occupied room or a student conflict.
3. Take the pair adding the least soft penalty: ties by slot, then room.
4. If none is left, stop and report failure. There is no backtracking.

See `results/analysis.md` for how it compares with the GAs.

## Design tradeoffs

- **One gene per (slot, room).** Short and always satisfies H4. Room and slot
  cannot be inherited separately by crossover.
- **Penalties, not repair.** Infeasible chromosomes are allowed and ranked by
  violation count, which keeps the operators simple and identical in both GAs.
- **Lexicographic ranking, not big-M weights.** No penalty constant to tune, and
  soft scores can never pay for a hard violation. The price is that soft quality
  is ignored while hard counts differ.
- **Counting pairs.** Graded counts show the search whether it is getting closer
  to feasibility. H1 counts affected students, so it usually dominates H2 and
  H3, which count exams.

## Assumptions

- Every exam lasts one slot, and every room is available in every slot.
- One exam uses exactly one room, and rooms are not shared.
- Periods are unordered within a day: back-to-back exams cost the same as any
  other same-day pair.
- No invigilators, travel time or student preferences.
- `data/instance.json` is authoritative. NumPy does not promise identical random
  streams across versions, so the NumPy version is pinned.

## Limitations

- The instance is easy for the GA: all runs end close to `soft = 0`, which
  leaves little room to separate methods.
- One small synthetic instance. Results will not generalise to real
  universities.
- The best achievable soft score is unknown.
