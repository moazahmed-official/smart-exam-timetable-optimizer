# Comparison notes

Table: [comparison.md](comparison.md). Chart: [convergence.png](convergence.png).

## Feasibility

All three approaches produced timetables with no hard violations: every one of
the five runs of both GAs, and the single Greedy run.

## Solution quality

- Greedy scores a soft penalty of 2 (two same-day exam pairs, balanced days).
- Both GAs reach 2 in their best runs. Their medians are 4 (NumPy) and 2 (DEAP),
  so no GA run in this experiment beat Greedy and some finished behind it.
- The NumPy and DEAP gap is within run-to-run variation. In 50 extra runs of
  each (seeds 100-149, a development check that is not saved here) both had a
  median and mean soft penalty of 3.0 and 3.06.
- 2 is not proven optimal. A few of those extra runs reached 1.

## Runtime

Greedy takes about 2 ms and a GA run about 1.1 s, roughly 500 times longer.

## Why they behave differently

- Greedy uses knowledge of the problem. It places the largest exams first and
  checks each candidate placement for conflicts before accepting it.
- The GAs start from random timetables and learn only from the score of a
  complete timetable, so they spend their first 13-30 generations just becoming
  feasible.
- Greedy never revisits a choice, so it can get stuck on other data
  (`tests/test_greedy.py::test_no_backtracking` shows a case). The GAs can keep
  changing any exam, but guarantee nothing either.

## Limitations

- One synthetic instance, and an easy one. The ranking may differ on a tighter
  instance.
- Five seeds per GA do not support claims of statistical superiority.
- Greedy is one deterministic run, with one time measurement.
- The three runtimes were measured in separate sessions on one machine, and are
  for these particular Python implementations.
- GA settings were fixed in advance and not tuned.
