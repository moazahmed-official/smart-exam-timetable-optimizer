# NumPy GA vs DEAP GA

| Measure | NumPy | DEAP |
|---|---|---|
| Feasibility rate | 5/5 | 5/5 |
| Best soft penalty (feasible runs) | 2 | 2 |
| Soft penalty, median (range) | 4 (2-4) | 2 (2-3) |
| First feasible generation, median (range) | 21 (14-30) | 17 (13-27) |
| Runtime in seconds, median (range) | 1.09 (1.09-1.10) | 1.12 (1.11-1.13) |
| Evaluations per run | 15680 | 15680 |

Five seeds per method. The two use different random generators, so equal seed numbers do not give equal searches. Small differences are not evidence that one implementation is better.
