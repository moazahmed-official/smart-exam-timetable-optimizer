# NumPy GA vs DEAP GA vs Greedy

GA cells are the median over seeds 42-46, with the range in brackets.

| Measure | NumPy GA | DEAP GA | Greedy |
|---|---|---|---|
| Runs | 5 | 5 | 1 (deterministic) |
| Feasible runs | 5/5 | 5/5 | 1/1 |
| Hard violations | 0 (0-0) | 0 (0-0) | 0 |
| Soft penalty | 4 (2-4) | 2 (2-3) | 2 |
| Best soft penalty | 2 | 2 | 2 |
| Runtime (seconds) | 1.094 (1.086-1.101) | 1.119 (1.113-1.130) | 0.002 |
| Full timetables scored per run | 15680 | 15680 | 1 |
| Single placements checked | - | - | 1080 |
| First feasible generation | 21 (14-30) | 17 (13-27) | - |

Scoring a full timetable and checking one placement are different amounts of work; do not compare those two rows with each other.
