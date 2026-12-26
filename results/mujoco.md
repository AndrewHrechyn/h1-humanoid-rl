Falls in plain MuJoCo, % of 20 episodes of 20 s per policy, mean over 3 training seeds (each seed in brackets).

| Condition | Baseline | DR | DR + delay |
|---|---:|---:|---:|
| Nominal | 3 (5, 0, 5) | 2 (5, 0, 0) | 0 (0, 0, 0) |
| Slippery (μ 0.3) | 7 (20, 0, 0) | 0 (0, 0, 0) | 3 (5, 0, 5) |
| Delay 20 ms | 0 (0, 0, 0) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Delay 40 ms | 68 (95, 25, 85) | 72 (55, 60, 100) | 0 (0, 0, 0) |
| Delay 60 ms | 100 (100, 100, 100) | 100 (100, 100, 100) | 0 (0, 0, 0) |
