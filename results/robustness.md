One 20 s episode for each of 512 robots per policy, mean ± std over training seeds. Scenarios marked * are outside the training range of the randomized policies.

| Scenario | Baseline: falls (%) | Domain randomization: falls (%) | Baseline: speed error (m/s) | Domain randomization: speed error (m/s) |
|---|---:|---:|---:|---:|
| Nominal | 0.6 ± 0.3 | 0.1 ± 0.1 | 0.065 ± 0.003 | 0.064 ± 0.001 |
| Slippery (μ 0.3) | 27.9 ± 6.6 | 5.7 ± 1.4 | 0.079 ± 0.002 | 0.067 ± 0.001 |
| Ice (μ 0.15)* | 99.7 ± 0.1 | 90.8 ± 1.2 | 0.357 ± 0.030 | 0.159 ± 0.013 |
| Torso mass ×1.5* | 1.0 ± 0.5 | 0.0 ± 0.0 | 0.077 ± 0.003 | 0.069 ± 0.001 |
| Motor gains ×0.7* | 5.9 ± 4.4 | 0.1 ± 0.1 | 0.085 ± 0.009 | 0.071 ± 0.003 |
| Pushes 1.5 m/s* | 53.3 ± 5.4 | 0.7 ± 0.5 | 0.135 ± 0.003 | 0.101 ± 0.003 |
| Combined | 49.7 ± 2.7 | 18.4 ± 1.3 | 0.126 ± 0.003 | 0.093 ± 0.003 |
