One 20 s episode for each of 512 robots per policy, mean ± std over training seeds. Scenarios marked * are outside the training range of every group; delays were trained only by DR + delay.

| Scenario | Baseline: falls (%) | Domain randomization: falls (%) | DR + delay: falls (%) | Baseline: speed error (m/s) | Domain randomization: speed error (m/s) | DR + delay: speed error (m/s) |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 0.5 ± 0.1 | 0.0 ± 0.0 | 0.1 ± 0.1 | 0.065 ± 0.004 | 0.064 ± 0.002 | 0.060 ± 0.002 |
| Slippery (μ 0.3) | 28.8 ± 5.6 | 5.1 ± 0.5 | 3.0 ± 0.8 | 0.078 ± 0.004 | 0.067 ± 0.001 | 0.062 ± 0.001 |
| Ice (μ 0.15)* | 99.4 ± 0.3 | 89.6 ± 3.6 | 87.8 ± 3.0 | 0.363 ± 0.029 | 0.163 ± 0.024 | 0.170 ± 0.008 |
| Torso mass ×1.5* | 1.0 ± 0.6 | 0.1 ± 0.1 | 1.0 ± 1.3 | 0.077 ± 0.004 | 0.069 ± 0.002 | 0.069 ± 0.002 |
| Motor gains ×0.7* | 5.6 ± 3.8 | 0.3 ± 0.1 | 7.3 ± 5.3 | 0.085 ± 0.009 | 0.071 ± 0.003 | 0.095 ± 0.028 |
| Pushes 1.5 m/s* | 51.1 ± 5.2 | 0.8 ± 1.0 | 2.7 ± 2.1 | 0.136 ± 0.001 | 0.101 ± 0.003 | 0.102 ± 0.006 |
| Combined | 49.4 ± 2.1 | 16.7 ± 2.5 | 7.2 ± 1.2 | 0.127 ± 0.002 | 0.094 ± 0.002 | 0.086 ± 0.002 |
| Delay 20 ms | 2.7 ± 1.4 | 0.2 ± 0.2 | 0.1 ± 0.1 | 0.093 ± 0.011 | 0.074 ± 0.001 | 0.065 ± 0.001 |
| Delay 40 ms | 98.5 ± 2.1 | 93.8 ± 6.4 | 0.1 ± 0.1 | 0.436 ± 0.038 | 0.380 ± 0.051 | 0.071 ± 0.001 |
| Delay 60 ms* | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.7 ± 0.8 | 0.678 ± 0.022 | 0.710 ± 0.007 | 0.095 ± 0.005 |
