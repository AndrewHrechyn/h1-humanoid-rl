Averages over the last 10 of 500 PPO iterations. "Stops falling at" = first iteration where the smoothed mean episode length reaches 900 of 1000 steps.

## By number of robots (mean ± std over seeds)

| Robots | Seeds | Env steps | Mean reward | Episode length | Fall rate (%) | Stops falling at | Train time (min) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 3 | 768k | -4.9 ± 0.1 | 63 ± 1 | 100 ± 0 | never | 4.8 ± 1.7 |
| 256 | 3 | 3.07M | -5.6 ± 0.4 | 125 ± 28 | 100 ± 0 | never | 4.3 ± 0.1 |
| 1,024 | 3 | 12.3M | 24.7 ± 0.8 | 986 ± 10 | 2 ± 1 | 164 ± 5 | 4.6 ± 0.0 |
| 2,048 | 3 | 24.6M | 28.7 ± 0.4 | 988 ± 6 | 1 ± 0 | 122 ± 4 | 5.1 ± 0.1 |
| 4,096 | 3 | 49.2M | 31.9 ± 0.2 | 993 ± 5 | 0 ± 0 | 99 ± 2 | 6.3 ± 0.4 |

## Individual runs

| Run | Robots | Seed | Mean reward | Episode length | Fall rate | Stops falling at | Steps/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| run_64_envs_s1 | 64 | 1 | -4.9 | 61 | 100% | never | 3,465 |
| run_64_envs_s2 | 64 | 2 | -5.0 | 63 | 100% | never | 3,673 |
| run_64_envs | 64 | 42 | -4.9 | 63 | 100% | never | 2,130 |
| run_256_envs_s1 | 256 | 1 | -5.1 | 95 | 100% | never | 12,346 |
| run_256_envs_s2 | 256 | 2 | -6.0 | 150 | 100% | never | 12,838 |
| run_256_envs | 256 | 42 | -5.6 | 131 | 100% | never | 12,124 |
| run_1024_envs_s1 | 1,024 | 1 | 25.1 | 996 | 1% | 158 | 42,702 |
| run_1024_envs_s2 | 1,024 | 2 | 25.2 | 987 | 1% | 168 | 45,619 |
| run_1024_envs | 1,024 | 42 | 23.8 | 976 | 2% | 166 | 48,224 |
| run_2048_envs_s1 | 2,048 | 1 | 28.6 | 993 | 1% | 119 | 70,216 |
| run_2048_envs_s2 | 2,048 | 2 | 29.1 | 991 | 1% | 121 | 73,274 |
| run_2048_envs | 2,048 | 42 | 28.3 | 981 | 1% | 126 | 88,234 |
| run_4096_envs_s1 | 4,096 | 1 | 31.8 | 991 | 1% | 98 | 141,925 |
| run_4096_envs_s2 | 4,096 | 2 | 32.1 | 998 | 0% | 102 | 136,641 |
| run_4096_envs | 4,096 | 42 | 31.7 | 988 | 0% | 98 | 143,252 |
