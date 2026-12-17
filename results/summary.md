Averages over the last 10 of 500 PPO iterations. "Stops falling at" = first iteration where the smoothed mean episode length reaches 900 of 1000 steps.

| Robots | Env steps | Mean reward | Episode length | Fall rate | Stops falling at | Steps/s | Train time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 768k | -4.9 | 63 | 100% | never | 2,130 | 6.8 min |
| 256 | 3.07M | -5.6 | 131 | 100% | never | 12,124 | 4.3 min |
| 1,024 | 12.3M | 23.8 | 976 | 2% | iter 166 | 48,224 | 4.6 min |
| 2,048 | 24.6M | 28.3 | 981 | 1% | iter 126 | 88,234 | 5.1 min |
| 4,096 | 49.2M | 31.7 | 988 | 0% | iter 98 | 143,252 | 6.7 min |
