Plain MuJoCo, 20 episodes of 20 s per policy, mean over 3 training seeds (each seed in brackets). Bumps: random heights every 10 cm; blocks: 45 cm squares of random height; both sizes are the difference between the lowest and the highest point. Slopes: height per distance.

## Falls (%)

| Ground | Flat floor only, 0 kg | Uneven ground, 0 kg | Flat floor only, 20 kg | Uneven ground, 20 kg |
|---|---:|---:|---:|---:|
| Flat | 0 (0, 0, 0) | 0 (0, 0, 0) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Bumps 6 cm | 2 (5, 0, 0) | 0 (0, 0, 0) | 28 (35, 25, 25) | 0 (0, 0, 0) |
| Bumps 10 cm | 12 (10, 10, 15) | 0 (0, 0, 0) | 40 (30, 50, 40) | 0 (0, 0, 0) |
| Bumps 14 cm | 33 (30, 30, 40) | 2 (0, 0, 5) | 75 (65, 75, 85) | 0 (0, 0, 0) |
| Blocks 8 cm | 3 (5, 0, 5) | 0 (0, 0, 0) | 35 (45, 35, 25) | 0 (0, 0, 0) |
| Blocks 12 cm | 28 (25, 25, 35) | 0 (0, 0, 0) | 67 (75, 60, 65) | 0 (0, 0, 0) |
| Blocks 16 cm | 97 (95, 100, 95) | 5 (5, 0, 10) | 92 (100, 95, 80) | 10 (5, 10, 15) |
| Uphill 20 % | 0 (0, 0, 0) | 0 (0, 0, 0) | 33 (40, 25, 35) | 0 (0, 0, 0) |
| Uphill 30 % | 48 (70, 30, 45) | 0 (0, 0, 0) | 78 (75, 75, 85) | 3 (5, 0, 5) |
| Uphill 40 % | 82 (90, 70, 85) | 2 (0, 5, 0) | 78 (80, 80, 75) | 12 (10, 20, 5) |
| Downhill 20 % | 5 (5, 5, 5) | 0 (0, 0, 0) | 28 (25, 35, 25) | 0 (0, 0, 0) |
| Downhill 30 % | 57 (55, 50, 65) | 0 (0, 0, 0) | 75 (65, 80, 80) | 0 (0, 0, 0) |
| Downhill 40 % | 97 (100, 90, 100) | 0 (0, 0, 0) | 100 (100, 100, 100) | 37 (40, 35, 35) |

## Speed error in episodes without a fall (m/s)

| Ground | Flat floor only, 0 kg | Uneven ground, 0 kg | Flat floor only, 20 kg | Uneven ground, 20 kg |
|---|---:|---:|---:|---:|
| Flat | 0.07 | 0.07 | 0.10 | 0.06 |
| Bumps 6 cm | 0.12 | 0.07 | 0.19 | 0.07 |
| Bumps 10 cm | 0.15 | 0.08 | 0.27 | 0.10 |
| Bumps 14 cm | 0.20 | 0.10 | 0.36 | 0.14 |
| Blocks 8 cm | 0.11 | 0.07 | 0.20 | 0.07 |
| Blocks 12 cm | 0.13 | 0.08 | 0.27 | 0.09 |
| Blocks 16 cm | 0.23 | 0.10 | 0.28 | 0.11 |
| Uphill 20 % | 0.11 | 0.08 | 0.23 | 0.10 |
| Uphill 30 % | 0.21 | 0.12 | 0.32 | 0.16 |
| Uphill 40 % | 0.27 | 0.15 | 0.33 | 0.18 |
| Downhill 20 % | 0.11 | 0.09 | 0.16 | 0.09 |
| Downhill 30 % | 0.19 | 0.11 | 0.14 | 0.12 |
| Downhill 40 % | 0.32 | 0.15 | – | 0.17 |
