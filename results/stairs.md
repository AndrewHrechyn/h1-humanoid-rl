Plain MuJoCo, one flight of 10 steps, each 30 cm deep. 40 episodes of at most 20 s per policy, commanded speed 0.4 to 1 m/s, mean over 3 training seeds (each seed in brackets). An episode that neither finishes nor falls was too slow or got stuck.

## Finished the flight (%)

| Steps | Load | Uneven ground, blind | Stairs, blind | Stairs, height map |
|---|---:|---:|---:|---:|
| Up, 10 cm | 0 kg | 98 (100, 100, 95) | 99 (100, 100, 98) | 100 (100, 100, 100) |
| Up, 15 cm | 0 kg | 27 (30, 35, 15) | 100 (100, 100, 100) | 100 (100, 100, 100) |
| Up, 18 cm | 0 kg | 1 (0, 2, 0) | 84 (82, 85, 85) | 96 (100, 90, 98) |
| Up, 10 cm | 20 kg | 56 (48, 88, 32) | 96 (92, 100, 95) | 100 (100, 100, 100) |
| Up, 15 cm | 20 kg | 0 (0, 0, 0) | 92 (95, 100, 80) | 90 (100, 92, 78) |
| Up, 18 cm | 20 kg | 0 (0, 0, 0) | 12 (22, 12, 0) | 70 (80, 82, 48) |
| Down, 10 cm | 0 kg | 94 (98, 100, 85) | 88 (72, 92, 98) | 100 (100, 100, 100) |
| Down, 15 cm | 0 kg | 56 (60, 60, 48) | 86 (78, 88, 92) | 100 (100, 100, 100) |
| Down, 18 cm | 0 kg | 20 (28, 8, 25) | 79 (75, 75, 88) | 92 (88, 100, 90) |
| Down, 10 cm | 20 kg | 82 (60, 90, 95) | 66 (48, 58, 92) | 100 (100, 100, 100) |
| Down, 15 cm | 20 kg | 12 (8, 18, 12) | 58 (42, 38, 92) | 91 (80, 100, 92) |
| Down, 18 cm | 20 kg | 1 (2, 0, 0) | 48 (45, 32, 68) | 75 (60, 95, 70) |

## Fell (%)

| Steps | Load | Uneven ground, blind | Stairs, blind | Stairs, height map |
|---|---:|---:|---:|---:|
| Up, 10 cm | 0 kg | 2 (0, 0, 5) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Up, 15 cm | 0 kg | 73 (70, 65, 85) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Up, 18 cm | 0 kg | 99 (100, 98, 100) | 16 (18, 15, 15) | 0 (0, 0, 0) |
| Up, 10 cm | 20 kg | 44 (52, 12, 68) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Up, 15 cm | 20 kg | 100 (100, 100, 100) | 7 (2, 0, 18) | 5 (0, 0, 15) |
| Up, 18 cm | 20 kg | 100 (100, 100, 100) | 88 (75, 88, 100) | 9 (2, 0, 25) |
| Down, 10 cm | 0 kg | 0 (0, 0, 0) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Down, 15 cm | 0 kg | 38 (32, 40, 42) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Down, 18 cm | 0 kg | 80 (72, 92, 75) | 2 (0, 2, 2) | 3 (2, 0, 8) |
| Down, 10 cm | 20 kg | 14 (30, 10, 2) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Down, 15 cm | 20 kg | 88 (92, 82, 88) | 11 (15, 12, 5) | 1 (0, 0, 2) |
| Down, 18 cm | 20 kg | 99 (98, 100, 100) | 45 (42, 62, 30) | 15 (25, 2, 18) |

## Falls on uneven ground (%)

The hardest cases of [terrain.md](terrain.md), 20 episodes per policy.

| Ground | Load | Uneven ground, blind | Stairs, blind | Stairs, height map |
|---|---:|---:|---:|---:|
| Bumps, 14 cm | 0 kg | 2 (0, 0, 5) | 0 (0, 0, 0) | 3 (5, 5, 0) |
| Bumps, 14 cm | 20 kg | 0 (0, 0, 0) | 2 (0, 5, 0) | 7 (15, 5, 0) |
| Blocks, 16 cm | 0 kg | 5 (5, 0, 10) | 0 (0, 0, 0) | 3 (5, 5, 0) |
| Blocks, 16 cm | 20 kg | 10 (5, 10, 15) | 3 (5, 0, 5) | 8 (20, 5, 0) |
| Uphill 40 % | 0 kg | 2 (0, 5, 0) | 0 (0, 0, 0) | 3 (0, 0, 10) |
| Uphill 40 % | 20 kg | 12 (10, 20, 5) | 12 (15, 0, 20) | 22 (15, 10, 40) |
| Downhill 40 % | 0 kg | 0 (0, 0, 0) | 0 (0, 0, 0) | 0 (0, 0, 0) |
| Downhill 40 % | 20 kg | 37 (40, 35, 35) | 2 (5, 0, 0) | 0 (0, 0, 0) |
