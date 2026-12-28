# Stairs, with and without a height map

**Question:** does the robot climb stairs better if it knows the shape of the ground around it?

**Short answer:** yes in the hard cases. With 20 kg it finishes 70 % of the flights up 18 cm steps, against 12 % for a blind robot trained on the same stairs. On lower steps up both do equally well.

![A blind robot and a robot with a height map on stairs](../videos/stairs.gif)

*Both robots trained on the same stairs and carry 20 kg up 18 cm steps. The left one is blind, the right one gets a height map ([mp4](../videos/stairs.mp4)). Seed 42 of each group.*

## Training

Two tasks that differ in one thing only:

| Group | Task | What the policy knows about the ground |
|---|---|---|
| Stairs, blind | `Isaac-Velocity-Stairs-H1-Blind` | nothing; it can only feel the ground through its own motion |
| Stairs, height map | `Isaac-Velocity-Stairs-H1` | the height of 187 points around it: 17 × 11, every 10 cm, 80 cm forward and back, 50 cm to each side, with up to 3 cm of noise |

Half of the training ground is stairs up and down with steps of 3–20 cm, the rest is flat ground, bumps, blocks and slopes. Robots that walk far enough move on to higher steps. Random backpacks, pushes and motor delay stay on. Both groups train from scratch for 2000 iterations with 3 seeds and use the same network (512-256-128). The third group in the results is the [uneven-ground policy](terrain.md), which never trained on stairs.

## Results

![Finished flights of stairs](../results/stairs.png)

Episodes in plain MuJoCo that finish a flight of 10 steps within 20 s, % of 40 episodes per policy, mean over 3 seeds:

| Steps | Load | Never trained on stairs | Stairs, blind | Stairs, height map |
|---|---:|---:|---:|---:|
| Up, 15 cm | 0 kg | 27 | 100 | 100 |
| Up, 18 cm | 0 kg | 1 | 84 | **96** |
| Up, 15 cm | 20 kg | 0 | 92 | 90 |
| Up, 18 cm | 20 kg | 0 | 12 | **70** |
| Down, 15 cm | 0 kg | 56 | 86 | **100** |
| Down, 18 cm | 0 kg | 20 | 79 | **92** |
| Down, 15 cm | 20 kg | 12 | 58 | **91** |
| Down, 18 cm | 20 kg | 1 | 48 | **75** |

*Single seeds, falls and 10 cm steps: [`results/stairs.md`](../results/stairs.md).*

1. **Training on stairs matters most.** Without a load even the blind policy climbs 15 cm steps in every episode, against 27 % for the policy that never trained on them.
2. **The height map helps in the hard cases:** 18 cm steps, a load, and going down. On 15 cm steps up it adds nothing.
3. **Going down, the blind robot is often too slow rather than falling.** With 20 kg on 15 cm steps it falls in 11 % of the episodes and runs out of time in 31 %.
4. **Uneven ground still works:** on the hardest bumps, blocks and slopes both stairs groups fall about as often as the uneven-ground policy. The exception is a 40 % climb with 20 kg, where the height-map policies fall in 22 % of the episodes against 12 %, mostly because of one seed. In return, the steep descent with 20 kg improves from 37 % falls to 2 % (blind) and 0 % (height map).

## Limits

- **The spread between seeds is large in the hardest case:** up 18 cm steps with 20 kg the three height-map policies finish 80, 82 and 48 % of the episodes.
- **The height map is nearly perfect.** In MuJoCo it is computed from the exact shape of the ground, without noise or delay. A real robot would have to build it from a camera or a lidar.
- **One training had to be repeated.** The height-map run with seed 2 stopped at iteration 99 because the simulation returned NaN. The cause is not known; the second attempt with the same settings finished.
- **Only one kind of stairs was tested:** straight flights of 10 steps, 30 cm deep.

## Reproduce

```bash
python train.py --task Isaac-Velocity-Stairs-H1 --iterations 2000 --name run_4096_envs_stairs                # about 35 min
python train.py --task Isaac-Velocity-Stairs-H1-Blind --iterations 2000 --name run_4096_envs_stairs_blind    # both also with --seed 1 / 2
python eval_stairs.py --jobs 16             # the test, about 5 min; needs 3 seeds of all three groups
```

Setup and all other commands: [usage.md](usage.md).

---

[← Back to the main page](../README.md)
