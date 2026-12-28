# Uneven ground, without seeing it

**Question:** can a robot that does not see the ground walk over bumps, blocks and slopes with a load?

**Short answer:** mostly. After 500 more iterations on uneven ground it falls in at most 12 % of the episodes, except on a steep descent with 20 kg (37 %).

![Before and after training on uneven ground](../videos/terrain.gif)

*Both robots carry 20 kg over blocks that differ in height by up to 16 cm ([mp4](../videos/terrain.mp4)).*

The Backpack policies learned on a perfectly flat floor. In the task `Isaac-Velocity-Rough-H1-Blind` they continue for 500 iterations (about 9 minutes) on bumps, blocks and slopes, still with random backpacks, pushes and delay. Observations, rewards and the network stay the same, so the robot does not see the ground and can only feel it through its own motion. Robots that walk far enough move on to harder ground.

![Falls on uneven ground](../results/terrain.png)

Falls in plain MuJoCo, % of 20 episodes per policy, mean over 3 seeds:

| Ground | No load: before | after | 20 kg: before | after |
|---|---:|---:|---:|---:|
| Flat | 0 | 0 | 0 | 0 |
| Bumps, 10 cm | 12 | **0** | 40 | **0** |
| Bumps, 14 cm* | 33 | **2** | 75 | **0** |
| Blocks, 12 cm | 28 | **0** | 67 | **0** |
| Blocks, 16 cm | 97 | **5** | 92 | **10** |
| Uphill 40 % | 82 | **2** | 78 | **12** |
| Downhill 30 % | 57 | **0** | 75 | **0** |
| Downhill 40 % | 97 | **0** | 100 | **37** |

*\* Rougher than the bumps used in training (10 cm). Sizes are the difference between the lowest and the highest point. All cases, single seeds and speed errors: [`results/terrain.md`](../results/terrain.md).*

1. **Nothing is lost on the flat floor**, and the speed is followed better on every kind of ground, for example 0.10 instead of 0.27 m/s of error on 10 cm bumps with 20 kg.
2. **The weak spot is a steep descent with a load:** at 40 % with 20 kg about every third episode ends in a fall.
3. **Limits:** stairs are a [separate experiment](stairs.md). The effect of the 500 extra iterations was not separated from that of the uneven ground. During this training the exploration noise kept growing (action std from 0.7 to about 1.15), so longer training with the same settings may become unstable.

## Reproduce

```bash
python train.py --task Isaac-Velocity-Rough-H1-Blind --init_from run_4096_envs_backpack_2k --name run_4096_envs_rough_blind
python eval_terrain.py --jobs 14            # the test, about 2 min; needs 3 seeds of both runs
```

Setup and all other commands: [usage.md](usage.md).

---

[← Back to the main page](../README.md)
