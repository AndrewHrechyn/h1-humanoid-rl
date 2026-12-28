# Domain randomization and control delay

**Question:** can the policy cope with slippery floors, pushes, weak motors and slow reactions?

**Short answer:** yes, if it has met such variety in training. Falls under strong pushes drop from 51 % to 1 %, but a motor delay has to be trained explicitly, and ice defeats every policy.

The policies of the [scaling experiment](scaling.md) were trained and scored in almost the same simulation. Here the 4096-robot setup is trained again with the physics varied between robots, and all policies are then tested under conditions they may not have seen. Three groups, 3 seeds each, 500 iterations, same rewards, observations and PPO settings:

| Group | Task | What varies in training |
|---|---|---|
| Baseline | `Isaac-Velocity-Flat-H1` | stock task: torso mass ×0.8–1.25, observation noise, pushes up to 0.5 m/s |
| Domain randomization (DR) | `Isaac-Velocity-Flat-H1-DR` | also foot friction 0.3–1.25, torso centre of mass (±5 cm forward/back, ±3 cm sideways and vertically), motor gains ×0.8–1.2, pushes up to 1.0 m/s and more often |
| DR + delay | `Isaac-Velocity-Flat-H1-DR-Delay` | also a motor command delay of 0–40 ms, constant within an episode; the policy does not observe it |

![Robustness](../results/robustness_delay.png)

Robots that fall within one 20 s episode, % (512 robots per policy, mean ± std over seeds):

| Test condition | Baseline | DR | DR + delay |
|---|---:|---:|---:|
| Nominal | 0.5 ± 0.1 | 0.0 ± 0.0 | 0.1 ± 0.1 |
| Slippery floor (μ 0.3) | 28.8 ± 5.6 | 5.1 ± 0.5 | 3.0 ± 0.8 |
| Ice (μ 0.15)* | 99.4 ± 0.3 | 89.6 ± 3.6 | 87.8 ± 3.0 |
| Torso mass ×1.5* | 1.0 ± 0.6 | 0.1 ± 0.1 | 1.0 ± 1.3 |
| Motor gains ×0.7* | 5.6 ± 3.8 | **0.3 ± 0.1** | 7.3 ± 5.3 |
| Pushes 1.5 m/s* | 51.1 ± 5.2 | **0.8 ± 1.0** | 2.7 ± 2.1 |
| Combined (moderate, no delay) | 49.4 ± 2.1 | 16.7 ± 2.5 | **7.2 ± 1.2** |
| Delay 20 ms | 2.7 ± 1.4 | 0.2 ± 0.2 | 0.1 ± 0.1 |
| Delay 40 ms | 98.5 ± 2.1 | 93.8 ± 6.4 | **0.1 ± 0.1** |
| Delay 60 ms* | 100.0 ± 0.0 | 100.0 ± 0.0 | **0.7 ± 0.8** |

*\* Outside the training range of every group. Delays were trained only by DR + delay. Speed errors are in [`results/robustness_delay.md`](../results/robustness_delay.md).*

1. **Randomization makes the policy much more robust at no cost in nominal accuracy:** falls under strong pushes drop from 51 % to 1 %, while the nominal speed error stays the same (0.060–0.065 m/s in all groups).
2. **Delay has to be trained explicitly.** A 40 ms delay topples nearly every baseline and DR robot. Training with 0–40 ms fixes that and carries over to 60 ms.
3. **Delay training has a price:** the policy stops falling later (iteration ~135, against ~109 for DR and ~99 for the baseline), and with weak motors it falls more often than plain DR, with a large spread between seeds. Longer training does not close this gap ([see below](#does-longer-training-help)).
4. **Not solved or not known:** ice defeats every policy, and the contribution of each randomized parameter was not measured separately.

## Does longer training help?

DR and DR + delay were trained again for 2000 iterations instead of 500, with 3 seeds each. Falls in % (512 robots per policy); conditions with at most 1 % falls in all four groups are left out:

| Test condition | DR, 500 | DR, 2000 | DR + delay, 500 | DR + delay, 2000 |
|---|---:|---:|---:|---:|
| Slippery floor (μ 0.3) | 4.8 ± 2.1 | 6.6 ± 2.2 | 3.1 ± 1.2 | 3.9 ± 3.0 |
| Ice (μ 0.15)* | 90.4 ± 3.1 | 85.4 ± 6.0 | 88.9 ± 1.7 | 84.0 ± 7.2 |
| Motor gains ×0.7* | 0.1 ± 0.1 | 0.2 ± 0.3 | 5.7 ± 3.3 | 5.8 ± 4.7 |
| Pushes 1.5 m/s* | 1.2 ± 1.0 | 1.4 ± 0.4 | 1.9 ± 1.4 | 0.7 ± 0.5 |
| Combined (moderate, no delay) | 15.5 ± 0.7 | **10.9 ± 1.3** | 8.1 ± 2.9 | **3.6 ± 2.3** |
| Delay 40 ms | 92.3 ± 8.4 | **52.3 ± 19.6** | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Delay 60 ms* | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.6 ± 0.9 | 0.1 ± 0.2 |

It helps when several problems come together, but it does not replace variety: DR never trained with delay, and after four times as much training it still falls in half of the episodes at 40 ms. All conditions, speed errors and the 256-robot runs are in [`results/robustness_2k.md`](../results/robustness_2k.md). The 500-iteration numbers differ slightly from the table above because it is a separate test run.

**Friction in this simulator:** contact friction is the *maximum* of the foot and ground values, so with the stock ground friction of 1.0 any foot friction below 1.0 has no effect. The DR tasks and the test lower the ground friction to 0.05 so that the foot value decides.

## Reproduce

```bash
# Repeat with --seed 1 / 2 and names ending in _s1 / _s2
python train.py --task Isaac-Velocity-Flat-H1-DR --name run_4096_envs_dr
python train.py --task Isaac-Velocity-Flat-H1-DR-Delay --name run_4096_envs_dr_delay
python eval_robustness.py --name robustness_delay    # the test, about 5 min
```

Setup and all other commands: [usage.md](usage.md).

---

[← Back to the main page](../README.md)
