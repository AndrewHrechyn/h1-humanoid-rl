# Carrying a backpack of unknown weight

**Question:** can the robot carry a load without knowing how heavy it is?

**Short answer:** yes. After training with random loads it did not fall once in 1440 test episodes with 0–30 kg.

![Falling and walking with a 25 kg backpack](../videos/backpack.gif)

*The same 25 kg backpack and the same commands in MuJoCo: a policy that never trained with a load (left) and one that trained with random backpacks (right). [mp4](../videos/backpack.mp4)*

**Problem.** In MuJoCo, the policies of the [earlier experiments](robustness.md) fall more and more often from about 15 kg on the back. Standing is hard for them too: they tip over backwards. The load pulls the robot back, and the stock task asks it to stand in only 2 % of the commands.

**Training.** The task `Isaac-Velocity-Flat-H1-Backpack` adds to DR + delay:

- a load of 0–25 kg fixed to the torso, different for every robot, with 20 % of the robots carrying nothing;
- a random centre of mass of the load, up to 10 cm sideways and at different heights and distances from the back;
- standing in 20 % of the commands instead of 2 %.

The policy does not observe the load. The rewards are unchanged; 3 seeds, 2000 iterations.

![Falls with a backpack](../results/backpack.png)

Falls in plain MuJoCo, % of 20 episodes per policy, mean over 3 seeds, all groups trained for 2000 iterations:

| Situation | Load | DR | DR + delay | Backpack |
|---|---|---:|---:|---:|
| Walking | 20 kg | 28 | 57 | **0** |
| Walking | 25 kg | 63 | 100 | **0** |
| Walking | 30 kg (more than in training) | 90 | 100 | **0** |
| Walking | 20 kg, packed off-centre | 72 | 100 | **0** |
| Standing | 20 kg | 27 | 60 | **0** |
| Walking, then stopping | 20 kg | 43 | 65 | **0** |

1. **The Backpack policies did not fall once in this test:** 1440 episodes over 3 seeds, 8 loads and 3 situations. The true fall rate is low, not exactly zero; a smaller earlier test had 2 falls in 30 episodes of standing without a load.
2. **They also follow the commanded speed better:** the error with 20 kg is 0.11 m/s, against 0.43 for DR and 0.80 for DR + delay. Without a load all groups are equal (0.07 m/s).
3. **Longer training alone does not help with loads.** The 500-iteration policies are in [`results/backpack.md`](../results/backpack.md) and fail in the same range.
4. **Not separated:** the load and the extra standing commands were added together, so their individual effect is unknown. The backpack is a rigid box that does not touch anything, and there are no pushes in this test.

**A variant that did not work:** `Isaac-Velocity-Flat-H1-Backpack-Upright` also penalizes a low pelvis and motor torque, to remove the crouched gait. The knees did straighten (about 10° of bend instead of 70°), but 2 of 3 trainings stopped when the simulation returned NaN, and the finished policy often fell while standing with a load. The cause is not known yet.

## Reproduce

```bash
python train.py --task Isaac-Velocity-Flat-H1-Backpack --iterations 2000 --name run_4096_envs_backpack_2k    # also with --seed 1 / 2
python eval_backpack.py --jobs 16           # the test, about 4 min
```

Setup and all other commands: [usage.md](usage.md).

---

[← Back to the main page](../README.md)
