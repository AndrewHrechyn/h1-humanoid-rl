# Sim-to-sim: the policy in plain MuJoCo

**Question:** does the policy still work in a simulator it was not trained in?

**Short answer:** yes. All policies walk there without retraining, and again only those trained with delay survive a delay of 40 ms or more.

A policy can learn quirks of the simulator it was trained in. As a check, [`play_mujoco.py`](../play_mujoco.py) runs the exported ONNX network in plain MuJoCo with a different H1 model (Unitree's, from MuJoCo Menagerie), which has other foot contact shapes, lower motor torque limits and extra joint damping. Nothing was retrained.

Falls, % of 20 episodes of 20 s per policy with random walking commands and no pushes, mean over 3 seeds ([per seed](../results/mujoco.md)):

| Condition | Baseline | DR | DR + delay |
|---|---:|---:|---:|
| Nominal | 3 | 2 | 0 |
| Slippery floor (μ 0.3) | 7 | 0 | 3 |
| Delay 20 ms | 0 | 0 | 0 |
| Delay 40 ms | 68 | 72 | **0** |
| Delay 60 ms | 100 | 100 | **0** |

All policies walk in the second simulator, and the main result holds there too: only the policies trained with delay survive 40 ms and more. Differences of a few percent are 1–4 falls out of 60 and mean nothing. Isaac Lab uses MuJoCo-Warp physics here, so the two simulators are related: this tests the export, the control loop and another robot model rather than entirely different physics.

## Reproduce

```bash
python play_mujoco.py                       # arrow keys: speed and turning, space: stop
python play_mujoco.py --delay_ms 40         # the baseline falls
python eval_mujoco.py                       # the test
```

Setup and all other commands: [usage.md](usage.md).

---

[← Back to the main page](../README.md)
