# H1 Humanoid Locomotion with Massively Parallel RL

Training a **Unitree H1** humanoid to walk and follow velocity commands in **NVIDIA Isaac Lab**, using **PPO** ([rsl_rl](https://github.com/leggedrobotics/rsl_rl)), and an experiment on how the **number of parallel simulated robots** decides whether the policy learns at all.

![H1 walking](videos/demo.gif)

*16 robots running the final policy (iteration 499) and following random velocity commands (arrows). Full 20 s video: [`videos/h1_walking_4096_envs.mp4`](videos/h1_walking_4096_envs.mp4).*

## Result in one picture

![Training comparison](results/comparison.png)

Same task, same hyperparameters, same 500 PPO iterations. The only difference is the number of parallel environments:

| Run | Parallel robots | Mean reward | Episode length (max 1000) | Fall rate | Sim steps/s | Wall time |
|---|---|---|---|---|---|---|
| `run_4096_envs` | 4096 | **31.7** | **988** | **0 %** | ~143,000 | ~7 min |
| `run_64_envs` | 64 | −4.9 | 63 | 100 % | ~2,100 | ~8 min |

*Averages over the last 10 iterations; see [`results/summary.md`](results/summary.md). Hardware: one RTX 5070 Ti Laptop GPU (12 GB).*

**Takeaways**
- With **4096 robots** H1 stops falling after about 100 iterations and then learns to track the commanded velocity (linear tracking reward ≈ 0.94 per episode, term weight 1.0).
- With **64 robots** the policy never leaves the "fall immediately" regime in 500 iterations.
- Both runs take about the same wall time: the GPU simulates 4096 robots almost as fast as 64. One PPO iteration collects `num_envs × 24` transitions, so the big run sees **64× more experience** (≈ 49 M vs 0.77 M steps) at no extra time cost. That is the core idea behind *Learning to Walk in Minutes* (Rudin et al., 2021).

## Task

| | |
|---|---|
| Environment | `Isaac-Velocity-Flat-H1` (Isaac Lab, manager-based), Newton/MuJoCo-Warp physics |
| Robot | Unitree H1, joint position targets tracked by PD controllers |
| Observations | base linear/angular velocity, projected gravity, velocity command, joint positions/velocities, last action |
| Command | forward velocity 0–1 m/s, yaw rate ±1 rad/s |
| Control | policy at 50 Hz (sim dt 0.005 s, decimation 4), episodes of 20 s (1000 steps) |
| Algorithm | PPO, actor and critic MLP 128-128-128 (ELU), 24 steps/env per iteration, 5 epochs × 4 mini-batches, adaptive LR (KL target 0.01), γ 0.99, λ 0.95 |

Main reward terms ([`configs/rough_env_cfg.py`](configs/rough_env_cfg.py)): velocity tracking (+1.0 linear, +1.0 yaw), feet air time (+0.25), fall penalty (−200), feet slide (−0.25), torso orientation (−1.0), action rate (−0.005), joint deviation for hips/arms/torso, ankle joint limits. Per-term curves are in `results/reward_terms_*.png`.

## Repository layout

```
train.py            train a policy and copy the run into checkpoints/
play.py             run a trained policy in a viewer, or record a video
plot_results.py     build comparison plots and a summary table from TensorBoard logs
common.py           shared paths and helpers
checkpoints/
  run_4096_envs/    model_*.pt every 50 iterations, exported/policy.{pt,onnx}, params/, TensorBoard events
  run_64_envs/      the same for the small run
results/            comparison.png, reward_terms_*.png, summary.md
videos/             recorded rollouts of the trained policy
configs/            the Isaac Lab task and PPO configs used (copied for reference, BSD-3, © Isaac Lab Project Developers)
scripts/            the original PowerShell launch scripts used for the two runs
docs/               learning notes on RL for robotics (in Ukrainian)
```

## How to run

**Requirements:** Isaac Sim + [Isaac Lab](https://isaac-sim.github.io/IsaacLab) installed (tested with Isaac Lab 3.x / Isaac Sim 6.2 on Windows 11), an NVIDIA GPU. For video recording also install MoviePy in the Isaac Lab environment:

```bash
python -m pip install "moviepy>=1.0.3,<2.0.0.dev0"
```

All commands use the **Python of the Isaac Lab environment**. Tell the scripts where Isaac Lab is with `--isaaclab` or the `ISAACLAB_PATH` environment variable (default `C:\isaac\IsaacLab`).

```bash
# Train (headless): 4096 robots, 500 iterations, about 7 min on a laptop RTX 5070 Ti
python train.py

# Train a small run with a viewer window
python train.py --num_envs 64 --viz

# Watch the trained policy (latest checkpoint of run_4096_envs)
python play.py
python play.py --run run_64_envs            # compare with the small run
python play.py --checkpoint model_100.pt    # an early iteration

# Record a 20 s video into videos/
python play.py --video --video_length 1000

# Rebuild the plots and summary
python plot_results.py
```

On the first launch Omniverse Kit asks you to accept the NVIDIA Omniverse EULA (or set `OMNI_KIT_ACCEPT_EULA=YES`).

The exported policy (`checkpoints/run_4096_envs/exported/policy.onnx`) is a plain MLP and can be run outside Isaac Lab, for example for sim-to-sim tests in MuJoCo.

## Next steps

- [ ] Scaling sweep: 256 / 1024 / 2048 robots, plotting the learning curve against total environment steps
- [ ] Reward ablations: remove feet air time / action rate and compare the gait
- [ ] Rough terrain (`Isaac-Velocity-Rough-H1`) and the Unitree G1
- [ ] Sim-to-sim: run the ONNX policy in MuJoCo

## Credits

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) provides the `Isaac-Velocity-Flat-H1` environment, the reward design and the training/play entry points (BSD-3-Clause). The files in `configs/` are unmodified copies, kept for reference.
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl) provides the PPO implementation.
- N. Rudin, D. Hoeller, P. Reist, M. Hutter. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* CoRL 2021.
- J. Schulman et al. *Proximal Policy Optimization Algorithms.* 2017.

This project contributes the experiment design, the wrapper scripts (`train.py`, `play.py`), the analysis (`plot_results.py`) and the results.

## License

The code in this repository is released under the [MIT License](LICENSE). The files in `configs/` are copies from Isaac Lab and remain under their original BSD-3-Clause license (see the headers in those files).
