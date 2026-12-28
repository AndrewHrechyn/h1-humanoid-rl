# Usage, task details and repository layout

- [How to run](#how-to-run)
- [Task](#task)
- [Repository layout](#repository-layout)

## How to run

**Requirements:** Isaac Sim + [Isaac Lab](https://isaac-sim.github.io/IsaacLab) installed (tested with Isaac Lab 3.x, Isaac Sim 6.2.0, rsl-rl-lib 5.5.1, PyTorch 2.11 and Python 3.12 on Windows 11), an NVIDIA GPU. Isaac Lab has its own installer, so it is not in `requirements.txt`; use a separate environment for that file. For video recording also install MoviePy in the Isaac Lab environment:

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

# Reproduce the whole scaling sweep: 5 robot counts × 3 seeds (about 80 min), then rebuild the plots
python sweep.py --envs 64 256 1024 2048 4096 --seeds 42 1 2
python plot_results.py

# Train with domain randomization and control delay (repeat with --seed 1 / 2 and names ending in _s1 / _s2)
python train.py --task Isaac-Velocity-Flat-H1-DR --name run_4096_envs_dr
python train.py --task Isaac-Velocity-Flat-H1-DR-Delay --name run_4096_envs_dr_delay

# Watch the DR + delay policy with the delay switched on
python play.py --run run_4096_envs_dr_delay --task Isaac-Velocity-Flat-H1-DR-Delay

# Train with random backpacks, 2000 iterations
python train.py --task Isaac-Velocity-Flat-H1-Backpack --iterations 2000 --name run_4096_envs_backpack_2k
python export_onnx.py --run run_4096_envs_backpack_2k    # for play_mujoco.py

# Continue the backpack policy on uneven ground, 500 more iterations
python train.py --task Isaac-Velocity-Rough-H1-Blind --init_from run_4096_envs_backpack_2k --name run_4096_envs_rough_blind

# Train on stairs with a height map (without it: Isaac-Velocity-Stairs-H1-Blind)
python train.py --task Isaac-Velocity-Stairs-H1 --iterations 2000 --name run_4096_envs_stairs

# Repeat the robustness test (about 5 min)
python eval_robustness.py --name robustness_delay
```

**Without Isaac Lab:** any Python with `pip install mujoco onnxruntime numpy` can run the policy on the CPU. `pip install -r requirements.txt` adds what the MuJoCo tests, the ONNX export, the plots and the videos need, with the tested versions.

```bash
python play_mujoco.py                       # arrow keys: speed and turning, space: stop
python play_mujoco.py --delay_ms 40         # the baseline falls with a 40 ms motor delay...
python play_mujoco.py --delay_ms 40 --run run_4096_envs_dr_delay    # ...the policy trained with delay walks on
python play_mujoco.py --backpack 25         # the baseline with 25 kg on its back
python play_mujoco.py --terrain blocks --terrain_size 0.12    # also: bumps, uphill, downhill, stairs_up, stairs_down

# These need runs that are not in the repository (see Trained models on the main page)
python play_mujoco.py --backpack 25 --run run_4096_envs_backpack_2k
python eval_backpack.py --jobs 16           # the backpack test, about 4 min, also needs torch and onnx
python eval_terrain.py --jobs 14            # the uneven-ground test, about 2 min, also needs torch and onnx
python eval_stairs.py --jobs 16             # the stairs test, about 5 min, also needs torch and onnx
python play_mujoco.py --terrain stairs_up --terrain_size 0.18 --backpack 20 --run run_4096_envs_stairs
```

On the first launch Omniverse Kit asks you to accept the NVIDIA Omniverse EULA (or set `OMNI_KIT_ACCEPT_EULA=YES`).

The exported policy (`checkpoints/run_4096_envs/exported/policy.onnx`) is a plain MLP. `export_onnx.py --run <run>` creates the same file for the other runs (needs `torch` and `onnx`).

## Task

| | |
|---|---|
| Environment | `Isaac-Velocity-Flat-H1` (Isaac Lab, manager-based), Newton/MuJoCo-Warp physics |
| Robot | Unitree H1, joint position targets tracked by PD controllers |
| Observations | base linear/angular velocity, projected gravity, velocity command, joint positions/velocities, last action |
| Command | forward velocity 0–1 m/s, yaw rate ±1 rad/s |
| Control | policy at 50 Hz (sim dt 0.005 s, decimation 4), episodes of 20 s (1000 steps) |
| Algorithm | PPO, actor and critic MLP 128-128-128 (ELU), 24 steps/env per iteration, 5 epochs × 4 mini-batches, adaptive LR (KL target 0.01), γ 0.99, λ 0.95 |

Main reward terms ([`configs/flat_env_cfg.py`](../configs/flat_env_cfg.py) on top of [`configs/rough_env_cfg.py`](../configs/rough_env_cfg.py)): velocity tracking (+1.0 linear, +1.0 yaw), feet air time (+1.0, up to 0.6 s), left/right air-time variance (−2.0), fall penalty (−200), feet slide (−0.25), torso orientation (−1.0), action rate (−0.005), joint deviation for hips/arms/torso, ankle joint limits. Per-term curves are in `results/reward_terms_*.png`.

**How the algorithm works, with every formula mapped to the line of code that implements it:** [`docs/math_explained.md`](math_explained.md) (in Ukrainian).

The later tasks in [`h1_tasks/`](../h1_tasks) keep these rewards and change the physics, the load and the ground; the stairs task with a height map also adds observations and uses a larger network (see [stairs.md](stairs.md)).

## Repository layout

```
requirements.txt    packages for everything that runs without Isaac Lab
train.py            train a policy and copy the run into checkpoints/
play.py             run a trained policy in a viewer, or record a video
sweep.py            run the scaling sweep (several robot counts, one after another)
plot_results.py     build comparison and scaling plots and a summary table from TensorBoard logs
eval_robustness.py  test the trained policies under changed friction, mass, motor gains, pushes and delay
play_mujoco.py      run an exported policy in plain MuJoCo (viewer, video or headless)
export_onnx.py      export a checkpoint to ONNX without starting Isaac Lab
eval_mujoco.py      count falls of all policies in plain MuJoCo
eval_backpack.py    count falls with backpacks of different weight in plain MuJoCo
eval_terrain.py     count falls on bumps, blocks and slopes in plain MuJoCo
eval_stairs.py      test the stairs policies in plain MuJoCo
mujoco_terrain.py   uneven ground and stairs for the MuJoCo scripts
h1_tasks/           this project's tasks: domain randomization, control delay, backpack, uneven ground, stairs
common.py           shared paths and helpers
checkpoints/
  run_4096_envs/    model_*.pt every 50 iterations, exported/policy.{pt,onnx}, params/, TensorBoard events
  run_<N>_envs/     the other robot counts (64, 256, 1024, 2048), seed 42
  run_<N>_envs_s1/  the same robot counts with seed 1 (and _s2 with seed 2)
  run_4096_envs_dr*/  domain randomization and DR + delay (run_4096_envs_dr_delay*), 3 seeds each
  *_2k*/            2000-iteration runs, including the backpack policies (not in the repository, see Trained models on the main page)
  *_rough_blind*/   backpack policies continued on uneven ground (not in the repository either)
  *_stairs*/        stairs policies, blind and with a height map (not in the repository either)
results/            comparison.png, scaling.png, sample_efficiency.png, reward_terms_*.png, summary.md,
                    robustness_delay.* (all 3 groups), robustness.* (earlier test: baseline vs DR, no delay),
                    robustness_2k.* (500 against 2000 iterations), mujoco.md (test in plain MuJoCo),
                    backpack.* (backpacks of 0–30 kg in MuJoCo), terrain.* (uneven ground in MuJoCo),
                    stairs.* (stairs in MuJoCo)
assets/             architecture diagram, H1 model for MuJoCo (BSD-3, © Unitree Robotics)
videos/             recorded rollouts of the trained policy
configs/            the Isaac Lab task and PPO configs used (copied for reference, BSD-3, © Isaac Lab Project Developers)
scripts/            make_arch_diagram.py, make_backpack_video.py and the original PowerShell launch scripts
docs/               one page per experiment, this page, and learning notes on RL (in Ukrainian)
```

---

[← Back to the main page](../README.md)
