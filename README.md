# H1 Humanoid Locomotion with Massively Parallel RL

Teaching a simulated **Unitree H1** humanoid to walk, carry a load of unknown weight and climb stairs. The policies are trained with **PPO** in **NVIDIA Isaac Lab** and then tested in a second setup, **plain MuJoCo**, with a different model of the robot.

![H1 walking](videos/demo.gif)

*16 robots running the final policy (iteration 499) and following random velocity commands (arrows). Full 20 s video: [`videos/h1_walking_4096_envs.mp4`](videos/h1_walking_4096_envs.mp4).*

![A blind robot and a robot with a height map on stairs](videos/stairs.gif)

*Both robots trained on stairs and carry 20 kg up 18 cm steps. The left one is blind, the right one knows the height of the ground around it. [Details](docs/stairs.md), [mp4](videos/stairs.mp4).*

## Results

Every experiment uses 3 training seeds per group. Each experiment has its own page with the method, all results and what did not work.

| Experiment | Main result | Page |
|---|---|---|
| **Stairs with a height map** | Finishes 70 % of the flights up 18 cm steps with 20 kg; a blind robot trained on the same stairs finishes 12 % | [Stairs](docs/stairs.md) |
| **Uneven ground, blind** | Falls on blocks of up to 12 cm drop from 28 % to 0 %, with 20 kg from 67 % to 0 % | [Uneven ground](docs/terrain.md) |
| **Backpack of unknown weight** | No falls in 1440 test episodes with 0–30 kg | [Backpack](docs/backpack.md) |
| **Domain randomization** | Falls under strong pushes drop from 51 % to 1 %; a motor delay has to be trained explicitly | [Robustness](docs/robustness.md) |
| **Another simulator** | The policies walk in plain MuJoCo without retraining | [Sim-to-sim](docs/mujoco.md) |
| **Number of robots** | 1024 or more parallel robots learn to walk within 500 iterations, 64 and 256 do not | [Scaling](docs/scaling.md) |

| 25 kg backpack: never trained with a load (left), trained with random loads (right) | Blocks of up to 16 cm with 20 kg: trained on a flat floor (left), trained on uneven ground (right) |
|---|---|
| [![Backpack](videos/backpack.gif)](docs/backpack.md) | [![Uneven ground](videos/terrain.gif)](docs/terrain.md) |

## How it works

Fifty times per second a small neural network reads the robot's state (its velocity and tilt, the angles and speeds of its joints, its last action) and the commanded speed, and sets a target angle for each of the 19 joints. PPO trains it on 4096 simulated robots at once: following the commanded speed earns reward, falling costs a lot. The policy is never told the weight of the load, the friction or the motor delay. A policy that walks on flat ground needs about 7 minutes on a laptop RTX 5070 Ti, a stairs policy about 35.

<p align="center"><img src="assets/arch_policy.svg" width="100%" alt="H1 policy architecture: 69 observations, actor MLP 128-128-128-19, joint targets, PD motor control, and the critic used only in training"></p>
<p align="center"><sub>Generated from the checkpoint's layer sizes by <code>scripts/make_arch_diagram.py</code>.</sub></p>

*The stairs policies use a larger network (512-256-128), and the height map adds 187 inputs.*

- Observations, rewards and PPO settings: [task details](docs/usage.md#task)
- Every formula of the algorithm mapped to the line of code that implements it: [`docs/math_explained.md`](docs/math_explained.md) (in Ukrainian)

## Quick start

Watch a trained policy, without Isaac Lab or a GPU:

```bash
git clone https://github.com/AndrewHrechyn/h1-humanoid-rl
cd h1-humanoid-rl
pip install mujoco onnxruntime numpy
python play_mujoco.py                       # arrow keys: speed and turning, space: stop
python play_mujoco.py --delay_ms 40 --run run_4096_envs_dr_delay
```

The MuJoCo tests, plots and videos need a few more packages: `pip install -r requirements.txt`.

Train your own, in the Python environment of [Isaac Lab](https://isaac-sim.github.io/IsaacLab):

```bash
python train.py                             # 4096 robots, 500 iterations, about 7 min
python play.py
```

Requirements, all commands and the repository layout: [`docs/usage.md`](docs/usage.md).

## Trained models

The final checkpoint, the ONNX policy and the training configs of the baseline, DR and DR + delay groups (3 seeds each) are on the Hugging Face Hub: **[huggingface.co/Hre4ka/h1-humanoid-rl](https://huggingface.co/Hre4ka/h1-humanoid-rl)**.

```bash
pip install -U huggingface_hub
hf download Hre4ka/h1-humanoid-rl --include "run_*" --local-dir checkpoints
```

The 2000-iteration policies (`*_2k*`), including the backpack ones, the uneven-ground policies (`*_rough_blind*`) and the stairs policies (`*_stairs*`) are not published yet. To get them, train them with the commands on each experiment's page.

## Next steps

- Build the height map from a simulated camera instead of the exact ground
- Measure the effect of each randomized parameter and reward term separately
- A straighter gait, and the Unitree G1

## Credits

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) provides the `Isaac-Velocity-Flat-H1` environment, the reward design and the training/play entry points (BSD-3-Clause). The files in `configs/` are unmodified copies, kept for reference.
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (commit `0b8773a`) provides the H1 model in `assets/unitree_h1/` (© Unitree Robotics, BSD-3-Clause, see its [LICENSE](assets/unitree_h1/LICENSE)).
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl) provides the PPO implementation.
- N. Rudin, D. Hoeller, P. Reist, M. Hutter. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* CoRL 2021.
- J. Schulman et al. *Proximal Policy Optimization Algorithms.* 2017.

This project contributes the experiment design, the wrapper scripts (`train.py`, `play.py`, `sweep.py`), the domain randomization, backpack, uneven-ground and stairs tasks (`h1_tasks/`), the analysis (`plot_results.py`, `eval_robustness.py`), the MuJoCo transfer (`play_mujoco.py`, `eval_mujoco.py`, `eval_backpack.py`, `eval_terrain.py`, `eval_stairs.py`) and the results.

## License

The code in this repository is released under the [MIT License](LICENSE). The files in `configs/` are copies from Isaac Lab and remain under their original BSD-3-Clause license (see the headers in those files). The robot model in `assets/unitree_h1/` is under its own BSD-3-Clause license.
