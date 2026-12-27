"""Compare trained policies under conditions they may not have seen in training.

Every scenario is one simulation in which each policy controls its own block of robots for one 20 s
episode, and falls are counted. Results go to ./results/<name>.{json,md,png}.

Examples:
    python eval_robustness.py
    python eval_robustness.py --num_envs 256 --scenarios nominal ice
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

from common import CHECKPOINTS_DIR, DEFAULT_ISAACLAB, DEFAULT_TASK, RESULTS_DIR, latest_model, task_env

# friction: foot friction; mass: torso mass scale; gains: PD gain scale; push: max push speed per axis, m/s;
# delay: motor command delay in 5 ms physics steps
NOMINAL = {"friction": 1.0, "mass": 1.0, "gains": 1.0, "push": 0.5, "delay": 0}
SCENARIOS = {
    "nominal": ("Nominal", {}),
    "slippery": ("Slippery (μ 0.3)", {"friction": 0.3}),
    "ice": ("Ice (μ 0.15)*", {"friction": 0.15}),
    "heavy": ("Torso mass ×1.5*", {"mass": 1.5}),
    "weak": ("Motor gains ×0.7*", {"gains": 0.7}),
    "pushes": ("Pushes 1.5 m/s*", {"push": 1.5}),
    "combined": ("Combined", {"friction": 0.35, "mass": 1.2, "gains": 0.85, "push": 1.0}),
    "delay20": ("Delay 20 ms", {"delay": 4}),
    "delay40": ("Delay 40 ms", {"delay": 8}),
    "delay60": ("Delay 60 ms*", {"delay": 12}),
}
POLICIES = {
    "Baseline": ["run_4096_envs", "run_4096_envs_s1", "run_4096_envs_s2"],
    "Domain randomization": ["run_4096_envs_dr", "run_4096_envs_dr_s1", "run_4096_envs_dr_s2"],
    "DR + delay": ["run_4096_envs_dr_delay", "run_4096_envs_dr_delay_s1", "run_4096_envs_dr_delay_s2"],
    "256 robots, 2000 it.": ["run_256_envs_2k", "run_256_envs_2k_s1", "run_256_envs_2k_s2"],
    "DR, 2000 it.": ["run_4096_envs_dr_2k", "run_4096_envs_dr_2k_s1", "run_4096_envs_dr_2k_s2"],
    "DR + delay, 2000 it.": [
        "run_4096_envs_dr_delay_2k", "run_4096_envs_dr_delay_2k_s1", "run_4096_envs_dr_delay_2k_s2",
    ],
}
DEFAULT_GROUPS = ["Baseline", "Domain randomization", "DR + delay"]
COLORS = {
    "Baseline": "#84b9f3", "Domain randomization": "#257de0", "DR + delay": "#0e3d7e",
    "256 robots, 2000 it.": "#b9b9b9", "DR, 2000 it.": "#f3a65a", "DR + delay, 2000 it.": "#b3540b",
}


def evaluate_scenario(scenario: str, runs: list[str], num_envs: int, out: Path) -> None:
    """Worker: simulate one scenario for every run. Needs the Isaac Lab environment."""
    import gymnasium as gym
    import torch
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config

    from h1_tasks.delayed_actions import delayed_joint_pos
    from h1_tasks.flat_dr_env_cfg import let_feet_set_friction, motor_gains_event, set_foot_friction

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    launcher_args = parser.parse_args([])

    p = {**NOMINAL, **SCENARIOS[scenario][1]}
    env_cfg, agent_cfg = resolve_task_config(DEFAULT_TASK, "rsl_rl_cfg_entry_point", overrides=[])
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
    env_cfg.scene.num_envs = num_envs * len(runs)
    env_cfg.seed = 123
    let_feet_set_friction(env_cfg)
    set_foot_friction(env_cfg, p["friction"], p["friction"])
    env_cfg.events.add_base_mass.params["mass_distribution_params"] = (p["mass"], p["mass"])
    env_cfg.events.add_base_mass.params["distribution"] = "uniform"
    env_cfg.events.motor_gains = motor_gains_event(p["gains"], p["gains"])
    env_cfg.actions.joint_pos = delayed_joint_pos(p["delay"], p["delay"])
    env_cfg.events.push_robot.interval_range_s = (4.0, 6.0)
    env_cfg.events.push_robot.params["velocity_range"] = {a: (-p["push"], p["push"]) for a in "xy"}

    results = {}
    with launch_simulation(env_cfg, launcher_args):
        env = RslRlVecEnvWrapper(gym.make(DEFAULT_TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        base = env.unwrapped
        robot = base.scene["robot"]
        runner = create_rsl_rl_runner(env, agent_cfg)
        policies = []
        for name in runs:
            runner.load(str(latest_model(CHECKPOINTS_DIR / name)))
            policies.append(copy.deepcopy(runner.get_inference_policy(device=base.device)))
        blocks = [slice(i * num_envs, (i + 1) * num_envs) for i in range(len(runs))]

        env.reset()
        obs = env.get_observations()
        alive = torch.ones(env.num_envs, dtype=torch.bool, device=base.device)
        error_sum = torch.zeros(env.num_envs, device=base.device)
        samples = torch.zeros(env.num_envs, device=base.device)
        with torch.inference_mode():
            for _ in range(base.max_episode_length):
                command = base.command_manager.get_command("base_velocity")[:, 0].clone()
                actions = torch.cat([policy(obs[block]) for policy, block in zip(policies, blocks)])
                obs, _, dones, _ = env.step(actions)
                alive &= ~base.termination_manager.get_term("base_contact")
                # robots reset by the time limit on the last step no longer hold a valid velocity
                valid = alive & ~dones.bool()
                error_sum += torch.where(valid, (robot.data.root_lin_vel_b.torch[:, 0] - command).abs(), 0.0)
                samples += valid
        for name, block in zip(runs, blocks):
            results[name] = {
                "fall_rate": 1.0 - alive[block].float().mean().item(),
                "vel_error": (error_sum[block].sum() / samples[block].sum().clamp(min=1)).item(),
            }
            print(f"[EVAL] {scenario:10s} {name:22s} {results[name]}", flush=True)
        out.write_text(json.dumps(results), encoding="utf-8")
        env.close()


def cell(values: list[float], scale: float, digits: int) -> str:
    vals = [scale * v for v in values]
    std = f" ± {statistics.stdev(vals):.{digits}f}" if len(vals) > 1 else ""
    return f"{statistics.fmean(vals):.{digits}f}{std}"


def report(data: dict, num_envs: int, name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def values(scenario: str, policy: str, key: str) -> list[float]:
        return [data[scenario][r][key] for r in POLICIES[policy] if r in data[scenario]]

    policies = [p for p in POLICIES if values(next(iter(data)), p, "fall_rate")]
    lines = [
        f"One 20 s episode for each of {num_envs} robots per policy, mean ± std over training seeds. "
        "Scenarios marked * are outside the training range of every group; delays were trained only by DR + delay.",
        "",
        "| Scenario | " + " | ".join(f"{p}: falls (%)" for p in policies) + " | "
        + " | ".join(f"{p}: speed error (m/s)" for p in policies) + " |",
        "|---|" + "---:|" * (2 * len(policies)),
    ]
    for s in data:
        row = [cell(values(s, p, "fall_rate"), 100, 1) for p in policies]
        row += [cell(values(s, p, "vel_error"), 1, 3) for p in policies]
        lines.append(f"| {SCENARIOS[s][0]} | " + " | ".join(row) + " |")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)

    fig, ax = plt.subplots(figsize=(max(12, 1.6 * len(data)), 5))
    width = 0.8 / len(policies)
    for i, p in enumerate(policies):
        for j, s in enumerate(data):
            vals = [100 * v for v in values(s, p, "fall_rate")]
            x = j + (i - (len(policies) - 1) / 2) * width
            ax.bar(x, statistics.fmean(vals), width * 0.92, color=COLORS[p], label=p if j == 0 else None)
            ax.scatter([x] * len(vals), vals, s=16, color="white", edgecolors="#333333", linewidths=0.8, zorder=3)
            ax.text(x, max(vals) + 2, f"{statistics.fmean(vals):.0f}%", ha="center", fontsize=9, color="#333333")
    ax.set_xticks(range(len(data)), [SCENARIOS[s][0] for s in data])
    ax.set_ylim(0, 112)
    ax.set_ylabel("% of robots that fall within 20 s")
    ax.set_title("Robustness of H1 policies (dots = training seeds, * = outside the training range)",
                 loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{name}.png", dpi=130)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num_envs", type=int, default=512, help="robots per policy and scenario")
    p.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    p.add_argument("--groups", nargs="+", choices=list(POLICIES), default=DEFAULT_GROUPS, help="policy groups")
    p.add_argument("--name", default="robustness", help="base name of the files written to ./results")
    p.add_argument("--jobs", type=int, default=4, help="scenarios simulated at the same time on the GPU")
    p.add_argument("--isaaclab", default=DEFAULT_ISAACLAB, help="Isaac Lab repo path (or set ISAACLAB_PATH)")
    p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    runs = [r for g in args.groups for r in POLICIES[g] if (CHECKPOINTS_DIR / r).is_dir()]
    if args.worker:
        evaluate_scenario(args.worker, runs, args.num_envs, args.out)
        return 0

    with tempfile.TemporaryDirectory() as tmp:

        def simulate(s: str) -> dict:
            out, log = Path(tmp) / f"{s}.json", Path(tmp) / f"{s}.log"
            with log.open("w", encoding="utf-8") as f:
                subprocess.call(
                    [sys.executable, str(Path(__file__).resolve()), "--worker", s, "--out", str(out),
                     "--num_envs", str(args.num_envs), "--groups", *args.groups],
                    cwd=args.isaaclab, env={**task_env(), "PYTHONUTF8": "1"}, stdout=f, stderr=subprocess.STDOUT,
                )
            text = log.read_text(encoding="utf-8", errors="replace")
            if not out.is_file():
                raise RuntimeError(f"Scenario {s} failed:\n{text[-3000:]}")
            print("\n".join(line for line in text.splitlines() if line.startswith("[EVAL]")), flush=True)
            return json.loads(out.read_text(encoding="utf-8"))

        with ThreadPoolExecutor(args.jobs) as pool:
            data = dict(zip(args.scenarios, pool.map(simulate, args.scenarios)))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    report(data, args.num_envs, args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
