"""Test the trained policies in plain MuJoCo (CPU only) and count falls.

Every policy gets the same 20 random walking commands per condition, 20 s each. Unlike in
eval_robustness.py the robot is not pushed. Results go to ./results/mujoco.md.

Example:
    python eval_mujoco.py
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import CHECKPOINTS_DIR, RESULTS_DIR, latest_model
from export_onnx import export
from play_mujoco import H1, JOINTS, simulate

GROUPS = {"Baseline": "run_4096_envs", "DR": "run_4096_envs_dr", "DR + delay": "run_4096_envs_dr_delay"}
CONDITIONS = {
    "Nominal": {},
    "Slippery (μ 0.3)": {"friction": 0.3},
    "Delay 20 ms": {"delay_ms": 20},
    "Delay 40 ms": {"delay_ms": 40},
    "Delay 60 ms": {"delay_ms": 60},
}
EPISODES = 20


def fall_rate(job: tuple[str, str]) -> float:
    """Percentage of episodes in which the policy falls."""
    policy, condition = job
    robot = H1(Path(policy), **CONDITIONS[condition])
    rng = np.random.default_rng(7)
    falls = 0
    for _ in range(EPISODES):
        robot.reset(rng.uniform(-0.05, 0.05, len(JOINTS)))
        command = np.array([rng.uniform(0, 1), 0.0, rng.uniform(-1, 1)])
        falls += simulate(robot, command, 20)["fell_at"] is not None
    return 100 * falls / EPISODES


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=8, help="simulations running at the same time")
    args = p.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        keys, jobs = [], []
        for group, base in GROUPS.items():
            for run in (base, f"{base}_s1", f"{base}_s2"):
                policy = Path(tmp) / f"{run}.onnx"
                export(latest_model(CHECKPOINTS_DIR / run), policy)
                for condition in CONDITIONS:
                    keys.append((condition, group))
                    jobs.append((str(policy), condition))
        with ProcessPoolExecutor(args.jobs) as pool:
            rates = list(pool.map(fall_rate, jobs))

    lines = [
        f"Falls in plain MuJoCo, % of {EPISODES} episodes of 20 s per policy, mean over 3 training seeds "
        "(each seed in brackets).", "",
        "| Condition | " + " | ".join(GROUPS) + " |", "|---|" + "---:|" * len(GROUPS),
    ]
    for condition in CONDITIONS:
        cells = []
        for group in GROUPS:
            seeds = [r for k, r in zip(keys, rates) if k == (condition, group)]
            cells.append(f"{statistics.fmean(seeds):.0f} ({', '.join(f'{r:.0f}' for r in seeds)})")
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "mujoco.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
