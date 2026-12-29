"""Test the stairs policies on a flight of 10 steps in plain MuJoCo (CPU only).

Compares four groups: trained on uneven ground without stairs, trained on stairs without a height map, trained
on stairs with a height map, and the last group after more training with wrong maps (not in the plot). The hardest cases of eval_terrain.py are repeated to see whether the
stairs policies still handle uneven ground. Results go to ./results/stairs.{json,md,png}.

Examples:
    python eval_stairs.py --jobs 14
    python eval_stairs.py --plot_only      # rebuild the table and the plot from results/stairs.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import eval_terrain
from common import CHECKPOINTS_DIR, RESULTS_DIR, latest_model
from export_onnx import export
from mujoco_terrain import FLAT_RADIUS, STEP_DEPTH, STEPS
from play_mujoco import CONTROL_DT, H1, JOINTS, MapError

GROUPS = {
    "Uneven ground, blind": "run_4096_envs_rough_blind",
    "Stairs, blind": "run_4096_envs_stairs_blind",
    "Stairs, height map": "run_4096_envs_stairs",
    "Stairs, wrong maps": "run_4096_envs_stairs_wrong_map",
}
COLORS = {"Uneven ground, blind": ("#8a8983", "^"), "Stairs, blind": ("#f47230", "s"),
          "Stairs, height map": ("#257de0", "o")}
KINDS = {"stairs_up": "Up", "stairs_down": "Down"}
HEIGHTS = (0.10, 0.15, 0.18)  # m
LOADS = (0, 20)  # kg
CASES = [(kind, height, kg) for kind in KINDS for kg in LOADS for height in HEIGHTS]
GROUND = {("bumps", 0.14): "Bumps, 14 cm", ("blocks", 0.16): "Blocks, 16 cm", ("uphill", 0.4): "Uphill 40 %",
          ("downhill", 0.4): "Downhill 40 %"}
EPISODES = 40
SECONDS = 20
FINISH = FLAT_RADIUS + STEPS * STEP_DEPTH + 0.5  # half a metre onto the landing


def evaluate(job: tuple[str, str, float, int], map_error: MapError | None = None) -> dict:
    """Share of episodes in which the robot finishes the flight, falls, or does neither in time."""
    policy, kind, height, kg = job
    robot = H1(Path(policy), backpack_kg=kg, terrain=(kind, height), map_error=map_error)
    rng = np.random.default_rng(31)
    count = {"finished": 0, "fell": 0, "too_slow": 0}
    for _ in range(EPISODES):
        robot.reset(rng.uniform(-0.05, 0.05, len(JOINTS)))
        command = np.array([rng.uniform(0.4, 1.0), 0.0, 0.0])
        outcome = "too_slow"
        for _ in range(round(SECONDS / CONTROL_DT)):
            robot.step(command)
            if robot.fallen():
                outcome = "fell"
                break
            if np.abs(robot.data.body("pelvis").xpos[:2]).max() > FINISH:
                outcome = "finished"
                break
        count[outcome] += 1
    return {k: 100 * v / EPISODES for k, v in count.items()}


def simulate_all(jobs: int) -> dict:
    """{"stairs" or "ground": {case: {group: {run: result}}}}"""
    data: dict = {"stairs": {}, "ground": {}}
    ground = [(kind, size, kg) for kind, size in GROUND for kg in LOADS]
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(jobs) as pool:
        waiting = []
        for group, base in GROUPS.items():
            for run in (base, f"{base}_s1", f"{base}_s2"):
                policy = Path(tmp) / f"{run}.onnx"
                export(latest_model(CHECKPOINTS_DIR / run), policy)
                for part, cases, test in (("stairs", CASES, evaluate), ("ground", ground, eval_terrain.evaluate)):
                    for kind, size, kg in cases:
                        waiting.append((part, f"{kind} {size:g} {kg}", group, run,
                                        pool.submit(test, (str(policy), kind, size, kg))))
        for part, case, group, run, job in waiting:
            data[part].setdefault(case, {}).setdefault(group, {})[run] = job.result()
    return data


def cells(groups: dict, key: str) -> str:
    seeds = [[r[key] for r in groups[g].values()] for g in GROUPS]
    return " | ".join(f"{statistics.fmean(s):.0f} ({', '.join(f'{v:.0f}' for v in s)})" for s in seeds)


def write_table(data: dict) -> None:
    lines = [
        f"Plain MuJoCo, one flight of {STEPS} steps, each {100 * STEP_DEPTH:.0f} cm deep. {EPISODES} episodes of at most "
        f"{SECONDS} s per policy, commanded speed 0.4 to 1 m/s, mean over 3 training seeds (each seed in brackets). An "
        "episode that neither finishes nor falls was too slow or got stuck."]
    for key, title in (("finished", "Finished the flight (%)"), ("fell", "Fell (%)")):
        lines += ["", f"## {title}", "", "| Steps | Load | " + " | ".join(GROUPS) + " |", "|---|---:|" + "---:|" * len(GROUPS)]
        for kind, height, kg in CASES:
            values = cells(data["stairs"][f"{kind} {height:g} {kg}"], key)
            lines.append(f"| {KINDS[kind]}, {100 * height:.0f} cm | {kg} kg | {values} |")
    lines += ["", "## Falls on uneven ground (%)", "",
              f"The hardest cases of [terrain.md](terrain.md), {eval_terrain.EPISODES} episodes per policy.", "",
              "| Ground | Load | " + " | ".join(GROUPS) + " |", "|---|---:|" + "---:|" * len(GROUPS)]
    for (kind, size), title in GROUND.items():
        for kg in LOADS:
            lines.append(f"| {title} | {kg} kg | {cells(data['ground'][f'{kind} {size:g} {kg}'], 'falls')} |")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "stairs.md").write_text(text, encoding="utf-8")
    print(text)


def plot(data: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True)
    x = [100 * h for h in HEIGHTS]
    for ax, (kind, kg) in zip(axes, [(kind, kg) for kind in KINDS for kg in LOADS]):
        for group, (color, marker) in COLORS.items():
            seeds = [[r["finished"] for r in data["stairs"][f"{kind} {h:g} {kg}"][group].values()] for h in HEIGHTS]
            ax.fill_between(x, [min(s) for s in seeds], [max(s) for s in seeds], color=color, alpha=0.14, lw=0)
            ax.plot(x, [statistics.fmean(s) for s in seeds], color=color, lw=2, marker=marker, ms=7,
                    markeredgecolor="white", markeredgewidth=1, label=group, zorder=3, clip_on=False)
        ax.set_title(f"{KINDS[kind]}, {'no load' if kg == 0 else f'{kg} kg backpack'}", loc="left", fontsize=11)
        ax.set_xticks(x)
        ax.set_ylim(0, 103)
        ax.set_xlabel("Step height, cm")
        ax.grid(axis="y", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#52514e")
    axes[0].set_ylabel("Episodes that finish the flight, %")
    fig.suptitle("Climbing 10 steps in MuJoCo", x=0.008, ha="left", fontsize=13, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=3, frameon=False)
    fig.text(0.008, 0.015, "Lines: mean of 3 training seeds, bands: lowest to highest seed. The legend tells how the "
             "policy was trained.", fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(RESULTS_DIR / "stairs.png", dpi=130)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=8, help="simulations running at the same time")
    p.add_argument("--plot_only", action="store_true", help="reuse results/stairs.json")
    args = p.parse_args()
    path = RESULTS_DIR / "stairs.json"
    if args.plot_only:
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = simulate_all(args.jobs)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    write_table(data)
    plot(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
