"""Test the policies with backpacks of different weight in plain MuJoCo (CPU only) and count falls.

Three situations of 20 s each: walking, standing, and walking for 5 s before a stop command. Every policy
gets the same random commands. Results go to ./results/backpack.{json,md,png}.

Examples:
    python eval_backpack.py --jobs 16
    python eval_backpack.py --plot_only      # rebuild the table and the plot from results/backpack.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import CHECKPOINTS_DIR, RESULTS_DIR, latest_model
from export_onnx import export
from play_mujoco import CONTROL_DT, H1, JOINTS

GROUPS = {
    "Baseline, 500 it.": "run_4096_envs",
    "DR, 500 it.": "run_4096_envs_dr",
    "DR + delay, 500 it.": "run_4096_envs_dr_delay",
    "DR, 2000 it.": "run_4096_envs_dr_2k",
    "DR + delay, 2000 it.": "run_4096_envs_dr_delay_2k",
    "Backpack, 2000 it.": "run_4096_envs_backpack_2k",
}
# the plot compares groups trained for the same number of iterations
PLOTTED = {"DR, 2000 it.": ("#00b894", "s"), "DR + delay, 2000 it.": ("#f47230", "^"),
           "Backpack, 2000 it.": ("#257de0", "o")}
MODES = {"walk": "Walking", "stand": "Standing", "stop": "Walking, then stopping"}
WEIGHTS = (0, 5, 10, 15, 20, 25, 30)
MAX_TRAINED_KG = 25
OFF_CENTRE = (-0.08, 0.08, 0.10)  # shift of the load for the badly packed backpack, m
LOADS = {**{f"{kg} kg": (kg, (0.0, 0.0, 0.0)) for kg in WEIGHTS}, "20 kg off-centre": (20, OFF_CENTRE)}
EPISODES = 20
SECONDS = 20
STOP_AFTER = 5


def evaluate(job: tuple[str, str, str]) -> dict:
    """Falls and mean speed error (first 3 s and standing excluded) of one policy, load and situation."""
    policy, load, mode = job
    kg, com = LOADS[load]
    robot = H1(Path(policy), backpack_kg=kg, backpack_com=com)
    rng = np.random.default_rng(21)
    falls, errors = 0, []
    for _ in range(EPISODES):
        robot.reset(rng.uniform(-0.05, 0.05, len(JOINTS)))
        command = np.array([rng.uniform(0.3, 1), 0.0, rng.uniform(-1, 1)])
        for i in range(round(SECONDS / CONTROL_DT)):
            t = i * CONTROL_DT
            walking = mode == "walk" or (mode == "stop" and t < STOP_AFTER)
            robot.step(command if walking else np.zeros(3))
            if robot.fallen():
                falls += 1
                break
            if walking and t > 3:
                errors.append(float(np.linalg.norm(robot.body_velocity()[0][:2] - command[:2])))
    return {"falls": 100 * falls / EPISODES, "speed_error": statistics.fmean(errors) if errors else None}


def simulate_all(jobs: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        keys, work = [], []
        for group, base in GROUPS.items():
            for run in (base, f"{base}_s1", f"{base}_s2"):
                policy = Path(tmp) / f"{run}.onnx"
                export(latest_model(CHECKPOINTS_DIR / run), policy)
                for mode in MODES:
                    for load in LOADS:
                        keys.append((mode, load, group, run))
                        work.append((str(policy), load, mode))
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(evaluate, work))
    data: dict = {}
    for (mode, load, group, run), result in zip(keys, results):
        data.setdefault(mode, {}).setdefault(load, {}).setdefault(group, {})[run] = result
    return data


def write_table(data: dict) -> None:
    lines = [f"Plain MuJoCo, {EPISODES} episodes of {SECONDS} s per policy, load and situation; mean over 3 training "
             f"seeds (each seed in brackets). The Backpack group trained with 0–{MAX_TRAINED_KG} kg, the others without "
             "a backpack. Off-centre: the load is shifted 8 cm back, 8 cm to the left and 10 cm up.", ""]
    for mode, title in MODES.items():
        lines += [f"## {title}: falls (%)", "", "| Load | " + " | ".join(GROUPS) + " |",
                  "|---|" + "---:|" * len(GROUPS)]
        for load in LOADS:
            cells = []
            for group in GROUPS:
                seeds = [r["falls"] for r in data[mode][load][group].values()]
                cells.append(f"{statistics.fmean(seeds):.0f} ({', '.join(f'{s:.0f}' for s in seeds)})")
            lines.append(f"| {load} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Walking: speed error before any fall (m/s)", "", "| Load | " + " | ".join(GROUPS) + " |",
              "|---|" + "---:|" * len(GROUPS)]
    for load in LOADS:
        cells = []
        for group in GROUPS:
            seeds = [r["speed_error"] for r in data["walk"][load][group].values() if r["speed_error"] is not None]
            cells.append(f"{statistics.fmean(seeds):.2f}" if seeds else "–")
        lines.append(f"| {load} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "backpack.md").write_text(text, encoding="utf-8")
    print(text)


def plot(data: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(MODES), figsize=(13, 4.6), sharey=True)
    for ax, (mode, title) in zip(axes, MODES.items()):
        ax.axvspan(0, MAX_TRAINED_KG, color="#f3f3f1", zorder=0)
        for group, (color, marker) in PLOTTED.items():
            seeds = [[r["falls"] for r in data[mode][f"{kg} kg"][group].values()] for kg in WEIGHTS]
            ax.fill_between(WEIGHTS, [min(s) for s in seeds], [max(s) for s in seeds], color=color, alpha=0.13, lw=0)
            ax.plot(WEIGHTS, [statistics.fmean(s) for s in seeds], color=color, lw=2, marker=marker, ms=7,
                    markeredgecolor="white", markeredgewidth=1, label=group, zorder=3, clip_on=False)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Backpack weight, kg")
        ax.set_xticks(WEIGHTS)
        ax.set_ylim(0, 103)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#52514e")
    axes[0].set_ylabel("Episodes with a fall, %")
    fig.suptitle("Falls with a backpack in MuJoCo", x=0.008, ha="left", fontsize=13, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=len(PLOTTED), frameon=False)
    fig.text(0.008, 0.012, f"Lines: mean of 3 training seeds, bands: lowest to highest seed. Grey area: 0–{MAX_TRAINED_KG} kg, "
             "the weights the Backpack group trained with.", fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(RESULTS_DIR / "backpack.png", dpi=130)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=8, help="simulations running at the same time")
    p.add_argument("--plot_only", action="store_true", help="reuse results/backpack.json")
    args = p.parse_args()
    path = RESULTS_DIR / "backpack.json"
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
