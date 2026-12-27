"""Test policies on uneven ground in plain MuJoCo (CPU only) and count falls.

Compares the policies trained with backpacks on a flat floor with the same policies after 500 more
iterations on uneven ground. Results go to ./results/terrain.{json,md,png}.

Examples:
    python eval_terrain.py --jobs 14
    python eval_terrain.py --plot_only      # rebuild the table and the plot from results/terrain.json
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
from play_mujoco import H1, JOINTS, simulate

GROUPS = {"Flat floor only": "run_4096_envs_backpack_2k", "Uneven ground": "run_4096_envs_rough_blind"}
COLORS = {"Flat floor only": ("#f47230", "s"), "Uneven ground": ("#257de0", "o")}
# terrain: (title, unit, factor from the terrain size to the unit, sizes)
TERRAINS = {
    "bumps": ("Bumps", "cm", 100, (0.06, 0.10, 0.14)),
    "blocks": ("Blocks", "cm", 100, (0.08, 0.12, 0.16)),
    "uphill": ("Uphill", "%", 100, (0.2, 0.3, 0.4)),
    "downhill": ("Downhill", "%", 100, (0.2, 0.3, 0.4)),
}
LOADS = (0, 20)  # kg
CASES = [("flat", 0.0), *((k, size) for k, v in TERRAINS.items() for size in v[3])]
EPISODES = 20
SECONDS = 20


def evaluate(job: tuple[str, str, float, int]) -> dict:
    """Falls and mean speed error (episodes without a fall) of one policy."""
    policy, kind, size, kg = job
    robot = H1(Path(policy), backpack_kg=kg, terrain=None if kind == "flat" else (kind, size))
    rng = np.random.default_rng(31)
    falls, errors = 0, []
    for _ in range(EPISODES):
        robot.reset(rng.uniform(-0.05, 0.05, len(JOINTS)))
        result = simulate(robot, np.array([rng.uniform(0.3, 1), 0.0, rng.uniform(-0.5, 0.5)]), SECONDS)
        if result["fell_at"] is None:
            errors.append(result["speed_error"])
        else:
            falls += 1
    return {"falls": 100 * falls / EPISODES, "speed_error": statistics.fmean(errors) if errors else None}


def simulate_all(jobs: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        keys, work = [], []
        for group, base in GROUPS.items():
            for run in (base, f"{base}_s1", f"{base}_s2"):
                policy = Path(tmp) / f"{run}.onnx"
                export(latest_model(CHECKPOINTS_DIR / run), policy)
                for kind, size in CASES:
                    for kg in LOADS:
                        keys.append((f"{kind} {size:g}", str(kg), group, run))
                        work.append((str(policy), kind, size, kg))
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(evaluate, work))
    data: dict = {}
    for (case, kg, group, run), result in zip(keys, results):
        data.setdefault(case, {}).setdefault(kg, {}).setdefault(group, {})[run] = result
    return data


def write_table(data: dict) -> None:
    columns = [(kg, g) for kg in LOADS for g in GROUPS]
    header = ["| Ground | " + " | ".join(f"{g}, {kg} kg" for kg, g in columns) + " |",
              "|---|" + "---:|" * len(columns)]
    falls, errors = [], []
    for kind, size in CASES:
        name = "Flat" if kind == "flat" else "{0} {2:.0f} {1}".format(*TERRAINS[kind][:2], size * TERRAINS[kind][2])
        cells, error_cells = [], []
        for kg, g in columns:
            runs = data[f"{kind} {size:g}"][str(kg)][g].values()
            seeds = [r["falls"] for r in runs]
            cells.append(f"{statistics.fmean(seeds):.0f} ({', '.join(f'{s:.0f}' for s in seeds)})")
            err = [r["speed_error"] for r in runs if r["speed_error"] is not None]
            error_cells.append(f"{statistics.fmean(err):.2f}" if err else "–")
        falls.append(f"| {name} | " + " | ".join(cells) + " |")
        errors.append(f"| {name} | " + " | ".join(error_cells) + " |")
    text = "\n".join([
        f"Plain MuJoCo, {EPISODES} episodes of {SECONDS} s per policy, mean over 3 training seeds (each seed in "
        "brackets). Bumps: random heights every 10 cm; blocks: 45 cm squares of random height; both sizes are the "
        "difference between the lowest and the highest point. Slopes: height per distance.",
        "", "## Falls (%)", "", *header, *falls,
        "", "## Speed error in episodes without a fall (m/s)", "", *header, *errors]) + "\n"
    (RESULTS_DIR / "terrain.md").write_text(text, encoding="utf-8")
    print(text)


def plot(data: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(LOADS), len(TERRAINS), figsize=(13, 6.4), sharey=True, sharex="col")
    for row, kg in zip(axes, LOADS):
        for ax, (kind, (title, unit, factor, sizes)) in zip(row, TERRAINS.items()):
            x = [factor * s for s in sizes]
            for group, (color, marker) in COLORS.items():
                seeds = [[r["falls"] for r in data[f"{kind} {s:g}"][str(kg)][group].values()] for s in sizes]
                ax.fill_between(x, [min(s) for s in seeds], [max(s) for s in seeds], color=color, alpha=0.14, lw=0)
                ax.plot(x, [statistics.fmean(s) for s in seeds], color=color, lw=2, marker=marker, ms=7,
                        markeredgecolor="white", markeredgewidth=1, label=group, zorder=3, clip_on=False)
            ax.set_title(f"{title}, {'no load' if kg == 0 else f'{kg} kg backpack'}", loc="left", fontsize=11)
            ax.set_xticks(x)
            ax.set_ylim(0, 103)
            ax.grid(axis="y", color="#e1e0d9", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors="#52514e")
            if kg == LOADS[-1]:
                ax.set_xlabel(f"{'Steepness' if unit == '%' else 'Height difference'}, {unit}")
        row[0].set_ylabel("Episodes with a fall, %")
    fig.suptitle("Falls on uneven ground in MuJoCo", x=0.008, ha="left", fontsize=13, fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), title=None, loc="upper right", ncols=2, frameon=False)
    fig.text(0.008, 0.01, "Lines: mean of 3 training seeds, bands: lowest to highest seed. The legend tells where the "
             "policy was trained.", fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(RESULTS_DIR / "terrain.png", dpi=130)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=8, help="simulations running at the same time")
    p.add_argument("--plot_only", action="store_true", help="reuse results/terrain.json")
    args = p.parse_args()
    path = RESULTS_DIR / "terrain.json"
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
