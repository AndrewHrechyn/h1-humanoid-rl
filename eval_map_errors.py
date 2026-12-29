"""Test the stairs policies with a wrong height map in plain MuJoCo (CPU only).

In eval_stairs.py the map is perfect. Here one thing at a time goes wrong: noise, delay, a horizontal shift, a
wrong height, or lost points. The blind stairs policies are the reference: below them the map does harm.
Results go to ./results/map_errors.{json,md,png}.

Examples:
    python eval_map_errors.py --jobs 16
    python eval_map_errors.py --plot_only      # rebuild the table and the plot from results/map_errors.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import CHECKPOINTS_DIR, RESULTS_DIR, latest_model
from eval_stairs import EPISODES, evaluate
from export_onnx import export
from play_mujoco import MapError

GROUPS = {"Trained with good maps": "run_4096_envs_stairs", "Trained with wrong maps": "run_4096_envs_stairs_wrong_map"}
COLORS = {"Trained with good maps": ("#f47230", "s"), "Trained with wrong maps": ("#257de0", "o")}
BLIND = "run_4096_envs_stairs_blind"
STAIRS = {("stairs_up", 0.18, 0): "Up 18 cm, no load", ("stairs_up", 0.15, 20): "Up 15 cm, 20 kg",
          ("stairs_down", 0.18, 0): "Down 18 cm, no load", ("stairs_down", 0.15, 20): "Down 15 cm, 20 kg"}
# error: (title, unit, factor from the value to the unit, values)
ERRORS = {
    "noise": ("Noise in every point", "± cm", 100, (0.03, 0.06, 0.10, 0.15)),
    "delay": ("Delay", "ms", 1000, (0.1, 0.2, 0.4)),
    "shift": ("Horizontal shift", "cm", 100, (0.05, 0.10, 0.20)),
    "offset": ("Wrong height", "± cm", 100, (0.05, 0.10, 0.20)),
    "missing": ("Lost points", "%", 100, (0.1, 0.3, 0.6, 1.0)),
}
CASES = [("perfect", 0.0), *((kind, v) for kind, e in ERRORS.items() for v in e[3])]


def simulate_all(jobs: int) -> dict:
    """{group: {map: {stairs: {run: result}}}}; the blind policies have only the map "none"."""
    data: dict = {}
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(jobs) as pool:
        waiting = []
        for group, base in {**GROUPS, "Blind": BLIND}.items():
            for run in (base, f"{base}_s1", f"{base}_s2"):
                policy = Path(tmp) / f"{run}.onnx"
                export(latest_model(CHECKPOINTS_DIR / run), policy)
                for kind, value in [("none", 0.0)] if base == BLIND else CASES:
                    error = MapError(**{kind: value}) if kind in ERRORS else None
                    for stairs in STAIRS:
                        job = pool.submit(evaluate, (str(policy), *stairs), error)
                        waiting.append((group, f"{kind} {value:g}", STAIRS[stairs], run, job))
        for group, case, stairs, run, job in waiting:
            data.setdefault(group, {}).setdefault(case, {}).setdefault(stairs, {})[run] = job.result()
    return data


def write_table(data: dict) -> None:
    lines = [f"Plain MuJoCo, the stairs test of [stairs.md](stairs.md) with a wrong height map. {EPISODES} episodes per "
             "policy, mean over 3 training seeds (each seed in brackets).", "",
             "Good maps: ± 3 cm of noise and no other error in training. Wrong maps: the same policies after 1000 more "
             "iterations in which the map was up to 15 cm too high or low, up to 0.3 s late and up to 60 % of its points "
             "were lost; 20 % of the robots had a good map and 10 % none."]
    names = [("perfect 0", "**Perfect map**")]
    for kind, (title, unit, factor, values) in ERRORS.items():
        sign, plain = ("± ", unit[2:]) if unit.startswith("± ") else ("", unit)
        names += [(f"{kind} {v:g}", f"{title} {sign}{factor * v:.0f} {plain}") for v in values]
    def cell(group: str, case: str, stairs: str, key: str) -> str:
        seeds = [r[key] for r in data[group][case][stairs].values()]
        return f"{statistics.fmean(seeds):.0f} ({', '.join(f'{s:.0f}' for s in seeds)})"

    for key, title in (("finished", "finished the flight (%)"), ("fell", "fell (%)")):
        for group in GROUPS:
            lines += ["", f"## {group}: {title}", "", "| Height map | " + " | ".join(STAIRS.values()) + " |",
                      "|---|" + "---:|" * len(STAIRS)]
            for case, name in names:
                lines.append(f"| {name} | " + " | ".join(cell(group, case, s, key) for s in STAIRS.values()) + " |")
            lines.append("| **Blind policy** | " + " | ".join(cell("Blind", "none 0", s, key) for s in STAIRS.values()) + " |")
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "map_errors.md").write_text(text, encoding="utf-8")
    print(text)


def plot(data: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(STAIRS), len(ERRORS), figsize=(13, 9), sharey=True, sharex="col")
    for i, (row, stairs) in enumerate(zip(axes, STAIRS.values())):
        for ax, (kind, (title, unit, factor, values)) in zip(row, ERRORS.items()):
            x = [0, *(factor * v for v in values)]
            blind = statistics.fmean(r["finished"] for r in data["Blind"]["none 0"][stairs].values())
            ax.axhline(blind, color="#8a8983", lw=1.5, ls="--", label="Blind policy")
            for group, (color, marker) in COLORS.items():
                seeds = [[r["finished"] for r in data[group][c][stairs].values()]
                         for c in ("perfect 0", *(f"{kind} {v:g}" for v in values))]
                ax.fill_between(x, [min(s) for s in seeds], [max(s) for s in seeds], color=color, alpha=0.14, lw=0)
                ax.plot(x, [statistics.fmean(s) for s in seeds], color=color, lw=2, marker=marker, ms=7,
                        markeredgecolor="white", markeredgewidth=1, label=group, zorder=3, clip_on=False)
            ax.set_xticks(x)
            ax.set_ylim(0, 103)
            ax.grid(axis="y", color="#e1e0d9", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors="#52514e")
            if i == 0:
                ax.set_title(title, loc="left", fontsize=11)
            if i == len(STAIRS) - 1:
                ax.set_xlabel(unit)
        row[0].set_ylabel(f"{stairs}\nfinished, %")
    fig.suptitle("Climbing stairs with a wrong height map", x=0.008, ha="left", fontsize=13, fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncols=3, frameon=False)
    fig.text(0.008, 0.01, "Lines: mean of 3 training seeds, bands: lowest to highest seed.", fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    fig.savefig(RESULTS_DIR / "map_errors.png", dpi=130)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=8, help="simulations running at the same time")
    p.add_argument("--plot_only", action="store_true", help="reuse results/map_errors.json")
    args = p.parse_args()
    path = RESULTS_DIR / "map_errors.json"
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
