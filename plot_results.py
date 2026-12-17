"""Plot training curves of the runs in ./checkpoints and compare them.

Reads the TensorBoard event files that Isaac Lab / rsl_rl writes and saves PNGs
plus a short summary table into ./results.

Examples:
    python plot_results.py                               # all runs
    python plot_results.py --runs run_64_envs run_4096_envs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

from common import CHECKPOINTS_DIR, RESULTS_DIR  # noqa: E402

# (tag, title, y label)
MAIN_PLOTS = [
    ("Train/mean_reward", "Mean episode reward", "reward"),
    ("Train/mean_episode_length", "Mean episode length", "steps (1000 = 20 s, no fall)"),
    ("Episode_Reward/track_lin_vel_xy_exp", "Linear velocity tracking reward", "reward"),
    ("Episode_Termination/base_contact", "Falls (episodes ended by torso contact)", "fraction"),
]
REWARD_PREFIX = "Episode_Reward/"


def load_run(run_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    data = {}
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        data[tag] = ([e.step for e in events], [e.value for e in events])
    return data


def smooth(values: list[float], weight: float = 0.9) -> list[float]:
    """TensorBoard-style exponential moving average."""
    out, last = [], values[0] if values else 0.0
    for v in values:
        last = weight * last + (1 - weight) * v
        out.append(last)
    return out


def plot_comparison(runs: dict[str, dict], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (tag, title, ylabel) in zip(axes.flat, MAIN_PLOTS):
        for name, data in runs.items():
            if tag in data:
                steps, values = data[tag]
                line, = ax.plot(steps, smooth(values), label=name, linewidth=2)
                ax.plot(steps, values, color=line.get_color(), alpha=0.2, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Unitree H1, flat terrain: PPO training comparison", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_reward_terms(name: str, data: dict, path: Path) -> None:
    tags = sorted(t for t in data if t.startswith(REWARD_PREFIX))
    if not tags:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    for tag in tags:
        steps, values = data[tag]
        ax.plot(steps, smooth(values), label=tag[len(REWARD_PREFIX):], linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"{name}: reward terms per episode")
    ax.set_xlabel("iteration")
    ax.set_ylabel("reward")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def final(data: dict, tag: str, last_n: int = 10) -> float | None:
    if tag not in data or not data[tag][1]:
        return None
    vals = data[tag][1][-last_n:]
    return sum(vals) / len(vals)


def write_summary(runs: dict[str, dict], path: Path) -> str:
    cols = [
        ("Train/mean_reward", "Mean reward"),
        ("Train/mean_episode_length", "Episode length"),
        ("Episode_Termination/base_contact", "Fall rate"),
        ("Perf/total_fps", "Steps/s"),
    ]
    lines = ["| Run | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for name, data in runs.items():
        cells = []
        for tag, _ in cols:
            v = final(data, tag)
            cells.append("n/a" if v is None else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    text = "Averages over the last 10 iterations.\n\n" + "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", help="run folders under ./checkpoints (default: all)")
    args = p.parse_args()

    names = args.runs or sorted(d.name for d in CHECKPOINTS_DIR.iterdir() if d.is_dir())
    runs = {}
    for name in names:
        run_dir = CHECKPOINTS_DIR / name
        if not any(run_dir.glob("events.out.tfevents.*")):
            print(f"[SKIP] {name}: no TensorBoard events")
            continue
        runs[name] = load_run(run_dir)
        print(f"[LOAD] {name}: {len(runs[name])} metrics")
    if not runs:
        sys.exit("[ERROR] No runs with TensorBoard data found.")

    RESULTS_DIR.mkdir(exist_ok=True)
    plot_comparison(runs, RESULTS_DIR / "comparison.png")
    for name, data in runs.items():
        plot_reward_terms(name, data, RESULTS_DIR / f"reward_terms_{name}.png")
    print(write_summary(runs, RESULTS_DIR / "summary.md"))
    print(f"[DONE] Plots saved to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
