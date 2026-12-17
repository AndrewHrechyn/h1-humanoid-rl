"""Plot training curves of the runs in ./checkpoints and the scaling experiment.

Reads the TensorBoard event files that Isaac Lab / rsl_rl writes and saves PNGs
plus a summary table into ./results:

    comparison.png          reward, episode length, tracking, falls vs PPO iteration
    sample_efficiency.png   reward vs collected environment steps and vs wall-clock time
    scaling.png             final reward, fall rate and time-to-walk vs number of robots
    reward_terms_<run>.png  every reward term of one run
    summary.md              table with the numbers

Examples:
    python plot_results.py                               # all runs
    python plot_results.py --runs run_64_envs run_4096_envs
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

from common import CHECKPOINTS_DIR, RESULTS_DIR  # noqa: E402

# Ordinal blue ramp (light = few robots, dark = many). Light end kept >= 2:1 contrast on white.
RAMP = ["#84b9f3", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
TEXT = "#333333"
GRID = "#e5e5e5"

WALK_EPISODE_LEN = 900  # "walks": mean episode length above 900 of 1000 steps (falls are rare)

MAIN_PLOTS = [
    ("Train/mean_reward", "Mean episode reward", "reward"),
    ("Train/mean_episode_length", "Mean episode length", "steps (1000 = 20 s without falling)"),
    ("Episode_Reward/track_lin_vel_xy_exp", "Linear velocity tracking reward", "reward"),
    ("Episode_Termination/base_contact", "Fall rate (episodes ended by torso contact)", "fraction of episodes"),
]
REWARD_PREFIX = "Episode_Reward/"


# ---------------------------------------------------------------- loading


class Run:
    def __init__(self, name: str, run_dir: Path):
        self.name = name
        self.dir = run_dir
        self.num_envs = self._read_int(run_dir / "params" / "env.yaml", r"^\s+num_envs:\s*(\d+)")
        if self.num_envs is None:
            m = re.search(r"(\d+)_envs", name)
            self.num_envs = int(m.group(1)) if m else 0
        self.steps_per_env = self._read_int(run_dir / "params" / "agent.yaml", r"^num_steps_per_env:\s*(\d+)") or 24
        acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
        acc.Reload()
        self.data: dict[str, tuple[list[float], list[float]]] = {}
        for tag in acc.Tags().get("scalars", []):
            events = acc.Scalars(tag)
            self.data[tag] = ([e.step for e in events], [e.value for e in events])

    @staticmethod
    def _read_int(path: Path, pattern: str) -> int | None:
        if not path.is_file():
            return None
        m = re.search(pattern, path.read_text(encoding="utf-8", errors="ignore"), re.MULTILINE)
        return int(m.group(1)) if m else None

    @property
    def label(self) -> str:
        return f"{self.num_envs:,} robots"

    def series(self, tag: str):
        return self.data.get(tag, ([], []))

    def env_steps(self, iterations: list[float]) -> list[float]:
        """Total environment transitions collected after each iteration."""
        per_iter = self.num_envs * self.steps_per_env
        return [(i + 1) * per_iter for i in iterations]

    def final(self, tag: str, last_n: int = 10) -> float | None:
        vals = self.series(tag)[1][-last_n:]
        return sum(vals) / len(vals) if vals else None

    def first_walking_iteration(self) -> int | None:
        steps, vals = self.series("Train/mean_episode_length")
        for s, v in zip(steps, smooth(vals, 0.6)):
            if v >= WALK_EPISODE_LEN:
                return int(s)
        return None

    def wall_minutes(self) -> float | None:
        steps, _ = self.series("Train/mean_reward/time")
        return steps[-1] / 60 if steps else None


def smooth(values: list[float], weight: float = 0.9) -> list[float]:
    """TensorBoard-style exponential moving average (debiased, so it starts at the first value)."""
    out, avg = [], 0.0
    for i, v in enumerate(values, 1):
        avg = weight * avg + (1 - weight) * v
        out.append(avg / (1 - weight**i))
    return out


# ---------------------------------------------------------------- styling


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=9)


def colors_for(runs: list[Run]) -> dict[str, str]:
    """Spread the ramp over the runs in order of robot count; colour follows the run."""
    n = len(runs)
    idx = [round(i * (len(RAMP) - 1) / max(n - 1, 1)) for i in range(n)]
    return {r.name: RAMP[j] for r, j in zip(runs, idx)}


def steps_fmt(x, _pos=None) -> str:
    return f"{x / 1e6:.3g}M" if x >= 1e6 else f"{x / 1e3:.3g}k"


# ---------------------------------------------------------------- figures


def plot_comparison(runs: list[Run], colors: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (tag, title, ylabel) in zip(axes.flat, MAIN_PLOTS):
        for r in runs:
            steps, vals = r.series(tag)
            if steps:
                ax.plot(steps, vals, color=colors[r.name], alpha=0.18, linewidth=1)
                ax.plot(steps, smooth(vals), color=colors[r.name], linewidth=2, label=r.label)
        style(ax, title, "PPO iteration", ylabel)
    axes.flat[0].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.suptitle("Unitree H1, flat terrain: same 500 PPO iterations, different numbers of parallel robots",
                 fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sample_efficiency(runs: list[Run], colors: dict, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for r in runs:
        steps, vals = r.series("Train/mean_reward")
        if steps:
            ax1.plot(r.env_steps(steps), smooth(vals), color=colors[r.name], linewidth=2, label=r.label)
        t, tv = r.series("Train/mean_reward/time")
        if t:
            ax2.plot([s / 60 for s in t], smooth(tv), color=colors[r.name], linewidth=2, label=r.label)
    ax1.set_xscale("log")
    ax1.xaxis.set_major_formatter(FuncFormatter(steps_fmt))
    style(ax1, "Reward vs experience collected", "environment steps (log scale)", "mean episode reward")
    style(ax2, "Reward vs wall-clock time (one laptop GPU)", "minutes", "mean episode reward")
    ax1.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_scaling(runs: list[Run], colors: dict, path: Path) -> None:
    xs = [r.num_envs for r in runs]
    reward = [r.final("Train/mean_reward") for r in runs]
    falls = [100 * (r.final("Episode_Termination/base_contact") or 0) for r in runs]
    walk = [r.first_walking_iteration() for r in runs]
    cols = [colors[r.name] for r in runs]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [
        (axes[0], reward, "Final mean reward", "reward (last 10 iterations)", "{:.1f}"),
        (axes[1], falls, "Final fall rate", "% of episodes ending in a fall", "{:.0f}%"),
    ]
    for ax, ys, title, ylabel, fmt in panels:
        ax.plot(xs, ys, color="#bbbbbb", linewidth=2, zorder=1)
        ax.scatter(xs, ys, s=70, c=cols, edgecolors="white", linewidths=2, zorder=2)
        for x, y in zip(xs, ys):
            ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=9, color=TEXT)
        style(ax, title, "parallel robots (log scale)", ylabel)

    ax = axes[2]
    for i, (x, w) in enumerate(zip(xs, walk)):
        if w is None:
            ax.bar(i, 500, color="none", edgecolor="#bbbbbb", hatch="//", linewidth=1)
            ax.text(i, 510, "never\n(in 500)", ha="center", va="bottom", fontsize=9, color=TEXT)
        else:
            ax.bar(i, w, color=cols[i], width=0.7)
            ax.text(i, w + 10, f"{w}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(xs)), [f"{x:,}" for x in xs])
    ax.set_ylim(0, 620)
    style(ax, f"Iterations until it stops falling", "parallel robots",
          f"first iteration with episode length ≥ {WALK_EPISODE_LEN}")

    for ax in axes[:2]:
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(v):,}"))
    axes[1].set_ylim(-8, 112)
    fig.suptitle("Scaling the number of parallel robots (500 PPO iterations each)", fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_reward_terms(r: Run, path: Path) -> None:
    tags = sorted(t for t in r.data if t.startswith(REWARD_PREFIX))
    if not tags:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    for tag in tags:
        steps, vals = r.series(tag)
        ax.plot(steps, smooth(vals), label=tag[len(REWARD_PREFIX):], linewidth=1.5)
    ax.axhline(0, color="#999999", linewidth=0.8)
    style(ax, f"{r.label}: reward terms per episode", "PPO iteration", "reward")
    ax.legend(fontsize=8, ncol=2, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- summary


def write_summary(runs: list[Run], path: Path) -> str:
    header = "| Robots | Env steps | Mean reward | Episode length | Fall rate | Stops falling at | Steps/s | Train time |"
    lines = [header, "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        it = r.series("Train/mean_reward")[0]
        total = r.env_steps(it)[-1] if it else 0
        rew = r.final("Train/mean_reward")
        ep = r.final("Train/mean_episode_length")
        fall = r.final("Episode_Termination/base_contact")
        fps = r.final("Perf/total_fps")
        walk = r.first_walking_iteration()
        mins = r.wall_minutes()
        lines.append(
            f"| {r.num_envs:,} | {steps_fmt(total)} | {rew:.1f} | {ep:.0f} | {100 * fall:.0f}% | "
            f"{'never' if walk is None else f'iter {walk}'} | {fps:,.0f} | "
            f"{'n/a' if mins is None else f'{mins:.1f} min'} |"
        )
    text = (
        "Averages over the last 10 of 500 PPO iterations. \"Stops falling at\" = first iteration where the "
        f"smoothed mean episode length reaches {WALK_EPISODE_LEN} of 1000 steps.\n\n" + "\n".join(lines) + "\n"
    )
    path.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", help="run folders under ./checkpoints (default: all)")
    args = p.parse_args()

    names = args.runs or [d.name for d in CHECKPOINTS_DIR.iterdir() if d.is_dir()]
    runs = []
    for name in names:
        run_dir = CHECKPOINTS_DIR / name
        if not any(run_dir.glob("events.out.tfevents.*")):
            print(f"[SKIP] {name}: no TensorBoard events")
            continue
        runs.append(Run(name, run_dir))
        print(f"[LOAD] {name}: {runs[-1].num_envs} robots, {len(runs[-1].data)} metrics")
    if not runs:
        sys.exit("[ERROR] No runs with TensorBoard data found.")
    runs.sort(key=lambda r: r.num_envs)
    colors = colors_for(runs)

    RESULTS_DIR.mkdir(exist_ok=True)
    plot_comparison(runs, colors, RESULTS_DIR / "comparison.png")
    plot_sample_efficiency(runs, colors, RESULTS_DIR / "sample_efficiency.png")
    if len(runs) >= 2:
        plot_scaling(runs, colors, RESULTS_DIR / "scaling.png")
    for r in runs:
        plot_reward_terms(r, RESULTS_DIR / f"reward_terms_{r.name}.png")
    print(write_summary(runs, RESULTS_DIR / "summary.md"))
    print(f"[DONE] Plots saved to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
