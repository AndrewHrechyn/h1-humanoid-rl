"""Plot training curves of the runs in ./checkpoints and the scaling experiment.

Runs are grouped by the number of parallel robots. When a robot count was trained
with several seeds, curves show the mean across seeds with a min-max band, and the
scaling plot shows every seed as a dot plus the mean.

Outputs in ./results:
    comparison.png          reward, episode length, tracking, falls vs PPO iteration
    sample_efficiency.png   reward vs collected environment steps and vs wall-clock time
    scaling.png             final reward, fall rate and time-to-walk vs number of robots
    reward_terms_<run>.png  every reward term of the seed-42 runs
    summary.md              per-group table (mean ± std over seeds) and per-run table

Examples:
    python plot_results.py                               # all runs of the standard task
    python plot_results.py --runs run_64_envs run_4096_envs
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

from common import CHECKPOINTS_DIR, DEFAULT_TASK, RESULTS_DIR  # noqa: E402

# Ordinal blue ramp (light = few robots, dark = many). Light end kept >= 2:1 contrast on white.
RAMP = ["#84b9f3", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
TEXT = "#333333"
GRID = "#e5e5e5"
MUTED = "#bbbbbb"

WALK_EPISODE_LEN = 900  # "walks": mean episode length above 900 of 1000 steps (falls are rare)
ITERATIONS = 500

MAIN_PLOTS = [
    ("Train/mean_reward", "Mean episode reward", "reward"),
    ("Train/mean_episode_length", "Mean episode length", "steps (1000 = 20 s without falling)"),
    ("Episode_Reward/track_lin_vel_xy_exp", "Linear velocity tracking reward", "reward"),
    ("Episode_Termination/base_contact", "Fall rate (episodes ended by torso contact)", "fraction of episodes"),
]
REWARD_PREFIX = "Episode_Reward/"


# ---------------------------------------------------------------- loading


def read_int(path: Path, pattern: str) -> int | None:
    if not path.is_file():
        return None
    m = re.search(pattern, path.read_text(encoding="utf-8", errors="ignore"), re.MULTILINE)
    return int(m.group(1)) if m else None


def is_scaling_run(run_dir: Path) -> bool:
    """Runs of other tasks or training lengths must not be averaged into the scaling experiment."""
    if read_int(run_dir / "params" / "agent.yaml", r"^max_iterations:\s*(\d+)") not in (None, ITERATIONS):
        return False
    manifest = run_dir / "run.json"
    return not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")).get("task") == DEFAULT_TASK


def smooth(values, weight: float = 0.9) -> np.ndarray:
    """TensorBoard-style exponential moving average (debiased, so it starts at the first value)."""
    out, avg = [], 0.0
    for i, v in enumerate(values, 1):
        avg = weight * avg + (1 - weight) * v
        out.append(avg / (1 - weight**i))
    return np.asarray(out)


class Run:
    def __init__(self, name: str, run_dir: Path):
        self.name = name
        self.num_envs = read_int(run_dir / "params" / "env.yaml", r"^\s+num_envs:\s*(\d+)")
        if self.num_envs is None:
            m = re.search(r"(\d+)_envs", name)
            self.num_envs = int(m.group(1)) if m else 0
        self.seed = read_int(run_dir / "params" / "agent.yaml", r"^seed:\s*(-?\d+)")
        self.steps_per_env = read_int(run_dir / "params" / "agent.yaml", r"^num_steps_per_env:\s*(\d+)") or 24
        acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
        acc.Reload()
        self.data: dict[str, tuple[list[float], list[float]]] = {}
        for tag in acc.Tags().get("scalars", []):
            events = acc.Scalars(tag)
            self.data[tag] = ([e.step for e in events], [e.value for e in events])

    def series(self, tag: str):
        return self.data.get(tag, ([], []))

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


class Group:
    """All runs (seeds) with the same number of parallel robots."""

    def __init__(self, num_envs: int, runs: list[Run]):
        self.num_envs = num_envs
        self.runs = sorted(runs, key=lambda r: (r.seed is None, r.seed))
        self.steps_per_env = runs[0].steps_per_env

    @property
    def label(self) -> str:
        n = len(self.runs)
        return f"{self.num_envs:,} robots" + (f" ({n} seeds)" if n > 1 else "")

    def curve(self, tag: str, weight: float = 0.9):
        """Iterations plus mean / min / max of the smoothed curve across seeds."""
        curves = [r.series(tag) for r in self.runs if r.series(tag)[0]]
        if not curves:
            return None
        length = min(len(c[0]) for c in curves)
        steps = np.asarray(curves[0][0][:length])
        stack = np.vstack([smooth(c[1][:length], weight) for c in curves])
        return steps, stack.mean(axis=0), stack.min(axis=0), stack.max(axis=0)

    def env_steps(self, iterations) -> np.ndarray:
        return (np.asarray(iterations) + 1) * self.num_envs * self.steps_per_env

    def finals(self, tag: str) -> list[float]:
        return [v for v in (r.final(tag) for r in self.runs) if v is not None]


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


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


def colors_for(groups: list[Group]) -> dict[int, str]:
    """Spread the ramp over the groups in order of robot count; colour follows the robot count."""
    n = len(groups)
    idx = [round(i * (len(RAMP) - 1) / max(n - 1, 1)) for i in range(n)]
    return {g.num_envs: RAMP[j] for g, j in zip(groups, idx)}


def steps_fmt(x, _pos=None) -> str:
    return f"{x / 1e6:.3g}M" if x >= 1e6 else f"{x / 1e3:.3g}k"


def legend(ax, **kw) -> None:
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, **kw)


def seeds_note(groups: list[Group]) -> str:
    counts = sorted({len(g.runs) for g in groups})
    if counts == [1]:
        return ""
    return "  ·  line = mean over seeds, band = min-max"


# ---------------------------------------------------------------- figures


def plot_band(ax, x, c, color, label) -> None:
    _, mean, lo, hi = c
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, mean, color=color, linewidth=2, label=label)


def plot_comparison(groups: list[Group], colors: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (tag, title, ylabel) in zip(axes.flat, MAIN_PLOTS):
        for g in groups:
            c = g.curve(tag)
            if c:
                plot_band(ax, c[0], c, colors[g.num_envs], g.label)
        style(ax, title, "PPO iteration", ylabel)
    legend(axes.flat[0], loc="upper left")
    fig.suptitle("Unitree H1, flat terrain: 500 PPO iterations, different numbers of parallel robots"
                 + seeds_note(groups), fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sample_efficiency(groups: list[Group], colors: dict, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for g in groups:
        c = g.curve("Train/mean_reward")
        if c:
            plot_band(ax1, g.env_steps(c[0]), c, colors[g.num_envs], g.label)
        # wall-clock: seeds have different timestamps, so draw each seed as its own thin line
        for i, r in enumerate(g.runs):
            t, tv = r.series("Train/mean_reward/time")
            if t:
                ax2.plot(np.asarray(t) / 60, smooth(tv), color=colors[g.num_envs], linewidth=1.6,
                         alpha=0.9, label=g.label if i == 0 else None)
    ax1.set_xscale("log")
    ax1.xaxis.set_major_formatter(FuncFormatter(steps_fmt))
    style(ax1, "Reward vs experience collected", "environment steps (log scale)", "mean episode reward")
    style(ax2, "Reward vs wall-clock time (one laptop GPU, one line per seed)", "minutes", "mean episode reward")
    legend(ax1, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_scaling(groups: list[Group], colors: dict, path: Path) -> None:
    xs = [g.num_envs for g in groups]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    panels = [
        (axes[0], "Train/mean_reward", 1.0, "Final mean reward", "reward (last 10 iterations)", "{:.1f}"),
        (axes[1], "Episode_Termination/base_contact", 100.0, "Final fall rate", "% of episodes ending in a fall",
         "{:.0f}%"),
    ]
    for ax, tag, scale, title, ylabel, fmt in panels:
        means = []
        for g in groups:
            vals = [scale * v for v in g.finals(tag)]
            m, _ = mean_std(vals)
            means.append(m)
            col = colors[g.num_envs]
            # individual seeds, jittered slightly in log space so they do not overlap
            jitter = np.linspace(-0.06, 0.06, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter([g.num_envs * 2**j for j in jitter], vals, s=22, color=col, alpha=0.55, zorder=2,
                       edgecolors="none")
            if len(vals) > 1:
                ax.vlines(g.num_envs, min(vals), max(vals), color=col, linewidth=1.5, zorder=2)
        ax.plot(xs, means, color=MUTED, linewidth=2, zorder=1)
        ax.scatter(xs, means, s=70, c=[colors[x] for x in xs], edgecolors="white", linewidths=2, zorder=3)
        for x, m in zip(xs, means):
            ax.annotate(fmt.format(m), (x, m), textcoords="offset points", xytext=(10, 6), fontsize=9, color=TEXT)
        style(ax, title, "parallel robots (log scale)", ylabel)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(v):,}"))
    axes[1].set_ylim(-8, 112)

    ax = axes[2]
    for i, g in enumerate(groups):
        walks = [r.first_walking_iteration() for r in g.runs]
        ok = [w for w in walks if w is not None]
        col = colors[g.num_envs]
        if not ok:
            ax.bar(i, ITERATIONS, color="none", edgecolor=MUTED, hatch="//", linewidth=1, width=0.7)
            ax.text(i, ITERATIONS + 10, f"never\n(0/{len(walks)})", ha="center", va="bottom", fontsize=9, color=TEXT)
            continue
        m = statistics.fmean(ok)
        ax.bar(i, m, color=col, width=0.7)
        jitter = np.linspace(-0.18, 0.18, len(ok)) if len(ok) > 1 else [0.0]
        ax.scatter([i + j for j in jitter], ok, s=18, color="white", edgecolors=TEXT, linewidths=0.8, zorder=3)
        note = f"{m:.0f}" + (f"\n({len(ok)}/{len(walks)} walk)" if len(ok) < len(walks) else "")
        ax.text(i, max(ok) + 10, note, ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(xs)), [f"{x:,}" for x in xs])
    ax.set_ylim(0, 620)
    style(ax, "Iterations until it stops falling", "parallel robots",
          f"first iteration with episode length ≥ {WALK_EPISODE_LEN}")

    n_seeds = max(len(g.runs) for g in groups)
    sub = f" (500 PPO iterations, {n_seeds} seeds: small dots = seeds, big dots / bars = mean)" if n_seeds > 1 \
        else " (500 PPO iterations each)"
    fig.suptitle("Scaling the number of parallel robots" + sub, fontsize=12, color=TEXT)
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
    style(ax, f"{r.num_envs:,} robots (seed {r.seed}): reward terms per episode", "PPO iteration", "reward")
    ax.legend(fontsize=8, ncol=2, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- summary


def fmt_ms(values: list[float], spec: str, scale: float = 1.0) -> str:
    vals = [scale * v for v in values]
    m, s = mean_std(vals)
    if np.isnan(m):
        return "n/a"
    return f"{m:{spec}}" + (f" ± {s:{spec}}" if len(vals) > 1 else "")


def write_summary(groups: list[Group], path: Path) -> str:
    lines = [
        "## By number of robots (mean ± std over seeds)",
        "",
        "| Robots | Seeds | Env steps | Mean reward | Episode length | Fall rate (%) | Stops falling at | Train time (min) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        walks = [r.first_walking_iteration() for r in g.runs]
        ok = [w for w in walks if w is not None]
        walk = "never" if not ok else fmt_ms(ok, ".0f") + ("" if len(ok) == len(walks) else f" ({len(ok)}/{len(walks)})")
        mins = [m for m in (r.wall_minutes() for r in g.runs) if m is not None]
        lines.append(
            f"| {g.num_envs:,} | {len(g.runs)} | {steps_fmt(g.env_steps([ITERATIONS - 1])[0])} | "
            f"{fmt_ms(g.finals('Train/mean_reward'), '.1f')} | "
            f"{fmt_ms(g.finals('Train/mean_episode_length'), '.0f')} | "
            f"{fmt_ms(g.finals('Episode_Termination/base_contact'), '.0f', 100)} | "
            f"{walk} | {fmt_ms(mins, '.1f')} |"
        )
    lines += [
        "",
        "## Individual runs",
        "",
        "| Run | Robots | Seed | Mean reward | Episode length | Fall rate | Stops falling at | Steps/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in groups:
        for r in g.runs:
            walk = r.first_walking_iteration()
            lines.append(
                f"| {r.name} | {r.num_envs:,} | {r.seed} | {r.final('Train/mean_reward'):.1f} | "
                f"{r.final('Train/mean_episode_length'):.0f} | "
                f"{100 * r.final('Episode_Termination/base_contact'):.0f}% | "
                f"{'never' if walk is None else walk} | {r.final('Perf/total_fps'):,.0f} |"
            )
    text = (
        f"Averages over the last 10 of {ITERATIONS} PPO iterations. \"Stops falling at\" = first iteration where the "
        f"smoothed mean episode length reaches {WALK_EPISODE_LEN} of 1000 steps.\n\n" + "\n".join(lines) + "\n"
    )
    path.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", help="run folders under ./checkpoints (default: all of the standard task)")
    args = p.parse_args()

    names = args.runs or [d.name for d in CHECKPOINTS_DIR.iterdir() if d.is_dir() and is_scaling_run(d)]
    runs: list[Run] = []
    for name in sorted(names):
        run_dir = CHECKPOINTS_DIR / name
        if not any(run_dir.glob("events.out.tfevents.*")):
            print(f"[SKIP] {name}: no TensorBoard events")
            continue
        runs.append(Run(name, run_dir))
        print(f"[LOAD] {name}: {runs[-1].num_envs} robots, seed {runs[-1].seed}")
    if not runs:
        sys.exit("[ERROR] No runs with TensorBoard data found.")

    by_envs: dict[int, list[Run]] = {}
    for r in runs:
        by_envs.setdefault(r.num_envs, []).append(r)
    groups = [Group(n, rs) for n, rs in sorted(by_envs.items())]
    colors = colors_for(groups)

    RESULTS_DIR.mkdir(exist_ok=True)
    plot_comparison(groups, colors, RESULTS_DIR / "comparison.png")
    plot_sample_efficiency(groups, colors, RESULTS_DIR / "sample_efficiency.png")
    if len(groups) >= 2:
        plot_scaling(groups, colors, RESULTS_DIR / "scaling.png")
    for r in runs:
        if r.seed == 42:
            plot_reward_terms(r, RESULTS_DIR / f"reward_terms_{r.name}.png")
    print(write_summary(groups, RESULTS_DIR / "summary.md"))
    print(f"[DONE] Plots saved to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
