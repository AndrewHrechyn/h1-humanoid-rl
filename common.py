"""Shared paths and helpers for the H1 humanoid RL project."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints"
VIDEOS_DIR = PROJECT_DIR / "videos"
RESULTS_DIR = PROJECT_DIR / "results"

DEFAULT_TASK = "Isaac-Velocity-Flat-H1"
PROJECT_TASKS = (  # registered by h1_tasks
    "Isaac-Velocity-Flat-H1-DR",
    "Isaac-Velocity-Flat-H1-DR-Delay",
    "Isaac-Velocity-Flat-H1-Backpack",
    "Isaac-Velocity-Flat-H1-Backpack-Upright",
    "Isaac-Velocity-Rough-H1-Blind",
    "Isaac-Velocity-Mud-H1-Blind",
    "Isaac-Velocity-Mud-H1-Blind-Downhill",
    "Isaac-Velocity-Stairs-H1",
    "Isaac-Velocity-Stairs-H1-Blind",
    "Isaac-Velocity-Stairs-H1-Wrong-Map",
    "Isaac-Velocity-Stairs-H1-Wrong-Map-Slopes",
)
DEFAULT_ISAACLAB = os.environ.get("ISAACLAB_PATH", r"C:\isaac\IsaacLab")


def isaaclab_script(isaaclab_dir: str | Path, name: str) -> Path:
    """Path to an Isaac Lab RL entry script (train.py / play.py)."""
    script = Path(isaaclab_dir) / "scripts" / "reinforcement_learning" / name
    if not script.is_file():
        sys.exit(
            f"[ERROR] Isaac Lab script not found: {script}\n"
            "        Set --isaaclab or the ISAACLAB_PATH environment variable."
        )
    return script


def latest_model(run_dir: Path) -> Path:
    """Return the model_<N>.pt with the highest iteration number in run_dir."""
    models = []
    for p in run_dir.glob("model_*.pt"):
        m = re.fullmatch(r"model_(\d+)\.pt", p.name)
        if m:
            models.append((int(m.group(1)), p))
    if not models:
        sys.exit(f"[ERROR] No model_*.pt checkpoints in {run_dir}")
    return max(models)[1]


def task_args(task: str) -> list[str]:
    """Extra Isaac Lab arguments that register this project's own tasks."""
    return ["--external_callback", "h1_tasks.register"] if task in PROJECT_TASKS else []


def task_env() -> dict[str, str]:
    """Process environment in which Isaac Lab can import h1_tasks."""
    paths = [str(PROJECT_DIR), os.environ.get("PYTHONPATH", "")]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p)}


def run(cmd: list[str], cwd: Path) -> int:
    """Run a command, streaming its output, and return the exit code."""
    print("[RUN]", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.call([str(c) for c in cmd], cwd=str(cwd), env=task_env())
