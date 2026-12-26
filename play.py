"""Run a trained H1 policy (inference) from ./checkpoints, optionally recording a video.

Examples:
    python play.py                                   # latest model of run_4096_envs, viewer window
    python play.py --run run_64_envs                 # compare with the small run
    python play.py --video --video_length 1000       # record an mp4 into ./videos (headless)
    python play.py --checkpoint model_200.pt         # a specific iteration
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from common import (
    CHECKPOINTS_DIR,
    DEFAULT_ISAACLAB,
    DEFAULT_TASK,
    VIDEOS_DIR,
    isaaclab_script,
    latest_model,
    run,
    task_args,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="run_4096_envs", help="run folder under ./checkpoints")
    p.add_argument("--checkpoint", default=None, help="model file inside the run (default: latest model_*.pt)")
    p.add_argument("--task", default=DEFAULT_TASK, help="Isaac Lab task id")
    p.add_argument("--num_envs", type=int, default=16, help="number of robots to show")
    p.add_argument("--video", action="store_true", help="record an mp4 instead of opening a window (needs moviepy)")
    p.add_argument("--video_length", type=int, default=1000, help="video length in env steps (50 steps = 1 s)")
    p.add_argument("--isaaclab", default=DEFAULT_ISAACLAB, help="Isaac Lab repo path (or set ISAACLAB_PATH)")
    p.add_argument("--python", default=sys.executable, help="Python interpreter of the Isaac Lab environment")
    return p.parse_args()


def collect_videos(run_dir: Path, run_name: str, started: float) -> list[Path]:
    """Move mp4 files written by this play session into ./videos."""
    VIDEOS_DIR.mkdir(exist_ok=True)
    moved = []
    for mp4 in run_dir.rglob("*.mp4"):
        if mp4.stat().st_mtime < started:
            continue
        target = VIDEOS_DIR / f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}_{mp4.name}"
        shutil.move(str(mp4), target)
        moved.append(target)
    return moved


def main() -> int:
    args = parse_args()
    isaaclab = Path(args.isaaclab)
    run_dir = CHECKPOINTS_DIR / args.run
    if not run_dir.is_dir():
        sys.exit(f"[ERROR] Run not found: {run_dir}")
    model = run_dir / args.checkpoint if args.checkpoint else latest_model(run_dir)
    if not model.is_file():
        sys.exit(f"[ERROR] Checkpoint not found: {model}")
    print(f"[INFO] Checkpoint: {model}")

    cmd = [
        args.python, isaaclab_script(isaaclab, "play.py"),
        "--rl_library", "rsl_rl",
        "--task", args.task,
        "--num_envs", args.num_envs,
        "--checkpoint", model.resolve(),
        *task_args(args.task),
    ]
    if args.video:
        cmd += ["--video", "--video_length", args.video_length]
    else:
        cmd += ["--visualizer", "newton_gl"]

    started = time.time() - 1
    code = run(cmd, cwd=isaaclab)

    if args.video:
        videos = collect_videos(run_dir, args.run, started)
        for v in videos:
            print(f"[DONE] Video saved: {v}")
        if not videos:
            print("[WARN] No video file was produced.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
