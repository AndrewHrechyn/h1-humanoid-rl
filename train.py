"""Train a Unitree H1 locomotion policy with Isaac Lab (PPO, rsl_rl).

Thin wrapper around Isaac Lab's standard training entry point. It applies the
project defaults, then copies the finished run (checkpoints, exported policy,
TensorBoard logs) into ./checkpoints/<name> so every experiment lives in this repo.

Examples:
    python train.py                              # 4096 robots, 500 iterations, headless
    python train.py --num_envs 64 --viz          # few robots, with a viewer window
    python train.py --num_envs 1024 --iterations 1000 --name scale_1024
    python train.py --task Isaac-Velocity-Flat-H1-DR --name run_4096_envs_dr   # domain randomization
    python train.py --task Isaac-Velocity-Rough-H1-Blind --init_from run_4096_envs_backpack_2k --name run_4096_envs_rough_blind
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from common import CHECKPOINTS_DIR, DEFAULT_ISAACLAB, DEFAULT_TASK, isaaclab_script, latest_model, run, task_args


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default=DEFAULT_TASK, help="Isaac Lab task id")
    p.add_argument("--num_envs", type=int, default=4096, help="number of parallel robots")
    p.add_argument("--iterations", type=int, default=500, help="PPO iterations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init_from", default=None, metavar="RUN",
                   help="continue from the last model of this run in ./checkpoints (its iterations are added on top)")
    p.add_argument("--viz", action="store_true", help="open the newton_gl viewer (slower with many robots)")
    p.add_argument("--name", default=None, help="run folder name under ./checkpoints (default: run_<num_envs>_envs)")
    p.add_argument("--isaaclab", default=DEFAULT_ISAACLAB, help="Isaac Lab repo path (or set ISAACLAB_PATH)")
    p.add_argument("--python", default=sys.executable, help="Python interpreter of the Isaac Lab environment")
    return p.parse_args()


def find_new_run(logs_root: Path, started: float, name: str) -> Path | None:
    """Newest rsl_rl run folder of `name` created after `started` (other trainings may run in parallel)."""
    if not logs_root.is_dir():
        return None
    runs = [d for d in logs_root.glob(f"*/*_{name}") if d.is_dir() and d.stat().st_ctime >= started]
    return max(runs, key=lambda d: d.stat().st_ctime) if runs else None


def main() -> int:
    args = parse_args()
    isaaclab = Path(args.isaaclab)
    name = args.name or f"run_{args.num_envs}_envs"
    dest = CHECKPOINTS_DIR / name
    if dest.exists():
        sys.exit(f"[ERROR] {dest} already exists. Pick another --name or delete it.")

    cmd = [
        args.python, isaaclab_script(isaaclab, "train.py"),
        "--rl_library", "rsl_rl",
        "--task", args.task,
        "--num_envs", args.num_envs,
        "--max_iterations", args.iterations,
        "--seed", args.seed,
        "--run_name", name,
        *task_args(args.task),
    ]
    if args.init_from:
        cmd += ["--checkpoint", latest_model(CHECKPOINTS_DIR / args.init_from), "--resume_optimizer_state"]
    if args.viz:
        cmd += ["--visualizer", "newton_gl"]

    started = time.time() - 1
    code = run(cmd, cwd=isaaclab)
    if code != 0:
        print(f"[ERROR] Training exited with code {code}")
        return code

    src = find_new_run(isaaclab / "logs" / "rsl_rl", started, name)
    if src is None:
        print("[WARN] Training finished, but no new run folder was found to copy.")
        return 1
    shutil.copytree(src, dest)
    print(f"[DONE] Run copied to {dest}")
    print(f"       Play it:  python play.py --run {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
