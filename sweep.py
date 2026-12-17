"""Scaling sweep: train H1 with several numbers of parallel robots, one after another.

Each run goes to ./checkpoints/run_<N>_envs. Runs that already exist are skipped,
so the sweep can be resumed after an interruption.

Examples:
    python sweep.py                                  # 256, 1024, 2048 robots
    python sweep.py --envs 64 256 1024 2048 4096     # the full sweep from scratch
    python sweep.py && python plot_results.py
"""

from __future__ import annotations

import argparse
import sys
import time

from common import CHECKPOINTS_DIR, DEFAULT_ISAACLAB, PROJECT_DIR, run


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", type=int, nargs="+", default=[256, 1024, 2048], help="numbers of parallel robots")
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--isaaclab", default=DEFAULT_ISAACLAB)
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    results = []
    for n in args.envs:
        name = f"run_{n}_envs"
        if (CHECKPOINTS_DIR / name).exists():
            print(f"[SKIP] {name} already exists")
            results.append((name, "skipped", 0.0))
            continue
        print(f"\n===== {name}: {n} robots, {args.iterations} iterations =====", flush=True)
        t0 = time.time()
        code = run(
            [
                args.python, PROJECT_DIR / "train.py",
                "--num_envs", n,
                "--iterations", args.iterations,
                "--seed", args.seed,
                "--isaaclab", args.isaaclab,
                "--python", args.python,
            ],
            cwd=PROJECT_DIR,
        )
        results.append((name, "ok" if code == 0 else f"failed ({code})", (time.time() - t0) / 60))

    print("\n===== Sweep summary =====")
    for name, status, minutes in results:
        print(f"{name:16s} {status:12s} {minutes:5.1f} min")
    return 0 if all(s in ("ok", "skipped") for _, s, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
