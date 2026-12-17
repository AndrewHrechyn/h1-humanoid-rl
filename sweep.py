"""Scaling sweep: train H1 with several numbers of parallel robots, one after another.

Each run goes to ./checkpoints/run_<N>_envs (seed 42) or run_<N>_envs_s<seed> (other seeds).
Runs that already exist are skipped, so the sweep can be resumed after an interruption.

Examples:
    python sweep.py                                          # 256, 1024, 2048 robots, seed 42
    python sweep.py --envs 64 256 1024 2048 4096             # the full sweep, seed 42
    python sweep.py --envs 64 256 1024 2048 4096 --seeds 42 1 2
    python sweep.py && python plot_results.py
"""

from __future__ import annotations

import argparse
import sys
import time

from common import CHECKPOINTS_DIR, DEFAULT_ISAACLAB, PROJECT_DIR, run


def run_name(num_envs: int, seed: int) -> str:
    """Seed 42 keeps the original names of the first sweep; other seeds get a suffix."""
    return f"run_{num_envs}_envs" if seed == 42 else f"run_{num_envs}_envs_s{seed}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", type=int, nargs="+", default=[256, 1024, 2048], help="numbers of parallel robots")
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="random seeds (one run per seed)")
    p.add_argument("--isaaclab", default=DEFAULT_ISAACLAB)
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    results = []
    for seed in args.seeds:
        for n in args.envs:
            name = run_name(n, seed)
            if (CHECKPOINTS_DIR / name).exists():
                print(f"[SKIP] {name} already exists")
                results.append((name, "skipped", 0.0))
                continue
            print(f"\n===== {name}: {n} robots, seed {seed}, {args.iterations} iterations =====", flush=True)
            t0 = time.time()
            code = run(
                [
                    args.python, PROJECT_DIR / "train.py",
                    "--num_envs", n,
                    "--iterations", args.iterations,
                    "--seed", seed,
                    "--name", name,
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
