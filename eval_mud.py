"""Walk the trained policies through mud made of particles (robot in MuJoCo, mud in Newton).

A strip of mud, 3 m long, lies on a hard floor in front of the robot. Only the last two groups trained on mud, on its simplified version.
Results go to ./results/mud.{json,md}, with a backpack to ./results/mud_<kg>kg.{json,md}. Runs in the Isaac Lab environment and needs a GPU.

Examples:
    python eval_mud.py                  # all policies
    python eval_mud.py --backpack 20    # with 20 kg, only the policies before and after training on mud
    python eval_mud.py --missing        # only policies that are not in results/mud.json yet
    python eval_mud.py --table_only     # rebuild the table from results/mud.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from common import CHECKPOINTS_DIR, RESULTS_DIR, latest_model
from export_onnx import export
from play_mujoco import CONTROL_DT, H1, JOINTS

SEEDS = ("", "_s1", "_s2")
# the blind stairs policies are missing because they cannot walk straight enough
GROUPS = {
    "Flat floor": [f"run_4096_envs_backpack_2k{s}" for s in SEEDS],
    "Uneven ground": [f"run_4096_envs_rough_blind{s}" for s in SEEDS],
    "Stairs, height map": [f"run_4096_envs_stairs{s}" for s in SEEDS],
    "Mud": [f"run_4096_envs_mud_blind{s}" for s in SEEDS],
    "Mud, more descents": ["run_4096_envs_mud_downhill"],
}
BACKPACK_GROUPS = ("Uneven ground", "Mud")
DEPTHS = (0.10, 0.20, 0.30)
LENGTH = 3.0
EPISODES = 8
SECONDS = 15


def evaluate(policy: Path, depth: float, kind: str, backpack_kg: float = 0.0) -> dict:
    """All episodes of one policy at the same time. The dry case (depth 0) has the same starts and speeds."""
    import mud

    rng = np.random.default_rng(31)
    robots, speeds, outcome = [], [], ["too_slow"] * EPISODES
    for _ in range(EPISODES):
        robots.append(H1(policy, backpack_kg=backpack_kg))
        robots[-1].reset(rng.uniform(-0.05, 0.05, len(JOINTS)))
        speeds.append(rng.uniform(0.4, 1.0))
    ground = mud.Mud(robots, depth, kind, LENGTH) if depth else None
    active, widest = [True] * EPISODES, 0.0
    for _ in range(round(SECONDS / CONTROL_DT)):
        commands = [mud.straight_ahead(r, v) for r, v in zip(robots, speeds)]
        if ground:
            ground.active = active
            mud.step(robots, ground, commands)
        else:
            for robot, command, on in zip(robots, commands, active):
                if on:
                    robot.step(command)
        for i, robot in enumerate(robots):
            if not active[i]:
                continue
            x, y = robot.data.qpos[:2]
            widest = max(widest, abs(y)) if x > mud.START else widest
            if robot.fallen():
                outcome[i], active[i] = "fell", False
            elif x > mud.START + LENGTH + 0.2:
                outcome[i], active[i] = "crossed", False
            elif x > mud.START and abs(y) > mud.WIDTH / 2:
                outcome[i], active[i] = "left", False  # walked out of the mud sideways
        if not any(active):
            break
    result = {k: 100 * outcome.count(k) / EPISODES for k in ("crossed", "fell", "left", "too_slow")}
    return {**result, "distance": [float(r.data.qpos[0] - mud.START) for r in robots], "sideways": float(widest)}


def write_table(data: dict, backpack_kg: float, path: Path) -> None:
    names = list(next(iter(data.values())))
    load = f"{backpack_kg:g} kg backpack" if backpack_kg else "no load"
    trained = "group" if backpack_kg else "two groups"
    lines = [f"Strip of particle mud, {LENGTH:g} m long, on a hard floor. {EPISODES} episodes per policy, commanded speed "
             f"0.4 to 1 m/s, {load}, at most {SECONDS} s. Mean over the training seeds (each seed in brackets). Only the last "
             f"{trained} trained on mud, on its simplified version."]
    for key, title in (("crossed", "Crossed the mud (%)"), ("fell", "Fell (%)"), ("left", "Walked out sideways (%)")):
        lines += ["", f"## {title}", "", "| Mud | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
        for case, groups in data.items():
            cells = [[r[key] for r in groups[g].values()] for g in names]
            lines.append(f"| {case} | " + " | ".join(
                f"{statistics.fmean(c):.0f} ({', '.join(f'{v:.0f}' for v in c)})" for c in cells) + " |")
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    print(text)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table_only", action="store_true", help="reuse the results file")
    p.add_argument("--missing", action="store_true", help="keep the results file and add the policies missing in it")
    p.add_argument("--backpack", type=float, default=0.0, help="weight of a backpack on the torso, kg")
    args = p.parse_args()
    path = RESULTS_DIR / (f"mud_{args.backpack:g}kg.json" if args.backpack else "mud.json")
    chosen = {g: GROUPS[g] for g in BACKPACK_GROUPS} if args.backpack else GROUPS
    if args.table_only:
        write_table(json.loads(path.read_text(encoding="utf-8")), args.backpack, path.with_suffix(".md"))
        return 0
    cases = {"None": (0.0, ""), **{f"{100 * d:.0f} cm, {k}": (d, k) for d in DEPTHS for k in ("runny", "thick")}}
    data: dict = {case: {g: {} for g in chosen} for case in cases}
    if args.missing:
        for case, groups in json.loads(path.read_text(encoding="utf-8")).items():
            data[case].update(groups)
    with tempfile.TemporaryDirectory() as tmp:
        for group, runs in chosen.items():
            for run in runs:
                if all(run in data[case][group] for case in cases):
                    continue
                policy = Path(tmp) / f"{run}.onnx"
                export(latest_model(CHECKPOINTS_DIR / run), policy)
                for case, (depth, kind) in cases.items():
                    start = time.perf_counter()
                    result = data[case][group][run] = evaluate(policy, depth, kind, args.backpack)
                    print(f"{run} | {case}: crossed {result['crossed']:.0f} %, fell {result['fell']:.0f} %, left {result['left']:.0f} %, sideways "
                          f"{result['sideways']:.2f} m, {time.perf_counter() - start:.0f} s", flush=True)
                path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    write_table(data, args.backpack, path.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
