"""Record two policies side by side in MuJoCo, both with the same backpack and the same commands.

Needs: pip install mujoco onnxruntime numpy pillow imageio imageio-ffmpeg

Examples:
    python scripts/make_backpack_video.py        # writes videos/backpack.mp4 and videos/backpack.gif
    python scripts/make_backpack_video.py --left run_4096_envs_backpack_2k --right run_4096_envs_rough_blind \
        --titles "Trained on a flat floor" "Trained on uneven ground" --kg 20 --terrain blocks --terrain_size 0.16 \
        --out videos/terrain.mp4
    python scripts/make_backpack_video.py --left run_4096_envs_stairs_blind --right run_4096_envs_stairs \
        --titles "Blind" "With a height map" --kg 20 --terrain stairs_up --terrain_size 0.18 --walk_s 8 \
        --camera 50 -18 --out videos/stairs.mp4
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import imageio
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
from mujoco_terrain import TERRAINS  # noqa: E402
from play_mujoco import CONTROL_DT, H1  # noqa: E402

W, H = 640, 640
EVERY = 2  # 25 frames per second


def record(run: str, title: str, kg: float, walk_s: float, stop_s: float, vx: float,
           terrain: tuple[str, float] | None, azimuth: float = 125, elevation: float = -12) -> list[Image.Image]:
    robot = H1(PROJECT_DIR / "checkpoints" / run / "exported" / "policy.onnx", backpack_kg=kg, terrain=terrain)
    robot.model.vis.global_.offwidth, robot.model.vis.global_.offheight = W, H
    renderer = mujoco.Renderer(robot.model, H, W)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = robot.model.body("pelvis").id
    camera.distance, camera.azimuth, camera.elevation = 3.6, azimuth, elevation
    big, small = (ImageFont.load_default(size) for size in (26, 21))
    frames, fell_at = [], None
    for i in range(round((walk_s + stop_s) / CONTROL_DT)):
        t = i * CONTROL_DT
        walking = t < walk_s
        if fell_at is None or t < fell_at + 0.8:  # then the fallen robot is switched off
            robot.step(np.array([vx if walking else 0.0, 0.0, 0.0]))
        if fell_at is None and robot.fallen():
            fell_at = t
        if i % EVERY:
            continue
        renderer.update_scene(robot.data, camera)
        frame = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, W, 78), fill=(20, 24, 30))
        draw.text((16, 8), title, font=big, fill="white")
        command = f"command: walk {vx:g} m/s" if walking else "command: stop"
        draw.text((16, 44), f"{kg:g} kg backpack, {command}", font=small, fill=(200, 205, 212))
        if fell_at is not None:
            draw.rectangle((0, H - 46, W, H), fill=(178, 34, 34))
            draw.text((16, H - 38), f"fell after {fell_at:.1f} s", font=big, fill="white")
        frames.append(frame)
    print(f"{run}: {'no fall' if fell_at is None else f'fell at {fell_at:.1f} s'}")
    return frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--left", default="run_4096_envs_dr_delay_2k")
    p.add_argument("--right", default="run_4096_envs_backpack_2k")
    p.add_argument("--kg", type=float, default=25)
    p.add_argument("--vx", type=float, default=0.8)
    p.add_argument("--walk_s", type=float, default=6, help="seconds of walking before the stop command")
    p.add_argument("--camera", type=float, nargs=2, default=(125, -12), metavar=("AZIMUTH", "ELEVATION"),
                   help="viewing direction in degrees; an azimuth below 90 looks from behind the robot")
    p.add_argument("--titles", nargs=2, default=("Trained without a backpack", "Trained with random backpacks"))
    p.add_argument("--terrain", choices=list(TERRAINS), default=None)
    p.add_argument("--terrain_size", type=float, default=0.16)
    p.add_argument("--out", type=Path, default=PROJECT_DIR / "videos" / "backpack.mp4")
    args = p.parse_args()

    terrain = (args.terrain, args.terrain_size) if args.terrain else None
    left = record(args.left, args.titles[0], args.kg, args.walk_s, 3, args.vx, terrain, *args.camera)
    right = record(args.right, args.titles[1], args.kg, args.walk_s, 3, args.vx, terrain, *args.camera)
    pairs = [np.hstack([np.asarray(a), np.full((H, 8, 3), 255, np.uint8), np.asarray(b)]) for a, b in zip(left, right)]
    fps = round(1 / CONTROL_DT / EVERY)
    imageio.mimsave(args.out, pairs, fps=fps, macro_block_size=8)
    gif = args.out.with_suffix(".gif")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(args.out), "-vf",
                    "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48[p];[b][p]paletteuse=dither=none",
                    str(gif)], check=True)
    print(f"[DONE] {args.out}, {gif} ({gif.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
