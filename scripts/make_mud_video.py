"""Two policies side by side on blocks with a pit of particle mud between them.

Simulates the mud with Newton (see mud.py), so it needs the Isaac Lab environment and a GPU. About 5 minutes.

Examples:
    python scripts/make_mud_video.py      # writes videos/swamp_before_after.mp4, videos/swamp.mp4 and videos/swamp.gif
    python scripts/make_mud_video.py --right run_4096_envs_mud_blind --mud runny
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import imageio
import imageio_ffmpeg
import mujoco
import newton
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, grey_dilation

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
import mud  # noqa: E402
import mujoco_terrain  # noqa: E402
from common import CHECKPOINTS_DIR, latest_model  # noqa: E402
from export_onnx import export  # noqa: E402
from play_mujoco import CONTROL_DT, H1, SCENE  # noqa: E402

PIT_START, PIT_END, PIT_HALF_WIDTH = 3.0, 7.6, 1.2  # m
BOTTOM, SURFACE = -0.25, -0.03  # m
FINISH, SPEED = 9.6, 0.75  # m, m/s
MARGIN, CELL, LOWEST = 0.3, 0.025, -0.6  # of the drawn mud surface, m
EVERY = 2  # 25 frames per second


def pit(blocks: np.ndarray, bumps: np.ndarray) -> np.ndarray:
    """Dig a pit with a bumpy bottom and sloping sides into the blocks."""
    axis = np.linspace(-mujoco_terrain.HALF_SIZE, mujoco_terrain.HALF_SIZE, len(blocks))
    x, y = np.meshgrid(axis, axis)
    ends = np.clip(np.minimum(x - PIT_START, PIT_END - x) / 0.8, 0, 1)
    inside = np.minimum(ends, np.clip((PIT_HALF_WIDTH - np.abs(y)) / 0.4, 0, 1))
    rim = (x > PIT_START - 0.3) & (x < PIT_END + 0.3) & (np.abs(y) < PIT_HALF_WIDTH + 0.3)
    z = np.where(rim, 0.6 * np.abs(blocks), blocks)  # nothing around the pit is lower than the mud
    return np.where(inside > 0, (1 - inside) * z + inside * (BOTTOM + bumps), z)


def ground_mesh(height) -> newton.Mesh:
    """Closed mesh of the ground around the pit, for the mud."""
    x = np.arange(PIT_START - 0.8, PIT_END + 0.8, 0.05)
    y = np.arange(-PIT_HALF_WIDTH - 0.8, PIT_HALF_WIDTH + 0.8, 0.05)
    grid_x, grid_y = np.meshgrid(x, y, indexing="ij")
    top = np.stack([grid_x, grid_y, height(grid_x, grid_y)], -1).reshape(-1, 3)
    bottom = top.copy()
    bottom[:, 2] = -0.9
    below, ny = len(top), len(y)
    faces = []
    for i in range(len(x) - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            faces += [(a, b, c), (a, c, d), (a + below, c + below, b + below), (a + below, d + below, c + below)]
    last_x, last_y = (len(x) - 1) * ny, ny - 1
    for i in range(len(x) - 1):
        a, b = i * ny, (i + 1) * ny
        faces += [(a, a + below, b), (b, a + below, b + below)]
        a, b = a + last_y, b + last_y
        faces += [(a, b, a + below), (b, b + below, a + below)]
    for j in range(ny - 1):
        faces += [(j, j + 1, j + below), (j + 1, j + 1 + below, j + below)]
        a = last_x + j
        faces += [(a, a + below, a + 1), (a + 1, a + below, a + 1 + below)]
    return newton.Mesh(np.vstack([top, bottom]).astype(np.float32), np.array(faces, np.int32).ravel(),
                       compute_inertia=False)


class PitMud(mud.Mud):
    """Mud that fills the pit instead of lying on a flat floor."""

    def add_ground(self, builder: newton.ModelBuilder) -> None:
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5)
        builder.add_shape_mesh(-1, mesh=ground_mesh(self.robots[0].ground_height), cfg=cfg)

    def add_mud(self, builder: newton.ModelBuilder, *_) -> None:
        size = 0.02
        axes = (np.arange(PIT_START, PIT_END, size), np.arange(-PIT_HALF_WIDTH, PIT_HALF_WIDTH, size),
                np.arange(BOTTOM - 0.09, SURFACE, size))
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        points = points[points[:, 2] > self.robots[0].ground_height(points[:, 0], points[:, 1]) + 0.008]
        n = len(points)
        builder.add_particles(pos=[tuple(map(float, p)) for p in points], vel=[(0.0, 0.0, 0.0)] * n,
                              mass=[size**3 * mud.DENSITY] * n, radius=[size / 2] * n)


def simulate(run: str, kind: str) -> dict:
    """Joint positions of the robot and the surface of the mud in every frame."""
    with tempfile.TemporaryDirectory() as tmp:
        policy = Path(tmp) / "policy.onnx"
        export(latest_model(CHECKPOINTS_DIR / run), policy)
        robot = H1(policy, terrain=("swamp", 0.10), terrain_seed=3)
        swamp = PitMud([robot], 0.2, kind)
        shape = (round(2 * (PIT_HALF_WIDTH + MARGIN) / CELL), round((PIT_END - PIT_START + 2 * MARGIN) / CELL))
        poses, surfaces, fell_at = [], [], None
        for i in range(round(18 / CONTROL_DT)):
            t = i * CONTROL_DT
            if fell_at is None or t < fell_at + 0.8:  # then the fallen robot is switched off
                mud.step([robot], swamp, [mud.straight_ahead(robot, SPEED)])
            if fell_at is None and robot.fallen():
                fell_at = t + CONTROL_DT
            if i % EVERY == 0:
                p = swamp.state.particle_q.numpy()
                column = ((p[:, 0] - PIT_START + MARGIN) / CELL).astype(int)
                row = ((p[:, 1] + PIT_HALF_WIDTH + MARGIN) / CELL).astype(int)
                ok = (column >= 0) & (column < shape[1]) & (row >= 0) & (row < shape[0])
                z = np.full(shape, LOWEST, np.float32)
                np.maximum.at(z, (row[ok], column[ok]), p[ok, 2] + 0.008)
                surfaces.append(gaussian_filter(grey_dilation(z, size=(3, 3)), 1.0))
                poses.append(robot.data.qpos.copy())
            if robot.data.qpos[0] > FINISH or (fell_at is not None and t > fell_at + 2):
                break
    print(f"{run}: {'no fall' if fell_at is None else f'fell at {fell_at:.1f} s'}, walked {robot.data.qpos[0]:.1f} m")
    return {"poses": poses, "surfaces": surfaces, "ground": robot.ground, "fell_at": fell_at}


def draw(sim: dict, title: str, kind: str, count: int, width: int, height: int) -> list[np.ndarray]:
    rows, columns = sim["surfaces"][0].shape
    spec = mujoco.MjSpec.from_file(str(SCENE))
    mujoco_terrain.replace_floor(spec, sim["ground"])
    spec.add_material(name="earth", rgba=[0.47, 0.45, 0.36, 1], specular=0.05, shininess=0.05)
    spec.geom("floor").material = "earth"
    field = spec.add_hfield(name="mud", nrow=rows, ncol=columns,
                            size=[(PIT_END - PIT_START) / 2 + MARGIN, PIT_HALF_WIDTH + MARGIN, 1.0, 0.01])
    field.userdata = np.linspace(0, 1, rows * columns)
    spec.add_material(name="mud", rgba=[0.26, 0.17, 0.10, 1], specular=0.7, shininess=0.8)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="mud", material="mud", contype=0,
                            conaffinity=0, pos=[(PIT_START + PIT_END) / 2, 0, LOWEST])
    model = spec.compile()
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    renderer, camera = mujoco.Renderer(model, height, width), mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3.9, 125, -18
    mud_id = model.hfield("mud").id
    start = model.hfield_adr[mud_id]
    big, small = (ImageFont.load_default(size=size) for size in (28, 22))
    frames = []
    for i in range(count):
        k = min(i, len(sim["poses"]) - 1)
        model.hfield_data[start:start + rows * columns] = np.clip(sim["surfaces"][k] - LOWEST, 0, 1).ravel()
        mujoco.mjr_uploadHField(model, renderer._mjr_context, mud_id)
        data.qpos[:] = sim["poses"][k]
        mujoco.mj_forward(model, data)
        camera.lookat[:] = [data.qpos[0] + 0.3, data.qpos[1], 0.6]
        renderer.update_scene(data, camera)
        frame = Image.fromarray(renderer.render())
        pen = ImageDraw.Draw(frame)
        pen.rectangle((0, 0, width, 80), fill=(20, 24, 30))
        pen.text((18, 8), title, font=big, fill="white")
        pen.text((18, 46), f"10 cm blocks, 20 cm of {kind} mud, {SPEED:g} m/s", font=small, fill=(200, 205, 212))
        fell_at = sim["fell_at"]
        if fell_at is not None and i * EVERY * CONTROL_DT >= fell_at:
            pen.rectangle((0, height - 46, width, height), fill=(178, 34, 34))
            pen.text((18, height - 40), f"fell after {fell_at:.1f} s", font=big, fill="white")
        frames.append(np.asarray(frame))
    return frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--left", default="run_4096_envs_rough_blind")
    p.add_argument("--right", default="run_4096_envs_mud_blind")
    p.add_argument("--titles", nargs=2, default=("Before: uneven ground only", "After: uneven ground and mud"))
    p.add_argument("--mud", choices=list(mud.MUDS), default="thick")
    p.add_argument("--out", type=Path, default=PROJECT_DIR / "videos" / "swamp.mp4")
    args = p.parse_args()

    blocks_or_other = mujoco_terrain.heights

    def heights(kind: str, size: float, seed: int = 0) -> np.ndarray:
        if kind != "swamp":
            return blocks_or_other(kind, size, seed)
        return pit(blocks_or_other("blocks", size, seed), blocks_or_other("bumps", 0.08, seed + 1))

    mujoco_terrain.heights = heights
    left, right = simulate(args.left, args.mud), simulate(args.right, args.mud)
    count = max(len(left["poses"]), len(right["poses"]))
    fps = round(1 / CONTROL_DT / EVERY)
    imageio.mimsave(args.out, draw(right, args.titles[1], args.mud, count, 1280, 720), fps=fps, macro_block_size=8)
    pair = [draw(s, t, args.mud, count, 640, 640) for s, t in zip((left, right), args.titles)]
    both = args.out.with_name(args.out.stem + "_before_after.mp4")
    line = np.full((640, 8, 3), 255, np.uint8)
    imageio.mimsave(both, [np.hstack([a, line, b]) for a, b in zip(*pair)], fps=fps, macro_block_size=8)
    gif = args.out.with_suffix(".gif")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(both), "-vf",
                    "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48[p];[b][p]paletteuse=dither=none",
                    str(gif)], check=True)
    print(f"[DONE] {args.out}, {both}, {gif}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
