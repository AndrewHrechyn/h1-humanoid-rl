"""Walk a trained policy over your own course, drawn as a table in Excel or any text editor.

One cell of the table is a square of ground, 50 cm wide. The robot walks from left to right, along the row with the S.

    S      start, at height 0 (exactly one)
    10     ground 10 cm high; -5 is 5 cm deep; an empty cell is 0
    m20    a pit filled with 20 cm of mud, its surface level with height 0

Save the table as CSV; commas, semicolons and tabs all work. Copy maps/blank.csv or maps/example.csv to begin.
Maps with mud need the Isaac Lab environment and a GPU; --dry leaves the pits empty and runs anywhere.

Examples:
    python play_map.py maps/example.csv --preview      # only draw the map from above, takes a second
    python play_map.py maps/example.csv                # writes videos/map_example.mp4
    python play_map.py maps/example.csv --backpack 20 --mud runny
    python play_map.py maps/example.csv --dry --run run_4096_envs_stairs
"""

from __future__ import annotations

import argparse
import csv
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import mujoco_terrain

PROJECT_DIR = Path(__file__).resolve().parent
SQUARE = 0.5  # side of one cell of the table, m
SURFACE = -0.02  # the mud ends just below the ground around it, m
PARTICLE = 0.02  # distance between mud particles, m
EVERY = 2  # 25 video frames per second


@dataclass
class Course:
    height: np.ndarray  # m, [row, column] as in the table; in mud: the hard bottom
    mud: np.ndarray  # True where there is mud
    start: tuple[int, int]  # row, column

    @property
    def finish(self) -> float:
        """Middle of the last column, m in front of the start."""
        return (self.height.shape[1] - 1 - self.start[1]) * SQUARE

    def cells(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row and column of points; the top row of the table is on the robot's left. May be outside the table."""
        row = np.floor(self.start[0] - np.asarray(y) / SQUARE + 0.5 + 1e-9).astype(int)
        column = np.floor(np.asarray(x) / SQUARE + self.start[1] + 0.5 + 1e-9).astype(int)
        return row, column

    def ground(self) -> np.ndarray:
        """Height grid for MuJoCo. Outside the table the outer cells go on; beside mud the ground is level."""
        axis = np.linspace(-mujoco_terrain.HALF_SIZE, mujoco_terrain.HALF_SIZE,
                           round(2 * mujoco_terrain.HALF_SIZE / mujoco_terrain.CELL) + 1)
        row, column = self.cells(*np.meshgrid(axis, axis))
        r, c = (np.clip(i, 0, n - 1) for i, n in zip((row, column), self.height.shape))
        outside = (r != row) | (c != column)
        return np.where(outside & self.mud[r, c], 0.0, self.height[r, c])

    def is_mud(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        row, column = self.cells(x, y)
        inside = (row >= 0) & (column >= 0) & (row < self.mud.shape[0]) & (column < self.mud.shape[1])
        r, c = (np.clip(i, 0, n - 1) for i, n in zip((row, column), self.mud.shape))
        return inside & self.mud[r, c]

    def mud_box(self) -> tuple[float, float, float, float]:
        """x and y range that contains all the mud, m."""
        rows, columns = np.nonzero(self.mud)
        return ((columns.min() - self.start[1] - 0.5) * SQUARE, (columns.max() - self.start[1] + 0.5) * SQUARE,
                (self.start[0] - rows.max() - 0.5) * SQUARE, (self.start[0] - rows.min() + 0.5) * SQUARE)


def cell_name(row: int, column: int) -> str:
    """Name of a cell as Excel shows it, for example C4."""
    letters, column = "", column + 1
    while column:
        column, rest = divmod(column - 1, 26)
        letters = chr(65 + rest) + letters
    return f"{letters}{row + 1}"


def load(path: Path) -> Course:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise SystemExit(f"[ERROR] {path} not found")
    except UnicodeDecodeError:
        raise SystemExit(f"[ERROR] {path} is not a text file. In Excel use Save As and choose CSV")
    delimiter = next((d for d in ";\t" if d in text), ",")
    table = [[cell.strip() for cell in row] for row in csv.reader(text.splitlines(), delimiter=delimiter)]
    while table and not any(table[-1]):  # Excel may leave empty rows at the end, and empty columns
        table.pop()
    width = max((i + 1 for row in table for i, cell in enumerate(row) if cell), default=0)
    if width < 2:
        raise SystemExit(f"[ERROR] {path} has fewer than two columns")
    height, mud, starts = np.zeros((len(table), width)), np.zeros((len(table), width), bool), []
    for r, row in enumerate(table):
        for c, cell in enumerate(row[:width]):
            if cell.upper() == "S":
                starts.append((r, c))
            elif cell:
                found = re.fullmatch(r"([mM]\s*)?(-?\d+(?:[.,]\d+)?)", cell)
                value = float(found[2].replace(",", ".")) / 100 if found else 0.0
                if not found or (found[1] and value <= 0):
                    raise SystemExit(f"[ERROR] cell {cell_name(r, c)} is {cell!r}. Use S, a height in cm (10) or mud (m20)")
                mud[r, c] = bool(found[1])
                height[r, c] = SURFACE - value if found[1] else value
    if len(starts) != 1:
        where = ", ".join(cell_name(*s) for s in starts) or "none"
        raise SystemExit(f"[ERROR] the map needs exactly one S (start), found: {where}")
    course = Course(height, mud, starts[0])
    if course.finish <= 0:
        raise SystemExit("[ERROR] S is in the last column, there is nowhere to walk")
    rows_beside = max(starts[0][0], len(table) - 1 - starts[0][0])
    reach = mujoco_terrain.HALF_SIZE - 1
    if max(course.finish, starts[0][1] * SQUARE, rows_beside * SQUARE) > reach:
        raise SystemExit(f"[ERROR] the map may reach at most {reach / SQUARE:.0f} cells from S in every direction")
    for r, c in zip(*np.nonzero(mud)):  # mud would flow out over lower ground
        around = np.s_[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
        if np.any(~mud[around] & (height[around] < 0)):
            raise SystemExit(f"[ERROR] the mud in {cell_name(r, c)} touches ground below 0 and would flow out")
    return course


def preview(course: Course, title: str, out: Path) -> None:
    """The map from above, with the numbers of the table."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, columns = course.height.shape
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * columns + 1), 0.45 * rows + 1.6))
    shown = np.where(course.mud, np.nan, 100 * course.height)
    limit = max(10.0, float(np.nanmax(np.abs(shown))))
    ax.set_facecolor("#6b4a2f")  # mud
    image = ax.imshow(shown, cmap="PuOr_r", vmin=-limit, vmax=limit)
    for r in range(rows):
        for c in range(columns):
            value = 100 * (SURFACE - course.height[r, c]) if course.mud[r, c] else shown[r, c]
            text = "S" if (r, c) == course.start else f"{'m' if course.mud[r, c] else ''}{value:.3g}"
            dark = course.mud[r, c] or abs(value) > 0.6 * limit
            ax.text(c, r, text, ha="center", va="center", fontsize=8, color="white" if dark else "black")
    ax.annotate("", (columns - 0.6, course.start[0] + 0.36), (course.start[1], course.start[0] + 0.36),
                arrowprops={"arrowstyle": "->", "color": "#c0392b"})
    ax.set_xticks(range(columns), [cell_name(0, c)[:-1] for c in range(columns)], fontsize=8)
    ax.set_yticks(range(rows), range(1, rows + 1), fontsize=8)
    ax.set_title(f"{title}: height in cm, m = mud, 1 cell = {100 * SQUARE:.0f} cm", fontsize=10)
    fig.colorbar(image, ax=ax, label="cm", shrink=0.8)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"[DONE] {out}")


def fill_with_mud(robot, course: Course, kind: str):
    try:
        import mud
    except ImportError as e:
        raise SystemExit(f"[ERROR] mud needs the Isaac Lab environment and a GPU ({e}). Use --dry to leave the pits empty")
    x0, x1, y0, y1 = course.mud_box()
    axes = (np.arange(x0 + PARTICLE / 2, x1, PARTICLE), np.arange(y0 + PARTICLE / 2, y1, PARTICLE),
            np.arange(SURFACE - PARTICLE / 2, course.height.min(), -PARTICLE))
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    points = points[course.is_mud(points[:, 0], points[:, 1])]
    points = points[points[:, 2] > robot.ground_height(points[:, 0], points[:, 1]) + 0.008]
    print(f"[INFO] {len(points)} mud particles; this takes a few minutes")
    return mud.MudInPits(robot, kind, points, PARTICLE, np.arange(x0 - 0.8, x1 + 0.8, 0.05),
                         np.arange(y0 - 0.8, y1 + 0.8, 0.05))


class MudSurface:
    """Top of the mud as a height field, for the video."""

    CELL, MARGIN = 0.025, 0.3

    def __init__(self, course: Course):
        x0, x1, y0, y1 = course.mud_box()
        self.x0, self.y0 = x0 - self.MARGIN, y0 - self.MARGIN
        self.size = (x1 - x0 + 2 * self.MARGIN, y1 - y0 + 2 * self.MARGIN)
        self.shape = (round(self.size[1] / self.CELL), round(self.size[0] / self.CELL))
        self.lowest = float(course.height.min()) - 0.3

    def measure(self, particles: np.ndarray) -> np.ndarray:
        from scipy.ndimage import gaussian_filter, grey_dilation

        column = np.floor((particles[:, 0] - self.x0) / self.CELL).astype(int)
        row = np.floor((particles[:, 1] - self.y0) / self.CELL).astype(int)
        ok = (column >= 0) & (column < self.shape[1]) & (row >= 0) & (row < self.shape[0])
        z = np.full(self.shape, self.lowest, np.float32)
        np.maximum.at(z, (row[ok], column[ok]), particles[ok, 2] + 0.008)
        return gaussian_filter(grey_dilation(z, size=(3, 3)), 1.0)


def walk(robot, course: Course, swamp, speed: float) -> dict:
    """Walk to the last column. Keeps the pose of the robot and the mud for every video frame."""
    from play_mujoco import CONTROL_DT, straight_ahead

    surface = MudSurface(course) if swamp else None
    poses, muds, fell_at, reached = [], [], None, False
    for i in range(round((2 * course.finish / speed + 3) / CONTROL_DT)):
        t = (i + 1) * CONTROL_DT
        if fell_at is None or t < fell_at + 0.8:  # then the fallen robot is switched off
            command = straight_ahead(robot, speed)
            if swamp:
                import mud

                mud.step([robot], swamp, [command])
            else:
                robot.step(command)
        if i % EVERY == 0:
            poses.append(robot.data.qpos.copy())
            if swamp:
                muds.append(surface.measure(swamp.state.particle_q.numpy()))
        if fell_at is None and robot.fallen():
            fell_at = t
        reached = fell_at is None and robot.data.qpos[0] >= course.finish
        if reached or (fell_at is not None and t > fell_at + 1.5):
            break
    return {"poses": poses, "muds": muds, "surface": surface, "fell_at": fell_at, "reached": reached,
            "seconds": t, "distance": float(robot.data.qpos[0])}


def paint(course: Course) -> np.ndarray:
    """Colours of the ground seen from above: higher cells are lighter, neighbouring cells differ a little."""
    n = 1760  # 2.5 cm per pixel
    axis = (np.arange(n) + 0.5) / n * 2 * mujoco_terrain.HALF_SIZE - mujoco_terrain.HALF_SIZE
    row, column = course.cells(*np.meshgrid(axis, axis))
    r, c = (np.clip(i, 0, k - 1) for i, k in zip((row, column), course.height.shape))
    z = np.where(course.mud[r, c], 0.0, course.height[r, c])
    low, high = min(z.min(), 0.0), max(z.max(), 0.05)
    share = ((z - low) / (high - low))[..., None]
    colour = (1 - share) * np.array([88, 98, 74]) + share * np.array([214, 178, 118])
    return (colour * np.where((row + column) % 2, 1.0, 0.92)[..., None]).astype(np.uint8)


def draw(result: dict, course: Course, backpack_kg: float, caption: str, out: Path) -> None:
    import imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from play_mujoco import CONTROL_DT, SCENE

    width, height = 1280, 720
    spec = mujoco.MjSpec.from_file(str(SCENE))
    mujoco_terrain.replace_floor(spec, course.ground())
    picture = paint(course)
    texture = spec.add_texture(name="earth", type=mujoco.mjtTexture.mjTEXTURE_2D, width=picture.shape[1],
                               height=picture.shape[0], nchannel=3)
    texture.data = picture.tobytes()
    earth = spec.add_material(name="earth", specular=0.05, shininess=0.05)
    earth.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "earth"
    spec.geom("floor").material = "earth"
    if backpack_kg > 0:
        spec.body("torso_link").add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.2, 0, 0.25], size=[0.1, 0.15, 0.2],
                                         mass=0, contype=0, conaffinity=0, rgba=[0.9, 0.35, 0.1, 1])
    surface = result["surface"]
    if surface:
        rows, columns = surface.shape
        field = spec.add_hfield(name="mud", nrow=rows, ncol=columns,
                                size=[surface.size[0] / 2, surface.size[1] / 2, 1.0, 0.01])
        field.userdata = np.linspace(0, 1, rows * columns)
        spec.add_material(name="mud", rgba=[0.26, 0.17, 0.10, 1], specular=0.7, shininess=0.8)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="mud", material="mud", contype=0,
                                conaffinity=0, pos=[surface.x0 + surface.size[0] / 2,
                                                    surface.y0 + surface.size[1] / 2, surface.lowest])
    model = spec.compile()
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    renderer, camera = mujoco.Renderer(model, height, width), mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 4.2, 125, -20
    font = ImageFont.load_default(size=26)
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out, fps=round(1 / CONTROL_DT / EVERY), macro_block_size=8) as writer:
        for i, pose in enumerate(result["poses"]):
            if surface:
                start = model.hfield_adr[model.hfield("mud").id]
                model.hfield_data[start:start + rows * columns] = np.clip(result["muds"][i] - surface.lowest, 0, 1).ravel()
                mujoco.mjr_uploadHField(model, renderer._mjr_context, model.hfield("mud").id)
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            camera.lookat[:] = [pose[0] + 0.3, pose[1], pose[2] - 0.35]
            renderer.update_scene(data, camera)
            frame = Image.fromarray(renderer.render())
            pen = ImageDraw.Draw(frame)
            pen.rectangle((0, 0, width, 46), fill=(20, 24, 30))
            pen.text((18, 8), caption, font=font, fill="white")
            if result["fell_at"] is not None and i * EVERY * CONTROL_DT >= result["fell_at"]:
                pen.rectangle((0, height - 46, width, height), fill=(178, 34, 34))
                pen.text((18, height - 40), f"fell after {result['fell_at']:.1f} s", font=font, fill="white")
            writer.append_data(np.asarray(frame))
    print(f"[DONE] {out}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("map", type=Path, help="CSV file with the map")
    p.add_argument("--run", default="run_4096_envs_mud_blind", help="run folder under ./checkpoints")
    p.add_argument("--vx", type=float, default=0.75, help="forward speed, m/s (trained: 0 to 1)")
    p.add_argument("--backpack", type=float, default=0.0, help="weight of a backpack on the torso, kg")
    p.add_argument("--mud", choices=("runny", "thick"), default="thick", help="kind of mud in all the pits")
    p.add_argument("--dry", action="store_true", help="leave the pits empty")
    p.add_argument("--preview", action="store_true", help="only draw the map from above, next to the CSV file")
    p.add_argument("--no_video", action="store_true", help="only print the result")
    p.add_argument("--out", type=Path, default=None, help="video file, default videos/map_<name>.mp4")
    args = p.parse_args()
    if not 0 < args.vx <= 1:
        raise SystemExit("[ERROR] --vx must be above 0 and at most 1 m/s")
    course = load(args.map)
    if args.preview:
        preview(course, args.map.name, args.map.with_suffix(".png"))
        return 0

    from common import CHECKPOINTS_DIR, latest_model
    from export_onnx import export
    from play_mujoco import H1

    if not (CHECKPOINTS_DIR / args.run).is_dir():
        raise SystemExit(f"[ERROR] checkpoints/{args.run} not found, choose another one with --run")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        policy = Path(tmp) / "policy.onnx"
        export(latest_model(CHECKPOINTS_DIR / args.run), policy)
        robot = H1(policy, backpack_kg=args.backpack, ground=course.ground())
        has_mud = bool(course.mud.any()) and not args.dry
        result = walk(robot, course, fill_with_mud(robot, course, args.mud) if has_mud else None, args.vx)
    outcome = ("reached the end" if result["reached"] else
               "did not reach the end in time" if result["fell_at"] is None else f"FELL at {result['fell_at']:.1f} s")
    print(f"[RESULT] {outcome}: {result['distance']:.1f} of {course.finish:.1f} m in {result['seconds']:.1f} s")
    if not args.no_video:
        parts = [args.map.stem, f"{args.vx:g} m/s"]
        parts += [f"{args.mud} mud"] if has_mud else []
        parts += [f"{args.backpack:g} kg backpack"] if args.backpack else []
        draw(result, course, args.backpack, ", ".join(parts), args.out or PROJECT_DIR / "videos" / f"map_{args.map.stem}.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
