"""Uneven ground for play_mujoco.py, built as a MuJoCo height field (stairs: from boxes).

Every terrain is flat at height 0 around the start and covers a 44 x 44 m square.
"""

from __future__ import annotations

import mujoco
import numpy as np

HALF_SIZE = 22.0  # m
CELL = 0.05  # distance between height samples, m
FLAT_RADIUS = 0.8  # flat start area, m
BLOCK = 0.45  # side of one block, m, as in Isaac Lab's "boxes" terrain

TERRAINS = {
    "bumps": "random heights every 10 cm; size = lowest to highest point, m",
    "blocks": "45 cm blocks of random height; size = lowest to highest block, m",
    "uphill": "a slope that rises in every direction; size = height gained per metre",
    "downhill": "a slope that falls in every direction; size = height lost per metre",
    "stairs_up": "a flight of 10 steps in every direction, 30 cm deep; size = height of one step, m",
    "stairs_down": "the same stairs, going down",
}
STEPS, STEP_DEPTH = 10, 0.3


def stair_heights(kind: str, size: float, edge: np.ndarray) -> np.ndarray:
    steps = np.clip(np.floor((edge - FLAT_RADIUS) / STEP_DEPTH + 1e-6) + 1, 0, STEPS)
    return (size if kind == "stairs_up" else -size) * steps


def heights(kind: str, size: float, seed: int = 0) -> np.ndarray:
    """Height of every grid point, [row = y, column = x], in metres."""
    n = round(2 * HALF_SIZE / CELL) + 1
    axis = np.linspace(-HALF_SIZE, HALF_SIZE, n)
    x, y = np.meshgrid(axis, axis)
    edge = np.maximum(np.abs(x), np.abs(y))  # distance from the start, measured along the axes
    rng = np.random.default_rng(seed)
    if kind == "bumps":
        coarse = rng.uniform(-size / 2, size / 2, (n // 2 + 1, n // 2 + 1))
        z = np.empty((n, n))
        z[::2, ::2] = coarse
        z[1::2, ::2] = (coarse[:-1] + coarse[1:]) / 2
        z[:, 1::2] = (z[:, :-1:2] + z[:, 2::2]) / 2
    elif kind == "blocks":
        index = np.floor((axis + HALF_SIZE) / BLOCK).astype(int)
        blocks = rng.uniform(-size / 2, size / 2, (index[-1] + 1, index[-1] + 1))
        z = blocks[np.ix_(index, index)]
    elif kind in ("uphill", "downhill"):
        z = (size if kind == "uphill" else -size) * (edge - FLAT_RADIUS)
    elif kind in ("stairs_up", "stairs_down"):
        z = stair_heights(kind, size, edge)
    else:
        raise ValueError(f"Unknown terrain {kind!r}, choose from {list(TERRAINS)}")
    return np.where(edge <= FLAT_RADIUS, 0.0, z)


def replace_floor(spec: mujoco.MjSpec, z: np.ndarray) -> None:
    """Turn the scene's flat floor into a height field."""
    low, high = float(z.min()), float(z.max())
    span = max(high - low, 1e-3)
    field = spec.add_hfield(name="terrain", nrow=z.shape[0], ncol=z.shape[1], size=[HALF_SIZE, HALF_SIZE, span, 0.5])
    field.userdata = ((z - low) / span).astype(np.float32).ravel()
    floor = spec.geom("floor")
    floor.type = mujoco.mjtGeom.mjGEOM_HFIELD
    floor.hfieldname = "terrain"
    floor.pos = [0, 0, low]


def add_stairs(spec: mujoco.MjSpec, kind: str, size: float) -> None:
    """Build the stairs from boxes: a height field would turn the vertical step edges into ramps."""
    rise = size if kind == "stairs_up" else -size
    bottom = min(0.0, STEPS * rise) - 0.5
    spec.geom("floor").pos = [0, 0, bottom]

    def box(x0: float, x1: float, y0: float, y1: float, top: float, shade: float) -> None:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[shade, shade, shade + 0.05, 1],
                                pos=[(x0 + x1) / 2, (y0 + y1) / 2, (top + bottom) / 2],
                                size=[(x1 - x0) / 2, (y1 - y0) / 2, (top - bottom) / 2])

    box(-FLAT_RADIUS, FLAT_RADIUS, -FLAT_RADIUS, FLAT_RADIUS, 0.0, 0.5)
    for i in range(1, STEPS + 1):
        a = FLAT_RADIUS + (i - 1) * STEP_DEPTH
        b = HALF_SIZE if i == STEPS else a + STEP_DEPTH  # the last step is a large landing
        shade = 0.35 if i % 2 else 0.5
        box(a, b, -b, b, i * rise, shade)
        box(-b, -a, -b, b, i * rise, shade)
        box(-a, a, a, b, i * rise, shade)
        box(-a, a, -b, -a, i * rise, shade)


def heights_at(kind: str, size: float, z: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ground height at any points: exact on stairs, interpolated between the grid points of `z` elsewhere."""
    if kind.startswith("stairs"):
        return stair_heights(kind, size, np.maximum(np.abs(x), np.abs(y)))
    column, row = (np.clip((v + HALF_SIZE) / CELL, 0, len(z) - 1.001) for v in (x, y))
    c, r = column.astype(int), row.astype(int)
    u, v = column - c, row - r
    return (1 - v) * ((1 - u) * z[r, c] + u * z[r, c + 1]) + v * ((1 - u) * z[r + 1, c] + u * z[r + 1, c + 1])
