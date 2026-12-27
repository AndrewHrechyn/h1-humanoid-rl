"""Uneven ground for play_mujoco.py, built as a MuJoCo height field.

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
}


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


def height_at(z: np.ndarray, x: float, y: float) -> float:
    column, row = (int(np.clip(round((v + HALF_SIZE) / CELL), 0, len(z) - 1)) for v in (x, y))
    return float(z[row, column])
