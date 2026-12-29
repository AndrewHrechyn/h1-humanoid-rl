"""Simplified mud: a few formulas instead of particles, fast enough for thousands of robots.

Force of the mud on a foot or a shin, against each part of its velocity (forward, sideways, up, down):

    F = C * speed^p * (sunk / 10 cm)^q * (1 + b * exp(-gap / 2 cm))

"sunk" is how deep the lowest point is under the surface and "gap" its height above the hard floor. The numbers were
fitted to the forces of the particle mud in mud.py, for legs pulled through it at 0.15 to 2 m/s.
"""

import torch

# (C in N, p, q, b): runny mud, thick mud
FIT = {
    "ankle": {
        "forward": ((73.1, 0.64, 0.41, 0.0), (222.4, 0.52, 0.24, 0.0)),
        "side": ((104.8, 0.67, 0.34, 0.0), (278.3, 0.59, 0.17, 0.0)),
        "up": ((148.6, 0.52, 0.23, 0.0), (326.1, 0.71, 0.19, 0.0)),
        "down": ((117.1, 1.01, 0.13, 6.0), (366.5, 0.62, 0.19, 0.64)),
    },
    "knee": {
        "forward": ((14.1, 0.95, 1.78, 0.0), (41.1, 0.61, 1.75, 0.0)),
        "side": ((14.3, 0.81, 1.39, 0.0), (38.6, 0.52, 1.44, 0.0)),
        "up": ((2.3, 0.58, 2.17, 0.0), (6.4, 0.49, 2.2, 0.0)),
        "down": ((6.2, 0.44, 1.86, 3.34), (34.7, 0.0, 1.81, 1.36)),
    },
}
LINK_MASS = 3.0  # kg, limits how much one time step may slow a link down (as in mud.py)


def mud_force(link: str, share: float, height: torch.Tensor, velocity: torch.Tensor, forward: torch.Tensor,
              depth: torch.Tensor, thickness: torch.Tensor, dt: float,
              strength: torch.Tensor | float = 1.0) -> torch.Tensor:
    """Force on one point of a link in the world frame, N. All tensors have the shape (N,) or (N, 2 or 3).

    share: part of the link's force that this point carries; height: of the point above the hard floor;
    forward: horizontal unit vector the link points to; thickness: 0 is the runny mud, 1 the thick one; strength multiplies the forces.
    """
    sunk = depth - height
    gap = height.clamp(min=0.0)
    speed = velocity.norm(dim=1).clamp(min=1e-3)
    left = torch.stack((-forward[:, 1], forward[:, 0]), dim=1)
    parts = {
        "forward": (velocity[:, :2] * forward).sum(1),
        "side": (velocity[:, :2] * left).sum(1),
        "up": velocity[:, 2].clamp(min=0.0),
        "down": velocity[:, 2].clamp(max=0.0),
    }
    force = {}
    for name, part in parts.items():
        (c0, *runny), (c1, *thick) = FIT[link][name]
        c = strength * c0 * (c1 / c0) ** thickness
        p, q, b = (a + (t - a) * thickness for a, t in zip(runny, thick))
        size = share * c * speed**p * (sunk.clamp(min=1e-3) / 0.1) ** q * (1 + b * torch.exp(-gap / 0.02))
        drag = size / speed
        drag = drag / (1 + drag * dt / (share * LINK_MASS))  # implicit step: drag can stop a link, never reverse it
        force[name] = -drag * part * (sunk > 0)
    horizontal = force["forward"][:, None] * forward + force["side"][:, None] * left
    return torch.cat((horizontal, (force["up"] + force["down"])[:, None]), dim=1)
