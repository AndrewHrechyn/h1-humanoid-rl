"""A backpack of random weight on the robot's torso."""

from __future__ import annotations

import torch

BACKPACK_SIZE = (0.2, 0.3, 0.4)  # depth, width, height in m


def combine_bodies(m1, c1, i1, m2, c2, i2):
    """Mass, centre of mass and inertia (about it) of two bodies that are rigidly joined."""

    def about(mass, offset, inertia):  # parallel axis theorem
        eye = torch.eye(3, device=offset.device)
        outer = offset[:, :, None] * offset[:, None, :]
        return inertia + mass[:, None, None] * ((offset**2).sum(1)[:, None, None] * eye - outer)

    mass = m1 + m2
    com = (m1[:, None] * c1 + m2[:, None] * c2) / mass[:, None]
    return mass, com, about(m1, c1 - com, i1) + about(m2, c2 - com, i2)


def add_backpack(env, env_ids, asset_cfg, mass_range, empty_fraction, position_range) -> None:
    """Startup event: merge a box of random weight and position into the torso of every robot.

    Must run after the other events that change the torso's mass or centre of mass.
    """
    asset = env.scene[asset_cfg.name]
    body = asset_cfg.body_ids
    n, device = env.num_envs, env.device
    ids = torch.arange(n, device=device)

    pack_mass = torch.empty(n, device=device).uniform_(*mass_range)
    pack_mass[torch.rand(n, device=device) < empty_fraction] = 0.0
    low, high = torch.tensor([position_range[k] for k in "xyz"], device=device).T
    pack_pos = low + (high - low) * torch.rand(n, 3, device=device)
    x, y, z = BACKPACK_SIZE
    box = torch.diag(torch.tensor([y * y + z * z, x * x + z * z, x * x + y * y], device=device) / 12)

    mass, com, inertia = combine_bodies(
        asset.data.body_mass.torch[:, body].reshape(n).clone(),
        asset.data.body_com_pos_b.torch[:, body].reshape(n, 3).clone(),
        asset.data.body_inertia.torch[:, body].reshape(n, 3, 3).clone(),
        pack_mass, pack_pos, pack_mass[:, None, None] * box,
    )
    asset.set_masses_index(masses=mass.reshape(n, 1), body_ids=body, env_ids=ids)
    asset.set_coms_index(coms=com.reshape(n, 1, 3), body_ids=body, env_ids=ids)
    asset.set_inertias_index(inertias=inertia.reshape(n, 1, 9), body_ids=body, env_ids=ids)
