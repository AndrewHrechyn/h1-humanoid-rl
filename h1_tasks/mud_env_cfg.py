"""H1 with a backpack on uneven ground, part of which is covered with mud, without seeing it.

Continues the policies of rough_env_cfg.py; observations, rewards and the network are the same. The mud lies on flat
tiles of the terrain and is made of forces on the feet and shins (mud_forces.py). Higher levels have deeper mud.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.terrains as terrain_gen
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from .delayed_actions import DelayedJointPositionAction, DelayedJointPositionActionCfg
from .mud_forces import mud_force
from .rough_env_cfg import UNEVEN_GROUND, H1RoughBlindEnvCfg

SHARES = {"flat": 0.05, "small_bumps": 0.05, "large_bumps": 0.1, "blocks": 0.25, "downhill": 0.1, "uphill": 0.15}
MUDDY_GROUND = UNEVEN_GROUND.replace(
    sub_terrains={
        **{name: UNEVEN_GROUND.sub_terrains[name].replace(proportion=share) for name, share in SHARES.items()},
        "mud": terrain_gen.MeshPlaneTerrainCfg(proportion=0.3),
    }
)
# points that feel the mud, in the frame of their link, and the part of the link's force that each one carries
POINTS = {"ankle": (((-0.065, 0.0, -0.07), 0.5), ((0.175, 0.0, -0.07), 0.5)), "knee": (((0.0, 0.0, -0.415), 1.0),)}


class MuddyJointPositionAction(DelayedJointPositionAction):
    """The delayed joint targets, plus the forces of the mud in every physics step."""

    cfg: MuddyJointPositionActionCfg

    def __init__(self, cfg: MuddyJointPositionActionCfg, env):
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        generator = terrain.cfg.terrain_generator
        # the generator gives every column of tiles one kind of ground, in the order of the shares
        shares = torch.tensor([t.proportion for t in generator.sub_terrains.values()])
        ends = (shares / shares.sum()).cumsum(0)
        columns = [int((c / generator.num_cols + 0.001 < ends).nonzero()[0]) for c in range(generator.num_cols)]
        names = list(generator.sub_terrains)
        self.muddy_column = torch.tensor([names[c] == "mud" for c in columns], device=self.device)
        self.terrain, self.levels, self.half_tile = terrain, generator.num_rows, generator.size[0] / 2
        self.links = {}
        for link in POINTS:
            ids, _ = self._asset.find_bodies([f"left_{link}_link", f"right_{link}_link"], preserve_order=True)
            self.links[link] = ids
        self.depth, self.thickness, self.strength, self.start = (torch.zeros(self.num_envs, device=self.device)
                                                                 for _ in range(4))
        self.dt = env.physics_dt
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None or isinstance(env_ids, slice) else env_ids
        rand = torch.rand(4, len(ids), device=self.device)
        muddy = self.muddy_column[self.terrain.terrain_types[ids]]
        self.depth[ids] = muddy * self.cfg.max_mud * (self.terrain.terrain_levels[ids] + rand[0]) / self.levels
        self.thickness[ids] = rand[1]
        low, high = self.cfg.mud_strength
        self.strength[ids] = low + (high - low) * rand[2]
        # half of the robots start on a dry spot and walk into the mud
        self.start[ids] = (4 * rand[3] - 2).clamp(min=0.0)

    def apply_actions(self):
        super().apply_actions()
        data, origin = self._asset.data, self.terrain.env_origins
        for link, bodies in self.links.items():
            for body in bodies:
                pos, quat = data.body_link_pos_w.torch[:, body], data.body_link_quat_w.torch[:, body]
                com = data.body_com_pos_w.torch[:, body]
                lin, ang = data.body_com_lin_vel_w.torch[:, body], data.body_com_ang_vel_w.torch[:, body]
                axis = torch.eye(3, device=self.device)
                forward = quat_apply(quat, axis[0].expand_as(pos))[:, :2]
                forward = forward / forward.norm(dim=1, keepdim=True).clamp(min=1e-3)
                total_force, total_torque = torch.zeros_like(pos), torch.zeros_like(pos)
                for point, share in POINTS[link]:
                    at = pos + quat_apply(quat, torch.tensor(point, device=self.device).expand_as(pos))
                    height = at[:, 2] - origin[:, 2]
                    away = at[:, :2] - origin[:, :2]
                    if link == "knee":  # the middle of the part that is in the mud
                        at = at + quat_apply(quat, axis[2].expand_as(pos)) * (self.depth - height).clamp(min=0)[:, None] / 2
                    velocity = lin + torch.cross(ang, at - com, dim=1)
                    force = mud_force(link, share, height, velocity, forward, self.depth, self.thickness, self.dt,
                                      self.strength)
                    inside = (away.norm(dim=1) >= self.start) & (away.abs().amax(1) < self.half_tile) & (self.depth > 0)
                    force = force * inside[:, None]
                    total_force += force
                    total_torque += torch.cross(at - com, force, dim=1)
                self._asset.instantaneous_wrench_composer.add_forces_and_torques_index(
                    forces=total_force[:, None], torques=total_torque[:, None], body_ids=[body], is_global=True)


@configclass
class MuddyJointPositionActionCfg(DelayedJointPositionActionCfg):
    class_type: type = MuddyJointPositionAction

    max_mud: float = 0.35
    """Depth of the mud at the highest level, m."""
    mud_strength: tuple[float, float] = (0.8, 1.8)
    """The forces are multiplied by a random factor; the formulas are a little weaker than the particle mud."""


@configclass
class H1MudEnvCfg(H1RoughBlindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = MUDDY_GROUND
        stock = self.actions.joint_pos
        self.actions.joint_pos = MuddyJointPositionActionCfg(
            asset_name=stock.asset_name, joint_names=stock.joint_names, scale=stock.scale,
            use_default_offset=stock.use_default_offset, min_delay=stock.min_delay, max_delay=stock.max_delay,
        )


@configclass
class H1MudDownhillEnvCfg(H1MudEnvCfg):
    """Twice as many downhill slopes, which the first mud policy got worse at, and less mud."""

    def __post_init__(self):
        super().__post_init__()
        ground = MUDDY_GROUND.sub_terrains
        self.scene.terrain.terrain_generator = MUDDY_GROUND.replace(
            sub_terrains={**ground, "downhill": ground["downhill"].replace(proportion=0.2),
                          "mud": ground["mud"].replace(proportion=0.2)}
        )
