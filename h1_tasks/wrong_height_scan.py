"""The height map of the stairs task with the errors a real one would have."""

from __future__ import annotations

import torch

import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg


class wrong_height_scan(ManagerTermBase):
    """Height scan with errors that are drawn for every robot at the start of an episode.

    The whole map is too high or too low, arrives late, and has lost points that read as level ground. Some
    robots get a perfect map and some get none (all points lost).
    """

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(cfg, env)
        self.pattern = env.scene.sensors[cfg.params["sensor_cfg"].name].cfg.pattern_cfg
        columns, rows = (round(s / self.pattern.resolution) + 1 for s in self.pattern.size)
        n, points = env.num_envs, rows * columns
        self.centre = points // 2  # the point right below the torso
        self.offset = torch.zeros(n, 1, device=env.device)
        self.delay = torch.zeros(n, dtype=torch.long, device=env.device)
        self.lost = torch.zeros(n, points, dtype=torch.bool, device=env.device)
        self.history = torch.zeros(cfg.params["max_delay"] + 1, n, points, device=env.device)
        self.now = 0
        self.fresh = torch.ones(n, dtype=torch.bool, device=env.device)
        self.reset()

    def reset(self, env_ids=None) -> None:
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None or isinstance(env_ids, slice) else env_ids
        n, p = len(ids), self.cfg.params
        kind = torch.rand(n, device=self.device)
        perfect, no_map = kind < p["perfect_share"], kind > 1 - p["no_map_share"]
        offset = (2 * torch.rand(n, 1, device=self.device) - 1) * p["max_offset"]
        offset[perfect] = 0
        delay = torch.randint(0, p["max_delay"] + 1, (n,), device=self.device)
        delay[perfect] = 0
        lost_share = torch.rand(n, 1, device=self.device) * p["max_lost"]
        lost_share[perfect], lost_share[no_map] = 0, 1
        self.offset[ids], self.delay[ids] = offset, delay
        self.lost[ids] = torch.rand(n, self.lost.shape[1], device=self.device) < lost_share
        self.fresh[ids] = True

    def __call__(self, env, sensor_cfg: SceneEntityCfg, max_offset: float, max_delay: int, max_lost: float,
                 perfect_share: float, no_map_share: float) -> torch.Tensor:
        scan = mdp.height_scan(env, sensor_cfg)
        wrong = torch.where(self.lost, scan[:, self.centre : self.centre + 1], scan - self.offset)
        self.now = (self.now + 1) % len(self.history)
        self.history[self.now] = wrong
        self.history[:, self.fresh] = wrong[self.fresh]  # nothing older exists right after a reset
        self.fresh[:] = False
        robots = torch.arange(self.num_envs, device=self.device)
        return self.history[(self.now - self.delay) % len(self.history), robots]
