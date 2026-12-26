"""Joint position action whose targets reach the motors with a delay."""

from __future__ import annotations

from collections.abc import Sequence

from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer


class DelayedJointPositionAction(JointPositionAction):
    """Each robot gets its own constant delay, redrawn at every reset."""

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._delay = DelayBuffer(
            cfg.max_delay, self.num_envs, self.device, min_lag=cfg.min_delay, hold_prob=1.0
        )

    def apply_actions(self):
        # called once per physics step, so the delay is counted in physics steps
        target = self._delay.compute(self.processed_actions)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._delay.reset(env_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction

    min_delay: int = 0
    """Smallest delay in physics steps (5 ms each)."""
    max_delay: int = 0
    """Largest delay in physics steps (5 ms each)."""


def delayed_joint_pos(min_delay: int, max_delay: int) -> DelayedJointPositionActionCfg:
    """The stock H1 action (all joints, scale 0.5, default pose offset) plus a delay."""
    return DelayedJointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True,
        min_delay=min_delay, max_delay=max_delay,
    )
