"""H1 on flat terrain with a backpack of unknown weight, on top of DR + delay.

The policy does not observe the weight. H1BackpackUprightEnvCfg also rewards straighter legs.
"""

import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from .backpack import add_backpack
from .flat_dr_env_cfg import H1FlatDRDelayEnvCfg


@configclass
class H1BackpackEnvCfg(H1FlatDRDelayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.backpack = EventTerm(
            func=add_backpack,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "mass_range": (0.0, 25.0),
                "empty_fraction": 0.2,
                # centre of mass of the load: badly packed backpacks are off-centre, high, low or far back
                "position_range": {"x": (-0.30, -0.12), "y": (-0.10, 0.10), "z": (0.08, 0.42)},
            },
        )
        # the stock task lets the robot stand in only 2% of the commands, so it barely learns to stand
        self.commands.base_velocity.rel_standing_envs = 0.2


@configclass
class H1BackpackUprightEnvCfg(H1BackpackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # pelvis height is about 1.04 m with straight legs and 0.9 m in the usual crouched gait
        self.rewards.base_height = RewTerm(func=mdp.base_height_l2, weight=-20.0, params={"target_height": 1.0})
        self.rewards.dof_torques_l2.weight = -5.0e-6
