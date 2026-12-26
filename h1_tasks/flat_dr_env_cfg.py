"""H1 on flat terrain with domain randomization.

The stock task already randomizes the torso mass (x0.8-1.25), adds observation noise and
pushes the robot (up to 0.5 m/s per axis every 10-15 s). This variant adds foot friction, torso centre
of mass and motor gains, and makes the pushes stronger. H1FlatDRDelayEnvCfg also delays the motor
commands. Rewards, observations and PPO are unchanged.
"""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab_tasks.core.velocity.config.h1.flat_env_cfg import H1FlatEnvCfg

from .delayed_actions import delayed_joint_pos

GROUND_FRICTION = 0.05


def let_feet_set_friction(cfg: H1FlatEnvCfg) -> None:
    """Make the robot's own friction decide the contact friction.

    MuJoCo-Warp uses max(foot, ground) and ignores the "multiply" combine mode. With the stock ground
    friction of 1.0 any foot friction below 1.0 has no effect, so the ground is made slippery instead.
    """
    material = cfg.scene.terrain.physics_material
    material.static_friction = GROUND_FRICTION
    material.dynamic_friction = GROUND_FRICTION
    cfg.sim.physics_material = material


def set_foot_friction(cfg: H1FlatEnvCfg, low: float, high: float) -> None:
    params = cfg.events.physics_material.params
    params["static_friction_range"] = (low, high)
    params["dynamic_friction_range"] = (low, high)


def motor_gains_event(low: float, high: float) -> EventTerm:
    """Scale the PD stiffness and damping of every joint."""
    return EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (low, high),
            "damping_distribution_params": (low, high),
            "operation": "scale",
            "distribution": "uniform",
        },
    )


@configclass
class H1FlatDREnvCfg(H1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        let_feet_set_friction(self)
        set_foot_friction(self, 0.3, 1.25)

        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "com_range": {"x": (-0.05, 0.05), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
            },
        )
        self.events.motor_gains = motor_gains_event(0.8, 1.2)

        self.events.push_robot.interval_range_s = (5.0, 10.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}


@configclass
class H1FlatDRDelayEnvCfg(H1FlatDREnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos = delayed_joint_pos(0, 8)  # 0-40 ms, constant within an episode
