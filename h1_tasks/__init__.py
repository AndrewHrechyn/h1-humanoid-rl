"""Project tasks built on top of Isaac Lab, registered through its ``--external_callback`` hook."""

from __future__ import annotations

import sys

import gymnasium as gym

ENV_CFGS = {
    "Isaac-Velocity-Flat-H1-DR": "flat_dr_env_cfg:H1FlatDREnvCfg",
    "Isaac-Velocity-Flat-H1-DR-Delay": "flat_dr_env_cfg:H1FlatDRDelayEnvCfg",
    "Isaac-Velocity-Flat-H1-Backpack": "backpack_env_cfg:H1BackpackEnvCfg",
    "Isaac-Velocity-Flat-H1-Backpack-Upright": "backpack_env_cfg:H1BackpackUprightEnvCfg",
    "Isaac-Velocity-Rough-H1-Blind": "rough_env_cfg:H1RoughBlindEnvCfg",
    "Isaac-Velocity-Mud-H1-Blind": "mud_env_cfg:H1MudEnvCfg",
    "Isaac-Velocity-Mud-H1-Blind-Downhill": "mud_env_cfg:H1MudDownhillEnvCfg",
    "Isaac-Velocity-Stairs-H1": "stairs_env_cfg:H1StairsEnvCfg",
    "Isaac-Velocity-Stairs-H1-Blind": "stairs_env_cfg:H1StairsBlindEnvCfg",
    "Isaac-Velocity-Stairs-H1-Wrong-Map": "stairs_env_cfg:H1StairsWrongMapEnvCfg",
    "Isaac-Velocity-Stairs-H1-Wrong-Map-Slopes": "stairs_env_cfg:H1StairsWrongMapSlopesEnvCfg",
}


def register() -> list[str]:
    """Register the project tasks. Isaac Lab expects the arguments left for Hydra in return."""
    for task, env_cfg in ENV_CFGS.items():
        if task in gym.registry:
            continue
        # stairs use the larger network of Isaac Lab's rough H1 task (512-256-128), all other tasks 128-128-128
        agent = "H1RoughPPORunnerCfg" if "Stairs" in task else "H1FlatPPORunnerCfg"
        gym.register(
            id=task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.{env_cfg}",
                "rsl_rl_cfg_entry_point": (
                    f"isaaclab_tasks.core.velocity.config.h1.agents.rsl_rl_ppo_cfg:{agent}"
                ),
                "default_agent": "rsl_rl",
            },
        )
    return sys.argv[1:]
