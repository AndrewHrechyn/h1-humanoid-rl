"""H1 with a backpack on stairs and uneven ground, with and without a height map of the ground.

H1StairsEnvCfg adds the heights of 17 x 11 points around the robot to the observations. H1StairsBlindEnvCfg
is the same task without them, to show how much the map helps. Both are trained from scratch.
H1StairsWrongMapEnvCfg continues the first one with maps that are wrong in a different way for every robot.
H1StairsWrongMapSlopesEnvCfg does it with smaller errors and more uphill slopes.
"""

import isaaclab.terrains as terrain_gen
import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from .rough_env_cfg import UNEVEN_GROUND, H1RoughBlindEnvCfg
from .wrong_height_scan import wrong_height_scan

STEPS = {"step_height_range": (0.03, 0.20), "step_width": 0.3, "platform_width": 2.0, "border_width": 0.25}
SHARES = {"flat": 0.1, "small_bumps": 0.05, "large_bumps": 0.1, "blocks": 0.15, "downhill": 0.05, "uphill": 0.05}
STAIRS = UNEVEN_GROUND.replace(
    sub_terrains={
        **{name: UNEVEN_GROUND.sub_terrains[name].replace(proportion=share) for name, share in SHARES.items()},
        "stairs_down": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.25, **STEPS),
        "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.25, **STEPS),
    }
)


@configclass
class H1StairsBlindEnvCfg(H1RoughBlindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = STAIRS


@configclass
class H1StairsEnvCfg(H1StairsBlindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # the sensor of Isaac Lab's rough H1 task: 1.6 x 1.0 m, a point every 10 cm, turning with the robot
        self.scene.height_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
            mesh_prim_paths=["/World/ground"],
            global_world_only=True,
            update_period=self.decimation * self.sim.dt,
        )
        self.observations.policy.height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=UniformNoiseCfg(n_min=-0.03, n_max=0.03),
            clip=(-1.0, 1.0),
        )


@configclass
class H1StairsWrongMapEnvCfg(H1StairsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        scan = self.observations.policy.height_scan
        scan.func = wrong_height_scan
        scan.params.update(
            max_offset=0.15,  # m
            max_delay=15,  # policy steps: 0.3 s
            max_lost=0.6,  # share of the points
            perfect_share=0.2,
            no_map_share=0.1,
        )


@configclass
class H1StairsWrongMapSlopesEnvCfg(H1StairsWrongMapEnvCfg):
    """Four times more uphill slopes, which the policies forgot in the longer training, and smaller map errors."""

    def __post_init__(self):
        super().__post_init__()
        shares = {"flat": 0.05, "large_bumps": 0.05, "blocks": 0.1, "uphill": 0.2}
        ground = STAIRS.sub_terrains
        self.scene.terrain.terrain_generator = STAIRS.replace(
            sub_terrains={**ground, **{name: ground[name].replace(proportion=share) for name, share in shares.items()}}
        )
        self.observations.policy.height_scan.params.update(max_offset=0.10, max_delay=10, perfect_share=0.4)
