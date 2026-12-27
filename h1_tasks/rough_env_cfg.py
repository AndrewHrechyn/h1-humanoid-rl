"""H1 with a backpack on uneven ground, without seeing it ("blind"), on top of the backpack task.

Observations, rewards and the network are those of the flat tasks: the robot can only feel the ground
through its own motion. Robots that walk far enough move on to harder terrain (Isaac Lab's curriculum).
"""

import isaaclab.terrains as terrain_gen
import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass

from .backpack_env_cfg import H1BackpackEnvCfg

SLOPE = {"slope_range": (0.0, 0.4), "platform_width": 2.0, "border_width": 0.25}
UNEVEN_GROUND = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,  # difficulty levels
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15),
        # the difficulty level does not change these two
        "small_bumps": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(-0.02, 0.02), noise_step=0.01, border_width=0.25
        ),
        "large_bumps": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15, noise_range=(-0.05, 0.05), noise_step=0.01, border_width=0.25
        ),
        "blocks": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.3, grid_width=0.45, grid_height_range=(0.01, 0.15), platform_width=2.0
        ),
        "downhill": terrain_gen.HfPyramidSlopedTerrainCfg(proportion=0.15, **SLOPE),
        "uphill": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(proportion=0.15, **SLOPE),
    },
)


@configclass
class H1RoughBlindEnvCfg(H1BackpackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = UNEVEN_GROUND
        self.scene.terrain.max_init_terrain_level = 3
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
        # uneven ground produces more contacts than a plane
        self.sim.physics.default.solver_cfg.njmax = 300
        self.sim.physics.default.solver_cfg.nconmax = 100
