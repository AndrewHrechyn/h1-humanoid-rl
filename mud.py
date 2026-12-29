"""Mud made of particles for H1 in plain MuJoCo.

The robot runs in MuJoCo on the CPU, the mud in Newton's implicit MPM solver on the GPU. They meet at the feet and
shins: the mud sees their shape and speed and gives back a force on each of them. Under the mud is a hard floor.
Several robots can walk at the same time, each through its own strip of mud, for almost the price of one.

Needs the Isaac Lab environment (newton and warp).
"""

from __future__ import annotations

import mujoco
import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM
from scipy.spatial import ConvexHull

from play_mujoco import ACTION_SCALE, CONTROL_DT, SIM_DT, H1, straight_ahead  # noqa: F401

wp.config.quiet = True

LINKS = [f"{side}_{link}_link" for side in ("left", "right") for link in ("ankle", "knee")]
MUDS = {"runny": (300.0, 100.0), "thick": (3000.0, 300.0)}  # yield stress in Pa, viscosity in Pa s
START, WIDTH = 0.8, 1.2  # where the strip of mud begins in front of the robot, and its width, m
MUD_DT = 0.005  # s
LINK_MASS = 3.0  # mass of a foot or shin as the mud feels it, kg; larger than the link because the leg is behind it
DENSITY = 1700.0  # kg/m3
PARKED = 50.0  # legs of robots that are done are moved this far up


def link_hull(model: mujoco.MjModel, body: int) -> tuple[np.ndarray, np.ndarray]:
    """Convex hull of the visible mesh of a link, in the frame of the link."""
    geom = next(g for g in range(model.ngeom)
                if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
    mesh, rot = model.geom_dataid[geom], np.zeros(9)
    points = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]]
    mujoco.mju_quat2Mat(rot, model.geom_quat[geom])
    points = points @ rot.reshape(3, 3).T + model.geom_pos[geom]
    hull = ConvexHull(points)
    new_index = {old: new for new, old in enumerate(hull.vertices)}
    faces = np.array([[new_index[v] for v in face] for face in hull.simplices])
    points = points[hull.vertices]
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    inward = np.sum(np.cross(b - a, c - a) * (a - points.mean(0)), axis=1) < 0
    faces[inward] = faces[inward][:, ::-1]
    return points, faces


class Mud:
    def __init__(self, robots: list[H1], depth: float, kind: str = "runny", length: float = 3.0,
                 voxel: float = 0.05, particles_per_cell: float = 2.5):
        self.robots, self.n = robots, 4 * len(robots)
        self.active = [True] * len(robots)
        self.lanes = np.arange(len(robots)) * (WIDTH + 1.0)  # sideways shift of each robot in the mud's world
        self.inertia = LINK_MASS * 0.08**2
        self.force, self.torque = np.zeros((self.n, 3)), np.zeros((self.n, 3))

        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        i = self.inertia
        for robot in robots:
            for name in LINKS:
                link = robot.model.body(name).id
                points, faces = link_hull(robot.model, link)
                body = builder.add_body(mass=LINK_MASS, com=wp.vec3(*map(float, robot.model.body_ipos[link])),
                                        inertia=wp.mat33(i, 0, 0, 0, i, 0, 0, 0, i), lock_inertia=True)
                mesh = newton.Mesh(points.astype(np.float32), faces.astype(np.int32).ravel(), compute_inertia=False)
                builder.add_shape_mesh(body, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5))
        self.add_ground(builder)
        self.add_mud(builder, depth, length, voxel, particles_per_cell)
        self.model = builder.finalize()
        # a fluid that does not flow below the yield stress, as the mud in Newton's multi-material example
        yield_stress, viscosity = MUDS[kind]
        mud = self.model.mpm
        mud.yield_pressure.fill_(1e10)
        mud.yield_stress.fill_(yield_stress)
        mud.tensile_yield_ratio.fill_(1.0)
        mud.friction.fill_(0.0)
        mud.viscosity.fill_(viscosity)

        config = SolverImplicitMPM.Config()
        config.voxel_size, config.grid_type, config.strain_basis = voxel, "sparse", "P0"
        config.max_iterations, config.tolerance, config.critical_fraction = 50, 1e-5, 0.0
        self.solver = SolverImplicitMPM(self.model, config=config)
        self.state = self.model.state()
        self.solver.setup_collider(body_q=self.state.body_q)
        self.collider_body = self.solver.collider_body_index.numpy()

    def add_ground(self, builder: newton.ModelBuilder) -> None:
        builder.add_ground_plane()

    def add_mud(self, builder: newton.ModelBuilder, depth: float, length: float, voxel: float,
                particles_per_cell: float) -> None:
        """One strip of mud in front of every robot."""
        size = np.array([length, WIDTH, depth])
        count = np.ceil(particles_per_cell * size / voxel).astype(int)
        cell = size / count
        for lane in self.lanes:
            corner = np.array([START, lane - WIDTH / 2, 0.0]) + cell / 2
            builder.add_particle_grid(
                pos=wp.vec3(*map(float, corner)), rot=wp.quat_identity(), vel=wp.vec3(0.0),
                dim_x=int(count[0]), dim_y=int(count[1]), dim_z=int(count[2]),
                cell_x=float(cell[0]), cell_y=float(cell[1]), cell_z=float(cell[2]),
                mass=float(np.prod(cell) * DENSITY), jitter=float(cell.max() / 2), radius_mean=float(cell.max() / 2))

    def step(self) -> None:
        """Move the mud by MUD_DT and put its forces on the legs of the robots."""
        pose, speed = np.zeros((self.n, 7), np.float32), np.zeros((self.n, 6), np.float32)
        centre, velocity = np.zeros((self.n, 3)), np.zeros(6)
        pose[:, 6] = 1
        pose[:, 2] = PARKED
        for r, robot in enumerate(self.robots):
            if not self.active[r]:
                continue
            data, shift = robot.data, np.array([0.0, self.lanes[r], 0.0])
            for k, name in enumerate(LINKS, start=4 * r):
                link = robot.model.body(name).id
                pose[k, :3], pose[k, 3:] = data.xpos[link] + shift, data.xquat[link][[1, 2, 3, 0]]
                centre[k] = data.xipos[link] + shift
                mujoco.mj_objectVelocity(robot.model, data, mujoco.mjtObj.mjOBJ_BODY, link, velocity, 0)
                # the solver needs the speed the link would have without the mud
                speed[k, :3] = velocity[3:] - MUD_DT * self.force[k] / LINK_MASS
                speed[k, 3:] = velocity[:3] - MUD_DT * self.torque[k] / self.inertia
        self.state.body_q.assign(pose)
        self.state.body_qd.assign(speed)
        self.solver.step(self.state, self.state, contacts=None, control=None, dt=MUD_DT)

        impulse, point, collider = (a.numpy() for a in self.solver.collect_collider_impulses(self.state))
        hit = (collider >= 0) & (collider < len(self.collider_body))
        force, point, body = impulse[hit] / MUD_DT, point[hit], self.collider_body[collider[hit]]
        force, point, body = force[body >= 0], point[body >= 0], body[body >= 0]
        self.force[:], self.torque[:] = 0, 0
        np.add.at(self.force, body, force)
        np.add.at(self.torque, body, np.cross(point - centre[body], force))
        for r, robot in enumerate(self.robots):
            for k, name in enumerate(LINKS, start=4 * r):
                robot.data.xfrc_applied[robot.model.body(name).id] = [*self.force[k], *self.torque[k]]


def ground_mesh(height, x: np.ndarray, y: np.ndarray) -> newton.Mesh:
    """Closed mesh of the ground over the grid x, y; `height(x, y)` gives its top."""
    grid_x, grid_y = np.meshgrid(x, y, indexing="ij")
    top = np.stack([grid_x, grid_y, height(grid_x, grid_y)], -1).reshape(-1, 3)
    bottom = top.copy()
    bottom[:, 2] = min(-0.9, top[:, 2].min() - 0.5)
    below, ny = len(top), len(y)
    faces = []
    for i in range(len(x) - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            faces += [(a, b, c), (a, c, d), (a + below, c + below, b + below), (a + below, d + below, c + below)]
    last_x, last_y = (len(x) - 1) * ny, ny - 1
    for i in range(len(x) - 1):
        a, b = i * ny, (i + 1) * ny
        faces += [(a, a + below, b), (b, a + below, b + below)]
        a, b = a + last_y, b + last_y
        faces += [(a, b, a + below), (b, b + below, a + below)]
    for j in range(ny - 1):
        faces += [(j, j + 1, j + below), (j + 1, j + 1 + below, j + below)]
        a = last_x + j
        faces += [(a, a + below, a + 1), (a + 1, a + below, a + 1 + below)]
    return newton.Mesh(np.vstack([top, bottom]).astype(np.float32), np.array(faces, np.int32).ravel(),
                       compute_inertia=False)


class MudInPits(Mud):
    """Mud that fills pits in the ground of one robot. `points`: its particles, `size` apart; `x`, `y`: grid of the ground."""

    def __init__(self, robot: H1, kind: str, points: np.ndarray, size: float, x: np.ndarray, y: np.ndarray):
        self.points, self.size, self.x, self.y = points, size, x, y
        super().__init__([robot], 0.0, kind)

    def add_ground(self, builder: newton.ModelBuilder) -> None:
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5)
        builder.add_shape_mesh(-1, mesh=ground_mesh(self.robots[0].ground_height, self.x, self.y), cfg=cfg)

    def add_mud(self, builder: newton.ModelBuilder, *_) -> None:
        n = len(self.points)
        builder.add_particles(pos=[tuple(map(float, p)) for p in self.points], vel=[(0.0, 0.0, 0.0)] * n,
                              mass=[self.size**3 * DENSITY] * n, radius=[self.size / 2] * n)


def step(robots: list[H1], mud: Mud, commands: list[np.ndarray]) -> None:
    """H1.step() for several robots that share one mud simulation. Robots that are not active stand still."""
    active = [(r, c) for r, c, on in zip(robots, commands, mud.active) if on]
    targets = []
    for robot, command in active:
        obs = robot.observation(command).astype(np.float32)[None]
        robot.last_action = robot.policy.run(None, {"obs": obs})[0][0].astype(float)
        targets.append(robot.default + ACTION_SCALE * robot.last_action)
    for i in range(round(CONTROL_DT / SIM_DT)):
        if i % round(MUD_DT / SIM_DT) == 0:
            for robot, _ in active:
                mujoco.mj_forward(robot.model, robot.data)
            mud.step()
        for (robot, _), target in zip(active, targets):
            data = robot.data
            torque = robot.kp * (target - data.qpos[robot.qpos_ids]) - robot.kd * data.qvel[robot.qvel_ids]
            data.ctrl[robot.motor_ids] = np.clip(torque, -robot.torque_limit, robot.torque_limit)
            mujoco.mj_step(robot.model, data)
    for robot, _ in active:
        mujoco.mj_forward(robot.model, robot.data)
