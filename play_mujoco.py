"""Run a trained policy in plain MuJoCo: no Isaac Lab, no GPU (sim-to-sim transfer).

The robot model is Unitree's H1 from MuJoCo Menagerie, not the one used in training. It differs in the
foot contact shapes, the motor torque limits and the joint damping.

Needs: pip install mujoco onnxruntime numpy   (and imageio imageio-ffmpeg for --video)

Examples:
    python play_mujoco.py                                  # viewer; arrows = speed and turning, space = stop
    python play_mujoco.py --vx 0.8 --yaw 0.3
    python play_mujoco.py --headless --delay_ms 40         # only print the result
    python play_mujoco.py --backpack 10                    # carry 10 kg on the back
    python play_mujoco.py --terrain bumps --terrain_size 0.06
    python play_mujoco.py --video videos/h1_mujoco.mp4
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

import mujoco_terrain

PROJECT_DIR = Path(__file__).resolve().parent
SCENE = PROJECT_DIR / "assets" / "unitree_h1" / "scene.xml"

SIM_DT = 0.0025  # physics step, s
CONTROL_DT = 0.02  # the policy acts 50 times per second, as in training
ACTION_SCALE = 0.5

# Height map of the stairs policies: points around the torso, forward and left, m (same order as in Isaac Lab)
MAP_X, MAP_Y = (a.ravel() for a in np.meshgrid(np.linspace(-0.8, 0.8, 17), np.linspace(-0.5, 0.5, 11)))

# Joint order of the policy's inputs and outputs: (default angle, stiffness, damping), from params/env.yaml
LEG = {"hip_yaw": (0.0, 150, 5), "hip_roll": (0.0, 150, 5), "hip_pitch": (-0.28, 200, 5), "knee": (0.79, 200, 5),
       "ankle": (-0.52, 20, 4)}
ARM = {"shoulder_pitch": (0.28, 40, 10), "shoulder_roll": (0.0, 40, 10), "shoulder_yaw": (0.0, 40, 10),
       "elbow": (0.52, 40, 10)}
JOINTS = {
    **{f"left_{k}": v for k, v in LEG.items()},
    **{f"right_{k}": v for k, v in LEG.items()},
    "torso": (0.0, 200, 5),
    **{f"left_{k}": v for k, v in ARM.items()},
    **{f"right_{k}": v for k, v in ARM.items()},
}


@dataclass
class MapError:
    """What is wrong with the height map. All lengths in metres; the defaults are a perfect map."""

    noise: float = 0.0  # every point, new at every step: uniform within +- noise
    delay: float = 0.0  # the robot gets the map it should have had this many seconds ago
    shift: float = 0.0  # the whole map is moved horizontally by this distance, in a random direction per episode
    offset: float = 0.0  # the whole map is this much too high or too low, random sign per episode
    missing: float = 0.0  # share of the points that is lost in an episode; they read as level ground


class H1:
    """The robot in MuJoCo, with the same observations, actions and motor controller as in training."""

    def __init__(self, policy: Path, delay_ms: float = 0.0, friction: float = 1.0, backpack_kg: float = 0.0,
                 backpack_com: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 terrain: tuple[str, float] | None = None, terrain_seed: int = 0,
                 map_error: MapError | None = None, ground: np.ndarray | None = None):
        spec = mujoco.MjSpec.from_file(str(SCENE))
        if ground is not None:  # own height grid, in the format of mujoco_terrain.heights()
            terrain = ("own", 0.0)
        self.terrain = terrain
        self.map_error = map_error or MapError()
        self.map_rng = np.random.default_rng(0)  # separate, so that map errors do not change anything else
        self.ground = mujoco_terrain.heights(*terrain, terrain_seed) if terrain and ground is None else ground
        if terrain and terrain[0].startswith("stairs"):
            mujoco_terrain.add_stairs(spec, *terrain)
        elif terrain:
            mujoco_terrain.replace_floor(spec, self.ground)
        if backpack_kg > 0:
            # a rigid box fixed to the back; it adds weight but does not collide with anything
            pack = spec.body("torso_link").add_body(name="backpack", pos=[-0.2, 0, 0.25])
            pack.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.15, 0.2], mass=0,
                          contype=0, conaffinity=0, rgba=[0.9, 0.35, 0.1, 1])
            # the load may be packed off-centre; its inertia is that of the full box
            pack.explicitinertial = True
            pack.mass, pack.ipos = backpack_kg, backpack_com
            pack.inertia = [backpack_kg * i / 12 for i in (0.3**2 + 0.4**2, 0.2**2 + 0.4**2, 0.2**2 + 0.3**2)]
        self.model = spec.compile()
        self.model.opt.timestep = SIM_DT
        self.model.geom("floor").friction[0] = friction
        # contact friction is the larger of the two values, so the feet must not exceed the floor
        self.model.geom_friction[self.model.geom_bodyid != 0, 0] = min(friction, 1.0)
        self.data = mujoco.MjData(self.model)
        self.policy = ort.InferenceSession(str(policy), providers=["CPUExecutionProvider"])
        self.sees_ground = self.policy.get_inputs()[0].shape[1] > 69

        # look joints up by name, so nothing depends on the order inside the XML file
        joints = [self.model.joint(n) for n in JOINTS]
        self.qpos_ids = np.array([j.qposadr[0] for j in joints])
        self.qvel_ids = np.array([j.dofadr[0] for j in joints])
        self.motor_ids = np.array([self.model.actuator(n).id for n in JOINTS])
        self.torque_limit = self.model.actuator_ctrlrange[self.motor_ids, 1]
        self.default, self.kp, self.kd = np.array(list(JOINTS.values()), dtype=float).T
        self.pelvis_com = self.model.body("pelvis").ipos.copy()
        self.delay_steps = round(delay_ms / 1000 / SIM_DT)
        self.reset()

    def reset(self, joint_noise: np.ndarray | float = 0.0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = [0, 0, 1.05, 1, 0, 0, 0]
        self.data.qpos[self.qpos_ids] = self.default + joint_noise
        self.last_action = np.zeros(len(JOINTS))
        self.targets = deque([self.default] * (self.delay_steps + 1), maxlen=self.delay_steps + 1)
        mujoco.mj_forward(self.model, self.data)
        error, angle = self.map_error, self.map_rng.uniform(0, 2 * np.pi)
        self.map_shift = error.shift * np.array([np.cos(angle), np.sin(angle)])
        self.map_offset = error.offset * self.map_rng.choice([-1, 1])
        self.map_lost = self.map_rng.permutation(len(MAP_X)) < round(error.missing * len(MAP_X))
        self.maps: deque = deque(maxlen=round(error.delay / CONTROL_DT) + 1)

    def body_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """Linear velocity of the pelvis centre of mass and angular velocity, both in the pelvis frame."""
        rot = self.data.body("pelvis").xmat.reshape(3, 3)
        ang = self.data.qvel[3:6].copy()  # MuJoCo already gives it in the pelvis frame
        return rot.T @ self.data.qvel[:3] + np.cross(ang, self.pelvis_com), ang

    def observation(self, command: np.ndarray) -> np.ndarray:
        rot = self.data.body("pelvis").xmat.reshape(3, 3)
        lin, ang = self.body_velocity()
        return np.concatenate([
            lin,
            ang,
            rot.T @ [0, 0, -1],  # direction of gravity: tells the robot how it is tilted
            command,  # forward speed, sideways speed, turning speed
            self.data.qpos[self.qpos_ids] - self.default,
            self.data.qvel[self.qvel_ids],
            self.last_action,
            self.height_map() if self.sees_ground else [],
        ])

    def ground_height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.zeros_like(x) if self.terrain is None else mujoco_terrain.heights_at(*self.terrain, self.ground, x, y)

    def height_map(self) -> np.ndarray:
        """How far each point of the ground is below the torso frame, minus 0.5 m."""
        torso = self.data.body("torso_link")
        forward = torso.xmat[[0, 3]] / np.linalg.norm(torso.xmat[[0, 3]])  # heading, without tilt
        map_x, map_y = MAP_X + self.map_shift[0], MAP_Y + self.map_shift[1]
        x = torso.xpos[0] + forward[0] * map_x - forward[1] * map_y
        y = torso.xpos[1] + forward[1] * map_x + forward[0] * map_y
        ground = self.ground_height(x, y) + self.map_offset
        ground += self.map_rng.uniform(-1, 1, len(x)) * self.map_error.noise
        ground[self.map_lost] = self.ground_height(*torso.xpos[:2])
        self.maps.append(np.clip(torso.xpos[2] - ground - 0.5, -1, 1))
        return self.maps[0]  # the oldest one kept

    def step(self, command: np.ndarray) -> None:
        """One control step: ask the policy for joint targets, then let the motors track them."""
        obs = self.observation(command).astype(np.float32)[None]
        self.last_action = self.policy.run(None, {"obs": obs})[0][0].astype(float)
        target = self.default + ACTION_SCALE * self.last_action
        for _ in range(round(CONTROL_DT / SIM_DT)):
            self.targets.append(target)
            error = self.targets[0] - self.data.qpos[self.qpos_ids]
            torque = self.kp * error - self.kd * self.data.qvel[self.qvel_ids]
            self.data.ctrl[self.motor_ids] = np.clip(torque, -self.torque_limit, self.torque_limit)
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def fallen(self) -> bool:
        pelvis = self.data.body("pelvis")
        ground = self.ground_height(*pelvis.xpos[:2])
        return pelvis.xpos[2] - ground < 0.6 or pelvis.xmat[8] < 0.5


def straight_ahead(robot: H1, speed: float) -> np.ndarray:
    """Command that walks along the x axis and turns back to it."""
    rot = robot.data.body("pelvis").xmat
    yaw = np.arctan2(rot[3], rot[0])
    return np.array([speed, 0.0, np.clip(-4 * yaw - 6 * robot.data.qpos[1], -1, 1)])


def view(robot: H1, command: np.ndarray) -> None:
    import mujoco.viewer

    def on_key(key: int) -> None:
        change = {265: (0, 0.1), 264: (0, -0.1), 263: (2, 0.1), 262: (2, -0.1)}.get(key)  # up, down, left, right
        if change:
            command[change[0]] += change[1]
        elif key == 32:
            command[:] = 0
        command[0], command[2] = np.clip(command[0], 0, 1), np.clip(command[2], -1, 1)  # training range
        print(f"[CMD] forward {command[0]:.1f} m/s, turn {command[2]:+.1f} rad/s")

    with mujoco.viewer.launch_passive(robot.model, robot.data, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = robot.model.body("pelvis").id
        viewer.cam.distance = 4
        while viewer.is_running():
            start = time.perf_counter()
            robot.step(command)
            if robot.fallen():
                print("[INFO] The robot fell, starting again")
                robot.reset()
            viewer.sync()
            time.sleep(max(0.0, CONTROL_DT - (time.perf_counter() - start)))


def simulate(robot: H1, command: np.ndarray, seconds: float, video: Path | None = None) -> dict:
    """Run without a window. Speed errors skip the first 2 s, in which the robot accelerates."""
    renderer, frames, camera = None, [], mujoco.MjvCamera()
    if video:
        robot.model.vis.global_.offwidth, robot.model.vis.global_.offheight = 1280, 720
        renderer = mujoco.Renderer(robot.model, 720, 1280)
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = robot.model.body("pelvis").id
        camera.distance, camera.azimuth, camera.elevation = 4, 130, -15
    lin_err, yaw_err, fell_at = [], [], None
    for i in range(round(seconds / CONTROL_DT)):
        robot.step(command)
        t = (i + 1) * CONTROL_DT
        if renderer:
            renderer.update_scene(robot.data, camera)
            frames.append(renderer.render())
        if robot.fallen():
            fell_at = t
            break
        if t > 2:
            lin, ang = robot.body_velocity()
            lin_err.append(np.linalg.norm(lin[:2] - command[:2]))
            yaw_err.append(abs(ang[2] - command[2]))
    if video:
        import imageio

        video.parent.mkdir(exist_ok=True)
        imageio.mimsave(video, frames, fps=round(1 / CONTROL_DT), macro_block_size=8)
    return {
        "fell_at": fell_at,
        "distance": float(np.linalg.norm(robot.data.qpos[:2])),
        "speed_error": float(np.mean(lin_err)) if lin_err else None,
        "yaw_error": float(np.mean(yaw_err)) if yaw_err else None,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="run_4096_envs", help="run folder under ./checkpoints with exported/policy.onnx")
    p.add_argument("--vx", type=float, default=0.8, help="forward speed, m/s (trained: 0 to 1)")
    p.add_argument("--yaw", type=float, default=0.0, help="turning speed, rad/s (trained: -1 to 1)")
    p.add_argument("--friction", type=float, default=1.0, help="friction between the feet and the floor")
    p.add_argument("--delay_ms", type=float, default=0.0, help="delay of the motor commands, ms")
    p.add_argument("--backpack", type=float, default=0.0, help="weight of a backpack on the torso, kg")
    p.add_argument("--backpack_com", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "Z"),
                   help="shift of the load from the backpack's middle: forward, left, up, m")
    p.add_argument("--terrain", choices=list(mujoco_terrain.TERRAINS), default=None,
                   help="uneven ground instead of a flat floor: "
                        + "; ".join(f"{k}: {v}" for k, v in mujoco_terrain.TERRAINS.items()))
    p.add_argument("--terrain_size", type=float, default=0.06, help="how uneven the terrain is, see --terrain")
    p.add_argument("--seconds", type=float, default=20.0, help="length of a --headless or --video run")
    p.add_argument("--headless", action="store_true", help="no window, only print the result")
    p.add_argument("--video", type=Path, default=None, help="write an mp4 instead of opening a window")
    args = p.parse_args()

    policy = PROJECT_DIR / "checkpoints" / args.run / "exported" / "policy.onnx"
    if not policy.is_file():
        raise SystemExit(f"[ERROR] {policy} not found. Create it with: python export_onnx.py --run {args.run}")
    robot = H1(policy, args.delay_ms, args.friction, args.backpack, args.backpack_com,
               (args.terrain, args.terrain_size) if args.terrain else None)
    command = np.array([args.vx, 0.0, args.yaw])

    if not args.headless and not args.video:
        view(robot, command)
        return 0
    r = simulate(robot, command, args.seconds, args.video)
    print(f"[RESULT] {'walked ' + format(args.seconds, 'g') + ' s' if r['fell_at'] is None else 'FELL at ' + format(r['fell_at'], '.1f') + ' s'}, "
          f"{r['distance']:.1f} m from the start")
    if r["speed_error"] is not None:
        print(f"         mean error: speed {r['speed_error']:.3f} m/s, turning {r['yaw_error']:.3f} rad/s")
    if args.video:
        print(f"[DONE] Video saved: {args.video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
