from __future__ import annotations

import copy
from dataclasses import replace

import mujoco
import numpy as np

from ..geometry import look_at, mat_to_quat
from ..teleop import Target
from .arm import Arm
from .robots import Robot, mount
from .room import TABLE_HEIGHT, Room
from .tasks import Task

SCENE = """
<mujoco model="bonk-teleop">
  <compiler angle="radian"/>
  <option timestep="0.0016666666666667" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <size memory="64M"/>
  <visual>
    <global offwidth="960" offheight="720"/>
    <headlight ambient=".35 .35 .35" diffuse=".35 .35 .35" specular="0 0 0"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".80 .84 .88" rgb2=".55 .60 .66" width="64" height="384"/>
    <material name="table" rgba=".78 .70 .60 1" specular=".1" shininess=".1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.8 1.8" dir="0.1 0.4 -1" diffuse=".7 .7 .7" castshadow="true"/>
    <geom name="table" type="box" size="{tx} {ty} 0.02" pos="{cx} 0 -0.02" material="table" friction="0.8 0.005 0.0001"/>
    {legs}
    <camera name="front" pos="{eye}" quat="{quat}" fovy="{fov}"/>
    {bodies}
  </worldbody>
</mujoco>
"""


SPREAD = 0.34  # of two arms, either side of the middle


class World:
    """One arm, or two side by side, at a table with one task, driven by end-effector targets."""

    CONTROL_DT = 1 / 120

    def __init__(self, robot: Robot, task_type: type[Task], seed: int | None = None, arms: int | None = None, room: Room | None = None):
        arms = arms or task_type.arms
        thing = getattr(task_type, "thing", None)
        if thing:
            if room is None:
                raise ValueError(f"{task_type.prompt!r} needs the scan it is in: add --room")
            room = room.without(thing)
        if arms == 2:
            robot = replace(robot, center=(robot.center[0], 0.0))
        self.robot, self.task = robot, task_type.for_robot(robot)
        s, cx = robot.size, robot.center[0]
        # Beside and behind the arm: "away from me" on the phone is "into the picture".
        eye, look = np.array([cx - 0.62 * s, -0.95 * s, 0.68 * s]), np.array([cx + 0.02 * s, 0.03 * s, 0.05 * s])
        if arms == 2:  # from behind, so that left is left
            eye, look = np.array([cx - 1.15 * s, 0, 1.0 * s]), np.array([cx + 0.05 * s, 0, 0.05 * s])
        fov = 36
        if robot.desk is not None:  # from a humanoid's own head
            eye, look, fov = np.array([0.13, 0, 0.62]), np.array([cx + 0.03, 0, 0.02]), 68
        view = look_at(eye, look)
        self.forward = -view[:, 2] * [1, 1, 0]
        self.forward /= np.linalg.norm(self.forward)
        tx, ty, mid, legs, spot = 0.75 * s, (0.6 if arms == 1 else 0.85) * s, cx, "", None
        if room:
            back, front = -0.2 * s if robot.desk is None else robot.desk, cx + 0.34 * s
            tx, ty, mid = (front - back) / 2, (0.45 if arms == 1 else 0.8) * s, (front + back) / 2
            standing = -robot.base[2] if robot.desk is not None else None
            spot = room.place((back if standing is None else -0.3, front), ty, 0.8 * s, eye, look, standing)
            tall = standing or TABLE_HEIGHT
            if spot.stand:
                legs = "".join(
                    f'<geom type="box" size=".02 .02 {tall / 2 - 0.02}" material="table" '
                    f'pos="{mid + a * (tx - 0.03)} {b * (ty - 0.03)} {-tall / 2 - 0.02}"/>'
                    for a in (-1, 1) for b in (-1, 1)
                )  # fmt: skip
        elif robot.desk is not None:
            front = cx + 0.75 * s
            tx, mid = (front - robot.desk) / 2, (front + robot.desk) / 2
        fmt = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
        spec = mujoco.MjSpec.from_string(
            SCENE.format(
                cx=mid, tx=tx, ty=ty, eye=fmt(eye), quat=fmt(mat_to_quat(view)), bodies=self.task.bodies(), legs=legs, fov=fov,
            )  # fmt: skip
        )
        sides = {"robot/": 0.0} if arms == 1 or robot.mirror else {"left/": SPREAD * s, "right/": -SPREAD * s}
        for prefix, y in sides.items():
            mount(spec, robot, (0, y, 0), prefix)
        if room:
            if not spot.stand:
                spec.geom("table").group = 3  # it is level with the scanned one, which is what you see
            clear = np.array([back, -ty, 0.004]), np.array([front, ty, 0.8 * s])
            room.furnish(spec, spot, clear, 1.3 * (front - back))
        self.task.finish(spec)
        self.splats = room.splats_for(spot, clear, self.task.small if thing else None) if room else None
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.rng = np.random.default_rng(seed)
        if robot.mirror:
            self.arms = [Arm(robot.side(x), m, "robot/", np.zeros(3), f"{x}/") for x in ("left", "right")[2 - arms :]]
        else:
            self.arms = [Arm(robot, m, prefix, np.array([0, y, 0])) for prefix, y in sides.items()]
        self.hold = [(m.jnt_qposadr[m.joint("robot/" + j).id], m.actuator("robot/" + j).id, angle) for j, angle in robot.hold]
        for arm in self.arms:
            arm.limits.low[1], arm.limits.high[1] = -0.42 * s, 0.42 * s
        self.room_sha = room.sha if room else ""
        self.substeps = max(1, round(self.CONTROL_DT / m.opt.timestep))
        self._renderer: mujoco.Renderer | None = None
        self._wide: mujoco.Renderer | None = None
        self.reset()

    # The first arm, which is the only one in most scenes.
    ik = property(lambda self: self.arms[0].ik)
    limits = property(lambda self: self.arms[0].limits)

    # ---- control ----

    def reset(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Randomise the task, park the arms, and return each tool's pose."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        for qadr, act, angle in self.hold:
            d.qpos[qadr] = d.ctrl[act] = angle
        for arm in self.arms:
            arm.reset(d)
        self.task.reset(m, d, self.rng)
        for _ in range(int(0.6 / m.opt.timestep)):  # let everything settle
            mujoco.mj_step(m, d)
        return self.commanded()

    def save(self) -> tuple:
        """The whole situation, for `load`."""
        arms = [(arm.ik.q.copy(), arm.grip) for arm in self.arms]
        return copy.copy(self.data), self.model.body_pos.copy(), arms

    def load(self, saved: tuple) -> None:
        data, body_pos, arms = saved
        mujoco.mj_copyData(self.data, self.model, data)
        self.model.body_pos[:] = body_pos
        for arm, (q, grip) in zip(self.arms, arms):
            arm.ik.q, arm.grip = q.copy(), grip
        mujoco.mj_forward(self.model, self.data)

    def commanded(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Where each tool is being told to be."""
        return [arm.ik.forward() for arm in self.arms]

    def step(self, *targets: Target) -> None:
        """Advance CONTROL_DT seconds, each arm towards its target."""
        for arm, target in zip(self.arms, targets, strict=True):
            arm.follow(target, self.data, self.CONTROL_DT)
        self.advance()

    def play(self, action: np.ndarray) -> None:
        """Advance CONTROL_DT seconds with joint commands, in the units of `action()`."""
        for arm, a in zip(self.arms, np.split(np.asarray(action, float), len(self.arms))):
            arm.ik.q, arm.grip = np.clip(a[:-1], arm.ik.low, arm.ik.high), float(np.clip(a[-1], 0, 1))
            arm.command(self.data)
        self.advance()

    def advance(self) -> None:
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

    # ---- observation ----

    @property
    def names(self) -> list[str]:
        side = [""] if len(self.arms) == 1 else ["left_", "right_"]
        own = "" if self.robot.mirror else None  # a body's joints say which side they are on
        return [f"{p if own is None or j == 'gripper' else own}{j}.pos" for p, a in zip(side, self.arms) for j in (*a.robot.joints, "gripper")]

    def state(self) -> np.ndarray:
        """Each arm's measured joints in radians, then its gripper as 0 open .. 1 closed."""
        return np.concatenate([arm.state(self.data) for arm in self.arms]).astype(np.float32)

    def action(self) -> np.ndarray:
        """Commanded joints and grippers, in the same units as `state`."""
        return np.concatenate([arm.action() for arm in self.arms]).astype(np.float32)

    def touching(self) -> bool:
        return any(arm.touching(self.data) for arm in self.arms)

    def progress(self) -> float:
        return self.task.progress(self.model, self.data)

    def render(self, camera: str) -> np.ndarray:
        """480x640 RGB. Call from one thread only. In a scan the wrist views go without shadows on
        the table and objects, which take half the drawing time."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = not self.room_sha or camera == "front"
        self._renderer.update_scene(self.data, camera=self._camera(camera))
        return self._picture(self._renderer)

    def orbit(self, azimuth: float, elevation: float, distance: float, markers=()) -> np.ndarray:
        """720x960 RGB from a camera the viewer can turn. `markers` are (position, radius, rgba)
        balls that only exist in this picture. `distance` is in robot sizes."""
        if self._wide is None:
            self._wide = mujoco.Renderer(self.model, 720, 960)
        s, cam = self.robot.size, mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance * s
        cam.lookat[:] = self.robot.center[0] - 0.12 * s, 0, 0.16 * s
        self._wide.update_scene(self.data, camera=cam)
        scene = self._wide.scene
        for pos, radius, rgba in markers:
            if scene.ngeom < scene.maxgeom:
                geom = scene.geoms[scene.ngeom]
                size, turn = np.array([radius, 0, 0]), np.eye(3).ravel()
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, size, np.asarray(pos, float), turn, np.array(rgba, np.float32))
                scene.ngeom += 1
        return self._picture(self._wide)

    def _picture(self, renderer: mujoco.Renderer) -> np.ndarray:
        if not self.splats:
            return renderer.render()
        if hasattr(self.task, "pose"):
            self.splats.carry(*self.task.pose(self.data))
        return self.splats.render(renderer, self.model, self.data)

    def _camera(self, name: str) -> str:
        if name == "front":
            return name
        return self.arms[int(name == "right_wrist")].at_hand + "wrist"

    def close(self) -> None:
        for renderer in (self._renderer, self._wide):
            if renderer is not None:
                renderer.close()
        self._renderer = self._wide = None
        if self.splats:
            self.splats.close()
