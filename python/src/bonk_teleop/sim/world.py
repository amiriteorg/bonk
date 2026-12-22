from __future__ import annotations

import mujoco
import numpy as np

from ..geometry import look_at, mat_to_quat
from ..teleop import Limits, Target
from .ik import IK
from .robots import Robot, load, to_unit
from .tasks import Task

SCENE = """
<mujoco model="bonk-teleop">
  <compiler angle="radian"/>
  <option timestep="0.0016666666666667" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <size memory="64M"/>
  <visual>
    <global offwidth="640" offheight="480"/>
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
    <camera name="front" pos="{eye}" quat="{quat}" fovy="36"/>
    <site name="mount"/>
    {bodies}
  </worldbody>
</mujoco>
"""


class World:
    """A robot arm at a table with one task, driven by end-effector targets."""

    CONTROL_DT = 1 / 120
    # Fingertips pressed into the table cannot open or close, so they stop just above it.
    CLEARANCE = 0.002

    def __init__(self, robot: Robot, task_type: type[Task], seed: int | None = None):
        self.robot, self.task = robot, task_type(robot.center, robot.size)
        s, cx = robot.size, robot.center[0]
        # Beside and behind the arm: "away from me" on the phone is "into the picture".
        eye, look = np.array([cx - 0.62 * s, -0.95 * s, 0.68 * s]), np.array([cx + 0.02 * s, 0.03 * s, 0.05 * s])
        view = look_at(eye, look)
        self.forward = -view[:, 2] * [1, 1, 0]
        self.forward /= np.linalg.norm(self.forward)
        fmt = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
        spec = mujoco.MjSpec.from_string(
            SCENE.format(
                cx=cx, tx=0.75 * s, ty=0.6 * s, eye=fmt(eye), quat=fmt(mat_to_quat(view)), bodies=self.task.bodies()
            )
        )
        arm = load(robot)
        for option in ("timestep", "iterations", "ls_iterations"):  # the scene's solver settings win
            setattr(arm.option, option, getattr(spec.option, option))
        spec.attach(arm, site=spec.site("mount"), prefix="robot/")
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.rng = np.random.default_rng(seed)

        joints = [m.joint(f"robot/{j}").id for j in robot.joints]
        self._qadr = m.jnt_qposadr[joints]
        self._grip_qadr = m.joint(f"robot/{robot.grip_joint}").qposadr[0]
        actuator_of = {m.actuator_trnid[i, 0]: i for i in range(m.nu) if m.actuator_trntype[i] == 0}
        self._act = [actuator_of[j] for j in joints]
        self._grip_act = m.actuator(f"robot/{robot.grip_actuator}").id
        self._tool = m.site("robot/tool").id
        self._fingers = {m.body(f"robot/{b}").id for b in robot.finger_bodies}
        self._table = m.geom("table").id
        self._finger_geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] in self._fingers and m.geom_contype[i]]
        self._finger_qadr = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_bodyid[j] in self._fingers]
        self._finger_qadr = [a for a in self._finger_qadr if a not in self._qadr]  # the SO-101's wrist carries a jaw
        self._robot_bodies = {i for i in range(m.nbody) if m.body(i).name.startswith("robot/")}
        self.ik = IK(m, self._tool, joints, robot.home, robot.rot_weight, robot.joint_speed)
        self.grip = 0.0
        self.substeps = max(1, round(self.CONTROL_DT / m.opt.timestep))
        self.limits = Limits(
            low=np.array([cx - 0.3 * s, -0.42 * s, 0.008]), high=np.array([cx + 0.28 * s, 0.42 * s, 0.55 * s]), speed=1.0 * s
        )
        self._renderer: mujoco.Renderer | None = None
        self.reset()

    # ---- control ----

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Randomise the task, park the arm, and return the tool pose."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.ik.q, self.grip = self.ik.home.copy(), 0.0
        d.qpos[self._qadr] = self.ik.q
        for j in range(m.njnt):  # both fingers of a parallel gripper start open
            if m.jnt_bodyid[j] in self._fingers and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                d.qpos[m.jnt_qposadr[j]] = self.robot.grip_qpos[0]
        d.qpos[self._grip_qadr] = self.robot.grip_qpos[0]
        self.task.reset(m, d, self.rng)
        self._command()
        for _ in range(int(0.6 / m.opt.timestep)):  # let everything settle
            mujoco.mj_step(m, d)
        return self.ik.forward()

    def _command(self) -> None:
        self.data.ctrl[self._act] = self.ik.q
        lo, hi = self.robot.grip_ctrl
        self.data.ctrl[self._grip_act] = lo + self.grip * (hi - lo)

    def _clearance(self) -> float:
        """How far the fingertips would be above their lowest allowed height, up to 5 cm."""
        near = (mujoco.mj_geomDistance(self.model, self.ik.data, g, self._table, 0.05, None) for g in self._finger_geoms)
        return min(near) - self.CLEARANCE

    def step(self, target: Target) -> None:
        """Advance CONTROL_DT seconds towards the target."""
        self.ik.data.qpos[self._finger_qadr] = self.data.qpos[self._finger_qadr]  # a jaw can swing down
        self.ik.solve_above(target.pos, target.rot, self.CONTROL_DT, self._clearance)
        self.grip = target.grip
        self._command()
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

    # ---- observation ----

    @property
    def names(self) -> list[str]:
        return [*(f"{j}.pos" for j in self.robot.joints), "gripper.pos"]

    def state(self) -> np.ndarray:
        """Measured joints in radians, then the gripper as 0 open .. 1 closed."""
        grip = to_unit(self.data.qpos[self._grip_qadr], self.robot.grip_qpos)
        return np.append(self.data.qpos[self._qadr], grip).astype(np.float32)

    def action(self) -> np.ndarray:
        """Commanded joints and gripper, in the same units as `state`."""
        return np.append(self.ik.q, self.grip).astype(np.float32)

    def tool_pose(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        return d.site_xpos[self._tool].copy(), d.site_xmat[self._tool].reshape(3, 3).copy()

    def touching(self) -> bool:
        """A finger is in contact with something that is not the robot or the table."""
        m, d = self.model, self.data
        table = self._table
        for a, b in d.contact.geom[: d.ncon]:
            if a == table or b == table:
                continue
            ba, bb = (m.geom_bodyid[g] if g >= 0 else -1 for g in (a, b))
            if (ba in self._fingers) != (bb in self._fingers) and not {ba, bb} <= self._robot_bodies:
                return True
        return False

    def progress(self) -> float:
        return self.task.progress(self.model, self.data)

    def render(self, camera: str) -> np.ndarray:
        """480x640 RGB. Call from one thread only."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera="robot/wrist" if camera == "wrist" else camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
