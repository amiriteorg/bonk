from __future__ import annotations

import mujoco
import numpy as np

from ..geometry import look_at, mat_to_quat
from ..teleop import Target
from .arm import Arm
from .robots import Robot, mount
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
    {bodies}
  </worldbody>
</mujoco>
"""


SPREAD = 0.34  # of two arms, either side of the middle


class World:
    """One arm, or two side by side, at a table with one task, driven by end-effector targets."""

    CONTROL_DT = 1 / 120

    def __init__(self, robot: Robot, task_type: type[Task], seed: int | None = None, arms: int | None = None):
        arms = arms or task_type.arms
        self.robot, self.task = robot, task_type(robot.center, robot.size)
        s, cx = robot.size, robot.center[0]
        # Beside and behind the arm: "away from me" on the phone is "into the picture".
        eye, look = np.array([cx - 0.62 * s, -0.95 * s, 0.68 * s]), np.array([cx + 0.02 * s, 0.03 * s, 0.05 * s])
        if arms == 2:  # from behind, so that left is left
            eye, look = np.array([cx - 1.15 * s, 0, 1.0 * s]), np.array([cx + 0.05 * s, 0, 0.05 * s])
        view = look_at(eye, look)
        self.forward = -view[:, 2] * [1, 1, 0]
        self.forward /= np.linalg.norm(self.forward)
        fmt = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
        spec = mujoco.MjSpec.from_string(
            SCENE.format(
                cx=cx, tx=0.75 * s, ty=(0.6 if arms == 1 else 0.85) * s, eye=fmt(eye), quat=fmt(mat_to_quat(view)),
                bodies=self.task.bodies(),
            )  # fmt: skip
        )
        sides = {"robot/": 0.0} if arms == 1 else {"left/": SPREAD * s, "right/": -SPREAD * s}
        for prefix, y in sides.items():
            mount(spec, robot, (0, y, 0), prefix)
        self.model = m = spec.compile()
        self.data = mujoco.MjData(m)
        self.rng = np.random.default_rng(seed)
        self.arms = [Arm(robot, m, prefix, np.array([0, y, 0])) for prefix, y in sides.items()]
        for arm in self.arms:
            arm.limits.low[1], arm.limits.high[1] = -0.42 * s, 0.42 * s
        self.substeps = max(1, round(self.CONTROL_DT / m.opt.timestep))
        self._renderer: mujoco.Renderer | None = None
        self.reset()

    # The first arm, which is the only one in most scenes.
    ik = property(lambda self: self.arms[0].ik)
    limits = property(lambda self: self.arms[0].limits)

    # ---- control ----

    def reset(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Randomise the task, park the arms, and return each tool's pose."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        for arm in self.arms:
            arm.reset(d)
        self.task.reset(m, d, self.rng)
        for _ in range(int(0.6 / m.opt.timestep)):  # let everything settle
            mujoco.mj_step(m, d)
        return self.commanded()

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
        return [f"{p}{j}.pos" for p in side for j in (*self.robot.joints, "gripper")]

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
        """480x640 RGB. Call from one thread only."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera=self._camera(camera))
        return self._renderer.render()

    def _camera(self, name: str) -> str:
        if name == "wrist":
            return self.arms[0].prefix + "wrist"
        return name.replace("_wrist", "/wrist")

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
