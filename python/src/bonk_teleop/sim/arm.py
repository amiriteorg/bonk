"""One robot arm in a compiled scene: its joints, its gripper, and the IK that drives them."""

from __future__ import annotations

import mujoco
import numpy as np

from ..teleop import Limits, Target
from .ik import IK
from .robots import Robot, to_unit


class Arm:
    # Fingertips pressed into the table cannot open or close, so they stop just above it.
    CLEARANCE = 0.002

    def __init__(self, robot: Robot, model: mujoco.MjModel, prefix: str, base: np.ndarray, hand: str = ""):
        self.robot, self.model, self.prefix, self.base = robot, model, prefix, base
        self.at_hand = prefix + hand  # its tool and camera
        m = model
        joints = [m.joint(prefix + j).id for j in robot.joints]
        self.qadr, self.dadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.grip_qadr = m.joint(prefix + robot.grip_joint).qposadr[0]
        actuator_of = {m.actuator_trnid[i, 0]: i for i in range(m.nu) if m.actuator_trntype[i] == 0}
        self.act = [actuator_of[j] for j in joints]
        self.grip_act = m.actuator(prefix + robot.grip_actuator).id
        self.tool = m.site(self.at_hand + "tool").id
        self.fingers = {m.body(prefix + b).id for b in robot.finger_bodies}
        self.table = m.geom("table").id
        self.finger_geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] in self.fingers and m.geom_contype[i]]
        self.bodies = {i for i in range(m.nbody) if m.body(i).name.startswith(prefix)}
        # Everything that moves with the gripper; the SO-101's wrist joint carries a jaw but is not one of these.
        self.gripper_qadr = [
            m.jnt_qposadr[j]
            for j in range(m.njnt)
            if m.jnt_bodyid[j] in self.bodies and j not in joints and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
        ]
        self.ik = IK(m, self.tool, joints, robot.home, robot.rot_weight, robot.joint_speed)
        self.grip = 0.0
        s, (cx, cy) = robot.size, robot.center
        self.limits = Limits(
            low=np.array([cx - 0.3 * s, cy - 0.42 * s, 0.008]),
            high=np.array([cx + 0.28 * s, cy + 0.42 * s, 0.55 * s]),
            speed=1.0 * s,
        )

    @property
    def view(self) -> np.ndarray:
        """Forward, up and right in the wrist camera's picture, as columns in the tool's frame."""
        d = self.ik.data
        self.ik.forward()
        mujoco.mj_camlight(self.model, d)
        tool = d.site_xmat[self.tool].reshape(3, 3)
        right = tool.T @ d.cam_xmat[self.model.camera(self.at_hand + "wrist").id].reshape(3, 3)[:, 0]
        forward = np.array([0.0, 0.0, 1.0])
        right = right - (right @ forward) * forward
        right /= np.linalg.norm(right)
        return np.column_stack([forward, np.cross(right, forward), right])

    def reset(self, data: mujoco.MjData) -> None:
        self.ik.q, self.grip = self.ik.home.copy(), 0.0
        data.qpos[self.qadr] = self.ik.q
        m, open_at = self.model, self.robot.grip_qpos[0]
        for j in range(m.njnt):  # both fingers of a parallel gripper start open
            if m.jnt_bodyid[j] in self.fingers and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                data.qpos[m.jnt_qposadr[j]] = np.clip(open_at, *m.jnt_range[j])
        data.qpos[self.grip_qadr] = open_at
        self.command(data)

    def command(self, data: mujoco.MjData) -> None:
        data.ctrl[self.act] = self.ik.q
        lo, hi = self.robot.grip_ctrl
        data.ctrl[self.grip_act] = lo + self.grip * (hi - lo)

    def _clearance(self) -> float:
        """How far the fingertips would be above their lowest allowed height, up to 5 cm."""
        near = (mujoco.mj_geomDistance(self.model, self.ik.data, g, self.table, 0.05, None) for g in self.finger_geoms)
        return min(near) - self.CLEARANCE

    def follow(self, target: Target, data: mujoco.MjData, dt: float) -> None:
        """Command the joints one control step closer to the target."""
        self.ik.data.qpos[self.gripper_qadr] = data.qpos[self.gripper_qadr]  # a jaw can swing down
        self.ik.solve_above(target.pos, target.rot, dt, self._clearance)
        self.grip = target.grip
        self.command(data)

    def state(self, data: mujoco.MjData) -> np.ndarray:
        """Measured joints in radians, then the gripper as 0 open .. 1 closed."""
        return np.append(data.qpos[self.qadr], to_unit(data.qpos[self.grip_qadr], self.robot.grip_qpos))

    def action(self) -> np.ndarray:
        """Commanded joints and gripper, in the same units as `state`."""
        return np.append(self.ik.q, self.grip)

    def tool_pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        return data.site_xpos[self.tool].copy(), data.site_xmat[self.tool].reshape(3, 3).copy()

    def touching(self, data: mujoco.MjData) -> bool:
        """A finger is in contact with something that is not this robot or the table."""
        body = self.model.geom_bodyid
        for a, b in data.contact.geom[: data.ncon]:
            if a < 0 or b < 0:  # a flex (cloth) on one side
                if (a if a >= 0 else b) >= 0 and body[max(a, b)] in self.fingers:
                    return True
            elif self.table not in (a, b):
                a_mine, b_mine = body[a] in self.bodies, body[b] in self.bodies
                if a_mine != b_mine and (body[a] in self.fingers or body[b] in self.fingers):
                    return True
        return False
