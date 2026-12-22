from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np

from ..geometry import mat_to_rotvec


class IK:
    """Damped least squares on a private copy of the robot.

    It integrates its own commanded joints instead of the measured ones, so servo sag and
    contact forces do not feed back into the target.
    """

    def __init__(self, model: mujoco.MjModel, site: int, joints: list[int], home, rot_weight: float, speed: float):
        self.model, self.data, self.site = model, mujoco.MjData(model), site
        self.qadr = model.jnt_qposadr[joints]
        self.dadr = model.jnt_dofadr[joints]
        margin = 0.02
        self.low, self.high = model.jnt_range[joints, 0] + margin, model.jnt_range[joints, 1] - margin
        endless = ~model.jnt_limited[joints].astype(bool)
        self.low[endless], self.high[endless] = -np.inf, np.inf
        self.home, self.rot_weight, self.speed = np.array(home, float), rot_weight, speed
        self.q = self.home.copy()

    def forward(self, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qadr] = self.q if q is None else q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def solve_above(self, pos: np.ndarray, rot: np.ndarray, dt: float, clearance: Callable[[], float]) -> np.ndarray:
        """`solve`, then again a little higher while that leaves `clearance()` below zero. An arm
        at the end of its reach gives up some height for attitude, so once is not always enough."""
        start, lift = self.q.copy(), 0.0
        for _ in range(4):
            self.q = start.copy()
            self.solve(pos + [0, 0, lift], rot, dt)
            self.forward()
            if (gap := clearance()) >= -1e-4:
                break
            lift -= 1.5 * gap if lift else gap
        return self.q

    def solve(self, pos: np.ndarray, rot: np.ndarray, dt: float, iterations: int = 4) -> np.ndarray:
        """Joint positions one control step closer to the target pose."""
        start = self.q.copy()
        jac_p, jac_r = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        n = len(self.q)
        for _ in range(iterations):
            p, r = self.forward()
            error = np.concatenate([pos - p, self.rot_weight * mat_to_rotvec(rot @ r.T)])
            mujoco.mj_jacSite(self.model, self.data, jac_p, jac_r, self.site)
            j = np.vstack([jac_p[:, self.dadr], self.rot_weight * jac_r[:, self.dadr]])
            damping = 1e-4
            pinv = j.T @ np.linalg.inv(j @ j.T + damping * np.eye(6))
            null = np.eye(n) - pinv @ j
            step = pinv @ error + null @ (0.02 * (self.home - self.q))
            limit = self.speed * dt
            self.q = np.clip(self.q + step, np.maximum(self.low, start - limit), np.minimum(self.high, start + limit))
        return self.q
