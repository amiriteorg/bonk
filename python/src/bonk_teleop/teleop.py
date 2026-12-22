"""Phone pose -> end-effector target. Pure maths and state, no I/O and no robot."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .filters import PoseFilter
from .geometry import mat_to_rotvec, quat_to_mat, rotvec_to_mat
from .modes import Mode, Target
from .protocol import PoseSample


@dataclass
class Limits:
    low: np.ndarray = field(default_factory=lambda: np.full(3, -np.inf))
    high: np.ndarray = field(default_factory=lambda: np.full(3, np.inf))
    speed: float = 1.0  # m/s
    turn_rate: float = 4.0  # rad/s


def phone_forward(rot: np.ndarray) -> np.ndarray:
    """Horizontal direction the operator faces, for a phone held anywhere between upright
    and flat: the top edge and the back camera swap roles as it tilts, so use their sum."""
    f = rot[:, 1] - rot[:, 2]
    f = np.array([f[0], 0.0, f[2]])
    n = np.linalg.norm(f)
    return np.array([0.0, 0.0, -1.0]) if n < 0.2 else f / n


class TeleopMapper:
    """Hold-to-move mapping.

    Pressing the clutch anchors the phone pose to the current target; the target then follows
    the phone's motion since that press. The phone sends absolute poses and the difference is
    taken here, so a lost packet costs one frame of latency and never accumulates as drift.

    The target freezes when the clutch opens, packets stop, or tracking degrades, and every
    resume re-anchors. That is the property that keeps a real arm safe: it never jumps.

    Between packets it carries on at the hand's speed, for BRIDGE_S at most. That turns 60 Hz
    poses into smooth motion, and covers the short stalls that Wi-Fi has.
    """

    BRIDGE_S = 0.08
    STALE_S = 0.15
    JUMP_M_S = 5.0  # faster than a hand moves: a tracking relocalisation

    def __init__(self, forward=(1.0, 0.0, 0.0), scale: float = 1.0, limits: Limits | None = None, mode: Mode | None = None):
        f = np.array([forward[0], forward[1], 0.0], float)
        self._robot_axes = self._axes(f / np.linalg.norm(f), np.array([0.0, 0.0, 1.0]))
        self.scale = scale
        self.mirror = False  # left for right, so one hand can drive two arms
        self.use(mode or Mode())
        self.limits = limits or Limits()
        self.filter = PoseFilter()
        self._align: np.ndarray | None = None  # phone world -> robot base
        self.source, self._aligns = "phone", {}
        self._anchor = None
        self._last: PoseSample | None = None
        self._last_t = None
        self._recent: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=4)  # this hold's last poses
        self._grip_synced = True
        self.target: Target | None = None

    @staticmethod
    def _axes(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
        return np.column_stack([forward, up, np.cross(forward, up)])

    def reset(self, pos: np.ndarray, rot: np.ndarray, grip: float = 0.0, sync_grip: bool = False) -> None:
        """Set the pose the next clutch press starts from (call at start and after a scene reset).

        With `sync_grip`, `grip` holds until the phone's gripper agrees with it, so the phone's
        old value does not close a gripper that was just opened. Send it `grip_message()`."""
        self.target = Target(np.array(pos, float), np.array(rot, float), grip, False, "released")
        self._anchor = None
        self._grip_synced = not sync_grip

    def grip_message(self) -> dict | None:
        """What to tell the phone while its gripper disagrees after a reset, else None."""
        return None if self._grip_synced else {"t": "grip", "value": self.target.grip}

    def trust_grip(self) -> None:
        """The operator has just asked for this grip, so it need not agree first."""
        self._grip_synced = True

    def _grip(self, sample: PoseSample) -> float:
        self._grip_synced = self._grip_synced or abs(sample.grip - self.target.grip) < 0.05
        return sample.grip if self._grip_synced else self.target.grip

    def _bridge(self, ahead: float) -> tuple[float, np.ndarray, np.ndarray]:
        """Where the hand is `ahead` seconds after its newest pose, at its recent speed."""
        (t0, p0, r0), (t, p, r) = self._recent[0], self._recent[-1]
        if t <= t0 or ahead <= 0:
            return t, p, r
        k = ahead / (t - t0)
        return t + ahead, p + k * (p - p0), rotvec_to_mat(k * mat_to_rotvec(r @ r0.T)) @ r

    def use(self, mode: Mode) -> None:
        """Change control mode. The arm stays where it is; a hold in progress starts afresh."""
        self.mode = mode
        self.mode.operator = self._robot_axes
        self._anchor = None

    def listen_to(self, source: str) -> None:
        """Take poses from another device. Each has its own idea of where forward is, and its own
        gripper value, which is ignored until it agrees with where the gripper is."""
        if source == self.source:
            return
        self._aligns[self.source] = self._align
        self.source, self._align = source, self._aligns.get(source)
        self._anchor = self._last = None
        self._recent.clear()
        self._grip_synced = self.target is None

    def align(self) -> None:
        """Take a new "forward" at the next clutch press."""
        self._align = None
        self._aligns.clear()
        self._anchor = None

    def step(self, sample: PoseSample | None, age: float, now: float) -> Target:
        """`age` is seconds since `sample` arrived; `now` is any monotonic clock."""
        if self.target is None:
            raise RuntimeError("call reset() with the robot's pose first")
        dt = 0.0 if self._last_t is None else min(max(now - self._last_t, 0.0), 0.1)
        self._last_t = now

        reason = ""
        if sample is None:
            reason = "no phone"
        elif age > self.STALE_S:
            reason = "signal lost"
        elif not sample.clutch:
            reason = "released"
        elif not sample.tracking:
            reason = "tracking lost"
        if reason:
            self._anchor = None
            self._recent.clear()
            # Still honour the gripper while the arm is parked, unless the link is down.
            grip = self._grip(sample) if reason in ("released", "tracking lost") else self.target.grip
            self.target = Target(self.target.pos, self.target.rot, grip, False, reason)
            self._last = sample
            return self.target

        rot = quat_to_mat(np.roll(sample.quat, 1))
        prev, self._last = self._last, sample
        if self._anchor is not None and prev is not None and sample.t > prev.t:
            if np.linalg.norm(sample.pos - prev.pos) / (sample.t - prev.t) > self.JUMP_M_S:
                self._anchor = None

        if self._anchor is None:
            self._recent.clear()
        if not self._recent or sample.t > self._recent[-1][0]:
            self._recent.append((sample.t, sample.pos, rot))

        if self._anchor is None:
            if self._align is None:
                # Keys move along fixed axes, however far they have turned the gripper.
                facing = np.eye(3) if self.source == "desk" else rot
                phone_axes = self._axes(phone_forward(facing), np.array([0.0, 1.0, 0.0]))
                self._align = self._robot_axes @ phone_axes.T
            self.filter.reset()
            p, r = self.filter(sample.t, sample.pos, rot)
            self._anchor = (p.copy(), r.copy())
            self.mode.begin(self.target.pos.copy(), self.target.rot.copy(), self._align @ r)

        p, r = self.filter(*self._bridge(min(age, self.BRIDGE_S)))
        p0, r0 = self._anchor
        a = self._align
        moved, turned = self.scale * a @ (p - p0), a @ (r @ r0.T) @ a.T
        if self.mirror:
            right = self._robot_axes[:, 2]
            flip = np.eye(3) - 2 * np.outer(right, right)
            moved, turned = flip @ moved, flip @ turned @ flip
        want_p, want_r = self.mode.want(moved, turned, self.target, dt)
        want_p = np.clip(want_p, self.limits.low, self.limits.high)

        dp = want_p - self.target.pos
        dist = np.linalg.norm(dp)
        if dist > self.limits.speed * dt:
            dp *= self.limits.speed * dt / dist
        dr = mat_to_rotvec(want_r @ self.target.rot.T)
        angle = np.linalg.norm(dr)
        if angle > self.limits.turn_rate * dt:
            dr *= self.limits.turn_rate * dt / angle
        self.target = Target(self.target.pos + dp, rotvec_to_mat(dr) @ self.target.rot, self._grip(sample), True)
        return self.target
