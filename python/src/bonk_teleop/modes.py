"""Control modes: what the hand's motion since the hold began means for the gripper.

`TeleopMapper` owns everything that keeps an arm safe (hold to move, freezing, speed and
workspace limits), so a mode is only the interesting part and can be changed while driving.
The research each one comes from is listed in docs/LAB.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .geometry import mat_to_rotvec, rotvec_to_mat


@dataclass
class Target:
    pos: np.ndarray  # robot base frame, metres
    rot: np.ndarray  # 3x3
    grip: float  # 0 open, 1 closed
    active: bool  # True while the operator is driving
    reason: str = ""  # why not, when inactive


class Refused(ValueError):
    """The operator asked for something that cannot be done; the message is for them."""


class Mode:
    """Follow: the gripper does exactly what the hand does."""

    name, title = "follow", "Follow"
    about = "The gripper copies your hand."
    # Columns: the operator's forward, up and right, in the robot's frame. The mapper sets it.
    operator = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

    def begin(self, pos: np.ndarray, rot: np.ndarray, hand: np.ndarray) -> None:
        """A hold starts with the gripper here. `hand` is the phone's attitude in the robot's frame."""
        self.p0, self.r0 = pos, rot

    def want(self, moved: np.ndarray, turned: np.ndarray, now: Target, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """`moved` (metres) and `turned` (rotation) since the hold began, in the robot's frame."""
        return self.p0 + moved, turned @ self.r0


class Precise(Mode):
    """Slow hands are scaled down and fast ones are not, so one hold can cross the table and
    then thread a needle."""

    name, title = "precise", "Precise"
    about = "Slow movements become smaller still. Quick ones stay full size."
    SLOW, FAST, LEAST = 0.03, 0.20, 0.25  # m/s, m/s, and the scale at and below SLOW
    TURN = 4.0  # rad/s that count as 1 m/s

    def begin(self, pos, rot, hand) -> None:
        self.p, self.r, self.moved, self.turned = pos, rot, np.zeros(3), np.eye(3)
        self.speed = 0.0

    def want(self, moved, turned, now, dt):
        step, turn = moved - self.moved, mat_to_rotvec(turned @ self.turned.T)
        self.moved, self.turned = moved, turned
        if dt > 0:
            fresh = np.hypot(np.linalg.norm(step), np.linalg.norm(turn) / self.TURN) / dt
            self.speed += min(dt / 0.05, 1.0) * (fresh - self.speed)
        u = np.clip((self.speed - self.SLOW) / (self.FAST - self.SLOW), 0, 1)
        k = self.LEAST + (1 - self.LEAST) * u
        self.p, self.r = self.p + k * step, rotvec_to_mat(k * turn) @ self.r
        # Without this, pushing on past the edge of the workspace would have to be undone.
        if np.linalg.norm(self.p - now.pos) > 0.05:
            self.p = now.pos + (self.p - now.pos) * 0.05 / np.linalg.norm(self.p - now.pos)
        return self.p, self.r


class Drift(Mode):
    """The offset from where the hold began is a speed, like a joystick held in the air."""

    name, title = "drift", "Joystick"
    about = "Lean the phone away from where you grabbed it and the gripper keeps going that way."
    DEAD, GAIN = 0.012, 3.0  # metres, 1/s
    DEAD_TURN, GAIN_TURN = 0.12, 2.0

    def want(self, moved, turned, now, dt):
        p = now.pos + self._rate(moved, self.DEAD, self.GAIN) * dt
        return p, rotvec_to_mat(self._rate(mat_to_rotvec(turned), self.DEAD_TURN, self.GAIN_TURN) * dt) @ now.rot

    @staticmethod
    def _rate(v: np.ndarray, dead: float, gain: float) -> np.ndarray:
        n = np.linalg.norm(v)
        return np.zeros(3) if n <= dead else gain * (n - dead) / n * v


class Guide(Mode):
    """A virtual ruler: motion snaps to the axis it is mostly along, and the gripper only turns
    when it is clearly turned."""

    name, title = "guide", "Straight lines"
    about = "Moves along one axis at a time and keeps the gripper level. Good for stacking and inserting."
    TURN = 0.35  # rad before turning is taken to be meant

    def begin(self, pos, rot, hand) -> None:
        super().begin(pos, rot, hand)
        self.corner, self.axis, self.turn0 = np.zeros(3), None, None

    def want(self, moved, turned, now, dt):
        d = moved - self.corner
        biggest = int(np.argmax(np.abs(d)))
        if self.axis is None:
            if abs(d[biggest]) > 0.01:
                self.axis, self.corner = biggest, moved.copy()
                d = np.zeros(3)
        elif biggest != self.axis and abs(d[biggest]) > 0.02 + 0.5 * abs(d[self.axis]):
            # Turn a corner: what was done along the old axis stays, sideways wobble is forgotten.
            self.p0 = self.p0 + d[self.axis] * np.eye(3)[self.axis]
            self.corner, self.axis = moved.copy(), biggest
            d = np.zeros(3)
        p = self.p0 if self.axis is None else self.p0 + d[self.axis] * np.eye(3)[self.axis]
        if self.turn0 is None and np.linalg.norm(mat_to_rotvec(turned)) > self.TURN:
            self.turn0 = turned
        r = self.r0 if self.turn0 is None else turned @ self.turn0.T @ self.r0
        return p, r


class FirstPerson(Mode):
    """Motion is relative to the gripper, not to the room: pushing the phone away from you
    drives the gripper the way its own camera looks."""

    name, title = "tool", "First person"
    about = "Drive by the wrist camera: away from you means the way the gripper points."

    def __init__(self, view: np.ndarray | None = None):
        # Columns: forward, up and right in the wrist picture, in the tool's frame (z out, y across).
        self.view = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]) if view is None else view

    def begin(self, pos, rot, hand) -> None:
        super().begin(pos, rot, hand)
        self.to_tool = rot @ self.view @ self.operator.T

    def want(self, moved, turned, now, dt):
        m = self.to_tool
        return self.p0 + m @ moved, m @ turned @ m.T @ self.r0


@dataclass
class Goal:
    """Something the operator may be after: a pose for the gripper."""

    name: str
    pos: np.ndarray
    rot: np.ndarray | None = None  # None if any attitude will do
    near: float = 0.0  # metres off counts as there


class Assist(Mode):
    """Shared autonomy: works out which goal the hand is heading for, and as it becomes sure,
    steers the last part. You set the pace: it only bends the path your hand is taking, so
    letting it help cannot surprise you, and a firm pull away wins.

    Straight above a goal it is sure of there is a detent: small sideways movements are taken for
    misjudgement and absorbed. Moving away faster than SLIP for BREAK metres gets out of it."""

    name, title = "assist", "Assisted"
    about = "Guesses what you are reaching for and helps you line up. It only moves when you do."
    SURE = 25.0  # per metre of motion: how fast evidence builds up
    FORGET = 0.12  # metres of motion after which old evidence has faded
    RANGE = 0.22  # metres from the goal at which help begins
    MOST = 0.85  # share of the remaining error it may take out
    DETENT, SLIP, BREAK = 0.035, 0.06, 0.03  # metres, m/s, metres

    def __init__(self, goals: Callable[[], list[Goal]] = list):
        self.goals = goals
        self.belief: dict[str, float] = {}
        self.help = 0.0  # 0..1, for the display
        self.guess = ""

    def begin(self, pos, rot, hand) -> None:
        super().begin(pos, rot, hand)
        self.moved, self.turned = np.zeros(3), np.eye(3)
        self.p, self.r = pos, rot
        self.score: dict[str, float] = {}
        self.caught, self.pull = "", 0.0

    def _absorb(self, step: np.ndarray, goals: list[Goal], dt: float) -> np.ndarray:
        """The hand's step, less what the detent holds back."""
        goal = next((g for g in goals if g.name == self.caught), None)
        if goal is None:
            self.caught, self.pull = "", 0.0
            return step
        to = (goal.pos - self.p) * [1, 1, 0]
        side = step * [1, 1, 0]
        n = np.linalg.norm(to)
        away = side if n < 0.002 else min(side @ to, 0.0) / n**2 * to
        self.pull = max(self.pull + np.linalg.norm(away) - self.SLIP * dt, 0.0)
        if self.pull > self.BREAK:
            self.score[self.caught] = -10.0  # not this one, then
            self.caught, self.pull = "", 0.0
            return step
        return step - away

    def want(self, moved, turned, now, dt):
        step, turn = moved - self.moved, mat_to_rotvec(turned @ self.turned.T)
        self.moved, self.turned = moved, turned
        goals = self.goals()
        step = self._absorb(step, goals, dt)
        length = float(np.linalg.norm(step))
        fade = np.exp(-length / self.FORGET)
        score = {}
        for g in goals:
            # A hand heading for g gets closer by the whole length of each step it takes.
            gained = np.linalg.norm(g.pos - self.p) - np.linalg.norm(g.pos - self.p - step)
            score[g.name] = self.score.get(g.name, 0.0) * fade - self.SURE * (length - gained)
        self.score = score
        self.p, self.r = self.p + step, rotvec_to_mat(turn) @ self.r
        self.help, self.guess = 0.0, ""
        if goals:
            # Before there is evidence, nearer goals are likelier.
            raw = np.array([score[g.name] - 4.0 * np.linalg.norm(g.pos - self.p) for g in goals])
            p = np.exp(raw - raw.max())
            p /= p.sum()
            self.belief = {g.name: float(x) for g, x in zip(goals, p)}
            best = int(np.argmax(p))
            goal, sure = goals[best], float(p[best])
            if len(goals) == 1:  # nothing to compare with, so ask for evidence that it is wanted at all
                sure = float(np.exp(score[goal.name] / 2))
            to = goal.pos - self.p
            away = max(float(np.linalg.norm(to)) - goal.near, 0.0)
            self.help = self.MOST * np.clip((sure - 0.5) / 0.4, 0, 1) * np.clip(1.5 * (1 - away / self.RANGE), 0, 1)
            self.guess = goal.name if self.help > 0.05 else ""
            if self.help > 0.3 and goal.near < np.linalg.norm(to[:2]) < self.DETENT:
                self.caught = goal.name
            effort = length + np.linalg.norm(turn) * 0.05
            if length > 0 and away > 0 and step @ to >= -0.2 * length * np.linalg.norm(to):  # not while pulling away
                # Steer only. Moving along with the hand as well would carry it past the goal.
                aside = to - (to @ step) / length**2 * step
                self.p = self.p + min(self.help * effort / max(np.linalg.norm(aside), 0.02), 1.0) * aside
            if goal.rot is not None:
                share = min(self.help * effort / 0.05, 1.0) * self.help
                self.r = rotvec_to_mat(share * mat_to_rotvec(goal.rot @ self.r.T)) @ self.r
        if np.linalg.norm(self.p - now.pos) > 0.05:  # as in Precise
            self.p = now.pos + (self.p - now.pos) * 0.05 / np.linalg.norm(self.p - now.pos)
        return self.p, self.r


MODES: dict[str, type[Mode]] = {m.name: m for m in (Mode, Assist, Precise, Guide, Drift, FirstPerson)}
