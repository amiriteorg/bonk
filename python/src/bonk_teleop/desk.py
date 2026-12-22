"""Keyboard, mouse and gamepad on the dashboard, turned into the same pose samples a phone
sends, so every control mode, safety rule and recording works without a phone."""

from __future__ import annotations

import time

import numpy as np

from .geometry import mat_to_quat, rotvec_to_mat
from .protocol import PoseSample


class DeskHand:
    """An imaginary phone, held upright, that moves at the speed the keys ask for."""

    SPEED, TURN = 0.22, 1.2  # m/s and rad/s with a key held down
    SILENT_S = 0.3  # the page says something every 33 ms while a key is down

    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.pos, self.rot = np.zeros(3), np.eye(3)
        self.move, self.turn, self.grip, self.hold = np.zeros(3), np.zeros(3), 0.0, False
        self.meant = False
        self._speed, self._spin = np.zeros(3), np.zeros(3)
        self._at, self._t, self._seq = -np.inf, None, 0
        self.yaw = 0.0  # which way the operator is looking, so that forward stays into the picture

    def hear(self, message: dict) -> None:
        """`move` is right, up, forward and `turn` is pitch, yaw, roll, each -1..1."""
        vector = lambda key: np.clip(np.nan_to_num(np.array(message.get(key, [0, 0, 0]), float)), -1, 1)  # noqa: E731
        move, turn = vector("move"), vector("turn")
        if move.shape != (3,) or turn.shape != (3,):
            raise ValueError("move and turn have three numbers each")
        self.move, self.turn = move, turn
        self.grip = float(np.clip(float(message.get("grip", 0)), 0, 1))
        self.meant = bool(message.get("meant"))  # the grip was just pressed, not left over
        self.hold = bool(message.get("hold"))
        self._at = time.monotonic()

    @property
    def holding(self) -> bool:
        return self.hold and time.monotonic() - self._at < self.SILENT_S

    def sample(self, now: float) -> PoseSample:
        dt = 0.0 if self._t is None else min(max(now - self._t, 0.0), 0.05)
        self._t = now
        ease = min(dt / 0.06, 1.0)  # keys are on or off; hands are not
        on = self.holding
        self._speed += ease * (self.SPEED * self.move * on - self._speed)
        self._spin += ease * (self.TURN * self.turn * on - self._spin)
        right, up, forward = self._speed * dt
        look = rotvec_to_mat(np.array([0, self.yaw, 0]))
        self.pos = self.pos + look @ [right, up, -forward]
        pitch, yaw, roll = self._spin * dt
        self.rot = rotvec_to_mat(look @ [pitch, yaw, -roll]) @ self.rot
        self._seq += 1
        quat = np.roll(mat_to_quat(self.rot), -1)
        return PoseSample(self._seq, now, self.pos.copy(), quat, self.grip, np.zeros(3), on, True)
