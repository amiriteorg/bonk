from __future__ import annotations

import math
from collections import deque

import numpy as np

from .geometry import mat_to_rotvec, rotvec_to_mat


def _alpha(cutoff: float, dt: float) -> float:
    r = 2 * math.pi * cutoff * dt
    return r / (r + 1)


class PoseFilter:
    """One Euro filter on position and rotation: steady when still, no lag when fast."""

    def __init__(self, min_cutoff=2.0, pos_beta=30.0, rot_beta=6.0, d_cutoff=2.0):
        self.min_cutoff, self.pos_beta, self.rot_beta, self.d_cutoff = min_cutoff, pos_beta, rot_beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._t = None

    def __call__(self, t: float, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._t is None or t - self._t > 0.5:
            self._t, self._p, self._r = t, pos.copy(), rot.copy()
            self._v, self._w = np.zeros(3), np.zeros(3)
            return self._p, self._r
        dt = t - self._t
        if dt <= 0:
            return self._p, self._r
        self._t = t
        a_d = _alpha(self.d_cutoff, dt)
        step = mat_to_rotvec(rot @ self._r.T)
        self._v = self._v + a_d * ((pos - self._p) / dt - self._v)
        self._w = self._w + a_d * (step / dt - self._w)
        self._p = self._p + _alpha(self.min_cutoff + self.pos_beta * np.linalg.norm(self._v), dt) * (pos - self._p)
        self._r = rotvec_to_mat(_alpha(self.min_cutoff + self.rot_beta * np.linalg.norm(self._w), dt) * step) @ self._r
        return self._p, self._r


class ClockSync:
    """phone clock -> host clock, from ping round trips. The lowest-RTT ping of the last
    minute wins, because queueing delay only ever adds to a round trip."""

    def __init__(self, window: int = 60):
        self._pings: deque[tuple[float, float]] = deque(maxlen=window)
        self.offset: float | None = None  # host_time = phone_time + offset
        self.rtt = float("inf")

    def add(self, host_sent: float, phone: float, host_received: float) -> None:
        rtt = host_received - host_sent
        if rtt < 0:
            return
        self._pings.append((rtt, (host_sent + host_received) / 2 - phone))
        self.rtt, self.offset = min(self._pings)

    def to_host(self, phone_time: float) -> float | None:
        return None if self.offset is None else phone_time + self.offset
