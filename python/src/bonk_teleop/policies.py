"""Things that can drive instead of you: a script, a demonstration, or a trained network.

While one is running, taking hold of the arm takes over at once and letting go hands it back
(HG-DAgger, Kelly et al., 2019). In a recording, `teleop.clutch` is 1 on the frames you drove, so
the corrections can be trained on.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .demos import FPS, Demo, Replay, between
from .geometry import mat_to_rotvec, rotvec_to_mat
from .modes import Refused, Target


class Policy:
    name = title = about = ""
    cameras: tuple[str, ...] = ()  # views to be given to `observe`

    def begin(self, world) -> None:
        """Take over from wherever things are now."""

    def observe(self, state: np.ndarray, images: dict[str, np.ndarray]) -> None:
        """At 30 Hz, for policies that look."""

    def step(self, world) -> None:
        """Drive `world` for one control step."""
        raise NotImplementedError


class _Timed(Policy):
    """Follows a plan, and makes another if that did not work."""

    PATIENCE = 1.0  # seconds to wait for success at the end of a plan
    t, seconds = 0.0, 0.0

    def target(self, t: float) -> list[Target]:
        raise NotImplementedError

    def step(self, world) -> None:
        self.t += world.CONTROL_DT
        if self.t > self.seconds + self.PATIENCE and world.progress() < 1:
            self.begin(world)
        world.step(*self.target(min(self.t, self.seconds)))


class Script(_Timed):
    name, title = "script", "Script"
    about = "Knows where everything is and has a written plan for the task."

    def begin(self, world) -> None:
        from .demo import Waypoint, plan

        self.t = 0.0
        now = [(p, r, arm.grip) for (p, r), arm in zip(world.commanded(), world.arms)]
        self.paths = [[Waypoint(p, r, g, 0.0), *path] for (p, r, g), path in zip(now, plan(world))]
        self.seconds = max(sum(w.seconds for w in path) for path in self.paths)

    def target(self, t: float) -> list[Target]:
        out = []
        for path in self.paths:
            left, before = t, path[0]
            for after in path[1:]:
                if left < after.seconds:
                    u = left / after.seconds
                    u = u * u * (3 - 2 * u)
                    turn = rotvec_to_mat(u * mat_to_rotvec(after.rot @ before.rot.T))
                    at = before.pos + u * (after.pos - before.pos)
                    out.append(Target(at, turn @ before.rot, before.grip + u * (after.grip - before.grip), True))
                    break
                left, before = left - after.seconds, after
            else:
                out.append(Target(before.pos, before.rot, before.grip, True))
        return out


class Taught(_Timed):
    name, title = "taught", "Your demonstrations"
    about = "Bends the best match among your recordings to fit the scene as it is now."

    def __init__(self, demos: list[Demo]):
        if not demos:
            raise Refused("Record and save this task once first")
        self.demos = demos

    def begin(self, world) -> None:
        self.t = 0.0
        demo = min(self.demos, key=lambda d: self._distance(d, world))
        arm, start = world.arms[0], 0
        if len(world.arms) == 1 and arm.grip > 0.5 and arm.touching(world.data):
            start = demo.pieces(0)[0]  # already holding it
        self.replay = Replay(demo, world, start)
        self.seconds = (len(demo) - 1 - start) / FPS

    @staticmethod
    def _distance(demo: Demo, world) -> float:
        return sum(float(np.linalg.norm(p[0] - world.data.body(n).xpos)) for n, (p, _) in demo.bodies.items())

    def target(self, t: float) -> list[Target]:
        i = self.replay.start + t * FPS
        before, after = self.replay.targets(math.floor(i)), self.replay.targets(math.floor(i) + 1)
        return [between(a, b, i % 1) for a, b in zip(before, after)]


class Learned(Policy):
    """A policy trained with LeRobot on recordings made here. Needs `lerobot` installed."""

    name, title = "learned", "Trained policy"
    about = "A neural network that sees the two cameras and the joints, like a policy on a real arm."
    cameras = ("front", "wrist")

    def __init__(self, act: Callable[[np.ndarray, dict[str, np.ndarray]], np.ndarray], reset: Callable[[], None]):
        self._act, self._reset = act, reset

    @classmethod
    def load(cls, folder: Path) -> Learned:
        from .learn import load  # imports torch

        return cls(*load(folder))

    def begin(self, world) -> None:
        self._reset()
        self._from = self._to = world.action()
        self._k = 0

    def observe(self, state, images) -> None:
        self._from, self._to, self._k = self._to, self._act(state, images), 0

    def step(self, world) -> None:
        n = round(1 / FPS / world.CONTROL_DT)
        self._k = min(self._k + 1, n)
        world.play(self._from + self._k / n * (self._to - self._from))
