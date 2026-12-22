"""The things in a scan, to pick up: Bonk has already told them apart from the furniture
(docs/adr/0006-objects.md). Each becomes a task, "Put the mug in the tray".

A thing keeps the splats and the weight the scan gave it, and is taken out of where it was scanned.
Its solid shape is a stack of slices, each as wide as the splats at that height. The grip is across
wherever it is narrowest. Something too wide for the gripper is made smaller, and says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property

import mujoco
import numpy as np

from ..geometry import rotvec_to_mat
from ..modes import Goal
from .tasks import Task, tray

SMALLEST = 0.35  # of its real size; any smaller is a toy
LONGEST = 0.22  # of what a Panda can move about its table, in metres
ANGLES = np.radians(np.arange(0, 180, 7.5))
WAYS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])


@dataclass(frozen=True)
class Thing:
    """Something in a scan, with z up and the middle of its underside at zero."""

    id: int  # in the scan
    label: str
    mass: float  # kg
    corner: np.ndarray  # where its zero was in the scan, z up
    slices: tuple[tuple[float, float, np.ndarray], ...]  # from the bottom up: where each starts and ends, and its outline
    scale: float = 1.0

    @classmethod
    def seen(cls, id: int, label: str, mass: float, corner: np.ndarray, points: np.ndarray) -> Thing:
        """From points on its surface."""
        height = float(points[:, 2].max())
        ends = np.linspace(0, height, int(np.clip(round(height / 0.015), 1, 8)) + 1)
        outlines = []
        for low, high in zip(ends, ends[1:]):
            p = points[(points[:, 2] >= low - 0.004) & (points[:, 2] <= high + 0.004), :2]
            outlines.append(_outline(p) if len(p) >= 12 else None)
        known = [i for i, o in enumerate(outlines) if o is not None]
        if not known:
            return cls(id, label, mass, corner, ((0.0, height, _outline(points[:, :2])),))
        # A scanner rarely sees all the way down the sides, or all the way round. Where much of a
        # slice is missing, the sides are taken to go straight down from the one above.
        near = [outlines[min(known, key=lambda k: abs(k - i))] for i in range(len(outlines))]
        for i in reversed(range(len(near) - 1)):
            here, above = near[i], near[i + 1]
            if (np.ptp(here @ WAYS, 0) < 0.7 * np.ptp(above @ WAYS, 0)).any():
                near[i] = _corners(np.concatenate([here, above.mean(0) + 0.92 * (above - above.mean(0))]))
        return cls(id, label, mass, corner, tuple(zip(map(float, ends), map(float, ends[1:]), near)))

    @property
    def height(self) -> float:
        return self.slices[-1][1]

    @cached_property
    def _widths(self) -> np.ndarray:
        across = np.concatenate([o for _, _, o in self.slices]) @ WAYS
        return across.max(0) - across.min(0)

    @property
    def long(self) -> float:
        return float(self._widths.max())

    @property
    def narrow(self) -> float:
        return float(self._widths.min())

    def shrunk(self, scale: float) -> Thing:
        slices = tuple((low * scale, high * scale, o * scale) for low, high, o in self.slices)
        return replace(self, scale=scale, slices=slices, mass=self.mass * scale**3)

    def grip(self, reach: float) -> tuple[np.ndarray, float, float]:
        """Where to hold it from above with fingers this long: the point, the direction to close in
        as an angle, and how wide it is there."""
        z = max(self.height - min(0.6 * self.height, reach), min(0.012, 0.5 * self.height))
        above = [o for low, high, o in self.slices if high > z]
        ends = np.array([[(o @ WAYS).min(0), (o @ WAYS).max(0)] for o in above])
        low, high = ends[:, 0].min(0), ends[:, 1].max(0)
        best = int(np.argmin(high - low))
        way, side = WAYS[:, best], np.array([-WAYS[1, best], WAYS[0, best]])
        along = above[0] @ side
        at = (low[best] + high[best]) / 2 * way + (along.min() + along.max()) / 2 * side
        return np.array([*at, z]), float(ANGLES[best]), float(high[best] - low[best])


def _outline(p: np.ndarray) -> np.ndarray:
    """At most 48 corners around these points, leaving out strays, which have no others near them."""
    p = p[:: 1 + len(p) // 800]
    near = (((p[:, None] - p) ** 2).sum(2) < 0.012**2).sum(1) - 1
    if (near >= 4).mean() > 0.5:
        p = p[near >= 4]
    return _corners(p)


def _corners(p: np.ndarray) -> np.ndarray:
    return p[np.unique((p @ np.concatenate([WAYS, -WAYS], 1)).argmax(0))]


def fit(thing: Thing, robot) -> tuple[Thing, np.ndarray, float, float] | None:
    """The thing at a size this robot can handle, and how to hold it; None if there is none."""
    if thing.narrow < 0.25 * thing.height:
        return None  # a scrap of wall, which would not stand up
    reach = 0.045 * max(robot.size, 0.6)
    for scale in np.arange(1.0, SMALLEST - 1e-6, -0.01):
        small = thing.shrunk(round(float(scale), 2))
        at, angle, wide = small.grip(reach)
        if wide <= 0.8 * robot.opens and small.long <= LONGEST * max(robot.size, 0.5) and small.height <= 0.25 * max(robot.size, 0.5):
            return (small, at, angle, wide) if small.height >= 0.015 else None
    return None


class PickThing(Task):
    """Made for each thing in a scan by `Room.tasks`."""

    about = {0: (("thing", 180), ("tray", 0))}
    thing: Thing
    needs_room = True

    def __init__(self, center, size, robot):
        super().__init__(center, size)
        fitted = fit(self.thing, robot)
        if fitted is None:
            raise ValueError(f"The {self.thing.label} is not something {robot.title} can pick up, even made smaller")
        self.small, at, angle, self.wide = fitted
        # In the task, the thing is turned so that the fingers close along its y.
        self.turn = rotvec_to_mat(np.array([0, 0, math.pi / 2 - angle]))
        self.middle = np.array([*at[:2], self.small.height / 2])  # the body's origin, seen from the thing's
        self.up = float(at[2]) - self.small.height / 2
        self.tray = max(self.tray, 0.75 * self.small.long)  # turned any way, with room for the fingers
        # One jaw that swings towards one that does not: that one goes up against the thing.
        self.beside = max(self.wide / 2 - 0.0125, 0.0) if robot.hand_body in robot.finger_bodies else 0.0
        if self.small.scale < 1:
            self.remark = f"The {self.thing.label} is drawn at {self.small.scale:.0%} of its size, to fit this gripper."

    @classmethod
    def for_robot(cls, robot):
        return cls(robot.center, robot.size, robot)

    def bodies(self) -> str:
        return tray(self.cx, self.cy + 0.12 * self.s + self.tray, self.tray, 0.02 * self.s) + '<body name="thing"><freejoint name="thing"/></body>'

    def finish(self, spec: mujoco.MjSpec) -> None:
        body, parts = spec.body("thing"), self.small.slices
        area = [max(np.ptp(o[:, 0]) * np.ptp(o[:, 1]) * (high - low), 1e-9) for low, high, o in parts]
        for k, (low, high, o) in enumerate(parts):
            ring = np.concatenate([np.column_stack([o, np.full(len(o), z)]) for z in (low, high)])
            mesh = spec.add_mesh(name=f"thing{k}", uservert=((ring - self.middle) @ self.turn.T).ravel())
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, mass=max(self.small.mass, 0.005) * area[k] / sum(area),
                group=4, condim=4, friction=[1.2, 0.01, 0.001],
            )  # fmt: skip

    def pose(self, data) -> tuple[np.ndarray, np.ndarray]:
        """What takes the thing's own frame to the scene's, without the scale."""
        b = data.body("thing")
        rot = b.xmat.reshape(3, 3) @ self.turn
        return rot, b.xpos - rot @ self.middle

    def reset(self, model, data, rng) -> None:
        room = max(0.10 * self.s - 0.35 * self.small.long, 0.02 * self.s)
        x = self.cx + rng.uniform(-0.8, 0.8) * room
        y = self.cy - 0.09 * self.s + rng.uniform(-1, 1) * room
        self._place(model, data, "thing", x, y, self.small.height / 2 + 0.002, rng.uniform(-0.6, 0.6))

    def hold(self, data, rot: np.ndarray) -> Goal:
        """How to take it, for a gripper that is now turned like `rot`."""
        b = data.body("thing")
        way = b.xmat.reshape(3, 3)[:, 1]
        angle = math.atan2(way[1], way[0]) - math.atan2(rot[1, 1], rot[0, 1])
        r = rotvec_to_mat(np.array([0, 0, (angle + math.pi / 2) % math.pi - math.pi / 2])) @ rot
        return Goal(self.thing.label, b.xpos + [0, 0, self.up] + self.beside * r[:, 1] * [1, 1, 0], r)

    def goals(self, data, rot, holding):
        if holding:
            above = self.small.height / 2 + self.up + 0.06 * self.s
            return [Goal("tray", data.body("tray").xpos + [0, 0, above], near=0.02 * self.s)]
        return [self.hold(data, rot)]

    def progress(self, model, data) -> float:
        d = data.body("thing").xpos - data.body("tray").xpos
        low = max(self.small.height, self.small.long) / 2 + 0.015
        still = np.abs(data.joint("thing").qvel[:3]).max() < 0.05
        return float(max(abs(d[0]), abs(d[1])) < 0.94 * self.tray and d[2] < low and still)
