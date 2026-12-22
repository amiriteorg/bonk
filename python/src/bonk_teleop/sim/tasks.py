"""Table-top tasks. Each is a bit of MJCF, a randomised reset, and a success test."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..geometry import rotvec_to_mat
from ..modes import Goal

WALL = 'type="box" condim="4" friction="1.0 0.02 0.0001"'  # torsional friction, or a held cup swings


def _cup(name: str, radius: float, height: float, rgba: str, mass: float, wall: float = 0.0025, sides: int = 16) -> str:
    """An open cup from flat staves, because MuJoCo collides meshes as convex hulls."""
    half = radius * math.tan(math.pi / sides) + wall
    m = mass / (sides + 1)
    staves = "".join(
        f'<geom {WALL} size="{wall} {half} {height / 2}" mass="{m}" rgba="{rgba}" '
        f'pos="{radius * math.cos(a)} {radius * math.sin(a)} {height / 2}" euler="0 0 {a}"/>'
        for a in (2 * math.pi * i / sides for i in range(sides))
    )
    return (
        f'<body name="{name}"><freejoint name="{name}"/>{staves}'
        f'<geom type="cylinder" size="{radius} {wall}" pos="0 0 {wall}" mass="{m}" rgba="{rgba}"/></body>'
    )


def tray(x: float, y: float, half: float, h: float) -> str:
    walls = "".join(
        f'<geom type="box" size="{a} {b} {h}" pos="{dx} {dy} {h}" rgba=".25 .35 .55 1"/>'
        for a, b, dx, dy in (
            (half, 0.004, 0, half), (half, 0.004, 0, -half), (0.004, half, half, 0), (0.004, half, -half, 0),
        )  # fmt: skip
    )
    return (
        f'<body name="tray" pos="{x} {y} 0"><geom type="box" size="{half} {half} 0.002" '
        f'pos="0 0 0.002" rgba=".3 .42 .65 1"/>{walls}</body>'
    )


class Task:
    name: str
    prompt: str  # stored in the dataset as the language instruction
    remark = ""  # something to know about this task with this robot
    needs_room = False  # is it about something in a scan?

    def __init__(self, center: tuple[float, float], size: float):
        self.cx, self.cy, self.s = *center, size
        self.half = max(0.022 * size, 0.0125)  # of a cube; small arms do not have small jaws
        self.tray = max(0.08 * size, 0.03)  # half its width

    arms = 1

    @classmethod
    def for_robot(cls, robot) -> Task:
        return cls(robot.center, robot.size)

    def bodies(self) -> str:
        raise NotImplementedError

    def finish(self, spec: mujoco.MjSpec) -> None:
        """Add what is easier to add to a scene than to write in MJCF."""

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def progress(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """0..1; 1 is success."""
        raise NotImplementedError

    def goals(self, data: mujoco.MjData, rot: np.ndarray, holding: bool) -> list[Goal]:
        """Poses the operator may be steering a gripper towards, for assisted control. `rot` is
        the gripper's attitude now; `holding` is whether it has something in it."""
        return []

    # What each arm's motion is about: until its gripper closes, the first thing, and then the
    # second. With each, the turn in degrees after which it looks the same (0: turns do not
    # matter). "" is something fixed. demos.py uses this to reuse demonstrations.
    about: dict[int, tuple[tuple[str, float], ...]] = {}

    def _on(self, data, body: str, rot: np.ndarray, up: float = 0.0) -> Goal:
        """Gripping an upright square thing: fingers flat against whichever faces are nearest."""
        b = data.body(body)
        return Goal(body, b.xpos + [0, 0, up], square_to(b.xmat.reshape(3, 3), rot))

    def _place(self, model, data, name: str, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        adr = model.joint(name).qposadr[0]
        data.qpos[adr : adr + 7] = [x, y, z, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


class PickCube(Task):
    name, prompt = "cube", "Put the red cube in the tray"
    about = {0: (("cube", 90), ("tray", 0))}

    def bodies(self) -> str:
        s = self.s
        return tray(self.cx, self.cy + 0.12 * s + self.tray, self.tray, 0.02 * s) + _cube("cube", self.half, ".85 .16 .12 1")

    def reset(self, model, data, rng) -> None:
        x, y = self.cx + rng.uniform(-0.08, 0.08) * self.s, self.cy + rng.uniform(-0.18, 0.02) * self.s
        self._place(model, data, "cube", x, y, self.half, rng.uniform(-0.6, 0.6))

    def goals(self, data, rot, holding):
        if holding:
            return [Goal("tray", data.body("tray").xpos + [0, 0, 0.09 * self.s], near=0.02 * self.s)]
        return [self._on(data, "cube", rot)]

    def progress(self, model, data) -> float:
        d = data.body("cube").xpos - data.body("tray").xpos
        return float(max(abs(d[0]), abs(d[1])) < 0.94 * self.tray and d[2] < max(0.05 * self.s, self.half + 0.01))


def square_to(box: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """`rot`, turned about the vertical so that it lines up with the nearest side of `box`."""
    angle = math.atan2(box[1, 0], box[0, 0]) - math.atan2(rot[1, 1], rot[0, 1])
    return rotvec_to_mat(np.array([0, 0, (angle + math.pi / 4) % (math.pi / 2) - math.pi / 4])) @ rot


def _cube(name: str, half: float, rgba: str) -> str:
    return (
        f'<body name="{name}"><freejoint name="{name}"/><geom type="box" size="{half} {half} {half}" '
        f'mass="{0.08 * (half / 0.022) ** 3}" rgba="{rgba}" friction="1.2 0.01 0.001" condim="4"/></body>'
    )


class StackCubes(Task):
    name, prompt = "stack", "Put the red cube on top of the green cube"
    about = {0: (("red", 90), ("green", 90))}

    def bodies(self) -> str:
        return _cube("red", self.half, ".85 .16 .12 1") + _cube("green", self.half * 1.15, ".2 .62 .3 1")

    def reset(self, model, data, rng) -> None:
        s = self.s
        x, y = self.cx + rng.uniform(-0.08, 0.08, 2) * s, self.cy + np.array([rng.uniform(-0.18, -0.08), rng.uniform(0.08, 0.18)]) * s
        self._place(model, data, "red", x[0], y[0], self.half, rng.uniform(-0.6, 0.6))
        self._place(model, data, "green", x[1], y[1], self.half * 1.15, rng.uniform(-0.6, 0.6))

    def goals(self, data, rot, holding):
        return [self._on(data, "green", rot, 2.2 * self.half)] if holding else [self._on(data, "red", rot)]

    def progress(self, model, data) -> float:
        d = data.body("red").xpos - data.body("green").xpos
        level = abs(d[2] - 2.15 * self.half) < 0.2 * self.half
        still = np.abs(data.joint("red").qvel[:3]).max() < 0.05
        return float(level and still and max(abs(d[0]), abs(d[1])) < self.half)


class InsertPeg(Task):
    """The classic precision task: 2.5 mm to spare on each side."""

    name, prompt = "insert", "Put the peg in the hole"
    about = {0: (("peg", 90), ("socket", 0))}
    GAP = 0.0025

    def __init__(self, center, size):
        super().__init__(center, size)
        self.long = max(0.05 * size, 0.035)  # half the peg's length
        self.wide = max(0.013 * size, 0.009)

    def bodies(self) -> str:
        w, h, gap = self.wide, 0.55 * self.long, self.GAP
        inner, wall = w + gap, 0.6 * w + 0.004
        rim = "".join(
            f'<geom type="box" size="{a} {b} {h}" pos="{x} {y} {h}" rgba=".3 .42 .65 1" friction="0.4 0.005 0.0001"/>'
            for a, b, x, y in (
                (wall, inner + 2 * wall, inner + wall, 0), (wall, inner + 2 * wall, -inner - wall, 0),
                (inner, wall, 0, inner + wall), (inner, wall, 0, -inner - wall),
            )  # fmt: skip
        )
        return (
            f'<body name="socket" pos="{self.cx} {self.cy + 0.15 * self.s} 0">{rim}</body>'
            f'<body name="peg"><freejoint name="peg"/><geom type="box" size="{w} {w} {self.long}" mass="0.05" '
            f'rgba=".95 .55 .15 1" friction="1.0 0.01 0.001" condim="4"/>'
            f'<geom type="box" size="{2 * w} {2 * w} 0.002" pos="0 0 {0.1 * self.long}" mass="0.005" '
            f'rgba=".95 .55 .15 1"/></body>'
        )

    def reset(self, model, data, rng) -> None:
        x, y = self.cx + rng.uniform(-0.08, 0.08) * self.s, self.cy + rng.uniform(-0.18, -0.06) * self.s
        self._place(model, data, "peg", x, y, self.long, rng.uniform(-0.3, 0.3))

    def goals(self, data, rot, holding):
        if holding:
            return [self._on(data, "socket", rot, 1.8 * self.long + 0.5 * self.long)]
        return [self._on(data, "peg", rot, 0.6 * self.long)]

    def progress(self, model, data) -> float:
        d = data.body("peg").xpos - data.body("socket").xpos
        upright = data.body("peg").xmat[8] > 0.97
        return float(upright and np.hypot(d[0], d[1]) < 2 * self.GAP and d[2] < 1.15 * self.long)


class OpenDrawer(Task):
    name, prompt = "drawer", "Open the drawer"
    about = {0: (("handle", 0),)}

    def bodies(self) -> str:
        s = self.s
        w, deep, h = 0.09 * s, 0.09 * s, 0.045 * s
        side = 'type="box" rgba=".72 .60 .46 1" friction="0.3 0.005 0.0001"'
        bar = max(0.007 * s, 0.005)
        return (
            f'<body name="cabinet" pos="{self.cx + 0.2 * s} {self.cy} 0">'
            f'<geom {side} size="{deep} {w + 0.012} 0.004" pos="0 0 {2 * h + 0.012}"/>'
            f'<geom {side} size="{deep} 0.005 {h + 0.004}" pos="0 {w + 0.008} {h + 0.004}"/>'
            f'<geom {side} size="{deep} 0.005 {h + 0.004}" pos="0 {-w - 0.008} {h + 0.004}"/>'
            f'<body name="drawer" pos="0 0 {h + 0.004}">'
            f'<joint name="drawer" type="slide" axis="-1 0 0" range="0 {0.15 * s}" damping="4" frictionloss="0.6"/>'
            f'<geom type="box" size="0.004 {w} {h * 0.9}" pos="{-deep} 0 0" mass="0.15" rgba=".85 .74 .58 1"/>'
            f'<geom type="box" size="{deep} {w} 0.003" pos="0 0 {-h * 0.8}" mass="0.15" rgba=".85 .74 .58 1"/>'
            f'<geom type="box" size="{0.035 * s} 0.004 {bar}" pos="{-deep - 0.035 * s} {0.06 * s} 0" mass="0.01" rgba=".3 .3 .33 1"/>'
            f'<geom type="box" size="{0.035 * s} 0.004 {bar}" pos="{-deep - 0.035 * s} {-0.06 * s} 0" mass="0.01" rgba=".3 .3 .33 1"/>'
            f'<body name="handle" pos="{-deep - 0.07 * s} 0 0"><geom type="box" size="{bar} {0.064 * s} {bar}" mass="0.03" '
            f'rgba=".3 .3 .33 1" friction="1.2 0.01 0.001" condim="4"/></body></body></body>'
        )

    def reset(self, model, data, rng) -> None:
        body = model.body("cabinet").id
        model.body_pos[body, 1] = self.cy + rng.uniform(-0.12, 0.12) * self.s

    def goals(self, data, rot, holding):
        if holding:
            return []
        across = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])  # fingers in front of and behind the bar
        if rot[0, 1] < 0:
            across = across * [-1, -1, 1]
        return [Goal("handle", data.body("handle").xpos.copy(), across)]

    def progress(self, model, data) -> float:
        return float(np.clip(data.joint("drawer").qpos[0] / (0.11 * self.s), 0, 1))


class HandOver(Task):
    """Neither arm can do it alone."""

    name, prompt = "handover", "Pass the stick from one hand to the other, and put it in the tray"
    arms = 2
    about = {0: (("", 0), ("tray", 0)), 1: (("stick", 180), ("", 0))}

    def bodies(self) -> str:
        s = self.s
        half, w = max(0.1 * s, 0.06), max(0.012 * s, 0.009)
        return (
            f'<body name="tray" pos="{self.cx} {self.cy + 0.33 * s} 0"><geom type="box" size="{0.09 * s} {0.09 * s} 0.002" '
            f'pos="0 0 0.002" rgba=".3 .42 .65 1"/></body>'
            f'<body name="stick"><freejoint name="stick"/><geom type="box" size="{w} {half} {w}" mass="0.03" '
            f'rgba=".95 .55 .15 1" friction="1.5 0.06 0.001" condim="4"/></body>'
        )

    def reset(self, model, data, rng) -> None:
        x, y = self.cx + rng.uniform(-0.05, 0.05) * self.s, self.cy - rng.uniform(0.27, 0.33) * self.s
        self._place(model, data, "stick", x, y, max(0.012 * self.s, 0.009), rng.uniform(-0.2, 0.2))

    def goals(self, data, rot, holding):
        return [] if holding else [Goal("stick", data.body("stick").xpos.copy())]

    def progress(self, model, data) -> float:
        d = data.body("stick").xpos - data.body("tray").xpos
        return float(max(abs(d[0]), abs(d[1])) < 0.09 * self.s and d[2] < 0.03 * self.s + 0.01)


class LiftPot(Task):
    name, prompt = "lift", "Lift the pot with both hands"
    arms = 2
    about = {0: (("pot", 0),), 1: (("pot", 0),)}

    def bodies(self) -> str:
        s = self.s
        half, h = 0.13 * s, 0.05 * s
        bar = max(0.014 * s, 0.009)
        walls = "".join(
            f'<geom type="box" size="{a} {b} {h}" pos="{x} {y} {h}" mass="0.02" rgba=".75 .2 .18 1"/>'
            for a, b, x, y in ((0.1 * s, 0.004, 0, half), (0.1 * s, 0.004, 0, -half), (0.004, half, 0.1 * s, 0), (0.004, half, -0.1 * s, 0))
        )
        ears = "".join(
            f'<body name="ear{i}" pos="0 {side * (half + 0.07 * s)} {1.6 * h}"><geom type="box" size="{0.05 * s} {bar} {bar}" mass="0.02" '
            f'rgba=".2 .2 .22 1" friction="1.4 0.02 0.001" condim="4"/>'
            f'<geom type="box" size="{bar} {0.035 * s} {bar}" pos="{0.05 * s} {-side * 0.035 * s} 0" mass="0.01" rgba=".2 .2 .22 1"/>'
            f'<geom type="box" size="{bar} {0.035 * s} {bar}" pos="{-0.05 * s} {-side * 0.035 * s} 0" mass="0.01" rgba=".2 .2 .22 1"/></body>'
            for i, side in enumerate((1, -1))
        )
        return (
            f'<body name="pot"><freejoint name="pot"/><geom type="box" size="{0.1 * s} {half} 0.003" pos="0 0 0.003" mass="0.05" '
            f'rgba=".75 .2 .18 1"/>{walls}{ears}</body>'
        )

    def reset(self, model, data, rng) -> None:
        x, y = self.cx + rng.uniform(-0.04, 0.04) * self.s, self.cy + rng.uniform(-0.03, 0.03) * self.s
        self._place(model, data, "pot", x, y, 0.001)

    def goals(self, data, rot, holding):
        return [] if holding else [self._on(data, f"ear{i}", rot) for i in (0, 1)]

    def progress(self, model, data) -> float:
        pot = data.body("pot")
        level = pot.xmat[8] > math.cos(math.radians(12))
        return float(np.clip(pot.xpos[2] / (0.1 * self.s), 0, 1)) if level else 0.0


class PourCoffee(Task):
    name, prompt = "pour", "Pour the coffee beans from the cup into the bowl"
    about = {0: (("cup", 0), ("bowl", 0))}
    BEANS = 40

    def bodies(self) -> str:
        s, r = self.s, 0.0055 * self.s
        beans = "".join(
            f'<body name="bean{i}"><freejoint name="bean{i}"/><geom type="ellipsoid" size="{r} {r} {r * 1.25}" '
            f'mass="0.0006" rgba=".28 .16 .09 1" friction="0.5 0.003 0.0008" condim="6" solref="0.008 1.2"/></body>'
            for i in range(self.BEANS)
        )
        bowl = _cup("bowl", 0.075 * s, 0.06 * s, ".85 .87 .9 1", 0.5)
        return _cup("cup", 0.03 * s, 0.09 * s, ".95 .55 .15 1", 0.08) + bowl + beans

    def reset(self, model, data, rng) -> None:
        s = self.s
        x, y = self.cx + rng.uniform(-0.05, 0.05) * s, self.cy + rng.uniform(-0.16, -0.08) * s
        self._place(model, data, "cup", x, y, 0.001)
        self._place(model, data, "bowl", self.cx, self.cy + 0.14 * s, 0.001)
        for i in range(self.BEANS):  # stacked in rings of 5; they settle before the episode starts
            a, layer = 2 * math.pi * (i % 5) / 5 + (i // 5) * 0.6, i // 5
            self._place(
                model, data, f"bean{i}", x + 0.015 * s * math.cos(a), y + 0.015 * s * math.sin(a), (0.012 + 0.0135 * layer) * s
            )  # fmt: skip

    def goals(self, data, rot, holding):
        if holding:
            return [Goal("bowl", data.body("bowl").xpos + [0, 0, 0.19 * self.s], near=0.04 * self.s)]
        return [Goal("cup", data.body("cup").xpos + [0, 0, 0.055 * self.s])]

    def progress(self, model, data) -> float:
        bowl = data.body("bowl")
        beans = np.array([data.body(f"bean{i}").xpos for i in range(self.BEANS)])
        local = (beans - bowl.xpos) @ bowl.xmat.reshape(3, 3)
        inside = (np.hypot(local[:, 0], local[:, 1]) < 0.075 * self.s) & (local[:, 2] > 0) & (local[:, 2] < 0.07 * self.s)
        return min(1.0, float(inside.mean()) / 0.8)  # 80% in the bowl counts as poured


class FoldTowel(Task):
    name, prompt = "towel", "Fold the towel in half"
    N = 11

    def bodies(self) -> str:
        spacing = 0.2 * self.s / (self.N - 1)
        return (
            f'<flexcomp name="towel" type="grid" dim="2" count="{self.N} {self.N} 1" spacing="{spacing} {spacing} 0.05" '
            f'pos="{self.cx} {self.cy} 0.012" radius="{min(0.004, 0.45 * spacing)}" mass="0.05" rgba=".2 .62 .6 1">'
            '<edge equality="true" damping="0.002"/>'
            '<contact condim="4" friction="1.2 0.01 0.001" selfcollide="none" solref="0.01 1"/>'
            "</flexcomp>"
        )

    def goals(self, data, rot, holding):
        v = self._vertices(data)
        mid = self.N // 2
        edges = {"near edge": v[mid, 0], "far edge": v[mid, -1], "left edge": v[0, mid], "right edge": v[-1, mid]}
        return [] if holding else [Goal(k, np.array(p)) for k, p in edges.items()]

    def _vertices(self, data) -> np.ndarray:
        return data.flexvert_xpos.reshape(self.N, self.N, 3)

    def reset(self, model, data, rng) -> None:
        pass  # qpos0 is the flat towel

    def progress(self, model, data) -> float:
        v = self._vertices(data)
        size = 0.2 * self.s
        best = 0.0
        for grid in (v, v.transpose(1, 0, 2)):
            gap = np.linalg.norm(grid[0, :, :2] - grid[-1, :, :2], axis=1).mean()  # one edge brought to the other
            lying = max(np.linalg.norm(edge[0] - edge[-1]) for edge in (grid[0], grid[-1])) / size
            if lying > 0.85:  # the edge that was not picked up is still spread out, so folded, not crumpled
                best = max(best, np.clip((1 - gap / size) / 0.7, 0, 1))
        return float(best)


TASKS = {t.name: t for t in (PickCube, StackCubes, InsertPeg, OpenDrawer, PourCoffee, FoldTowel, HandOver, LiftPot)}
