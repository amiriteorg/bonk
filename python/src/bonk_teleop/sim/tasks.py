"""Table-top tasks. Each is a bit of MJCF, a randomised reset, and a success test."""

from __future__ import annotations

import math

import mujoco
import numpy as np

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


class Task:
    name: str
    prompt: str  # stored in the dataset as the language instruction

    def __init__(self, center: tuple[float, float], size: float):
        self.cx, self.cy, self.s = *center, size

    assets = ""

    def bodies(self) -> str:
        raise NotImplementedError

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def progress(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """0..1; 1 is success."""
        raise NotImplementedError

    def _place(self, model, data, name: str, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        adr = model.joint(name).qposadr[0]
        data.qpos[adr : adr + 7] = [x, y, z, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


class PickCube(Task):
    name, prompt = "cube", "Put the red cube in the tray"

    def bodies(self) -> str:
        s, h = self.s, 0.02 * self.s
        half = 0.08 * s
        walls = "".join(
            f'<geom type="box" size="{a} {b} {h}" pos="{x} {y} {h}" rgba=".25 .35 .55 1"/>'
            for a, b, x, y in (
                (half, 0.004, 0, half), (half, 0.004, 0, -half), (0.004, half, half, 0), (0.004, half, -half, 0),
            )  # fmt: skip
        )
        c = 0.022 * s
        return (
            f'<body name="tray" pos="{self.cx} {self.cy + 0.2 * s} 0"><geom type="box" size="{half} {half} 0.002" '
            f'pos="0 0 0.002" rgba=".3 .42 .65 1"/>{walls}</body>'
            f'<body name="cube"><freejoint name="cube"/><geom type="box" size="{c} {c} {c}" mass="{0.08 * s**3}" '
            f'rgba=".85 .16 .12 1" friction="1.2 0.01 0.001" condim="4"/></body>'
        )

    def reset(self, model, data, rng) -> None:
        x, y = self.cx + rng.uniform(-0.08, 0.08) * self.s, self.cy + rng.uniform(-0.18, 0.02) * self.s
        self._place(model, data, "cube", x, y, 0.022 * self.s, rng.uniform(-0.6, 0.6))

    def progress(self, model, data) -> float:
        d = data.body("cube").xpos - data.body("tray").xpos
        return float(max(abs(d[0]), abs(d[1])) < 0.075 * self.s and d[2] < 0.05 * self.s)


class PourCoffee(Task):
    name, prompt = "pour", "Pour the coffee beans from the cup into the bowl"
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
            f'pos="{self.cx} {self.cy} 0.012" radius="0.004" mass="0.05" rgba=".2 .62 .6 1">'
            '<edge equality="true" damping="0.002"/>'
            '<contact condim="4" friction="1.2 0.01 0.001" selfcollide="none" solref="0.01 1"/>'
            "</flexcomp>"
        )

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


TASKS = {t.name: t for t in (PickCube, PourCoffee, FoldTowel)}
