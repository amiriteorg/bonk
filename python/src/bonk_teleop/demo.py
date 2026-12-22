"""Scripted operator: does the tasks by moving a fake phone, so the whole pipeline can be
exercised (and a sample dataset produced) without hardware."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .fake_phone import Hand
from .geometry import mat_to_quat, mat_to_rotvec, rotvec_to_mat
from .sim.world import World
from .teleop import TeleopMapper, phone_forward

Z = np.array([0.0, 0.0, 1.0])


@dataclass
class Waypoint:
    pos: np.ndarray
    rot: np.ndarray
    grip: float
    seconds: float


def yaw(a: float) -> np.ndarray:
    return rotvec_to_mat(a * Z)


def plan_cube(world: World, rot: np.ndarray) -> list[Waypoint]:
    s = world.robot.size
    cube, tray = world.data.body("cube"), world.data.body("tray").xpos.copy()
    c = cube.xpos.copy()
    m = cube.xmat.reshape(3, 3)
    a = math.atan2(m[1, 0], m[0, 0])
    r = yaw((a + math.pi / 4) % (math.pi / 2) - math.pi / 4) @ rot
    up = c + [0, 0, 0.12 * s]
    over = tray + [0, 0, 0.14 * s]
    return [
        Waypoint(up, r, 0, 1.2),
        Waypoint(c, r, 0, 1.0),
        Waypoint(c, r, 1, 0.6),
        Waypoint(up, r, 1, 0.8),
        Waypoint(over, rot, 1, 1.2),
        Waypoint(over - [0, 0, 0.07 * s], rot, 1, 0.6),
        Waypoint(over - [0, 0, 0.07 * s], rot, 0, 0.5),
        Waypoint(over, rot, 0, 0.6),
    ]


def plan_pour(world: World, _rot: np.ndarray) -> list[Waypoint]:
    s = world.robot.size
    cup, bowl = world.data.body("cup").xpos.copy(), world.data.body("bowl").xpos.copy()
    # Come in 40 degrees below horizontal and 45 across: the Panda reaches this and can
    # still roll far enough to empty the cup. Pouring rolls about the horizontal heading.
    down, across = math.radians(40), math.radians(-45)
    heading = np.array([math.cos(across), math.sin(across), 0])
    z = math.cos(down) * heading - math.sin(down) * Z
    y = np.cross(Z, heading)  # fingers either side of the cup, and the way it tips
    grasp = np.column_stack([np.cross(y, z), y, z])
    hold = cup + [0, 0, 0.055 * s]
    back = hold - 0.1 * s * z
    lift = hold + [0, 0, 0.12 * s]
    beside = bowl - 0.03 * s * y - 0.03 * s * heading + [0, 0, 0.19 * s]
    out = [
        Waypoint(back + [0, 0, 0.05 * s], grasp, 0, 1.5),
        Waypoint(back, grasp, 0, 0.6),
        Waypoint(hold, grasp, 0, 1.0),
        Waypoint(hold, grasp, 1, 0.8),
        Waypoint(lift, grasp, 1, 1.0),
        Waypoint(beside, grasp, 1, 1.6),
    ]
    for degrees, seconds in ((60, 0.9), (100, 1.4), (130, 1.4), (130, 1.0), (0, 1.0)):
        out.append(Waypoint(beside, rotvec_to_mat(-math.radians(degrees) * heading) @ grasp, 1, seconds))
    return out


def plan_towel(world: World, rot: np.ndarray) -> list[Waypoint]:
    s, v = world.robot.size, world.data.flexvert_xpos.copy()
    center, half = v.mean(0), 0.1 * s
    r = rot
    edge = center + [0, -half + 0.018 * s, 0]
    edge[2] = 0.010
    return [
        Waypoint(edge + [0, 0, 0.1 * s], r, 0.3, 1.2),
        Waypoint(edge, r, 0.3, 1.0),
        Waypoint(edge, r, 1, 1.0),
        Waypoint(edge + [0, 0.05 * s, 0.09 * s], r, 1, 1.2),
        Waypoint(center + [0, 0.03 * s, 0.11 * s], r, 1, 1.0),
        Waypoint(center + [0, half - 0.01 * s, 0.035 * s], r, 1, 1.4),
        Waypoint(center + [0, half - 0.01 * s, 0.03 * s], r, 0, 0.6),
        Waypoint(center + [0, half - 0.01 * s, 0.13 * s], r, 0, 0.8),
    ]


PLANS = {"cube": plan_cube, "pour": plan_pour, "towel": plan_towel}


class Operator:
    """Turns tool waypoints into the hand motion that produces them."""

    def __init__(self, world: World, scale: float = 1.0, phone_yaw: float = 0.7):
        self.world, self.scale = world, scale
        # Held at 45 degrees, in a phone world whose heading has nothing to do with the robot's.
        c = math.cos(math.pi / 4)
        tilt = np.array([[1, 0, 0], [0, c, c], [0, -c, c]])
        self.rot0 = rotvec_to_mat(np.array([0, phone_yaw, 0])) @ tilt
        self.pos0 = np.array([0.3, -0.2, 1.1])
        up = np.array([0.0, 1.0, 0.0])
        axes = TeleopMapper._axes
        self.align = axes(world.forward, Z) @ axes(phone_forward(self.rot0), up).T
        self.path: list[Waypoint] = []
        self.start_t: float | None = None
        self.clock: Callable[[], float] | None = None  # overrides the phone's own time

    def begin(self, clock_now: float) -> float:
        """Plan from the current scene; returns the duration."""
        p, r = self.world.ik.forward()
        self.p0, self.r0 = p, r
        self.path = [Waypoint(p, r, 0, 0.0), *PLANS[self.world.task.name](self.world, r)]
        self.start_t = clock_now
        return sum(w.seconds for w in self.path)

    def end(self) -> None:
        self.start_t = None

    def hand(self, t: float) -> Hand:
        if self.clock:
            t = self.clock()
        if self.start_t is None:
            return Hand(self.pos0, np.roll(mat_to_quat(self.rot0), -1))
        t -= self.start_t
        prev = self.path[0]
        for w in self.path[1:]:
            if t < w.seconds:
                u = t / w.seconds
                u = u * u * (3 - 2 * u)
                p = prev.pos + u * (w.pos - prev.pos)
                r = rotvec_to_mat(u * mat_to_rotvec(w.rot @ prev.rot.T)) @ prev.rot
                grip = prev.grip + u * (w.grip - prev.grip)
                break
            t -= w.seconds
            prev = w
        else:
            p, r, grip = prev.pos, prev.rot, prev.grip
        a = self.align
        pos = self.pos0 + a.T @ (p - self.p0) / self.scale
        rot = a.T @ (r @ self.r0.T) @ a @ self.rot0
        return Hand(pos, np.roll(mat_to_quat(rot), -1), grip, clutch=True)


def run(app, phone, operator: Operator, episodes: int) -> list[bool]:
    """Record `episodes` demonstrations. Call on the thread that owns the simulator."""
    results = []
    # People watch the picture, so they slow down with a simulator that cannot keep up.
    operator.clock = lambda: app.sim_time
    for _ in range(episodes):
        app.run(0.5)
        if app.recorder:
            phone.press("record")
        app.run(0.2)
        seconds = operator.begin(app.sim_time)
        app.run(seconds + 0.5)
        ok = app.world.progress() >= 1
        results.append(ok)
        operator.end()
        app.run(0.2)
        phone.press(("save" if ok else "discard") if app.recorder else "reset")
        deadline = time.monotonic() + 5
        while (app.recording or app.link.stats()["pose_hz"] == 0) and time.monotonic() < deadline:
            app.run(0.1)
    return results
