"""Scripted operator: does the tasks by moving a fake phone, so the whole pipeline can be
exercised (and a sample dataset produced) without hardware."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .fake_phone import FakePhone, Hand
from .geometry import mat_to_quat, mat_to_rotvec, rotvec_to_mat
from .sim.tasks import square_to
from .sim.world import World
from .teleop import TeleopMapper, phone_forward

Z = np.array([0.0, 0.0, 1.0])


@dataclass
class Waypoint:
    pos: np.ndarray
    rot: np.ndarray
    grip: float
    seconds: float


def _body(world: World, name: str) -> tuple[np.ndarray, np.ndarray]:
    b = world.data.body(name)
    return b.xpos.copy(), b.xmat.reshape(3, 3).copy()


def plan_cube(world: World, rot: np.ndarray) -> list[Waypoint]:
    s = world.robot.size
    (c, m), (tray, _) = _body(world, "cube"), _body(world, "tray")
    r = square_to(m, rot)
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


def plan_thing(world: World, rot: np.ndarray) -> list[Waypoint]:
    s, task = world.robot.size, world.task
    grip, tray = task.hold(world.data, rot), world.data.body("tray").xpos
    lift = [0, 0, max(0.12 * s, 0.05 * s + 0.6 * task.small.height)]
    # The tray is as wide any way, so the wrist can turn back to where it is comfortable.
    put = tray + [0, 0, task.small.height / 2 + task.up + 0.012] + task.beside * rot[:, 1] * [1, 1, 0]
    return [
        Waypoint(grip.pos + lift, grip.rot, 0, 1.2),
        Waypoint(grip.pos, grip.rot, 0, 1.0),
        Waypoint(grip.pos, grip.rot, 1, 0.8),
        Waypoint(grip.pos + lift, grip.rot, 1, 1.0),
        Waypoint(put + lift, rot, 1, 1.4),
        Waypoint(put, rot, 1, 0.9),
        Waypoint(put, rot, 0, 0.5),
        Waypoint(put + lift, rot, 0, 0.7),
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


def plan_stack(world: World, rot: np.ndarray) -> list[Waypoint]:
    s, half = world.robot.size, world.task.half
    (red, m), (green, g) = _body(world, "red"), _body(world, "green")
    r, over = square_to(m, rot), green + [0, 0, 2.15 * half + 0.003]
    r2 = square_to(g, r)
    lift = [0, 0, 0.12 * s]
    return [
        Waypoint(red + lift, r, 0, 1.2),
        Waypoint(red, r, 0, 1.0),
        Waypoint(red, r, 1, 0.6),
        Waypoint(red + lift, r, 1, 0.8),
        Waypoint(over + lift, r2, 1, 1.4),
        Waypoint(over, r2, 1, 1.4),
        Waypoint(over, r2, 1, 0.4),
        Waypoint(over, r2, 0, 0.6),
        Waypoint(over + lift, r2, 0, 0.8),
    ]


def plan_insert(world: World, rot: np.ndarray) -> list[Waypoint]:
    s, long = world.robot.size, world.task.long
    (peg, m), (hole, h) = _body(world, "peg"), _body(world, "socket")
    r = square_to(m, rot)
    r2 = square_to(h, r)
    grab = peg + [0, 0, 0.6 * long]
    lift = [0, 0, 1.3 * long + 0.03 * s]
    over = hole + [0, 0, 1.6 * long]
    return [
        Waypoint(grab + lift, r, 0, 1.2),
        Waypoint(grab, r, 0, 1.0),
        Waypoint(grab, r, 1, 0.6),
        Waypoint(grab + lift, r, 1, 1.0),
        Waypoint(over + lift, r2, 1, 1.6),
        Waypoint(over + lift, r2, 1, 0.5),
        Waypoint(over + [0, 0, 0.05 * long], r2, 1, 2.0),
        Waypoint(over + [0, 0, 0.05 * long], r2, 0, 0.6),
        Waypoint(over + lift, r2, 0, 0.8),
    ]


def plan_drawer(world: World, rot: np.ndarray) -> list[Waypoint]:
    s = world.robot.size
    goal = world.task.goals(world.data, rot, False)[0]
    pull = np.array([-0.135 * s, 0, 0])
    return [
        Waypoint(goal.pos + [0, 0, 0.12 * s], goal.rot, 0, 1.8),
        Waypoint(goal.pos, goal.rot, 0, 1.0),
        Waypoint(goal.pos, goal.rot, 1, 0.6),
        Waypoint(goal.pos + pull, goal.rot, 1, 1.6),
        Waypoint(goal.pos + pull, goal.rot, 0, 0.5),
        Waypoint(goal.pos + pull + [0, 0, 0.1 * s], goal.rot, 0, 0.7),
    ]


def _across_y(rot: np.ndarray) -> np.ndarray:
    """`rot` turned a quarter so that the fingers close along x, on something lying along y."""
    return square_to(np.eye(3), rotvec_to_mat(math.pi / 2 * Z) @ rot)


def plan_handover(world: World, left: np.ndarray, right: np.ndarray) -> tuple[list[Waypoint], list[Waypoint]]:
    s = world.robot.size
    (stick, m), (tray, _) = _body(world, "stick"), _body(world, "tray")
    half = max(0.1 * s, 0.06)
    lean = rotvec_to_mat(math.atan2(-m[0, 1], m[1, 1]) * Z)
    along, r, l = lean @ [0, 1, 0], lean @ _across_y(right), _across_y(left)
    grab = stick - 0.55 * half * along
    meet = np.array([world.robot.center[0], 0, 0.2 * s])
    give, take = meet - [0, 0.55 * half, 0], meet + [0, 0.55 * half, 0]
    r2, up, put = _across_y(right), np.array([0, 0, 0.12 * s]), tray + [0, 0.55 * half, 0.025 * s + 0.004]
    a = [  # left
        Waypoint(take + up, l, 0, 4.2),
        Waypoint(take + up, l, 0, 1.2),
        Waypoint(take, l, 0, 1.0),
        Waypoint(take, l, 1, 0.6),
        Waypoint(take, l, 1, 1.4),
        Waypoint(put + up, l, 1, 1.4),
        Waypoint(put, l, 1, 0.8),
        Waypoint(put, l, 0, 0.5),
        Waypoint(put + up, l, 0, 0.7),
    ]
    b = [  # right
        Waypoint(grab + up, r, 0, 1.6),
        Waypoint(grab, r, 0, 0.9),
        Waypoint(grab, r, 1, 0.6),
        Waypoint(grab + up, r, 1, 0.8),
        Waypoint(give, r2, 1, 1.4),
        Waypoint(give, r2, 1, 2.0),
        Waypoint(give, r2, 0, 0.5),
        Waypoint(give - [0, 0.12 * s, -0.08 * s], r2, 0, 0.8),
    ]
    return a, b


def plan_lift(world: World, left: np.ndarray, right: np.ndarray) -> tuple[list[Waypoint], ...]:
    s, out = world.robot.size, []
    for i, rot in enumerate((left, right)):
        ear, m = _body(world, f"ear{i}")
        r = square_to(m, rot)
        up = np.array([0, 0, 0.13 * s])
        out.append(
            [
                Waypoint(ear + 0.8 * up, r, 0, 1.4),
                Waypoint(ear, r, 0, 1.0),
                Waypoint(ear, r, 1, 0.7),
                Waypoint(ear + up, r, 1, 1.6),
                Waypoint(ear + up, r, 1, 0.5),
            ]
        )
    return tuple(out)


PLANS = {
    "cube": plan_cube, "stack": plan_stack, "insert": plan_insert, "drawer": plan_drawer, "pour": plan_pour,
    "towel": plan_towel, "handover": plan_handover, "lift": plan_lift,
}  # fmt: skip


def plan(world: World) -> list[list[Waypoint]]:
    """What each arm's tool should do, from where the scene is now."""
    rots = [r for _, r in world.commanded()]
    out = PLANS.get(world.task.name, plan_thing)(world, *rots)
    return [out] if len(rots) == 1 else list(out)


class Operator:
    """Turns one arm's tool waypoints into the hand motion that produces them."""

    def __init__(self, world: World, scale: float = 1.0, phone_yaw: float = 0.7, arm: int = 0):
        self.world, self.scale, self.arm = world, scale, arm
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
        p, r = self.world.commanded()[self.arm]
        self.p0, self.r0 = p, r
        self.path = [Waypoint(p, r, 0, 0.0), *plan(self.world)[self.arm]]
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


def perform(app, episodes: int) -> tuple[list[bool], object | None]:
    """Record demonstrations of whatever `app` is set to; also returns the fake phone it used, if
    any. One phone cannot make two different movements, so two-armed tasks run from the script."""
    if len(app.mappers) == 1:
        operator = Operator(app.world)
        phone = FakePhone(app.link.uri, operator.hand).start()
        return run(app, phone, operator, episodes), phone
    results = []
    for _ in range(episodes):
        for command in ({"t": "record"}, {"t": "policy", "name": "script"}):
            app.link.press(command)
        app.run(0.1)
        app.run(app.policy.seconds + 0.5)
        results.append(app.world.progress() >= 1)
        app.link.press({"t": "policy", "name": ""})
        app.link.press({"t": ("save" if results[-1] else "discard") if app.recorder else "reset"})
        app.run(0.2)
    return results, None
