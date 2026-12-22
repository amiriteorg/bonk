"""Doing more with a demonstration: replaying it somewhere new, and multiplying it.

A demonstration of "put the cube in the tray" is two pieces of motion. Until the gripper closes
it is about the cube, and after that about the tray. Move each piece along with the object it is
about, blend them together, and one demonstration works for a cube and tray anywhere the arm can
reach. This is the idea of MimicGen (Mandlekar et al., 2023), with the pieces found from the
gripper instead of marked by hand. Results are kept only if the task succeeds in simulation.

It needs to know where things were, which video does not say, so each recorded episode gets a file
in `<dataset>/bonk/` next to the LeRobot files. LeRobot ignores that folder.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .geometry import mat_to_quat, mat_to_rotvec, quat_to_mat, rotvec_to_mat
from .teleop import Target

FPS = 30


class Trace:
    """What happened in the scene, one row per recorded frame."""

    def __init__(self, world):
        self.world = world
        self.names = sorted({name for parts in world.task.about.values() for name, _ in parts if name})
        self.rows: list[tuple] = []

    def add(self) -> None:
        w = self.world
        tools = w.commanded()
        self.rows.append(
            (
                w.data.qpos.copy(),
                np.array([p for p, _ in tools]),
                np.array([mat_to_quat(r) for _, r in tools]),
                np.array([arm.grip for arm in w.arms]),
                np.array([w.data.body(n).xpos for n in self.names]).reshape(-1, 3),
                np.array([w.data.body(n).xquat for n in self.names]).reshape(-1, 4),
            )
        )

    def arrays(self) -> dict[str, np.ndarray]:
        w = self.world
        keys = ("qpos", "tool_pos", "tool_quat", "grip", "body_pos", "body_quat")
        head = {"robot": w.robot.name, "size": w.robot.size, "task": w.task.name, "arms": len(w.arms), "room": w.room_sha, "bodies": self.names}
        columns = {k: np.array(v, np.float32) for k, v in zip(keys, zip(*self.rows))}
        return columns | {"about": np.array(json.dumps(head)), "model_body_pos": w.model.body_pos.astype(np.float32)}


def sidecar(root: Path, episode: int) -> Path:
    return Path(root) / "bonk" / f"episode_{episode:06d}.npz"


@dataclass
class Demo:
    """One recorded episode, ready to be replayed on other arrangements of the same task."""

    robot: str
    task: str
    pos: np.ndarray  # (frames, arms, 3)
    rot: np.ndarray  # (frames, arms, 3, 3)
    grip: np.ndarray  # (frames, arms)
    bodies: dict[str, tuple[np.ndarray, np.ndarray]]  # name -> positions, rotations over time
    size: float  # of the robot

    @classmethod
    def load(cls, path: Path) -> Demo:
        with np.load(path) as f:
            head = json.loads(str(f["about"]))
            quats = f["tool_quat"].astype(float)
            bodies = {
                n: (f["body_pos"][:, i].astype(float), np.array([quat_to_mat(q) for q in f["body_quat"][:, i].astype(float)]))
                for i, n in enumerate(head["bodies"])
            }
            rot = np.array([[quat_to_mat(q) for q in row] for row in quats])
            return cls(head["robot"], head["task"], f["tool_pos"].astype(float), rot, f["grip"].astype(float), bodies, head.get("size") or _size(head["robot"]))

    @classmethod
    def all(cls, root: Path) -> list[Demo]:
        return [cls.load(p) for p in sorted((Path(root) / "bonk").glob("episode_*.npz"))]

    def __len__(self) -> int:
        return len(self.pos)

    def pieces(self, arm: int) -> tuple[int, int]:
        """Frames at which the gripper took hold for good, and at which it let go."""
        shut = self.grip[:, arm] > 0.5
        change = np.flatnonzero(np.diff(shut.astype(int)))
        opens = [i + 1 for i in change if shut[i]]
        end = opens[-1] if opens else len(self)
        closes = [i + 1 for i in change if not shut[i] and i < end]
        return (closes[-1] if closes else end), end


def _turn(old: np.ndarray, new: np.ndarray, symmetry: float) -> np.ndarray:
    """The turn about the vertical from one attitude to another, for a thing that looks the same
    every `symmetry` degrees. 0 means that its attitude does not matter."""
    if not symmetry:
        return np.eye(3)
    s = math.radians(symmetry)
    angle = math.atan2(new[1, 0], new[0, 0]) - math.atan2(old[1, 0], old[0, 0])
    return rotvec_to_mat(np.array([0, 0, (angle + s / 2) % s - s / 2]))


def _ramp(i: float, start: float, stop: float) -> float:
    u = float(np.clip((i - start) / max(stop - start, 1), 0, 1))
    return u * u * (3 - 2 * u)


class Replay:
    """A demonstration bent to fit the scene as it is now. Also a policy: see policies.py."""

    LIFT = 12  # frames between taking hold and setting off

    def __init__(self, demo: Demo, world, start: int = 0):
        if (demo.task, demo.pos.shape[1]) != (world.task.name, len(world.arms)):
            raise ValueError(f"this demonstration is of {demo.task!r} with {demo.pos.shape[1]} arm(s)")
        self.demo, self.start = demo, start
        tools = world.commanded()
        self.scale = world.robot.size / demo.size
        self.plans = [self._plan(world, k, *tools[k], start) for k in range(len(tools))]

    def _plan(self, world, arm: int, pos: np.ndarray, rot: np.ndarray, start: int):
        demo, d = self.demo, world.data
        close, open_ = demo.pieces(arm)
        parts = world.task.about.get(arm, ())

        def change(part, frame):
            """(turn, where from, where to) that carries the demonstration's object onto ours."""
            name, symmetry = part
            if not name:
                return np.eye(3), np.zeros(3), np.zeros(3)
            p, r = demo.bodies[name]
            frame = min(max(frame, 0), len(demo) - 1)
            b = d.body(name)
            return _turn(r[frame], b.xmat.reshape(3, 3), symmetry), p[frame], b.xpos.copy()

        first = change(parts[0], close - 6) if parts else (np.eye(3), np.zeros(3), np.zeros(3))
        second = change(parts[1], open_ - 1) if len(parts) > 1 else first
        s = min(start, len(demo) - 1)
        now = (rot @ demo.rot[s, arm].T, demo.pos[s, arm], pos)
        return close, open_, now, first, second

    def __len__(self) -> int:
        return len(self.demo)

    def targets(self, i: int) -> list[Target]:
        """What each gripper should do at frame `i`."""
        i = min(i, len(self.demo) - 1)
        out = []
        for arm, (close, open_, now, first, second) in enumerate(self.plans):
            p, r = self.demo.pos[i, arm], self.demo.rot[i, arm]
            placed = [(q @ (p - a) * self.scale + b, q) for q, a, b in (now, first, second)]
            u = _ramp(i, self.start, max(self.start + 1, 0.6 * close)) if self.start < close else 1.0
            v = _ramp(i, close + self.LIFT, close + 0.65 * (open_ - close))
            if self.start >= close:  # picked up half way: go from here straight to the second piece
                u, v = _ramp(i, self.start, self.start + 0.6 * max(open_ - self.start, 1)), 1.0
            pos, q = _mix(placed[0], _mix(placed[1], placed[2], v), u)
            out.append(Target(pos, q @ r, float(self.demo.grip[i, arm]), True))
        return out


def _mix(a, b, u: float):
    (pa, qa), (pb, qb) = a, b
    return pa + u * (pb - pa), rotvec_to_mat(u * mat_to_rotvec(qb @ qa.T)) @ qa


def _size(robot: str) -> float:
    from .sim.robots import ROBOTS  # MuJoCo is slow to import

    return ROBOTS[robot].size if robot in ROBOTS else 1.0


def run(replay: Replay, world, each_frame=None, push=None) -> bool:
    """Play a replay to the end, faster than real time. `each_frame(world)` is called at 30 Hz.
    `push(frame)` is how far to shove the grippers off course."""
    steps = round(1 / FPS / world.CONTROL_DT)
    before = replay.targets(replay.start)
    for i in range(replay.start, len(replay)):
        after = replay.targets(i)
        if each_frame:
            each_frame(world)
        for k in range(1, steps + 1):
            targets = [between(a, b, k / steps) for a, b in zip(before, after)]
            if push:
                off = push(i - 1 + k / steps)
                targets = [replace(t, pos=t.pos + off) for t in targets]
            world.step(*targets)
        before = after
    return world.progress() >= 1


def between(a: Target, b: Target, u: float) -> Target:
    pos, rot = _mix((a.pos, a.rot), (b.pos, b.rot), u)
    return Target(pos, rot, a.grip + u * (b.grip - a.grip), b.active, b.reason)
