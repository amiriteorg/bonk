"""Many demonstrations from a few: replays them on fresh layouts, and keeps the ones that work."""

from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .demos import FPS, Demo, Trace, run, sidecar
from .geometry import mat_to_quat
from .policies import Taught
from .recorder import DatasetWriter, Video
from .teleop import Target


def shoves(seed: int, frames: int, size: float):
    """A shove every second or two: up to 4 cm (for a Panda) any way but down, gone within a second."""
    rng, at, out = np.random.default_rng((seed, 1)), 0.0, []
    while (at := at + rng.uniform(0.8, 2.0) * FPS) < frames:
        way = rng.normal(size=3) * [1, 1, 0.6]
        way[2] = abs(way[2])
        out.append((at, rng.uniform(0.01, 0.04) * size * way / np.linalg.norm(way), rng.uniform(5, 12)))

    def push(i: float) -> np.ndarray:
        off = np.zeros(3)
        for start, most, rise in out:
            x = (i - start) / rise
            if 0 < x < 6:
                off += most * x * np.exp(1 - x)
        return off

    return push


def missed(world, seed: int) -> None:
    """Leave the first arm as if it had just closed on nothing, a little way from what it is for."""
    parts = world.task.about.get(0, ())
    if not parts or not parts[0][0]:
        return
    rng, size = np.random.default_rng((seed, 2)), world.robot.size
    tools = world.commanded()
    (pos, rot), rest = tools[0], [Target(p, r, 0.0, True) for p, r in tools[1:]]
    way = rng.uniform(0, 2 * np.pi)
    side = rng.uniform(0.05, 0.10) * size * np.array([np.cos(way), np.sin(way), 0])
    there = world.data.body(parts[0][0]).xpos + side + [0, 0, rng.uniform(0.0, 0.08) * size]
    for u, grip in [*((u, 0.0) for u in np.linspace(0, 1, 120)), *((1.0, g) for g in np.linspace(0, 1, 60))]:
        world.step(Target(pos + u * (there - pos), rot, grip, True), *rest)
    if world.arms[0].touching(world.data):  # it caught something after all
        world.reset()


class _Worker:
    """One process with its own simulator."""

    def __init__(self, source: Path, robot, tmp: Path, push: bool, room: Path | None):
        from .app import cameras
        from .sim.room import enter
        from .sim.tasks import TASKS
        from .sim.world import World

        scan = enter(room)
        self.demos, self.tmp, self.push = Demo.all(source), tmp, push
        self.world = World(robot, TASKS[self.demos[0].task], room=scan)
        self.cameras = cameras(self.world)

    def make(self, seed: int):
        """An episode on layout number `seed`, or None if the replay did not do the task there."""
        world = self.world
        world.rng = np.random.default_rng(seed)
        world.reset()
        if self.push and seed % 3 == 0:
            missed(world, seed)
        taught = Taught(self.demos)
        taught.begin(world)
        start = world.save()
        actions = []

        def note(world) -> None:  # the command in force by the end of each frame, as in app.py
            actions.append(world.action())

        if not run(taught.replay, world, note):
            return None  # found out before spending time on pictures
        actions = [*actions[1:], world.action()]
        world.load(start)
        trace, rows, arms = Trace(world), {}, len(world.arms)
        videos = {key: Video(self.tmp / f"{seed}-{key}.mp4", 480, 640, FPS) for key in self.cameras}

        def each(world) -> None:
            pose = [x for (p, r), arm in zip(world.commanded(), world.arms) for x in (p, mat_to_quat(r), [arm.grip])]
            row = {
                "observation.state": world.state(),
                "teleop.ee_target": np.concatenate(pose),
                "teleop.phone_pose": np.zeros(7),
                "teleop.phone_gyro": np.zeros(3),
                "teleop.clutch": np.zeros(1),
            }
            for key, value in row.items():
                rows.setdefault(key, []).append(np.asarray(value, np.float32))
            for key, camera in self.cameras.items():
                videos[key].add(world.render(camera))
            trace.add()

        # When shoved, the recorded command is still the one that was right without the shove, so
        # that a policy learns to come back (DART, Laskey et al., 2017).
        ok = run(taught.replay, world, each, shoves(seed, len(actions), world.robot.size) if self.push else None)
        rows["action"] = actions
        stats = {key: video.finish() for key, video in videos.items()}
        if not ok:
            return None
        assert arms * 8 == len(rows["teleop.ee_target"][0])
        return rows, {key: (video.path, stats[key]) for key, video in videos.items()}, trace.arrays()


_worker: _Worker | None = None


def _start(*args) -> None:
    global _worker
    _worker = _Worker(*args)


def _make(seed: int):
    return _worker.make(seed)


def multiply(source: Path, target: Path, count: int = 50, robot: str | None = None, seed: int = 0, jobs: int = 0, push: bool = False, room: Path | None = None) -> tuple[int, int]:
    """`push` shoves the arm off course now and then, and starts some episodes after a missed grasp. Returns how many episodes were made, and how many layouts were tried."""
    from .app import features
    from .sim.robots import find
    from .sim.room import enter
    from .sim.tasks import TASKS
    from .sim.world import World

    demos = Demo.all(source)
    if not demos:
        raise ValueError(f"{source} has no recordings that say where things were (bonk/episode_*.npz)")
    if len({d.task for d in demos}) > 1:
        raise ValueError("these recordings are of different tasks")
    scan, task = enter(room), demos[0].task
    if task not in TASKS:
        raise ValueError(f"{task!r} is about something in a scan. Add --room and its .bonk file.")
    arm = find(robot or demos[0].robot)
    world = World(arm, TASKS[task], room=scan)
    writer = DatasetWriter(target, FPS, features(world, False), world.robot.name)
    target.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=target))
    limit, tried, made = 4 * count + 10, 0, 0
    jobs = jobs or max(1, (os.cpu_count() or 2) // 2)
    try:
        # "spawn", because a graphics context does not survive a fork.
        with mp.get_context("spawn").Pool(jobs, _start, (source, arm, tmp, push, room)) as pool:
            for result in pool.imap(_make, range(seed, seed + limit)):  # in order, so a seed always gives the same dataset
                tried += 1
                if result:
                    rows, videos, trace = result
                    index = writer.adopt(world.task.prompt, rows, videos)
                    sidecar(target, index).parent.mkdir(exist_ok=True)
                    np.savez_compressed(sidecar(target, index), **trace)
                    made += 1
                    print(f"\r{made} of {count}", end="", flush=True)
                if made == count or (tried >= 20 and not made):
                    break
        print()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        world.close()
    return made, tried
