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


class _Worker:
    """One process with its own simulator."""

    def __init__(self, source: Path, robot: str | None, tmp: Path):
        from .app import cameras
        from .sim.robots import ROBOTS
        from .sim.tasks import TASKS
        from .sim.world import World

        self.demos, self.tmp = Demo.all(source), tmp
        self.world = World(ROBOTS[robot or self.demos[0].robot], TASKS[self.demos[0].task])
        self.cameras = cameras(self.world)

    def make(self, seed: int):
        """An episode on layout number `seed`, or None if the replay did not do the task there."""
        world = self.world
        world.rng = np.random.default_rng(seed)
        world.reset()
        taught = Taught(self.demos)
        taught.begin(world)
        start = world.save()
        if not run(taught.replay, world):
            return None  # found out before spending time on pictures
        world.load(start)
        trace, rows, arms = Trace(world), {}, len(world.arms)
        videos = {key: Video(self.tmp / f"{seed}-{key}.mp4", 480, 640, FPS) for key in self.cameras}

        def end_of_frame() -> None:  # the command in force by the end of it, as in app.py
            if rows:
                rows["action"].append(world.action())

        def each(world) -> None:
            end_of_frame()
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
            rows.setdefault("action", [])
            for key, camera in self.cameras.items():
                videos[key].add(world.render(camera))
            trace.add()

        ok = run(taught.replay, world, each)
        end_of_frame()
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


def multiply(source: Path, target: Path, count: int = 50, robot: str | None = None, seed: int = 0, jobs: int = 0) -> tuple[int, int]:
    """Returns how many episodes were made, and how many layouts were tried."""
    from .app import features
    from .sim.robots import ROBOTS
    from .sim.tasks import TASKS
    from .sim.world import World

    demos = Demo.all(source)
    if not demos:
        raise ValueError(f"{source} has no recordings that say where things were (bonk/episode_*.npz)")
    if len({d.task for d in demos}) > 1:
        raise ValueError("these recordings are of different tasks")
    world = World(ROBOTS[robot or demos[0].robot], TASKS[demos[0].task])
    writer = DatasetWriter(target, FPS, features(world, False), world.robot.name)
    (target / "bonk").mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=target))
    limit, tried, made = 4 * count + 10, 0, 0
    jobs = jobs or max(1, (os.cpu_count() or 2) // 2)
    try:
        # "spawn", because a graphics context does not survive a fork.
        with mp.get_context("spawn").Pool(jobs, _start, (source, robot, tmp)) as pool:
            for result in pool.imap(_make, range(seed, seed + limit)):  # in order, so a seed always gives the same dataset
                tried += 1
                if result:
                    rows, videos, trace = result
                    index = writer.adopt(world.task.prompt, rows, videos)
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
