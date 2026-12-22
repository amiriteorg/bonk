"""Robot arms. Models come from MuJoCo Menagerie, pinned to one commit, cached on first use."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

MENAGERIE = "google-deepmind/mujoco_menagerie"
# The commit, and its files with their git hashes. Listing them here avoids GitHub's API,
# which turns away busy shared addresses (campuses, CI).
_PINNED = json.loads((Path(__file__).parent / "menagerie.json").read_text())
COMMIT, FILES = _PINNED["commit"], _PINNED["files"]
CACHE = Path(os.environ.get("BONK_TELEOP_CACHE", Path.home() / ".cache" / "bonk-teleop"))


@dataclass(frozen=True)
class Robot:
    name: str
    folder: str
    xml: str
    joints: tuple[str, ...]
    grip_joint: str
    grip_actuator: str
    grip_ctrl: tuple[float, float]  # actuator command at open, closed
    grip_qpos: tuple[float, float]  # joint position at open, closed
    finger_bodies: tuple[str, ...]
    hand_body: str
    tool: tuple[tuple, tuple] | str  # site name, or (pos, quat) of a new site on hand_body
    wrist_camera: tuple[tuple, tuple] | str  # camera name, or (pos, quat) on hand_body
    home: tuple[float, ...]
    center: tuple[float, float]  # middle of the work area on the table
    size: float  # scales the scene: 1.0 is a Panda
    rot_weight: float  # how much IK cares about orientation, against 1 m = 1 rad
    joint_speed: float  # rad/s
    gravity_compensation: bool  # does the real arm hold up its own weight, or do its servos sag?


PANDA = Robot(
    name="panda",
    folder="franka_emika_panda",
    xml="panda.xml",
    joints=tuple(f"joint{i}" for i in range(1, 8)),
    grip_joint="finger_joint1",
    grip_actuator="actuator8",
    grip_ctrl=(255.0, 0.0),
    grip_qpos=(0.04, 0.0),
    finger_bodies=("left_finger", "right_finger"),
    hand_body="hand",
    tool=((0, 0, 0.1034), (1, 0, 0, 0)),
    wrist_camera=((0.075, 0, -0.01), (0.0, 0.7660444, 0.6427876, 0.0)),
    home=(0, 0.1, 0, -2.2, 0, 2.3, 0.7853),
    center=(0.5, 0.0),
    size=1.0,
    rot_weight=0.3,
    joint_speed=2.5,
    gravity_compensation=True,
)

SO101 = Robot(
    name="so101",
    folder="robotstudio_so101",
    xml="so101.xml",
    joints=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
    grip_joint="gripper",
    grip_actuator="gripper",
    grip_ctrl=(1.2, -0.17),
    grip_qpos=(1.2, -0.17),
    finger_bodies=("moving_jaw_so101_v1", "gripper"),
    hand_body="gripper",
    tool="gripperframe",
    wrist_camera="wrist_cam",
    home=(0, -0.6, 0.6, 1.2, 0),
    center=(0.27, 0.0),
    size=0.6,
    rot_weight=0.05,  # five joints cannot hold a full pose, so position wins
    joint_speed=3.0,
    gravity_compensation=False,
)

ROBOTS = {r.name: r for r in (PANDA, SO101)}


def fetch(robot: Robot) -> Path:
    """Path to the robot's MJCF, downloading it the first time."""
    folder = CACHE / COMMIT[:12] / robot.folder
    if folder.exists():
        return folder / robot.xml
    print(f"Downloading the {robot.name} model (first run only)...", flush=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=folder.parent))
    try:

        def get(item: tuple[str, str]) -> None:
            path, sha = item
            url = f"https://raw.githubusercontent.com/{MENAGERIE}/{COMMIT}/{robot.folder}/{path}"
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != sha:
                raise OSError(f"{url} is not the file we pinned")
            out = tmp / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)

        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            list(pool.map(get, FILES[robot.folder].items()))
        tmp.rename(folder)  # all or nothing, so an interrupted download is not mistaken for a model
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return folder / robot.xml


def load(robot: Robot) -> mujoco.MjSpec:
    """The robot's spec with a `tool` site and a `wrist` camera."""
    spec = mujoco.MjSpec.from_file(str(fetch(robot)))
    hand = spec.body(robot.hand_body)
    if isinstance(robot.tool, str):
        spec.site(robot.tool).name = "tool"
    else:
        hand.add_site(name="tool", pos=robot.tool[0], quat=robot.tool[1], group=4)
    if isinstance(robot.wrist_camera, str):
        spec.camera(robot.wrist_camera).name = "wrist"
    else:
        hand.add_camera(name="wrist", pos=robot.wrist_camera[0], quat=robot.wrist_camera[1], fovy=70)
    if robot.gravity_compensation:
        for body in spec.bodies:
            body.gravcomp = 1
    for key in list(spec.keys):
        spec.delete(key)  # keyframes sized for the bare robot do not fit the composed scene
    return spec


def to_unit(value: float, ends: tuple[float, float]) -> float:
    """Gripper position as 0 (open) .. 1 (closed)."""
    return float(np.clip((value - ends[0]) / (ends[1] - ends[0]), 0.0, 1.0))
