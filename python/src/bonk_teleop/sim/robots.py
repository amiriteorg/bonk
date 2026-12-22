"""Robot arms. Models come from MuJoCo Menagerie, pinned to one commit, cached on first use."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass, fields
from pathlib import Path

import mujoco
import numpy as np

from ..geometry import look_at, mat_to_quat, quat_to_mat

MENAGERIE = "google-deepmind/mujoco_menagerie"
# The commit, and its files with their git hashes. Listing them here avoids GitHub's API,
# which turns away busy shared addresses (campuses, CI).
_PINNED = json.loads((Path(__file__).parent / "menagerie.json").read_text())
COMMIT, FILES = _PINNED["commit"], _PINNED["files"]
CACHE = Path(os.environ.get("BONK_TELEOP_CACHE", Path.home() / ".cache" / "bonk-teleop"))


@dataclass(frozen=True)
class Robot:
    name: str
    title: str
    folder: str  # in MuJoCo Menagerie, or a folder on this computer
    xml: str
    joints: tuple[str, ...]
    grip_actuator: str
    grip_ctrl: tuple[float, float]  # actuator command at open, closed
    gripper: str = ""  # a gripper from GRIPPERS to put on an arm that has none...
    gripper_site: str = ""  # ...at this site
    joint_speed: float = 2.5  # rad/s
    gravity_compensation: bool = True  # does the real arm hold up its own weight, or do its servos sag?
    rot_weight: float = 0.3  # how much IK cares about orientation, against 1 m = 1 rad
    # The rest can be worked out by fit.py:
    grip_joint: str = ""
    grip_qpos: tuple[float, float] = (0.0, 0.0)  # joint position at open, closed
    finger_bodies: tuple[str, ...] = ()
    hand_body: str = ""
    tool: tuple[tuple, tuple] | str = ""  # site name, or (pos, quat) of a new site on hand_body: z out, y across
    wrist_camera: tuple[tuple, tuple] | str = ""  # camera name, or (pos, quat) on hand_body
    home: tuple[float, ...] = ()
    center: tuple[float, float] = (0.5, 0.0)  # middle of the work area on the table
    size: float = 1.0  # scales the scene: 1.0 is a Panda
    yaw: float = 0.0  # turns the base so that the arm faces +x


GRIPPERS = {"2f85": ("robotiq_2f85", "2f85.xml")}


def _table() -> dict[str, Robot]:
    freeze = lambda v: tuple(freeze(x) for x in v) if isinstance(v, list) else v  # noqa: E731
    names = {f.name for f in fields(Robot)}
    rows = json.loads((Path(__file__).parent / "robots.json").read_text())
    return {r["name"]: Robot(**{k: freeze(v) for k, v in r.items() if k in names}) for r in rows}


ROBOTS = _table()
_TESTED = json.loads((Path(__file__).parent / "tested.json").read_text())


def tested(robot: str, task: str) -> int | None:
    """How many of 4 layouts the scripted operator manages, or None if it was not tried."""
    return _TESTED.get(robot, {}).get(task)


def fetch(folder_name: str) -> Path:
    """The model's folder, downloading it the first time."""
    if folder_name not in FILES:
        return Path(folder_name)  # someone's own robot
    folder = CACHE / COMMIT[:12] / folder_name
    if folder.exists():
        return folder
    print(f"Downloading {folder_name} (first run only)...", flush=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=folder.parent))
    try:

        def get(item: tuple[str, str]) -> None:
            path, sha = item
            url = f"https://raw.githubusercontent.com/{MENAGERIE}/{COMMIT}/{folder_name}/{path}"
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != sha:
                raise OSError(f"{url} is not the file we pinned")
            out = tmp / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)

        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            list(pool.map(get, FILES[folder_name].items()))
        tmp.rename(folder)  # all or nothing, so an interrupted download is not mistaken for a model
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return folder


def _same_options(spec: mujoco.MjSpec, parent: mujoco.MjSpec) -> None:
    for option in ("timestep", "iterations", "ls_iterations", "integrator", "cone", "impratio"):
        setattr(spec.option, option, getattr(parent.option, option))


def mount(parent: mujoco.MjSpec, robot: Robot, pos=(0.0, 0.0, 0.0), prefix: str = "") -> None:
    """Stand the robot in `parent`, with its gripper on, a `tool` site and a `wrist` camera."""
    spec = mujoco.MjSpec.from_file(str(fetch(robot.folder) / robot.xml))
    if robot.gripper:
        folder, xml = GRIPPERS[robot.gripper]
        site = spec.site(robot.gripper_site)
        grip = mujoco.MjSpec.from_file(str(fetch(folder) / xml))
        _same_options(grip, spec)
        wrist, bodies = site.parent, [f"{robot.gripper}/{b.name}" for b in grip.bodies if b.name != "world"]
        spec.attach(grip, site=site, prefix=f"{robot.gripper}/")
        for body in bodies:
            spec.add_exclude(bodyname1=wrist.name, bodyname2=body)
    # MuJoCo lets a link touch the one it hangs from, except when that one is bolted down.
    fixed = [b for b in spec.worldbody.bodies if not b.joints]
    for body in fixed:
        for child in body.bodies:
            if child.joints and body.name and child.name:
                spec.add_exclude(bodyname1=body.name, bodyname2=child.name)
            elif not child.joints:
                fixed.append(child)
    if robot.tool:
        for camera in list(spec.cameras):
            if camera.name == "wrist":
                spec.delete(camera)
        hand = spec.body(robot.hand_body)
        if isinstance(robot.tool, str):
            spec.site(robot.tool).name = "tool"
        else:
            hand.add_site(name="tool", pos=robot.tool[0], quat=robot.tool[1], group=4)
        if isinstance(robot.wrist_camera, str) and robot.wrist_camera:
            spec.camera(robot.wrist_camera).name = "wrist"
        else:
            at, quat = robot.wrist_camera or _wrist_view(*robot.tool, robot.size)
            hand.add_camera(name="wrist", pos=at, quat=quat, fovy=70)
    if robot.gravity_compensation:
        for body in spec.bodies:
            body.gravcomp = 1
    for key in list(spec.keys):
        spec.delete(key)  # keyframes sized for the bare robot do not fit the composed scene
    _same_options(spec, parent)
    turn = [math.cos(robot.yaw / 2), 0, 0, math.sin(robot.yaw / 2)]
    parent.attach(spec, site=parent.worldbody.add_site(name=f"{prefix}mount", pos=pos, quat=turn), prefix=prefix)


def _wrist_view(tool_pos, tool_quat, size: float) -> tuple[list, list]:
    """Beside the hand, looking past the fingertips."""
    r, p = quat_to_mat(np.array(tool_quat)), np.array(tool_pos)
    k = max(size, 0.75)  # small arms do not have smaller cameras
    eye = p + r @ [0.09 * k, 0, -0.12 * k]
    return eye.tolist(), mat_to_quat(look_at(eye, p + r @ [0, 0, 0.02 * k], up=r[:, 0])).tolist()


def to_unit(value: float, ends: tuple[float, float]) -> float:
    """Gripper position as 0 (open) .. 1 (closed)."""
    return float(np.clip((value - ends[0]) / (ends[1] - ends[0]), 0.0, 1.0))
