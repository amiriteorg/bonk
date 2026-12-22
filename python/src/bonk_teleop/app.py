"""The simulator loop: phone or keyboard in, robot, pictures out, demonstrations to disk."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from .demos import Demo, Trace, sidecar
from .desk import DeskHand
from .geometry import mat_to_quat
from .link import PhoneLink
from .modes import MODES, Assist, FirstPerson, Mode, Refused
from .policies import Learned, Nudge, Policy, Script, Taught
from .protocol import VIDEO_H, VIDEO_W, PoseSample
from .recorder import DatasetWriter, Recorder, image, vector
from .sim.robots import ROBOTS
from .sim.tasks import TASKS
from .sim.world import World
from .teleop import TeleopMapper

log = logging.getLogger("bonk_teleop")

FPS = 30
PHONE_CAMERA = "observation.images.phone"
PHONE_CAMERA_OFFSET = "teleop.phone_image_offset"
SIDES = ("left", "right")


def cameras(world: World) -> dict[str, str]:
    """Name in the dataset -> camera in the scene."""
    wrists = ["wrist"] if len(world.arms) == 1 else [f"{side}_wrist" for side in SIDES]
    return {f"observation.images.{name}": name for name in ("front", *wrists)}


def features(world: World, phone_camera: bool) -> dict[str, dict]:
    """`observation.*` and `action` are what a policy trains on. `teleop.*` is what the
    operator did; LeRobot carries it along but does not feed it to policies."""
    pose = ["x", "y", "z", "qw", "qx", "qy", "qz", "gripper"]
    sides = [""] if len(world.arms) == 1 else [f"{side}_" for side in SIDES]
    out = {
        "observation.state": vector(world.names),
        "action": vector(world.names),
        **{key: image(480, 640) for key in cameras(world)},
        "teleop.ee_target": vector([side + p for side in sides for p in pose]),
        "teleop.phone_pose": vector(["x", "y", "z", "qx", "qy", "qz", "qw"]),
        "teleop.phone_gyro": vector(["wx", "wy", "wz"]),
        "teleop.clutch": vector(["clutch"]),
    }
    if phone_camera:
        out[PHONE_CAMERA] = image(VIDEO_H, VIDEO_W)
        out[PHONE_CAMERA_OFFSET] = vector(["seconds"])
    return out


class SimApp:
    """One dataset with one robot and task (`dataset`), or a lab where both can be changed while
    it runs, with a dataset for each combination in `library`."""

    HAND_BACK_S = 0.7  # after you let go, before a policy carries on; long enough to take a new grip

    def __init__(
        self,
        link: PhoneLink,
        world: World,
        dataset: Path | None = None,
        scale: float = 1.0,
        library: Path | None = None,
        build: Callable[..., World] | None = None,
    ):
        self.link, self.scale, self.library = link, scale, library
        self._build = build or (lambda robot, task: World(ROBOTS[robot], TASKS[task]))
        self.desk, self.source = DeskHand(), "phone"
        self.mode, self.arm = "follow", "left"
        self.policy: Policy | None = None
        self.nudge = False  # does taking hold add to what a policy does, or replace it?
        self.trained: Path | None = None  # a folder with a trained policy
        self.recorder: Recorder | None = None
        self.episodes = 0
        self.note = ""
        self.late_s = 0.0
        self.sim_time = 0.0  # falls behind the clock on the wall if the computer is too slow
        self.view = {"azimuth": None, "elevation": -28.0, "distance": 2.2}
        self._built: list = []  # a World, or why there is none, from the building thread
        self.building = ""
        self._pending: tuple[dict, float] | None = None
        self._touching = False
        self._best = 0.0
        self._last_state: tuple = ()
        self._last_state_at = 0.0
        self.running = True
        self._enter(world, dataset)
        if dataset:
            self._open_recorder()  # says at once if the folder will not do

    # ---- which robot, which task ----

    def _enter(self, world: World, dataset: Path | None) -> None:
        self.world, self.dataset = world, dataset
        self.mappers = [TeleopMapper(world.forward, self.scale, arm.limits) for arm in world.arms]
        self.view["azimuth"] = float(np.degrees(np.arctan2(world.forward[1], world.forward[0])))
        self._front = self.view["azimuth"]
        if world.robot.desk is not None:
            self.view |= {"azimuth": self._front + 48, "elevation": -24.0, "distance": 2.6}  # not through its back
        self.policy, self._driving, self._let_go_at = None, False, -np.inf
        self._nudges = [Nudge() for _ in world.arms]
        self._trace: Trace | None = None
        self.use(self.mode)
        self._start_over(world.commanded())

    @property
    def mapper(self) -> TeleopMapper:
        """The one the operator is using, or the first of two that move together."""
        return self.mappers[self.driven[0]]

    @property
    def driven(self) -> list[int]:
        if len(self.mappers) == 1:
            return [0]
        return {"left": [0], "right": [1], "both": [0, 1]}[self.arm]

    def use(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"no control mode called {mode!r}")
        self.mode = mode
        for k, mapper in enumerate(self.mappers):
            mapper.use(self._mode_for(k))
            mapper.scale = self.scale

    def _mode_for(self, k: int) -> Mode:
        arm = self.world.arms[k]
        if self.mode == "drift" and self.source == "desk":
            return Mode()  # a key is a speed already
        if self.mode == "assist":
            return Assist(lambda: self._goals(k))
        return FirstPerson(arm.view) if self.mode == "tool" else MODES[self.mode]()

    def _goals(self, k: int):
        arm = self.world.arms[k]
        holding = arm.grip > 0.5 and arm.touching(self.world.data)
        return self.world.task.goals(self.world.data, self.mappers[k].target.rot, holding)

    def _open_recorder(self) -> None:
        link = self.link
        writer = DatasetWriter(self.dataset, FPS, features(self.world, link.camera), self.world.robot.name)
        self.episodes = writer.episodes
        keys = (PHONE_CAMERA, PHONE_CAMERA_OFFSET) if link.camera else (None, None)
        self.recorder = Recorder(writer, link, *keys)

    def _folder(self, world: World) -> Path | None:
        return self.library / f"{world.robot.name}-{world.task.name}" if self.library else None

    def _change(self, robot: str, task: str) -> None:
        """Build another scene on the side, so that this one keeps running meanwhile."""
        if self.building or self.recording:
            self.note = "Save or discard first" if self.recording else self.note
            return
        if robot not in ROBOTS or task not in TASKS:
            raise ValueError(f"no such robot or task: {robot!r}, {task!r}")

        def work() -> None:
            try:
                self._built.append(self._build(robot, task))
            except Exception as error:  # shown to the operator; the old scene is still fine
                log.exception("could not build %s with %s", robot, task)
                self._built.append(error)

        self.building = f"{ROBOTS[robot].title}, {TASKS[task].prompt[0].lower()}{TASKS[task].prompt[1:]}"
        threading.Thread(target=work, name="build", daemon=True).start()

    def _swap(self) -> None:
        if not self._built or self.recording:
            return
        new, self.building = self._built.pop(), ""
        if isinstance(new, Exception):
            self.note = f"That did not work: {new}"
            return
        self.close()
        self.recorder = None
        self.episodes, self.note, self._best, self._touching = 0, "", 0.0, False
        self._enter(new, self._folder(new))
        if self.dataset and (self.dataset / "meta/info.json").exists():
            try:
                self._open_recorder()
            except ValueError as error:  # recorded with other cameras, say: drive, but do not record
                self.dataset, self.note = None, f"Cannot record here: {error}"

    @property
    def recording(self) -> bool:
        return bool(self.recorder and self.recorder.recording)

    # ---- 120 Hz ----

    def run(self, seconds: float | None = None) -> None:
        """Real-time loop: 600 Hz physics, 120 Hz control, 30 Hz pictures and recording."""
        dt, per_tick = World.CONTROL_DT, round(1 / World.CONTROL_DT / FPS)
        step, start = 0, time.monotonic()
        while self.running and (seconds is None or step * dt < seconds):
            ahead = start + step * dt - time.monotonic()
            if ahead > 0:
                time.sleep(ahead)
            elif ahead < -0.25:  # too slow for real time, or just reset: do not race to catch up
                self.late_s -= ahead
                start -= ahead
            for command in self.link.commands():
                try:
                    self._handle(command)
                except Refused as error:
                    self.note = str(error)
                except (ValueError, KeyError, TypeError, ImportError) as error:
                    log.warning("ignored a command: %r", error)
            if step % per_tick == 0:
                self._behind = max(0.0, -ahead)
                self._swap()
                self._tick()
            self._control(time.monotonic())
            step += 1
            self.sim_time += dt

    def _control(self, now: float) -> None:
        phone, age = self.link.latest()
        on_phone = bool(phone and phone.clutch and age < TeleopMapper.STALE_S)
        if self.desk.holding or on_phone:
            source = "desk" if self.desk.holding else "phone"
            if source != self.source:
                self.source = source
                self.use(self.mode)
            self._driving, self._let_go_at = True, now
        elif self._driving and now - self._let_go_at > (0 if self.nudge else self.HAND_BACK_S):
            self._driving = False
            if self.policy and not self.nudge:
                self.policy.begin(self.world)
        nudged = any(np.linalg.norm(n.pos) > 1e-3 for n in self._nudges)
        if self.policy and not self._driving and not (self.nudge and nudged):
            self.policy.step(self.world)
            self._start_over(self.world.commanded())
            return
        sample = phone
        if self.source == "desk":
            self.desk.yaw = 0.0 if self.mode == "tool" else np.radians(self.view["azimuth"] - self._front)
            sample, age = self.desk.sample(now), 0.0
        self._sample = sample
        targets = []
        for k, mapper in enumerate(self.mappers):
            mine = k in self.driven
            mapper.listen_to(self.source if mine else "nobody")
            if mine and self.source == "desk" and self.desk.meant:
                mapper.trust_grip()
            mapper.mirror = mine and self.arm == "both" and k == 1
            targets.append(mapper.step(sample if mine else None, age, now))
        if self.policy and self.nudge:
            hands = [t if t.active else None for t in targets]
            plans = self.policy.targets(self.world)
            targets = [n.add(h, p, World.CONTROL_DT, self.policy.nudge_fades) for n, h, p in zip(self._nudges, hands, plans)]
        self.world.step(*targets)

    def _start_over(self, tools: list[tuple[np.ndarray, np.ndarray]]) -> None:
        for mapper, arm, tool in zip(self.mappers, self.world.arms, tools):
            mapper.reset(*tool, arm.grip, sync_grip=True)

    def close(self) -> None:
        if self.recorder:
            self.recorder.close()
            self._count_saved()
        self.world.close()

    # ---- 30 Hz ----

    def _tick(self) -> None:
        world, now = self.world, time.monotonic()
        self._flush()
        policy = self.policy if self.policy and (self.nudge or not self._driving) else None
        if self.recording or self.link.wants("phone") or (policy and policy.cameras):
            keys = list(cameras(world).items())
            wrist = keys[1 + (self.driven[0] if len(self.mappers) > 1 else 0)]
            if not self.recording and not (policy and policy.cameras):
                keys = [keys[0], wrist]
            views = {key: world.render(camera) for key, camera in keys}
            self.link.show(self._phone_view(views[keys[0][0]], views[wrist[0]]))
            if policy and policy.cameras:
                policy.observe(world.state(), views)
        # A robot that keeps time matters more than a smooth picture of it.
        self._undrawn += 1
        if self.link.wants("lab") and (self._behind < 0.008 or self._undrawn > 3):
            self._undrawn = 0
            self.link.show(world.orbit(**self.view, markers=self._markers()), "lab")
        if self.recording:
            sample: PoseSample | None = self._sample
            grips = [[arm.grip] for arm in world.arms]
            poses = world.commanded() if policy else [(m.target.pos, m.target.rot) for m in self.mappers]
            frame = {
                "observation.state": world.state(),
                **views,
                "teleop.ee_target": np.concatenate([x for (p, r), g in zip(poses, grips) for x in (p, mat_to_quat(r), g)]),
                "teleop.phone_pose": np.concatenate([sample.pos, sample.quat]) if sample else np.zeros(7),
                "teleop.phone_gyro": sample.gyro if sample else np.zeros(3),
                "teleop.clutch": np.array([float(self.mapper.target.active)]),
            }
            self._trace.add()
            self._pending = frame, now

        touching = world.touching()
        if touching and not self._touching:
            self.link.send({"t": "haptic", "kind": "contact"})
        self._touching = touching
        progress = world.progress()
        if progress >= 1 > self._best:
            self.link.send({"t": "haptic", "kind": "success"})
            self.note = "Done. Tap Save." if self.recording else "Done"
        self._best = max(self._best, progress)
        self._send_state(progress, now)

    _sample: PoseSample | None = None
    _behind, _undrawn = 0.0, 0  # seconds, and frames of the lab view left out

    def _markers(self) -> list[tuple[np.ndarray, float, tuple]]:
        """Drawn in the lab view only: where the hand is steering to, and what help is aiming at."""
        out = []
        size = 0.012 * self.world.robot.size
        for mapper in self.mappers:
            if mapper.target.active:
                out.append((mapper.target.pos, size, (1.0, 0.74, 0.18, 0.55)))
            mode = mapper.mode
            if isinstance(mode, Assist) and mapper.target.active and mode.guess:
                goals = {g.name: g for g in mode.goals()}
                if mode.guess in goals:
                    out.append((goals[mode.guess].pos, 2.2 * size, (0.35, 0.82, 0.6, 0.2 + 0.4 * mode.help)))
        return out

    def _flush(self) -> None:
        """Complete the last tick with the command that was in force by the end of it, which
        is the setpoint a 30 Hz policy would have to output to reproduce the motion."""
        if self._pending and self.recording:
            frame, at = self._pending
            self.recorder.add(frame | {"action": self.world.action()}, at)
        self._pending = None

    @staticmethod
    def _phone_view(front: np.ndarray, wrist: np.ndarray) -> np.ndarray:
        """Front over wrist, 480x720, to suit a phone held upright."""
        small = [np.asarray(Image.fromarray(v).resize((480, 360), Image.Resampling.BILINEAR)) for v in (front, wrist)]
        return np.vstack(small)

    def _count_saved(self) -> None:
        while not self.recorder.saved.empty():
            self.episodes = self.recorder.saved.get() + 1

    def _send_state(self, progress: float, now: float) -> None:
        if self.recorder:
            self._count_saved()
        frames = self.recorder.frames if self.recording else 0
        target, assist = self.mapper.target, self.mapper.mode
        self.link.lab = {
            "robot": self.world.robot.name,
            "task": self.world.task.name,
            "arms": len(self.mappers),
            "mode": self.mode,
            "arm": self.arm,
            "scale": self.scale,
            "source": self.source,
            "grip": round(target.grip, 2),
            "policy": self.policy.name if self.policy else "",
            "nudge": self.nudge,
            "pilot": "you" if self._driving or not self.policy else "policy",
            "help": round(float(assist.help), 2) if isinstance(assist, Assist) and target.active else 0,
            "guess": assist.guess if isinstance(assist, Assist) and target.active else "",
            "building": self.building,
            "can_change": self.dataset is None or self.library is not None,
            "folder": str(self.dataset) if self.dataset else "",
            "trained": bool(self.trained),
            "remark": self.world.task.remark,
        }
        state = (
            self.recording, self.episodes, target.active, target.reason, self.note, round(progress, 2),
            frames // FPS, self.world.task.prompt,
        )  # fmt: skip
        if state == self._last_state and now - self._last_state_at < 1:
            return
        self._last_state, self._last_state_at = state, now
        if grip := self.mapper.grip_message():
            self.link.send(grip)
        self.link.send(
            {
                "t": "state",
                "task": self.world.task.prompt,
                "can_record": self.dataset is not None,
                "recording": state[0],
                "seconds": state[6],
                "episodes": state[1],
                "active": state[2],
                "reason": state[3],
                "note": state[4],
                "progress": state[5],
            }
        )

    # ---- buttons ----

    def _handle(self, command: dict) -> None:
        kind = command.get("t")
        if kind == "hand":
            self.desk.hear(command)
        elif kind == "record" and self.building:
            self.note = "Wait for the new scene"
        elif kind == "record" and self.dataset and not self.recording:
            if self.link.camera and self.link.newest_camera_time() < time.monotonic() - 0.5:
                self.note = "Waiting for the phone camera"
                return
            if not self.recorder:
                self._open_recorder()
            self.recorder.begin(self.world.task.prompt)
            self._trace = Trace(self.world)
            self.note = ""
        elif kind == "save" and self.recording:
            self._flush()
            arrays, folder = self._trace.arrays(), self.dataset
            self.recorder.save(lambda index: _write_trace(sidecar(folder, index), arrays))
            self._reset_scene()
        elif kind == "discard" and self.recording:
            self._pending = None
            self.recorder.discard()
            self._reset_scene()
        elif kind == "reset" and not self.recording:
            self._reset_scene()
        elif kind == "align":
            for mapper in self.mappers:
                mapper.align()
        elif kind == "mode":
            self.use(command["name"])
        elif kind == "scale":
            self.scale = _number(command["value"], 0.1, 3.0)
            self.use(self.mode)
        elif kind == "arm" and command["name"] in (*SIDES, "both"):
            self.arm = command["name"]
            self.use(self.mode)
        elif kind == "view":
            self.view |= {
                "azimuth": self.view["azimuth"] + _number(command.get("turn", 0), -360, 360),
                "elevation": _number(command.get("elevation", self.view["elevation"]), -89, 5),
                "distance": _number(command.get("distance", self.view["distance"]), 0.4, 6),
            }
        elif kind == "setup" and (self.library or not self.dataset):
            self._change(command["robot"], command["task"])
        elif kind == "nudge":
            self.nudge = bool(command["on"])
            self._settle()
        elif kind == "policy":
            try:
                policy = self._policy(command["name"])
                if policy:
                    policy.begin(self.world)
            except Refused:
                raise
            except Exception as error:  # a file that is damaged or missing, or LeRobot is not installed
                log.exception("could not start %r", command["name"])
                raise Refused(f"That did not work: {str(error).splitlines()[0] if str(error) else type(error).__name__}") from error
            self.policy, self.note = policy, ""
            self._settle()

    def _settle(self) -> None:
        """Whoever drives next goes on from where the arms are now."""
        self._nudges = [Nudge() for _ in self.mappers]
        self._start_over(self.world.commanded())

    def _policy(self, name: str) -> Policy | None:
        if name == "script":
            return Script()
        if name == "taught":
            demos = Demo.all(self.dataset) if self.dataset else []
            return Taught([d for d in demos if (d.task, d.pos.shape[1]) == (self.world.task.name, len(self.world.arms))])
        if name == "learned":
            if not self.trained:
                raise Refused("Start with --policy FOLDER to use a trained policy")
            policy = Learned.load(self.trained)
            policy.check(self.world, {key: self.world.render(camera) for key, camera in cameras(self.world).items()})
            return policy
        return None

    def _reset_scene(self) -> None:
        self._start_over(self.world.reset())
        self._last_state_at = 0.0  # tell the phone at once
        self.note, self._best, self._touching = "", 0.0, False
        self._nudges = [Nudge() for _ in self.mappers]
        if self.policy:
            self.policy.begin(self.world)


def _number(value, low: float, high: float) -> float:
    if not np.isfinite(value := float(value)):
        raise ValueError("not a number")
    return min(max(value, low), high)


def _write_trace(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **arrays)
