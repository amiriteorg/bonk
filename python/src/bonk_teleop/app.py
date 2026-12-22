"""The simulator loop: phone in, robot, pictures out, demonstrations to disk."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import mat_to_quat
from .link import PhoneLink
from .protocol import VIDEO_H, VIDEO_W
from .recorder import DatasetWriter, Recorder, image, vector
from .sim.world import World
from .teleop import TeleopMapper

log = logging.getLogger("bonk_teleop")

FPS = 30
PHONE_CAMERA = "observation.images.phone"
PHONE_CAMERA_OFFSET = "teleop.phone_image_offset"


def features(world: World, phone_camera: bool) -> dict[str, dict]:
    """`observation.*` and `action` are what a policy trains on. `teleop.*` is what the
    operator did; LeRobot carries it along but does not feed it to policies."""
    out = {
        "observation.state": vector(world.names),
        "action": vector(world.names),
        "observation.images.front": image(480, 640),
        "observation.images.wrist": image(480, 640),
        "teleop.ee_target": vector(["x", "y", "z", "qw", "qx", "qy", "qz", "gripper"]),
        "teleop.phone_pose": vector(["x", "y", "z", "qx", "qy", "qz", "qw"]),
        "teleop.phone_gyro": vector(["wx", "wy", "wz"]),
        "teleop.clutch": vector(["clutch"]),
    }
    if phone_camera:
        out[PHONE_CAMERA] = image(VIDEO_H, VIDEO_W)
        out[PHONE_CAMERA_OFFSET] = vector(["seconds"])
    return out


class SimApp:
    def __init__(self, link: PhoneLink, world: World, dataset: Path | None, scale: float = 1.0):
        self.link, self.world = link, world
        self.mapper = TeleopMapper(forward=world.forward, scale=scale, limits=world.limits)
        self.mapper.reset(*world.tool_pose(), sync_grip=True)
        self.recorder: Recorder | None = None
        self.episodes = 0
        if dataset:
            writer = DatasetWriter(dataset, FPS, features(world, link.camera), world.robot.name)
            self.episodes = writer.episodes
            keys = (PHONE_CAMERA, PHONE_CAMERA_OFFSET) if link.camera else (None, None)
            self.recorder = Recorder(writer, link, *keys)
        self.note = ""
        self.late_s = 0.0
        self.sim_time = 0.0  # falls behind the clock on the wall if the computer is too slow
        self._pending: tuple[dict, float] | None = None
        self._touching = False
        self._best = 0.0
        self._last_state: tuple = ()
        self._last_state_at = 0.0
        self.running = True

    @property
    def recording(self) -> bool:
        return bool(self.recorder and self.recorder.recording)

    def run(self, seconds: float | None = None) -> None:
        """Real-time loop: 600 Hz physics, 120 Hz control, 30 Hz pictures and recording."""
        dt, per_tick = World.CONTROL_DT, round(1 / World.CONTROL_DT / FPS)
        step, start = 0, time.monotonic()
        self.mapper.reset(*self.world.ik.forward(), sync_grip=True)
        while self.running and (seconds is None or step * dt < seconds):
            ahead = start + step * dt - time.monotonic()
            if ahead > 0:
                time.sleep(ahead)
            elif ahead < -0.25:  # too slow for real time, or just reset: do not race to catch up
                self.late_s -= ahead
                start -= ahead
            for command in self.link.commands():
                self._handle(command)
            if step % per_tick == 0:
                self._tick()
            sample, age = self.link.latest()
            self.world.step(self.mapper.step(sample, age, time.monotonic()))
            step += 1
            self.sim_time += dt

    def close(self) -> None:
        if self.recorder:
            self.recorder.close()
        self.world.close()

    # ---- 30 Hz ----

    def _tick(self) -> None:
        world, now = self.world, time.monotonic()
        self._flush()
        front, wrist = world.render("front"), world.render("wrist")
        self.link.show(self._phone_view(front, wrist))
        if self.recording:
            sample, _ = self.link.latest()
            target = self.mapper.target
            frame = {
                "observation.state": world.state(),
                "observation.images.front": front,
                "observation.images.wrist": wrist,
                "teleop.ee_target": np.concatenate([target.pos, mat_to_quat(target.rot), [target.grip]]),
                "teleop.phone_pose": np.concatenate([sample.pos, sample.quat]) if sample else np.zeros(7),
                "teleop.phone_gyro": sample.gyro if sample else np.zeros(3),
                "teleop.clutch": np.array([float(target.active)]),
            }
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

    def _send_state(self, progress: float, now: float) -> None:
        if self.recorder:
            while not self.recorder.saved.empty():
                self.episodes = self.recorder.saved.get() + 1
        frames = self.recorder.frames if self.recording else 0
        state = (
            self.recording, self.episodes, self.mapper.target.active, self.mapper.target.reason, self.note,
            round(progress, 2), frames // FPS,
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
                "can_record": self.recorder is not None,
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
        if kind == "record" and self.recorder and not self.recording:
            if self.link.camera and self.link.newest_camera_time() < time.monotonic() - 0.5:
                self.note = "Waiting for the phone camera"
                return
            self.recorder.begin(self.world.task.prompt)
            self.note = ""
        elif kind == "save" and self.recording:
            self._flush()
            self.recorder.save()
            self._reset_scene()
        elif kind == "discard" and self.recording:
            self._pending = None
            self.recorder.discard()
            self._reset_scene()
        elif kind == "reset" and not self.recording:
            self._reset_scene()
        elif kind == "align":
            self.mapper.align()

    def _reset_scene(self) -> None:
        self.mapper.reset(*self.world.reset(), sync_grip=True)
        self._last_state_at = 0.0  # tell the phone at once
        self.note, self._best, self._touching = "", 0.0, False
