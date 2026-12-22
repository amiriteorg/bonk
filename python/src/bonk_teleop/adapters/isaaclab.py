"""Isaac Lab input device, a drop-in for `Se3Keyboard` in relative-IK environments.

    from bonk_teleop.adapters.isaaclab import Se3Phone
    device = Se3Phone(sim_device=env.device)
    device.add_callback("R", env.reset)
    while simulation_app.is_running():
        env.step(device.advance().repeat(env.num_envs, 1))

`advance()` returns [dx, dy, dz, rx, ry, rz, gripper]: motion since the last call in the
robot base frame (metres, rotation vector) and +1 open / -1 closed, which is what
`DifferentialInverseKinematicsActionCfg` with `use_relative_mode=True` consumes.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from ..geometry import mat_to_rotvec
from ..link import PhoneLink
from ..teleop import TeleopMapper


class Se3Phone:
    #: phone button -> the key name Isaac Lab's scripts register callbacks under
    BUTTONS = {"reset": "R", "record": "START", "save": "STOP", "discard": "RESET"}

    def __init__(
        self,
        pos_sensitivity: float = 1.0,
        rot_sensitivity: float = 1.0,
        gripper_term: bool = True,
        sim_device: str = "cpu",
        forward=(1.0, 0.0, 0.0),
        link: PhoneLink | None = None,
    ):
        self.pos_sensitivity, self.rot_sensitivity = pos_sensitivity, rot_sensitivity
        self.gripper_term, self.sim_device = gripper_term, sim_device
        self._own_link = link is None
        self.link = link or PhoneLink().start()
        self.mapper = TeleopMapper(forward=forward)
        self._callbacks: dict[str, Callable[[], None]] = {}
        self.reset()
        if self._own_link:
            print(f"Open http://localhost:{self.link.port} and scan the code with Bonk Teleop.")

    def __str__(self) -> str:
        return "Bonk Teleop phone: hold the pad to move, slide the thumb down to close the gripper"

    def reset(self) -> None:
        # Only differences leave this class, so the origin is arbitrary.
        self.mapper.reset(np.zeros(3), np.eye(3))
        self._pos, self._rot = np.zeros(3), np.eye(3)

    def add_callback(self, key: str, func: Callable[[], None]) -> None:
        self._callbacks[key] = func

    def command(self) -> np.ndarray:
        """`advance()` without torch."""
        for message in self.link.commands():
            if message["t"] == "align":
                self.mapper.align()
            elif (callback := self._callbacks.get(self.BUTTONS.get(message["t"], ""))) is not None:
                callback()
        sample, age = self.link.latest()
        target = self.mapper.step(sample, age, time.monotonic())
        d_pos = (target.pos - self._pos) * self.pos_sensitivity
        d_rot = mat_to_rotvec(target.rot @ self._rot.T) * self.rot_sensitivity
        self._pos, self._rot = target.pos, target.rot
        gripper = [-1.0 if target.grip > 0.5 else 1.0] if self.gripper_term else []
        return np.concatenate([d_pos, d_rot, gripper]).astype(np.float32)

    def advance(self):
        import torch

        return torch.tensor(self.command(), device=self.sim_device)

    def close(self) -> None:
        if self._own_link:
            self.link.stop()
