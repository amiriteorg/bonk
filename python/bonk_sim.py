"""Drive a Bonk digital twin from Python — no dependencies beyond the stdlib.

    from bonk_sim import Sim
    with Sim("room") as sim:                # the scanned messy room
        rover = sim.add_robot("rover", at=(0.2, 0.75), yaw=0.3)
        obs = sim.step(60, {rover: {"joints": {"left_wheel_joint": {"velocity": 8},
                                               "right_wheel_joint": {"velocity": 8}}}})
        print(obs[rover]["base"]["position"], min(obs[rover]["lidar"]["lidar"]))

`Sim` starts `bonk sim` as a child process and talks JSON lines over its
stdin/stdout: nothing goes over the network. World frame: metres, +Y up.
Physics runs at 120 Hz; `step(n)` advances n steps. See README "Robots".
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any

__all__ = ["Sim", "BonkError"]


class BonkError(RuntimeError):
    pass


def _find_binary() -> str:
    env = os.environ.get("BONK_BIN")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    built = os.path.join(here, "..", "target", "release", "bonk")
    if os.path.exists(built):
        return built
    found = shutil.which("bonk")
    if found:
        return found
    raise BonkError("bonk binary not found: build it (cargo build --release -p bonk-cli) or set BONK_BIN")


class Sim:
    STEP_DT = 1.0 / 120.0

    def __init__(self, scene: str = "room", binary: str | None = None):
        self._p = subprocess.Popen(
            [binary or _find_binary(), "sim", scene],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        hello = self._read()
        self.step_dt = hello.get("step_dt", self.STEP_DT)
        self.time = 0.0

    # -- plumbing -----------------------------------------------------------
    def _read(self) -> dict[str, Any]:
        assert self._p.stdout is not None
        line = self._p.stdout.readline()
        if not line:
            raise BonkError("bonk sim exited")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise BonkError(reply.get("error", "unknown error"))
        return reply

    def call(self, op: str, **kw: Any) -> dict[str, Any]:
        assert self._p.stdin is not None
        self._p.stdin.write(json.dumps({"op": op, **kw}) + "\n")
        self._p.stdin.flush()
        return self._read()

    # -- API ----------------------------------------------------------------
    def reset(self, scene: str = "room", segment: bool = True) -> dict[str, Any]:
        self.time = 0.0
        return self.call("reset", scene=scene, segment=segment)

    def add_robot(self, kind: str = "rover", at: tuple[float, float] = (0.0, 0.0), yaw: float = 0.0, urdf: str | None = None) -> int:
        """Place a robot on whatever surface is under (x, z). kind: rover | arm | drone | urdf."""
        kw: dict[str, Any] = {"kind": kind, "at": list(at), "yaw": yaw}
        if urdf is not None:
            kw["urdf"] = urdf
        return self.call("add_robot", **kw)["robot"]

    def step(self, n: int = 1, actions: dict[int, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Apply actions (robot index → action), advance n physics steps, return every robot's observation."""
        reply = self.call("step", n=n, actions={str(k): v for k, v in (actions or {}).items()})
        self.time = reply["time"]
        return reply["obs"]

    def obs(self, robot: int) -> dict[str, Any]:
        return self.call("obs", robot=robot)["obs"]

    def spawn(self, shape: str = "ball", at=(0.0, 1.0, 0.0), size: float = 0.03, velocity=None, material: str = "rubber") -> int:
        kw: dict[str, Any] = {"shape": shape, "at": list(at), "size": size, "material": material}
        if velocity is not None:
            kw["velocity"] = list(velocity)
        return self.call("spawn", **kw)["body"]

    def objects(self) -> list[dict[str, Any]]:
        """Scanned objects (socks, mugs…) with their current positions."""
        return self.call("objects")["objects"]

    def info(self) -> dict[str, Any]:
        return self.call("info")

    def close(self) -> None:
        if self._p.poll() is None:
            try:
                self.call("quit")
            except BonkError:
                pass
            self._p.wait(timeout=5)

    def __enter__(self) -> "Sim":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
