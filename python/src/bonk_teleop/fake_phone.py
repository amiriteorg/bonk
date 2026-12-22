"""A phone without the phone: speaks the real protocol over real WebRTC. Used by the tests
and by `bonk-teleop demo`."""

from __future__ import annotations

import asyncio
import fractions
import json
import secrets
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from av import VideoFrame

from .protocol import STRIP_H, VIDEO_H, VIDEO_W, PoseSample, draw_timecode, parse_pairing_uri, sign


@dataclass
class Hand:
    pos: np.ndarray
    quat: np.ndarray  # xyzw
    grip: float = 0.0
    clutch: bool = False
    tracking: bool = True


class _Camera(MediaStreamTrack):
    """Paints each frame's capture time into its brightness so tests can check the sync."""

    kind = "video"

    def __init__(self, phone: "FakePhone", fps: int = 30):
        super().__init__()
        self.phone, self.fps, self.n, self.start = phone, fps, 0, None

    async def recv(self) -> VideoFrame:
        loop = asyncio.get_running_loop()
        self.start = self.start or loop.time()
        self.n += 1
        await asyncio.sleep(max(0.0, self.start + self.n / self.fps - loop.time()))
        t = self.phone.clock()
        image = np.zeros((VIDEO_H + STRIP_H, VIDEO_W, 3), np.uint8)
        image[:VIDEO_H] = self.phone.paint(t)
        draw_timecode(image, t)
        frame = VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts, frame.time_base = self.n, fractions.Fraction(1, self.fps)
        return frame


class FakePhone:
    """Streams `hand(t)` at 60 Hz until `stop()`. Its clock is offset from the host's on
    purpose, as a real phone's is."""

    CLOCK_OFFSET = -1234.5

    def __init__(self, uri: str, hand: Callable[[float], Hand], paint: Callable[[float], int] = lambda t: 90):
        self.host, self.key = parse_pairing_uri(uri)
        self.hand, self.paint = hand, paint
        self.states: list[dict] = []
        self.haptics: list[str] = []
        self.grips: list[float] = []
        self.view_frames = 0
        self.last_view: np.ndarray | None = None
        self.muted = False  # stop sending poses, to imitate a dropout
        self._outbox: list[dict] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), name="fake-phone", daemon=True)

    def clock(self) -> float:
        return time.monotonic() + self.CLOCK_OFFSET

    def start(self, timeout: float = 15) -> "FakePhone":
        self._thread.start()
        if not self._ready.wait(timeout):
            raise TimeoutError("fake phone did not connect")
        if self._error:
            raise self._error
        return self

    def press(self, kind: str) -> None:
        self._loop.call_soon_threadsafe(self._ctrl.send, json.dumps({"t": kind}))

    def stop(self) -> None:
        if self._loop and self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(5)

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(
            f"http://{self.host}/offer", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as r:
                return json.load(r)
        except urllib.error.HTTPError as error:
            raise ConnectionError(json.load(error)["error"]) from None

    async def _main(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            pose = pc.createDataChannel("pose", ordered=False, maxRetransmits=0)
            ctrl = self._ctrl = pc.createDataChannel("ctrl")
            pc.addTrack(_Camera(self))
            opened = asyncio.Event()
            ctrl.on("open", opened.set)
            ctrl.on("message", self._on_ctrl)
            pc.on("track", lambda track: asyncio.ensure_future(self._watch(track)))
            await pc.setLocalDescription(await pc.createOffer())

            nonce, sdp = secrets.token_hex(16), pc.localDescription.sdp
            reply = await asyncio.to_thread(
                self._post, {"v": 1, "nonce": nonce, "sdp": sdp, "mac": sign(self.key, "offer", nonce, sdp)}
            )
            if reply["mac"] != sign(self.key, "answer", nonce, reply["sdp"], reply["config"]):
                raise ConnectionError("the host could not prove it knows the pairing key")
            await pc.setRemoteDescription(RTCSessionDescription(reply["sdp"], "answer"))
            await asyncio.wait_for(opened.wait(), 10)
            ctrl.send(json.dumps({"t": "hello", "platform": "fake", "model": "Fake phone", "app": "0"}))
            self._ready.set()

            seq = 0
            start = self._loop.time()
            while not self._stop.is_set():
                seq += 1
                if not self.muted:
                    t = self.clock()
                    h = self.hand(t)
                    pose.send(PoseSample(seq, t, h.pos, h.quat, h.grip, np.zeros(3), h.clutch, h.tracking).pack())
                await asyncio.sleep(max(0.0, start + seq / 60 - self._loop.time()))
        except Exception as error:
            self._error = error
            self._ready.set()
        finally:
            await pc.close()

    def _on_ctrl(self, message: str) -> None:
        m = json.loads(message)
        if m["t"] == "ping":
            self._ctrl.send(json.dumps({"t": "pong", "h": m["h"], "p": self.clock()}))
        elif m["t"] == "state":
            self.states.append(m)
        elif m["t"] == "haptic":
            self.haptics.append(m["kind"])
        elif m["t"] == "grip":
            self.grips.append(m["value"])

    async def _watch(self, track) -> None:
        while True:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            self.view_frames += 1
            if self.view_frames % 10 == 0:
                self.last_view = frame.to_ndarray(format="rgb24")
