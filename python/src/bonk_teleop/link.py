"""The host side of the phone connection: pairing, WebRTC, and the local dashboard.

Runs its own asyncio thread, so robot code stays an ordinary blocking loop.
"""

from __future__ import annotations

import asyncio
import fractions
import io
import json
import logging
import os
import secrets
import socket
import statistics
import threading
import time
from collections import Counter, deque
from importlib.resources import files
from pathlib import Path
from queue import Empty, SimpleQueue

import aiortc.codecs.vpx as vpx
import numpy as np
import segno
from aiohttp import web
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from av import VideoFrame
from PIL import Image
from yarl import URL

from .filters import ClockSync
from .protocol import VIDEO_H, VIDEO_W, STRIP_H, PoseSample, pairing_uri, read_timecode, sign

log = logging.getLogger("bonk_teleop")

# aiortc starts VP8 at 500 kbit/s, which is a smear at 480x720. This link is a LAN.
vpx.DEFAULT_BITRATE, vpx.MAX_BITRATE = 2_000_000, 5_000_000

KEY_FILE = Path.home() / ".bonk" / "teleop-key"
# aiortc defaults to Google's STUN server. A LAN does not need one: it would tell a third
# party about every session, and stall pairing for 5 s when it cannot be reached.
NO_STUN = RTCConfiguration(iceServers=[])
STALL_S = 0.05  # poses come every 17 ms
LOOPBACK = {"127.0.0.1", "::1"}


def load_key(path: Path = KEY_FILE, renew: bool = False) -> bytes:
    """The pairing key is kept between runs so a phone only scans once."""
    if not renew and path.exists() and len(key := path.read_bytes()) == 16:
        return key
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(16)
    path.unlink(missing_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(key)
    return key


def lan_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # picks the outgoing interface; sends nothing
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


class _ViewTrack(MediaStreamTrack):
    """Newest rendered view, at most `fps`. Skips frames rather than queueing them."""

    kind = "video"

    def __init__(self, link: "PhoneLink", fps: int = 30):
        super().__init__()
        self._link, self._fps, self._n, self._start = link, fps, 0, None

    async def recv(self) -> VideoFrame:
        loop = asyncio.get_running_loop()
        if self._start is None:
            self._start = loop.time()
        self._n = max(self._n + 1, int((loop.time() - self._start) * self._fps))
        await asyncio.sleep(max(0.0, self._start + self._n / self._fps - loop.time()))
        view = self._link._views.get("phone")
        if view is None:
            view = np.zeros((720, 480, 3), np.uint8)
        frame = VideoFrame.from_ndarray(view, format="rgb24")
        frame.pts, frame.time_base = self._n, fractions.Fraction(1, self._fps)
        return frame


class PhoneLink:
    """
    with PhoneLink() as phone:
        sample, age = phone.latest()
    """

    def __init__(self, port: int = 8765, key: bytes | None = None, host_ip: str | None = None, camera: bool = False):
        self.port, self.camera = port, camera
        self.key = key or load_key()
        self.host_ip = host_ip or lan_ip()
        self.status: dict = {}  # last state sent to the phone and shown on the dashboard
        self.clock = ClockSync()
        self.phone_info: dict = {}
        self._commands: SimpleQueue[dict] = SimpleQueue()
        self._sample: PoseSample | None = None
        self._sample_at = 0.0
        self._arrivals: deque[float] = deque(maxlen=120)
        self._stalls: deque[tuple[float, float, str]] = deque(maxlen=2000)  # when, how long, whose fault
        self._awake_at = self._blocked_until = 0.0  # see _watch_self
        self._frames: deque[tuple[float, np.ndarray]] = deque(maxlen=60)
        self.unreadable_frames = 0
        self.lab: dict = {}  # shown on the dashboard only
        self.catalog: dict = {}  # what can be chosen there
        self._views: dict[str, np.ndarray] = {}
        self._watchers: Counter[str] = Counter()
        self._pc: RTCPeerConnection | None = None
        self._ctrl = None
        self._nonces: deque[str] = deque(maxlen=1000)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._offer_lock = asyncio.Lock()
        self._sockets: set[web.WebSocketResponse] = set()

    # ---- used by robot code, from any thread ----

    @property
    def uri(self) -> str:
        return pairing_uri(self.host_ip, self.port, self.key)

    @property
    def connected(self) -> bool:
        pc = self._pc
        return pc is not None and pc.connectionState == "connected"

    def latest(self) -> tuple[PoseSample | None, float]:
        """Newest pose and how many seconds ago it arrived."""
        sample, at = self._sample, self._sample_at
        return sample, time.monotonic() - at

    def commands(self) -> list[dict]:
        """Button presses since the last call."""
        out = []
        while True:
            try:
                out.append(self._commands.get_nowait())
            except Empty:
                return out

    def press(self, command: dict) -> None:
        """As if the phone or the dashboard had sent it."""
        self._commands.put(command)

    def send(self, message: dict) -> None:
        if message.get("t") == "state":
            self.status = message
        if self._loop:
            self._loop.call_soon_threadsafe(self._send, json.dumps(message))

    def show(self, rgb: np.ndarray, view: str = "phone") -> None:
        """Set the picture on the phone, or "lab" on the dashboard (HxWx3 uint8, even sides). Not copied."""
        self._views[view] = rgb

    def wants(self, view: str) -> bool:
        """Is anyone looking? Drawing takes longer than physics."""
        return self._watchers[view] > 0 or (view == "phone" and self.connected)

    def camera_frame(self, at: float) -> tuple[float, np.ndarray] | None:
        """Phone camera frame captured nearest to host time `at` (time.monotonic())."""
        frames = list(self._frames)
        return min(frames, key=lambda f: abs(f[0] - at)) if frames else None

    def newest_camera_time(self) -> float:
        frames = self._frames
        return frames[-1][0] if frames else float("-inf")

    def stats(self) -> dict:
        now, arrivals = time.monotonic(), list(self._arrivals)
        recent = [a for a in arrivals if now - a < 1.0]
        sample, _ = self.latest()
        latency = None
        if sample is not None and (captured := self.clock.to_host(sample.t)) is not None:
            latency = round((self._sample_at - captured) * 1000, 1)
        return {
            "connected": self.connected,
            "pose_hz": len(recent),
            "latency_ms": latency,
            "phone": self.phone_info,
            "stalls": self._stall_stats(now),
        }

    def _stall_stats(self, now: float) -> dict:
        """Gaps in the poses since the phone connected, and what caused them."""
        stalls = list(self._stalls)
        apart = [b[0] - a[0] for a, b in zip(stalls, stalls[1:])]
        return {
            **{cause: sum(s[2] == cause for s in stalls) for cause in ("network", "phone", "computer")},
            "worst_ms": round(max((s[1] for s in stalls), default=0.0) * 1000),
            "typically_apart_s": round(statistics.median(apart), 2) if apart else None,
            "network_last_10_s": sum(s[2] == "network" and now - s[0] < 10 for s in stalls),
        }

    # ---- lifecycle ----

    def start(self) -> "PhoneLink":
        ready: SimpleQueue = SimpleQueue()
        self._thread = threading.Thread(target=self._run, args=(ready,), name="phone-link", daemon=True)
        self._thread.start()
        if (error := ready.get()) is not None:
            raise error
        return self

    def stop(self) -> None:
        if self._loop and self._thread and self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._stopping.set)
            self._thread.join(timeout=5)

    __enter__ = start

    def __exit__(self, *_exc) -> None:
        self.stop()

    def _run(self, ready: SimpleQueue) -> None:
        asyncio.run(self._main(ready))

    async def _main(self, ready: SimpleQueue) -> None:
        self._loop = asyncio.get_running_loop()
        self._stopping = asyncio.Event()
        app = web.Application(client_max_size=256 * 1024)
        app.add_routes(
            [
                web.post("/offer", self._offer),
                web.get("/", self._dashboard),
                web.get("/state", self._state),
                web.get("/qr.svg", self._qr),
                web.get("/view.mjpg", self._mjpeg),
                web.get("/lab.mjpg", self._mjpeg),
                web.get("/lab", self._lab),
                web.get("/hand", self._hand),
                web.post("/command", self._command),
            ]
        )
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.5)
        await runner.setup()
        try:
            await web.TCPSite(runner, "0.0.0.0", self.port).start()
        except OSError as error:
            await runner.cleanup()
            ready.put(OSError(f"port {self.port} is in use; pick another with --port ({error})"))
            return
        ready.put(None)
        tasks = [asyncio.create_task(self._ping()), asyncio.create_task(self._watch_self())]
        await self._stopping.wait()
        for open_ in list(self._sockets):
            await open_.close()
        for task in tasks:
            task.cancel()
        self._log_stalls()
        if self._pc:
            await self._pc.close()
        await runner.cleanup()

    # ---- signalling ----

    async def _offer(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            nonce, sdp, mac = str(body["nonce"]), str(body["sdp"]), str(body["mac"])
        except (ValueError, KeyError, TypeError):
            return web.json_response({"error": "malformed offer"}, status=400)
        if not secrets.compare_digest(mac.encode(), sign(self.key, "offer", nonce, sdp).encode()):
            return web.json_response({"error": "This code is out of date. Scan the QR code again."}, status=403)
        if len(nonce) < 16 or nonce in self._nonces:
            return web.json_response({"error": "replayed offer"}, status=403)
        self._nonces.append(nonce)
        if "m=application" not in sdp:
            return web.json_response({"error": "the offer has no data channel"}, status=400)

        async with self._offer_lock:
            old, pc = self._pc, RTCPeerConnection(NO_STUN)
            self._pc, self._ctrl, self._sample = pc, None, None
            self.clock = ClockSync()
            self._frames.clear()
            self._log_stalls()
            self._arrivals.clear()
            self._stalls.clear()
            if old:
                await old.close()

            @pc.on("datachannel")
            def on_channel(channel):
                if channel.label == "pose":
                    channel.on("message", lambda m: self._on_pose(pc, m))
                elif channel.label == "ctrl":
                    self._ctrl = channel
                    channel.on("message", lambda m: self._on_ctrl(pc, m))
                    if self.status:
                        self._send(json.dumps(self.status))

            @pc.on("track")
            def on_track(track):
                if track.kind == "video":
                    asyncio.ensure_future(self._receive_camera(pc, track))

            @pc.on("connectionstatechange")
            async def on_state():
                log.info("phone %s", pc.connectionState)
                if pc.connectionState in ("failed", "closed") and self._pc is pc:
                    self._sample = None

            try:
                await pc.setRemoteDescription(RTCSessionDescription(sdp, "offer"))
                if any(t.kind == "video" for t in pc.getTransceivers()):
                    pc.addTrack(_ViewTrack(self))  # reuses the phone's one sendrecv video line
                await pc.setLocalDescription(await pc.createAnswer())
            except Exception:
                log.exception("could not answer the phone's offer")
                await pc.close()
                return web.json_response({"error": "could not negotiate a connection"}, status=400)

        answer = pc.localDescription.sdp
        config = json.dumps({"camera": self.camera, "name": socket.gethostname().split(".")[0]})
        return web.json_response(
            {"sdp": answer, "config": config, "mac": sign(self.key, "answer", nonce, answer, config)}
        )

    # ---- data channels ----

    def _on_pose(self, pc, message) -> None:
        if pc is not self._pc or not isinstance(message, bytes):
            return
        try:
            sample = PoseSample.unpack(message)
        except ValueError as error:
            log.warning("dropped pose: %s", error)
            return
        if self._sample is not None and sample.seq <= self._sample.seq:
            return  # the channel is unordered
        now, last = time.monotonic(), self._sample
        if last is not None and (gap := now - self._sample_at) > STALL_S:
            if self._blocked_until > self._sample_at or now - self._awake_at > STALL_S / 2:
                cause = "computer"
            elif sample.seq == last.seq + 1 and sample.t - last.t > STALL_S:
                cause = "phone"  # it had nothing to send
            else:
                cause = "network"
            self._stalls.append((now, gap, cause))
        self._sample_at = now
        self._sample = sample
        self._arrivals.append(self._sample_at)

    def _on_ctrl(self, pc, message) -> None:
        if pc is not self._pc:
            return
        try:
            m = json.loads(message)
            kind = m["t"]
            if kind == "pong":
                self.clock.add(float(m["h"]), float(m["p"]), time.monotonic())
            elif kind == "hello":
                self.phone_info = {k: str(m.get(k, ""))[:64] for k in ("platform", "model", "app")}
            else:
                self._commands.put(m)
        except (ValueError, KeyError, TypeError):
            log.warning("dropped control message")

    def _send(self, text: str) -> None:
        if self._ctrl is not None and self._ctrl.readyState == "open":
            self._ctrl.send(text)

    async def _ping(self) -> None:
        while True:
            self._send(json.dumps({"t": "ping", "h": time.monotonic()}))
            # Settle the clock quickly after connecting, then stay out of the way.
            await asyncio.sleep(0.1 if len(self.clock._pings) < 10 else 1.0)

    async def _watch_self(self) -> None:
        """Notice when this computer is too busy to read the poses that have arrived."""
        self._awake_at = time.monotonic()
        while True:
            await asyncio.sleep(0.01)
            now, before = time.monotonic(), self._awake_at
            self._awake_at = now
            if now - before > STALL_S / 2:
                self._blocked_until = now

    def _log_stalls(self) -> None:
        if self._stalls:
            log.info("gaps in the poses: %s", self._stall_stats(time.monotonic()))

    async def _receive_camera(self, pc, track) -> None:
        while pc is self._pc:
            try:
                frame = await track.recv()
            except MediaStreamError:
                return
            now = time.monotonic()
            if not self.camera or self.clock.offset is None:
                continue
            yuv = frame.to_ndarray(format="yuv420p")
            t = read_timecode(yuv[: frame.height], now - self.clock.offset)
            if t is None:
                self.unreadable_frames += 1
                continue
            rgb = frame.to_ndarray(format="rgb24", width=VIDEO_W, height=VIDEO_H + STRIP_H)[:VIDEO_H]
            self._frames.append((t + self.clock.offset, rgb))

    # ---- dashboard: this computer only, because it shows the pairing key ----

    def _local(self, request: web.Request) -> None:
        # The Host check stops a web page from reaching this through DNS rebinding.
        if request.remote not in LOOPBACK or request.url.host not in LOOPBACK | {"localhost"}:
            raise web.HTTPForbidden(text="Open the dashboard on the computer running Bonk Teleop.")

    async def _dashboard(self, request: web.Request) -> web.Response:
        self._local(request)
        return web.Response(text=files(__package__).joinpath("dashboard.html").read_text(), content_type="text/html")

    async def _state(self, request: web.Request) -> web.Response:
        self._local(request)
        return web.json_response({**self.stats(), "state": self.status, "lab": self.lab, "uri": self.uri})

    async def _qr(self, request: web.Request) -> web.Response:
        self._local(request)
        out = io.BytesIO()
        segno.make(self.uri, error="m").save(out, kind="svg", scale=8, border=2, dark="#000", light="#fff")
        return web.Response(body=out.getvalue(), content_type="image/svg+xml")

    async def _command(self, request: web.Request) -> web.Response:
        self._local(request)
        if request.content_type != "application/json":  # forces a CORS preflight on other origins
            raise web.HTTPUnsupportedMediaType
        if not isinstance(command := await request.json(), dict):
            raise web.HTTPBadRequest
        self._commands.put(command)
        return web.json_response({})

    async def _lab(self, request: web.Request) -> web.Response:
        self._local(request)
        return web.json_response(self.catalog)

    async def _hand(self, request: web.Request) -> web.WebSocketResponse:
        """Keyboard and gamepad. Browsers let any page open a socket to localhost, so ask where
        this one comes from."""
        self._local(request)
        if URL(request.headers.get("Origin", "")).authority != request.host:
            raise web.HTTPForbidden(text="Only the dashboard may drive.")
        socket_ = web.WebSocketResponse(max_msg_size=4096, heartbeat=10)
        await socket_.prepare(request)
        self._sockets.add(socket_)
        try:
            async for message in socket_:
                try:
                    if isinstance(command := json.loads(message.data), dict):
                        self._commands.put(command)
                except (ValueError, TypeError):
                    log.warning("dropped a message from the dashboard")
        finally:
            self._sockets.discard(socket_)
        return socket_

    async def _mjpeg(self, request: web.Request) -> web.StreamResponse:
        self._local(request)
        name = "lab" if request.path == "/lab.mjpg" else "phone"
        self._watchers[name] += 1
        try:
            return await self._stream(request, name)
        finally:
            self._watchers[name] -= 1

    async def _stream(self, request: web.Request, name: str) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=f"})
        await response.prepare(request)
        last = None
        while not self._stopping.is_set():
            view = self._views.get(name)
            if view is not None and view is not last:
                last, out = view, io.BytesIO()
                Image.fromarray(view).save(out, "JPEG", quality=80)
                try:
                    await response.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + out.getvalue() + b"\r\n")
                except ConnectionError:
                    break
            await asyncio.sleep(1 / 60 if name == "lab" else 1 / 20)
        return response
