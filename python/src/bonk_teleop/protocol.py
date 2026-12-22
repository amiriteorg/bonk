"""Wire format shared with the iOS and Android apps. See protocol/PROTOCOL.md.

protocol/vectors.json pins this byte for byte; all three implementations test against it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import struct
from dataclasses import dataclass
from urllib.parse import parse_qs, urlencode, urlsplit

import numpy as np

VERSION = 1

# ---- pose packet -----------------------------------------------------------------------

_POSE = struct.Struct("<BBHId3f4ff3f")
POSE_SIZE = _POSE.size  # 60 bytes

FLAG_CLUTCH = 1 << 0
FLAG_TRACKING = 1 << 1


@dataclass(frozen=True)
class PoseSample:
    """One phone pose. World is right-handed, gravity aligned, +Y up.

    Device axes are for the phone held in portrait: +X right, +Y to the top edge,
    +Z out of the screen.
    """

    seq: int
    t: float  # phone monotonic clock, seconds
    pos: np.ndarray  # metres
    quat: np.ndarray  # xyzw, device -> world
    grip: float  # 0 open, 1 closed
    gyro: np.ndarray  # rad/s, device axes
    clutch: bool
    tracking: bool

    def pack(self) -> bytes:
        flags = (FLAG_CLUTCH if self.clutch else 0) | (FLAG_TRACKING if self.tracking else 0)
        return _POSE.pack(
            VERSION, flags, 0, self.seq & 0xFFFFFFFF, self.t, *self.pos, *self.quat, self.grip, *self.gyro
        )

    @staticmethod
    def unpack(data: bytes) -> "PoseSample":
        if len(data) != POSE_SIZE:
            raise ValueError(f"pose packet is {len(data)} bytes, expected {POSE_SIZE}")
        v = _POSE.unpack(data)
        if v[0] != VERSION:
            raise ValueError(f"pose packet version {v[0]}, expected {VERSION}")
        values = np.array(v[4:], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("pose packet has a non-finite value")
        quat = values[4:8]
        norm = np.linalg.norm(quat)
        if not 0.9 < norm < 1.1:
            raise ValueError("pose packet quaternion is not a unit quaternion")
        return PoseSample(
            seq=v[3],
            t=v[4],
            pos=values[1:4],
            quat=quat / norm,
            grip=float(np.clip(values[8], 0.0, 1.0)),
            gyro=values[9:12],
            clutch=bool(v[1] & FLAG_CLUTCH),
            tracking=bool(v[1] & FLAG_TRACKING),
        )


# ---- pairing ---------------------------------------------------------------------------


def pairing_uri(host: str, port: int, key: bytes) -> str:
    k = base64.urlsafe_b64encode(key).rstrip(b"=").decode()
    return "bonkteleop://pair?" + urlencode({"v": VERSION, "h": f"{host}:{port}", "k": k}, safe=":")


def parse_pairing_uri(uri: str) -> tuple[str, bytes]:
    parts = urlsplit(uri.strip())
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    if parts.scheme != "bonkteleop" or query.get("v") != str(VERSION) or not query.get("h"):
        raise ValueError("not a Bonk Teleop pairing code")
    k = query.get("k", "")
    key = base64.urlsafe_b64decode(k + "=" * (-len(k) % 4))
    if len(key) != 16:
        raise ValueError("pairing key must be 16 bytes")
    return query["h"], key


def sign(key: bytes, kind: str, nonce: str, *parts: str) -> str:
    """HMAC over the SDP. It covers the DTLS fingerprint, so only someone who has seen the
    QR code can take over the robot, even though signalling itself is plain HTTP."""
    message = "\n".join([f"bonk-teleop/{VERSION} {kind}", nonce, *parts])
    return hmac.new(key, message.encode(), hashlib.sha256).hexdigest()


# ---- video timecode --------------------------------------------------------------------
#
# WebRTC does not carry capture times end to end, so the phone burns one into the picture:
# a 16 px strip under the image, 30 cells of 16x16 px. Cells: 1,0 sync, 20 bits of capture
# time in ms (mod 2**20, MSB first), 8 bits CRC-8. The host reads it and crops it off.

VIDEO_W, VIDEO_H, STRIP_H = 480, 640, 16
CELLS = 30
TIMECODE_MOD = 1 << 20


def _crc8(value: int) -> int:
    crc = 0
    for byte in value.to_bytes(3, "big"):
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def timecode_bits(t: float) -> list[int]:
    ms = int(t * 1000 + 0.5) % TIMECODE_MOD
    word = (0b10 << 28) | (ms << 8) | _crc8(ms)
    return [(word >> (CELLS - 1 - i)) & 1 for i in range(CELLS)]


def draw_timecode(luma: np.ndarray, t: float) -> None:
    """Write the strip into the last rows of a luma (or RGB) image, in place."""
    cell = luma.shape[1] // CELLS
    for i, bit in enumerate(timecode_bits(t)):
        luma[-STRIP_H:, i * cell : (i + 1) * cell] = 235 if bit else 16


def read_timecode(luma: np.ndarray, near: float) -> float | None:
    """Capture time in phone seconds, unwrapped to the value nearest `near`; None if unreadable."""
    h, w = luma.shape
    strip = h * STRIP_H / (VIDEO_H + STRIP_H)  # still right if WebRTC downscaled the frame
    row0, row1 = int(h - strip * 0.7), max(int(h - strip * 0.3), int(h - strip * 0.7) + 1)
    cell = w / CELLS
    word = 0
    for i in range(CELLS):
        c0, c1 = int((i + 0.3) * cell), max(int((i + 0.7) * cell), int((i + 0.3) * cell) + 1)
        word = (word << 1) | int(luma[row0:row1, c0:c1].mean() > 125)
    ms, crc = (word >> 8) & (TIMECODE_MOD - 1), word & 0xFF
    if word >> 28 != 0b10 or _crc8(ms) != crc:
        return None
    near_ms = near * 1000
    wraps = round((near_ms - ms) / TIMECODE_MOD)
    return (ms + wraps * TIMECODE_MOD) / 1000
