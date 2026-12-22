"""Regenerates vectors.json from the Python implementation: `uv run python ../protocol/make_vectors.py`
from python/. The Swift and Kotlin tests read the same file."""

import json
from pathlib import Path

import numpy as np
from bonk_teleop.protocol import PoseSample, pairing_uri, sign, timecode_bits

KEY = bytes(range(16))
poses = [
    dict(seq=1, t=0.0, pos=[0, 0, 0], quat=[0, 0, 0, 1], grip=0.0, gyro=[0, 0, 0], clutch=False, tracking=False),
    dict(seq=123456, t=98765.4321, pos=[0.125, -1.5, 2.25], quat=[0.5, -0.5, 0.5, 0.5], grip=0.75, gyro=[0.5, -0.25, 3.0], clutch=True, tracking=True),
    dict(seq=4294967295, t=1e6 + 1 / 3, pos=[-0.1, 0.2, -0.3], quat=[0.6, 0, 0, 0.8], grip=1.0, gyro=[-1e-3, 0, 7], clutch=False, tracking=True),
]  # fmt: skip


def pack(p):
    return PoseSample(**p | {k: np.array(p[k], float) for k in ("pos", "quat", "gyro")}).pack().hex()


out = {
    "pose": [p | {"hex": pack(p)} for p in poses],
    "pairing": {"uri": pairing_uri("192.168.1.20", 8765, KEY), "host": "192.168.1.20:8765", "key_hex": KEY.hex()},
    "sign": {
        "key_hex": KEY.hex(),
        "nonce": "00112233445566778899aabbccddeeff",
        "sdp": "v=0\r\ns=-\r\n",
        "config": '{"camera": true, "name": "desk"}',
        "offer_mac": sign(KEY, "offer", "00112233445566778899aabbccddeeff", "v=0\r\ns=-\r\n"),
        "answer_mac": sign(
            KEY, "answer", "00112233445566778899aabbccddeeff", "v=0\r\ns=-\r\n", '{"camera": true, "name": "desk"}'
        ),
    },
    "timecode": [
        {"t": t, "bits": "".join(map(str, timecode_bits(t)))} for t in (0.0, 1.0, 1048.575, 1048.576, 98765.4321)
    ],
}
Path(__file__).with_name("vectors.json").write_text(json.dumps(out, indent=2) + "\n")
