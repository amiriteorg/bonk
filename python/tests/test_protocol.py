import numpy as np
import pytest
from bonk_teleop.protocol import (
    CELLS, STRIP_H, VIDEO_H, VIDEO_W, PoseSample, draw_timecode, pairing_uri, parse_pairing_uri, read_timecode, sign,
    timecode_bits,
)  # fmt: skip


def test_shared_vectors(vectors):
    for v in vectors["pose"]:
        sample = PoseSample.unpack(bytes.fromhex(v["hex"]))
        assert (sample.seq, sample.clutch, sample.tracking) == (v["seq"], v["clutch"], v["tracking"])
        assert sample.t == v["t"]
        for key in ("pos", "quat", "gyro", "grip"):
            np.testing.assert_allclose(getattr(sample, key), v[key], atol=1e-6)
    p = vectors["pairing"]
    assert parse_pairing_uri(p["uri"]) == (p["host"], bytes.fromhex(p["key_hex"]))
    s = vectors["sign"]
    key = bytes.fromhex(s["key_hex"])
    assert sign(key, "offer", s["nonce"], s["sdp"]) == s["offer_mac"]
    assert sign(key, "answer", s["nonce"], s["sdp"], s["config"]) == s["answer_mac"]
    for v in vectors["timecode"]:
        assert "".join(map(str, timecode_bits(v["t"]))) == v["bits"]


@pytest.mark.parametrize("change", ["short", "version", "nan", "zero quaternion"])
def test_rejects_bad_packets(vectors, change):
    data = bytearray.fromhex(vectors["pose"][1]["hex"])
    if change == "short":
        data = data[:-1]
    elif change == "version":
        data[0] = 9
    elif change == "nan":
        data[16:20] = np.float32(np.nan).tobytes()
    else:
        data[28:44] = bytes(16)
    with pytest.raises(ValueError):
        PoseSample.unpack(bytes(data))


@pytest.mark.parametrize("uri", ["https://example.com", "bonkteleop://pair?v=2&h=a:1&k=AAAA", "bonkteleop://pair?v=1&h=a:1&k=AAAA"])
def test_rejects_bad_codes(uri):
    with pytest.raises(ValueError):
        parse_pairing_uri(uri)


def test_pairing_round_trip():
    key = bytes(range(240, 256))
    assert parse_pairing_uri(pairing_uri("10.0.0.2", 1234, key)) == ("10.0.0.2:1234", key)


@pytest.mark.parametrize("t", [0.0, 12.345, 1048.575, 98765.432, 3e6 + 0.001])
@pytest.mark.parametrize("scale", [1, 2, 4])  # WebRTC may shrink frames when bandwidth drops
def test_timecode_survives_noise_and_downscaling(t, scale):
    rng = np.random.default_rng(0)
    luma = rng.integers(0, 255, (VIDEO_H + STRIP_H, VIDEO_W)).astype(np.uint8)
    draw_timecode(luma, t)
    small = luma.reshape(luma.shape[0] // scale, scale, luma.shape[1] // scale, scale).mean((1, 3))
    noisy = np.clip(small + rng.normal(0, 20, small.shape), 0, 255).astype(np.uint8)
    assert read_timecode(noisy, near=t + 300) == pytest.approx(t, abs=0.0006)


def test_timecode_rejects_corruption():
    luma = np.zeros((VIDEO_H + STRIP_H, VIDEO_W), np.uint8)
    assert read_timecode(luma, 0) is None
    draw_timecode(luma, 5.0)
    cell = VIDEO_W // CELLS
    luma[-STRIP_H:, 10 * cell : 11 * cell] = 251 - luma[-1, 10 * cell]
    assert read_timecode(luma, 5.0) is None
