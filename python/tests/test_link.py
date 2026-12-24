"""Real WebRTC over loopback, with FakePhone on the other end."""

import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
from bonk_teleop.adapters.isaaclab import Se3Phone
from bonk_teleop.fake_phone import FakePhone, Hand
from bonk_teleop.link import PhoneLink, load_key
from bonk_teleop.protocol import PoseSample, pairing_uri, sign

KEY = bytes(range(16))
IDENTITY = np.array([0, 0, 0, 1.0])


def wait(condition, seconds=8):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


@pytest.fixture
def link(port):
    with PhoneLink(port=port, key=KEY, host_ip="127.0.0.1", camera=True) as link:
        yield link


@pytest.fixture
def phones():
    made = []
    yield lambda *a, **k: made.append(p := FakePhone(*a, **k)) or p.start()
    for p in made:
        p.stop()


def test_pose_buttons_and_state(link, phones):
    phone = phones(link.uri, lambda t: Hand(np.array([1, 2, 3.0]), IDENTITY, 0.5, True))
    wait(lambda: link.phone_info)  # both ends of the control channel are up
    link.show(np.full((720, 480, 3), 200, np.uint8))
    link.send({"t": "state", "task": "x"})
    link.send({"t": "haptic", "kind": "contact"})
    phone.press("record")
    time.sleep(1.5)
    sample, age = link.latest()
    np.testing.assert_allclose(sample.pos, [1, 2, 3])
    assert sample.clutch and sample.grip == 0.5 and age < 0.1
    stats = link.stats()
    assert 50 <= stats["pose_hz"] <= 62 and stats["phone"]["platform"] == "fake"
    assert -2 < stats["latency_ms"] < 30  # the clocks are 1234.5 s apart
    assert link.commands() == [{"t": "record"}]
    assert phone.states[-1]["task"] == "x" and phone.haptics == ["contact"]
    wait(lambda: phone.last_view is not None and abs(phone.last_view.mean() - 200) < 8)


def test_stalls_are_counted_with_their_cause(link):
    pose = lambda seq, t: link._on_pose(None, PoseSample(seq, t, np.zeros(3), IDENTITY, 0, np.zeros(3), True, True).pack())  # noqa: E731
    pose(1, 0.0)
    time.sleep(0.08)
    pose(2, 0.017)  # sent on time, came late
    time.sleep(0.08)
    pose(3, 0.097)  # sent late
    time.sleep(0.08)
    pose(9, 0.177)  # some never came
    pose(10, 0.194)
    link._loop.call_soon_threadsafe(time.sleep, 0.08)
    time.sleep(0.1)
    pose(11, 0.21)
    stalls = link.stats()["stalls"]
    assert (stalls["network"], stalls["phone"], stalls["computer"]) == (2, 1, 1)
    assert 80 <= stalls["worst_ms"] < 200 and stalls["network_last_10_s"] == 2


def test_camera_frames_match_their_capture_time(link, phones):
    # Brightness is a sawtooth in the phone's clock, so a decoded frame says when it was taken.
    period, span = 1.0, 200
    phones(link.uri, lambda t: Hand(np.zeros(3), IDENTITY), paint=lambda t: int(20 + span * (t % period) / period))
    wait(lambda: len(link._frames) > 45, 10)
    errors = []
    for at, rgb in list(link._frames)[15:]:
        phase = ((at + FakePhone.CLOCK_OFFSET) % period) / period
        shown = (rgb[100:500, 100:400].mean() - 20) / span
        if 0.1 < phase < 0.9:
            errors.append(abs(shown - phase) * period)
    assert np.median(errors) < 0.012 and link.unreadable_frames <= 2  # one level of grey is 5 ms


def test_wrong_key_is_refused(link):
    phone = FakePhone(pairing_uri("127.0.0.1", link.port, bytes(16)), lambda t: Hand(np.zeros(3), IDENTITY))
    with pytest.raises(ConnectionError, match="Scan the QR code again"):
        phone.start()
    assert not link.connected


def post(link, path, body, headers={}):
    request = urllib.request.Request(
        f"http://127.0.0.1:{link.port}{path}", body, {"Content-Type": "application/json", **headers}
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_tampered_and_malformed_offers(link):
    nonce, sdp = "n" * 32, "v=0\r\n"
    good = {"nonce": nonce, "sdp": sdp, "mac": sign(KEY, "offer", nonce, sdp)}
    assert post(link, "/offer", json.dumps(good | {"sdp": sdp + "a=evil\r\n"}).encode()) == 403
    assert post(link, "/offer", b"[]") == 400
    assert post(link, "/offer", json.dumps(good).encode()) == 400  # genuine but not usable SDP
    assert post(link, "/offer", json.dumps(good).encode()) == 403  # and now a replay


def test_dashboard_is_closed_to_rebinding_and_form_posts(link):
    assert post(link, "/command", b'{"t":"reset"}') == 200
    assert post(link, "/command", b'{"t":"reset"}', {"Host": "evil.example"}) == 403
    assert post(link, "/command", b'{"t":"reset"}', {"Content-Type": "text/plain"}) == 415


def test_a_new_phone_replaces_the_old_one(link, phones):
    phones(link.uri, lambda t: Hand(np.zeros(3), IDENTITY))
    phones(link.uri, lambda t: Hand(np.ones(3), IDENTITY))
    wait(lambda: link.latest()[0] is not None)
    time.sleep(0.3)
    assert link.latest()[0].pos[0] == 1 and link.connected


def test_key_is_private_and_stable(tmp_path):
    path = tmp_path / "sub/key"
    key = load_key(path)
    assert load_key(path) == key and path.stat().st_mode & 0o777 == 0o600
    assert load_key(path, renew=True) != key


def test_isaac_device_deltas_add_up(link, phones):
    state = {"start": None}

    def hand(t):
        if state["start"] is None:
            return Hand(np.zeros(3), IDENTITY)
        u = np.clip((t - state["start"] - 0.2) / 0.5, 0, 1)  # take hold, then move
        return Hand(np.array([0, 0.1 * u, 0]), IDENTITY, grip=1.0, clutch=True)

    phone = phones(link.uri, hand)
    device = Se3Phone(link=link)
    pressed = []
    device.add_callback("R", lambda: pressed.append(1))
    phone.press("reset")
    wait(lambda: link.latest()[0] is not None)  # the pose channel is up
    state["start"] = phone.clock()
    total, end = np.zeros(6), time.monotonic() + 1.5
    while time.monotonic() < end:
        command = device.command()
        total += command[:6]
        time.sleep(1 / 60)
    np.testing.assert_allclose(total, [0, 0, 0.1, 0, 0, 0], atol=0.004)
    assert command.shape == (7,) and command[6] == -1 and pressed == [1]
