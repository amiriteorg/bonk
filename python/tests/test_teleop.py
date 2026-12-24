"""The mapping, checked against directions worked out by hand rather than its own formula."""

import numpy as np
import pytest
from bonk_teleop.filters import ClockSync
from bonk_teleop.geometry import mat_to_quat, mat_to_rotvec, quat_to_mat, rotvec_to_mat
from bonk_teleop.protocol import PoseSample
from bonk_teleop.teleop import Limits, TeleopMapper

# Phone world is +Y up; at yaw 0 the operator faces -Z with +X to their right.
UPRIGHT = np.eye(3)  # screen towards the operator, top edge up
FLAT = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # screen up, top edge forward


class Hand:
    def __init__(self, mapper, rot=FLAT, yaw=0.0):
        self.m, self.t, self.seq = mapper, 0.0, 0
        self.yaw = rotvec_to_mat(np.array([0, yaw, 0]))
        self.pos, self.rot = np.array([0.4, 1.2, -0.7]), self.yaw @ rot

    def step(self, clutch=True, tracking=True, age=0.0, grip=0.0, dt=1 / 60):
        self.t += dt
        self.seq += 1
        q = np.roll(mat_to_quat(self.rot), -1)
        return self.m.step(PoseSample(self.seq, self.t, self.pos, q, grip, np.zeros(3), clutch, tracking), age, self.t)

    def move(self, d=(0, 0, 0), turn=(0, 0, 0), n=60, settle=60, **kw):
        """d and turn are in the operator's own frame: x right, y up, -z forward."""
        d, w = self.yaw @ np.array(d, float), self.yaw @ np.array(turn, float)
        self.step(**kw)  # take hold before moving
        for _ in range(n):
            self.pos = self.pos + d / n
            self.rot = rotvec_to_mat(w / n) @ self.rot
            out = self.step(**kw)
        for _ in range(settle):
            out = self.step(**kw)
        return out


def mapper(**kw):
    m = TeleopMapper(**kw)
    m.reset(np.array([0.5, 0.0, 0.3]), rotvec_to_mat(np.array([np.pi, 0, 0])))
    return m


@pytest.mark.parametrize("rot", [UPRIGHT, FLAT], ids=["upright", "flat"])
@pytest.mark.parametrize("yaw", [0.0, 1.0, -2.5])
@pytest.mark.parametrize("move,expected", [
    ((0, 0, -0.1), (0.1, 0, 0)),  # away from me -> robot +x (its forward)
    ((0.1, 0, 0), (0, -0.1, 0)),  # my right -> robot -y
    ((0, 0.1, 0), (0, 0, 0.1)),  # up -> up
])  # fmt: skip
def test_directions(rot, yaw, move, expected):
    out = Hand(mapper(), rot, yaw).move(move)
    np.testing.assert_allclose(out.pos - [0.5, 0, 0.3], expected, atol=5e-4)


def test_follows_the_camera_heading():
    out = Hand(mapper(forward=(0, 1, 0))).move((0, 0, -0.1))
    np.testing.assert_allclose(out.pos - [0.5, 0, 0.3], (0, 0.1, 0), atol=5e-4)


def test_rotation_turns_about_the_same_world_axis():
    m = mapper()
    before = m.target.rot
    out = Hand(m, yaw=0.8).move(turn=(0, 0.5, 0))  # anticlockwise seen from above
    np.testing.assert_allclose(mat_to_rotvec(out.rot @ before.T), (0, 0, 0.5), atol=2e-3)
    out = Hand(m2 := mapper()).move(turn=(0, 0, -0.5))  # roll right, about my forward
    np.testing.assert_allclose(mat_to_rotvec(out.rot @ before.T), (0.5, 0, 0), atol=2e-3)
    assert m2.target.active


def test_reclutch_never_moves_the_target():
    m = mapper()
    hand = Hand(m)
    parked = hand.move((0, 0, -0.1)).pos
    hand.move((0.3, -0.2, 0.4), clutch=False)
    assert np.array_equal(m.target.pos, parked) and not m.target.active
    np.testing.assert_allclose(hand.step().pos, parked, atol=1e-9)
    np.testing.assert_allclose(hand.move((0, 0.05, 0)).pos, parked + [0, 0, 0.05], atol=5e-4)


@pytest.mark.parametrize("fault,reason", [({"age": 0.2}, "signal lost"), ({"tracking": False}, "tracking lost")])
def test_faults_freeze_and_resume_without_a_jump(fault, reason):
    m = mapper()
    hand = Hand(m)
    parked = hand.move((0, 0, -0.1)).pos
    out = hand.move((0.2, 0.2, 0.2), **fault)  # hand keeps moving, clutch still held
    assert out.reason == reason and np.array_equal(out.pos, parked)
    np.testing.assert_allclose(hand.step().pos, parked, atol=1e-9)


def test_lost_signal_holds_the_gripper():
    hand = Hand(mapper())
    hand.step(grip=1.0)
    assert hand.step(grip=0.0, age=1.0).grip == 1.0


def test_tracking_relocalisation_does_not_move_the_arm():
    m = mapper()
    hand = Hand(m)
    parked = hand.move((0, 0, -0.1)).pos
    hand.pos = hand.pos + [0.5, 0, 0]  # half a metre in one frame
    np.testing.assert_allclose(hand.step().pos, parked, atol=1e-6)
    np.testing.assert_allclose(hand.move((0, 0.05, 0)).pos, parked + [0, 0, 0.05], atol=5e-4)


def test_packet_loss_does_not_drift():
    a, b = mapper(), mapper()
    ha, hb = Hand(a), Hand(b)
    rng = np.random.default_rng(1)
    for i in range(300):
        d = 0.002 * np.array([np.sin(i / 20), np.cos(i / 15), np.sin(i / 10)])
        ha.pos, hb.pos = ha.pos + d, hb.pos + d
        ha.step()
        if rng.random() > 0.3:
            hb.step()
        else:
            hb.t += 1 / 60
    for h in (ha, hb):
        h.move(settle=60)
    np.testing.assert_allclose(a.target.pos, b.target.pos, atol=1e-4)


def reach(stall, bridge):
    """A 30 cm reach in 0.8 s, seen at 120 Hz, with every pose of `stall` seconds arriving at its end."""
    m = mapper(limits=Limits(speed=10))
    m.BRIDGE_S = bridge
    along = lambda t: 0.3 * np.clip(t / 0.8, 0, 1) ** 2 * (3 - 2 * np.clip(t / 0.8, 0, 1))  # noqa: E731
    out = []
    for i in range(180):
        now = i / 120
        sent = np.floor(now * 60) / 60
        if 0.3 <= now < 0.3 + stall:
            sent = 0.3
        pose = PoseSample(int(sent * 60), sent, np.array([0, along(sent), 0]), [0, 0, 0, 1.0], 0, np.zeros(3), True, True)
        out.append(m.step(pose, now - sent, now).pos[2] - 0.3)
    return np.array(out), along(np.arange(180) / 120)


def test_a_short_stall_does_not_stop_the_arm():
    off, hand = reach(0.07, 0.0)
    on, _ = reach(0.07, TeleopMapper.BRIDGE_S)
    during = slice(37, 45)
    assert np.diff(off[during]).min() < 1e-6  # without bridging it stood still
    assert np.diff(on[during]).min() > 0.0015  # the hand moves 0.0045 a tick here
    assert np.abs(on - hand).max() < 0.6 * np.abs(off - hand).max()
    assert on.max() < 0.302 and on[-1] == pytest.approx(0.3, abs=5e-4)  # and does not run on past the hand


def test_after_a_reset_the_gripper_waits_for_the_phone():
    m = mapper()
    hand = Hand(m)
    hand.step(grip=1.0)
    m.reset(m.target.pos, m.target.rot, sync_grip=True)
    assert hand.step(grip=1.0).grip == 0 and hand.step(grip=1.0, clutch=False).grip == 0
    assert m.grip_message() == {"t": "grip", "value": 0.0}
    hand.step(grip=0.0)
    assert m.grip_message() is None and hand.step(grip=0.7).grip == 0.7


def test_limits():
    lim = Limits(low=np.array([0.4, -0.1, 0.05]), high=np.array([0.6, 0.1, 0.5]), speed=0.2)
    m = mapper(limits=lim)
    hand = Hand(m)
    last = m.target.pos
    for _ in range(60):
        hand.pos = hand.pos + [0, -0.02, 0]
        pos = hand.step().pos
        assert np.linalg.norm(pos - last) <= 0.2 / 60 + 1e-9
        last = pos
    assert hand.move(settle=200).pos[2] == pytest.approx(0.05)


def test_scale():
    out = Hand(mapper(scale=0.5)).move((0, 0.1, 0))
    assert out.pos[2] == pytest.approx(0.35, abs=5e-4)


def test_filter_quiets_a_still_hand_without_lagging_a_fast_one():
    m = mapper()
    hand, rng = Hand(m), np.random.default_rng(0)
    base, track = hand.pos.copy(), []
    for _ in range(300):
        hand.pos = base + rng.normal(0, 0.001, 3)
        track.append(hand.step().pos)
    assert np.std(track[60:], axis=0).max() < 0.0006
    m = mapper(limits=Limits(speed=10))
    hand = Hand(m)
    for _ in range(60):
        hand.pos = hand.pos + [0, 0.5 / 60, 0]  # 0.5 m/s
        out = hand.step()
    lag_s = (0.5 * 59 / 60 - (out.pos[2] - 0.3)) / 0.5
    assert lag_s < 0.020


def test_rotation_helpers():
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.normal(size=3)
        v *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(v)
        m = rotvec_to_mat(v)
        np.testing.assert_allclose(mat_to_rotvec(m), v, atol=1e-6)
        np.testing.assert_allclose(quat_to_mat(mat_to_quat(m)), m, atol=1e-9)


def test_clock_sync_ignores_queueing_delay():
    clock, rng = ClockSync(), np.random.default_rng(0)
    for i in range(50):
        up, down = 0.002 + rng.exponential(0.02), 0.002 + rng.exponential(0.02)
        clock.add(i, i + up - 777.0, i + up + down)
    assert clock.offset == pytest.approx(777.0, abs=0.004)
