"""Needs the robot models (downloaded on first run) and an OpenGL context."""

import json
import os

import av
import numpy as np
import pyarrow.parquet as pq
import pytest
from bonk_teleop.app import SimApp
from bonk_teleop.demo import Operator, run
from bonk_teleop.fake_phone import FakePhone, Hand
from bonk_teleop.geometry import rotvec_to_mat
from bonk_teleop.link import PhoneLink
from bonk_teleop.protocol import PoseSample
from bonk_teleop.sim import robots
from bonk_teleop.sim.robots import ROBOTS
from bonk_teleop.sim.tasks import TASKS
from bonk_teleop.sim.world import World
from bonk_teleop.teleop import Target, TeleopMapper


def by_phone(world, seed):
    """Operators -> pose packets -> mappers -> IK -> physics, faster than real time."""
    mappers = [TeleopMapper(world.forward, limits=arm.limits) for arm in world.arms]
    for mapper, tool in zip(mappers, world.commanded()):
        mapper.reset(*tool)
    operators = [Operator(world, arm=k) for k in range(len(world.arms))]
    assert world.progress() < 0.1
    seconds = max(o.begin(0.0) for o in operators)
    for i in range(int((seconds + 0.5) / world.CONTROL_DT)):
        t = i * world.CONTROL_DT
        targets = []
        for mapper, operator in zip(mappers, operators):
            h = operator.hand(t)
            packet = PoseSample(i, t, h.pos, h.quat, h.grip, np.zeros(3), h.clutch, True).pack()
            targets.append(mapper.step(PoseSample.unpack(packet), 0.0, t))
        world.step(*targets)
    return world.progress() >= 1


# Every pair that `bonk-teleop robots` says works takes minutes, so by default only a sample.
PAIRS = [(r, t) for r in ROBOTS for t in TASKS if robots.tested(r, t) == 4]
SAMPLE = [(r, t) for r, t in PAIRS if t == "cube" or r == "panda"] + [("so100", "lift"), ("xarm7", "handover")]


@pytest.mark.parametrize("robot,task", PAIRS if os.environ.get("BONK_TELEOP_ALL") else SAMPLE)
def test_task_can_be_done_with_a_phone(robot, task):
    for seed in range(4) if (robot, task) not in SAMPLE or robot == "panda" else (0,):
        assert by_phone(World(ROBOTS[robot], TASKS[task], seed=seed), seed), seed


@pytest.mark.parametrize("robot", ROBOTS)
def test_unreachable_targets_stay_within_joint_limits(robot):
    world = World(ROBOTS[robot], TASKS["cube"], seed=0)
    mapper_target = TeleopMapper(world.forward)
    mapper_target.reset(np.array([3.0, 3.0, 3.0]), np.eye(3))
    for _ in range(240):
        before = world.ik.q.copy()
        world.step(mapper_target.target)
        assert np.all(world.ik.q >= world.ik.low - 1e-9) and np.all(world.ik.q <= world.ik.high + 1e-9)
        assert np.abs(world.ik.q - before).max() <= world.robot.joint_speed * world.CONTROL_DT + 1e-9
    assert np.isfinite(world.data.qpos).all()


@pytest.mark.parametrize("tilt", [0, 20, 35])
@pytest.mark.parametrize("robot", ROBOTS)
def test_the_gripper_works_as_low_as_the_arm_goes(robot, tilt):
    """A real operator pushed the fingertips into the table, where friction held them shut."""
    world = World(ROBOTS[robot], TASKS["cube"], seed=0)
    world.task._place(world.model, world.data, "cube", world.robot.center[0], 0.3 * world.robot.size, 0.02)
    pos, rot = world.commanded()[0]
    rot = rotvec_to_mat(np.array([0, np.radians(tilt), 0])) @ rot
    down = np.array([world.robot.center[0], world.robot.center[1] - 0.05, world.limits.low[2]])  # bare table
    for ticks, grip in ((300, 0.0), (90, 1.0), (90, 0.0), (90, 0.5)):
        for _ in range(ticks):
            pos = pos + np.clip(down - pos, -0.003, 0.003)
            world.step(Target(pos, rot, grip, True))
        assert world.state()[-1] == pytest.approx(grip, abs=0.06)


def test_a_reset_opens_the_gripper_and_tells_the_phone(port):
    link = PhoneLink(port=port, key=bytes(16), host_ip="127.0.0.1")
    app = SimApp(link, World(ROBOTS["panda"], TASKS["cube"], seed=0), None)
    with link:
        # Like the app: the gripper stays shut until the computer opens it.
        phone = FakePhone(link.uri, lambda t: Hand(np.zeros(3), np.array([0, 0, 0, 1.0]), 0.0 if phone_opened() else 1.0))
        phone_opened = lambda: len(phone.grips) >= 1 + resets  # noqa: E731
        resets = 0
        phone.start()
        app.run(1.0)
        assert phone.grips and app.mapper.grip_message() is None
        resets = len(phone.grips)  # the operator closes it again
        app.run(0)
        phone.press("reset")
        app.run(1.0)
        assert len(phone.grips) > resets and app.mapper.grip_message() is None and app.world.arms[0].grip == 0
        phone.stop()
    app.close()


def test_record_over_webrtc_in_real_time(port, tmp_path):
    """The whole product: phone, WebRTC, simulator, phone camera, dataset."""
    root = tmp_path / "demo"
    link = PhoneLink(port=port, key=bytes(16), host_ip="127.0.0.1", camera=True)
    world = World(ROBOTS["panda"], TASKS["cube"], seed=3)
    app = SimApp(link, world, root)
    operator = Operator(world)
    with link:
        phone = FakePhone(link.uri, operator.hand).start()
        assert run(app, phone, operator, 1) == [True]
        phone.stop()
    app.close()
    assert app.recorder.error is None and "success" in phone.haptics and "contact" in phone.haptics
    assert phone.view_frames > 100

    info = json.loads((root / "meta/info.json").read_text())
    n = info["total_frames"]
    assert info["total_episodes"] == 1 and n > 150
    rows = pq.read_table(root / "data").to_pydict()
    state, action = np.array(rows["observation.state"]), np.array(rows["action"])
    # Arms trail their commands: action must lead state, not equal or lag it.
    lead = [np.abs(action[: n - 20, :7] - state[k : n - 20 + k, :7]).mean() for k in range(12)]
    assert 0 < int(np.argmin(lead)) < 12
    assert np.abs(np.array(rows["teleop.phone_image_offset"])).max() < 0.05
    for key in ("front", "wrist", "phone"):
        with av.open(str(root / f"videos/observation.images.{key}/chunk-000/file-000.mp4")) as v:
            assert sum(1 for _ in v.decode(video=0)) == n


def test_replaying_the_recorded_actions_repeats_the_task(port, tmp_path):
    """The dataset is only worth having if its actions, at 30 Hz, do the job."""
    root = tmp_path / "demo"
    link = PhoneLink(port=port, key=bytes(16), host_ip="127.0.0.1")
    app = SimApp(link, World(ROBOTS["panda"], TASKS["cube"], seed=5), root)
    operator = Operator(app.world)
    with link:
        phone = FakePhone(link.uri, operator.hand).start()
        assert run(app, phone, operator, 1) == [True]
        phone.stop()
    app.close()
    actions = np.array(pq.read_table(root / "data").to_pydict()["action"])

    world = World(ROBOTS["panda"], TASKS["cube"], seed=5)  # same seed, same cube
    for a in actions:
        for _ in range(4):
            world.play(a)
    assert world.progress() >= 1
