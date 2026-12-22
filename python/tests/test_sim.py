"""Needs the robot models (downloaded on first run) and an OpenGL context."""

import json

import av
import numpy as np
import pyarrow.parquet as pq
import pytest
from bonk_teleop.app import SimApp
from bonk_teleop.demo import Operator, run
from bonk_teleop.fake_phone import FakePhone
from bonk_teleop.link import PhoneLink
from bonk_teleop.protocol import PoseSample
from bonk_teleop.sim.robots import ROBOTS
from bonk_teleop.sim.tasks import TASKS
from bonk_teleop.sim.world import World
from bonk_teleop.teleop import TeleopMapper


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("robot,task", [("panda", "cube"), ("panda", "pour"), ("panda", "towel"), ("so101", "cube")])
def test_task_can_be_done_with_a_phone(robot, task, seed):
    """Operator -> pose packets -> mapper -> IK -> physics, faster than real time."""
    world = World(ROBOTS[robot], TASKS[task], seed=seed)
    mapper = TeleopMapper(world.forward, limits=world.limits)
    mapper.reset(*world.ik.forward())
    operator = Operator(world)
    assert world.progress() < 0.1
    seconds = operator.begin(0.0)
    for i in range(int((seconds + 0.5) / world.CONTROL_DT)):
        t = i * world.CONTROL_DT
        h = operator.hand(t)
        packet = PoseSample(i, t, h.pos, h.quat, h.grip, np.zeros(3), h.clutch, True).pack()
        world.step(mapper.step(PoseSample.unpack(packet), 0.0, t))
    assert world.progress() >= 1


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

    import mujoco

    world = World(ROBOTS["panda"], TASKS["cube"], seed=5)  # same seed, same cube
    for a in actions:
        world.ik.q, world.grip = a[:7], a[7]
        world._command()
        for _ in range(4 * world.substeps):
            mujoco.mj_step(world.model, world.data)
    assert world.progress() >= 1
