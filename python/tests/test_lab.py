"""The Lab: control modes, keyboard, policies and taking over, switching, scans, multiplying."""

import asyncio
import json
import shutil
import time
from pathlib import Path

import aiohttp
import mujoco
import numpy as np
import pyarrow.parquet as pq
import pytest
from bonk_teleop.app import SimApp
from bonk_teleop.demos import Demo, Replay, run
from bonk_teleop.desk import DeskHand
from bonk_teleop.link import PhoneLink
from bonk_teleop.policies import Learned, Script, Taught
from bonk_teleop.modes import MODES, Assist, Goal
from bonk_teleop.multiply import missed, multiply
from bonk_teleop.protocol import PoseSample
from bonk_teleop.sim.fit import from_file
from bonk_teleop.sim.robots import ROBOTS, fetch
from bonk_teleop.sim.room import Room, colour, enter
from bonk_teleop.sim.splats import Splats
from bonk_teleop.sim.tasks import TASKS
from bonk_teleop.sim.things import Thing, fit
from bonk_teleop.sim.world import World
from bonk_teleop.teleop import TeleopMapper
from human import attempt

SCAN = Path(__file__).parents[2] / "fixtures/desk.bonk"
THINGS = Path(__file__).parents[2] / "fixtures/room.bonk"  # its objects told apart
IDENTITY = np.array([0, 0, 0, 1.0])


def scene(robot="panda", task="cube", seed=0, **kw):
    return World(ROBOTS[robot], TASKS[task], seed=seed, **kw)


class Lab:
    """The app without a browser: commands go in as if from the page."""

    def __init__(self, port, world, **kw):
        self.link = PhoneLink(port=port, key=bytes(16), host_ip="127.0.0.1")
        self.app = SimApp(self.link, world, **kw)

    def go(self, seconds, *commands):
        for command in commands:
            self.link.press(command)
        self.app.run(seconds)

    def hold(self, seconds, **hand):
        for _ in range(round(seconds * 30)):
            self.go(1 / 30, {"t": "hand", "hold": True, **hand})
        self.link.press({"t": "hand"})

    def at(self, arm=0):
        return self.app.world.commanded()[arm][0]


@pytest.fixture
def lab(port):
    made = []

    def make(world, **kw):
        made.append(Lab(port, world, **kw))
        return made[-1]

    yield make
    for one in made:
        one.app.close()


# ---- control modes ----


@pytest.mark.parametrize("task", ["cube", "stack", "insert"])
@pytest.mark.parametrize("mode", MODES)
def test_every_mode_can_do_the_tasks(mode, task):
    """An operator with a shaky hand, who sees everything 0.2 s late and 15 mm off."""
    for seed in range(2):
        assert attempt(scene(task=task, seed=seed), mode, misjudge=0.015, seed=seed)[0]


def test_assistance_makes_up_for_misjudgement():
    """30 mm off is a miss by hand. See docs/LAB.md for more of these."""
    done = {m: sum(attempt(scene(seed=s), m, misjudge=0.03, seed=s)[0] for s in range(5)) for m in ("follow", "assist")}
    assert done["follow"] <= 2 and done["assist"] >= 4


def drive(mode, path, start=(0.0, 0.0, 0.2)):
    """Feed a hand's path (metres, robot frame: forward is x) to a mode at 120 Hz."""
    mapper = TeleopMapper(mode=mode)
    mapper.reset(np.array(start), np.diag([1.0, -1, -1]))
    out = []
    for i, p in enumerate(path):
        phone = np.array([-p[1], p[2], -p[0]])
        out.append(mapper.step(PoseSample(i, i / 120, phone, IDENTITY, 0, np.zeros(3), True, True), 0, i / 120).pos)
    return np.array(out)


def test_assistance_only_moves_with_the_hand_and_a_firm_pull_wins():
    goal = Goal("cube", np.array([0.1, 0.0, 0.05]))
    still = drive(Assist(lambda: [goal]), np.zeros((240, 3)))
    assert np.abs(still - still[0]).max() < 1e-6
    there = np.linspace([0, 0, 0], [0.09, 0.015, -0.15], 180)
    near = drive(Assist(lambda: [goal]), there)[-1]
    assert np.linalg.norm(near - goal.pos) < 0.5 * np.linalg.norm(np.array([0, 0, 0.2]) + there[-1] - goal.pos)
    away = np.concatenate([there, np.linspace(there[-1], there[-1] + [0, 0.2, 0], 120)])
    assert drive(Assist(lambda: [goal]), away)[-1][1] > 0.1


def test_assistance_picks_the_goal_the_hand_heads_for():
    goals = [Goal("left", np.array([0.2, 0.1, 0.2])), Goal("right", np.array([0.2, -0.1, 0.2]))]
    for goal in goals:
        mode = Assist(lambda: goals)
        drive(mode, np.linspace([0, 0, 0], 0.7 * (goal.pos - [0, 0, 0.2]), 120))
        assert mode.guess == goal.name and mode.belief[goal.name] > 0.8


def test_changing_mode_while_driving_does_not_move_the_arm():
    mapper = TeleopMapper()
    mapper.reset(np.zeros(3), np.eye(3))
    names = [*MODES, *MODES]
    for i in range(120 * len(names)):
        if i % 120 == 0:
            mapper.use(MODES[names[i // 120]]())
        p = np.array([0.1 * np.sin(i / 40), 0.05 * np.sin(i / 25), 0.0])
        before = mapper.target.pos
        after = mapper.step(PoseSample(i, i / 120, p, IDENTITY, 0, np.zeros(3), True, True), 0, i / 120).pos
        assert np.linalg.norm(after - before) < 0.006


# ---- keyboard ----


def test_keys_move_the_way_the_viewer_looks_and_stop_when_the_page_goes_quiet():
    desk = DeskHand()
    desk.hear({"move": [0, 0, 1], "hold": True})
    for i in range(24):
        desk.sample(i / 120)
    assert desk.pos[2] < -0.02 and abs(desk.pos[0]) < 1e-9
    desk.clear()
    desk.yaw = np.pi / 2
    desk.hear({"move": [0, 0, 1], "hold": True})
    for i in range(24):
        desk.sample(i / 120)
    assert desk.pos[0] < -0.02 and abs(desk.pos[2]) < 1e-9
    time.sleep(DeskHand.SILENT_S + 0.05)
    assert not desk.holding and not desk.sample(1.0).clutch


def test_the_first_key_can_be_the_gripper(lab):
    one = lab(scene())
    one.go(0.2, {"t": "hand", "grip": 1, "hold": True})  # left over from before a reset
    assert one.app.world.arms[0].grip == 0
    one.go(0.2, {"t": "hand", "grip": 1, "hold": True, "meant": True})
    assert one.app.world.arms[0].grip == 1


def test_another_device_takes_over_without_a_jump_or_opening_the_gripper():
    mapper = TeleopMapper()
    mapper.reset(np.zeros(3), np.eye(3))
    give = lambda i, p, grip: mapper.step(PoseSample(i, i / 60, np.array(p), IDENTITY, grip, np.zeros(3), True, True), 0, i / 60)  # noqa: E731
    for i in range(30):
        give(i, [0, 0, -0.001 * i], 1.0)
    before = mapper.target
    assert before.grip == 1
    mapper.listen_to("desk")
    after = give(30, [5.0, 5.0, 5.0], 0.0)
    assert np.allclose(after.pos, before.pos) and after.grip == 1  # until it agrees once
    give(31, [5.0, 5.0, 5.0], 1.0)
    assert give(32, [5.0, 5.0, 5.0], 0.0).grip == 0


def test_only_the_dashboard_may_open_the_socket(port):
    with PhoneLink(port=port, key=bytes(16), host_ip="127.0.0.1") as link:

        async def talk(origin):
            async with aiohttp.ClientSession() as session:
                headers = {"Origin": origin} if origin else {}
                async with session.ws_connect(f"http://127.0.0.1:{port}/hand", headers=headers) as ws:
                    for text in ("nonsense", "[1]", json.dumps({"t": "hand"})):
                        await ws.send_str(text)
                    await asyncio.sleep(0.2)

        for origin in ("http://evil.example", None, f"http://127.0.0.1:{port + 1}"):
            with pytest.raises(aiohttp.WSServerHandshakeError):
                asyncio.run(talk(origin))
        asyncio.run(talk(f"http://127.0.0.1:{port}"))
        assert link.commands() == [{"t": "hand"}]


# ---- the app ----


def test_one_hand_drives_two_arms_in_mirror(lab):
    one = lab(scene("xarm7", "lift"))
    one.go(0.1, {"t": "arm", "name": "both"})
    left, right = one.at(0), one.at(1)
    one.hold(0.6, move=[1, 0.5, 0])
    a, b = one.at(0) - left, one.at(1) - right
    assert abs(a[1]) > 0.04 and np.allclose(a, b * [1, -1, 1], atol=0.004)
    one.go(0.5, {"t": "arm", "name": "right"})
    left = one.at(0)
    one.hold(0.4, move=[0, 1, 0])
    assert np.allclose(one.at(0), left, atol=1e-3)


def test_taking_over_from_a_policy_and_handing_back(lab, tmp_path):
    one = lab(scene(), dataset=tmp_path / "d")
    one.go(1.0, {"t": "record"}, {"t": "policy", "name": "script"})
    assert one.link.lab["pilot"] == "policy"
    before = one.at()
    one.hold(0.6, move=[0, 1, 0])  # up, which the plan was not doing
    assert one.link.lab["pilot"] == "you" and one.at()[2] - before[2] > 0.05
    # It waits before carrying on, then makes a new plan from where the arm was left.
    held = one.at()
    one.go(0.4)
    assert np.allclose(one.at(), held, atol=0.02)
    one.go(9)
    assert one.link.lab["pilot"] == "policy" and one.app.world.progress() >= 1
    one.go(1.0, {"t": "save"})
    one.app.close()
    clutch = np.array(pq.read_table(tmp_path / "d/data").to_pydict()["teleop.clutch"])
    assert 12 <= clutch.sum() <= 24 and clutch[:25].sum() == 0  # the frames a person drove, and only those


def test_nudging_a_policy_adds_to_what_it_does(lab):
    one, other = lab(scene()), scene()
    from bonk_teleop.policies import Script

    alone = Script()
    alone.begin(other)
    one.go(0, {"t": "policy", "name": "script"}, {"t": "nudge", "on": True})
    one.hold(0.4, move=[0, 1, 0])
    for _ in range(round(one.app.policy.t * 120)):
        alone.step(other)
    up = one.at() - other.commanded()[0][0]
    assert 0.03 < up[2] < 0.1 and np.abs(up[:2]).max() < 0.02  # raised, and still following the plan
    one.go(9)
    assert one.app.world.progress() >= 1


def test_a_task_shown_once_is_repeated_on_a_new_layout(lab, tmp_path):
    one = lab(scene(seed=3), dataset=tmp_path / "d")
    one.go(0.1, {"t": "policy", "name": "taught"})
    assert one.app.policy is None and "once first" in one.app.note
    one.go(8.5, {"t": "record"}, {"t": "policy", "name": "script"})
    one.go(1.5, {"t": "save"})
    cube = one.app.world.data.body("cube").xpos.copy()
    one.go(9, {"t": "policy", "name": "taught"}, {"t": "reset"})
    assert one.app.episodes == 1 and one.app.world.progress() >= 1
    assert np.linalg.norm(cube - one.app.world.data.body("cube").xpos) > 0.02


def test_switching_robot_and_task_while_running(lab, tmp_path):
    one = lab(scene(), dataset=tmp_path / "panda-cube", library=tmp_path)
    one.hold(0.3, move=[0, 1, 0])
    one.go(0.05, {"t": "setup", "robot": "xarm7", "task": "handover"})
    deadline = time.monotonic() + 30
    while one.app.world.robot.name != "xarm7" and time.monotonic() < deadline:
        before = one.app.sim_time
        one.go(0.1)
        assert one.app.sim_time > before  # it does not stop meanwhile
    assert one.app.world.task.name == "handover" and len(one.app.mappers) == 2
    one.go(0.5, {"t": "record"})
    one.go(0.8, {"t": "save"})
    info = json.loads((tmp_path / "xarm7-handover/meta/info.json").read_text())
    assert info["total_episodes"] == 1 and info["features"]["action"]["shape"] == [16]
    assert {"observation.images.left_wrist", "observation.images.right_wrist"} <= info["features"].keys()
    assert not (tmp_path / "panda-cube").exists()  # nothing was recorded there


def test_a_policy_or_dataset_that_does_not_fit_is_refused(lab, tmp_path, monkeypatch):
    """Neither may stop the arm that is being driven."""
    one = lab(scene(), library=tmp_path)
    one.app.trained = tmp_path

    def picky(state, images):
        raise ValueError("this policy also wants a head camera")

    for act, why in ((lambda state, images: np.zeros(6), "moves 6 joints"), (picky, "head camera")):
        monkeypatch.setattr(Learned, "load", lambda folder, act=act: Learned(act, lambda: None))
        one.go(0.1, {"t": "policy", "name": "learned"})
        assert one.app.policy is None and why in one.app.note

    (tmp_path / "xarm7-cube/meta").mkdir(parents=True)
    (tmp_path / "xarm7-cube/meta/info.json").write_text('{"fps": 10, "features": {}, "total_episodes": 1}')
    one.go(0.05, {"t": "setup", "robot": "xarm7", "task": "cube"})
    deadline = time.monotonic() + 30
    while one.app.world.robot.name != "xarm7" and time.monotonic() < deadline:
        one.go(0.1)
    assert "Cannot record" in one.app.note and not one.app.recording
    at = one.at()
    one.hold(0.4, move=[0, 1, 0])
    assert np.linalg.norm(one.at() - at) > 0.02


def test_keys_go_the_same_way_after_turning_and_changing_arm(lab):
    """A review found that a new arm took the turned gripper for a new forward."""
    one = lab(scene("panda", "lift"))
    one.go(0.05, {"t": "arm", "name": "left"})
    one.hold(1.2, turn=[0, 1, 0])
    one.go(0.1, {"t": "arm", "name": "right"})
    at = one.at(1)
    one.hold(0.6, move=[0, 0, 1])
    moved = one.at(1) - at
    assert moved[0] > 0.05 and abs(moved[1]) < 0.01


def test_mirroring_during_a_hold_does_not_swing_the_arm(lab):
    one = lab(scene("panda", "lift"))
    one.go(0.05, {"t": "arm", "name": "right"})
    one.hold(0.7, move=[1, 0, 0])
    at = one.at(1)
    one.go(0.3, {"t": "hand", "hold": True}, {"t": "arm", "name": "both"})
    assert np.linalg.norm(one.at(1) - at) < 0.02


def test_forward_is_forgotten_for_every_device():
    mapper = TeleopMapper()
    mapper.reset(np.zeros(3), np.eye(3))
    give = lambda i, p, yaw: mapper.step(  # noqa: E731
        PoseSample(i, i / 60, np.array(p, float), np.array([0, np.sin(yaw / 2), 0, np.cos(yaw / 2)]), 0, np.zeros(3), True, True), 0, i / 60
    )
    give(0, [0, 0, 0], 0)
    mapper.listen_to("nobody")
    mapper.align()
    mapper.listen_to("phone")
    for i in range(1, 40):  # now facing left, and moving that way
        give(i, [-0.002 * i, 0, 0], np.pi / 2)
    assert mapper.target.pos[0] > 0.05 and abs(mapper.target.pos[1]) < 0.01


def test_a_new_scene_never_costs_a_recording(lab, tmp_path):
    one = lab(scene(), dataset=tmp_path / "panda-cube", library=tmp_path)
    one.app.building = "something slow"
    one.go(0.1, {"t": "record"})
    assert not one.app.recording and "Wait" in one.app.note
    one.app.building = ""
    one.go(0.3, {"t": "record"})
    one.app._built.append(scene("xarm7"))
    one.go(0.2)
    assert one.app.recording and one.app.world.robot.name == "panda"
    one.go(0.5, {"t": "save"})
    assert one.app.world.robot.name == "xarm7"
    assert len(Demo.all(tmp_path / "panda-cube")) == 1


def test_recordings_that_do_not_fit_or_open_are_explained(lab, shown, tmp_path):
    shutil.copytree(shown / "cube", tmp_path / "mixed")
    one = lab(scene(task="stack"), dataset=tmp_path / "mixed")
    one.go(0.1, {"t": "policy", "name": "taught"})
    assert one.app.policy is None and "Record" in one.app.note  # only of another task
    next((tmp_path / "mixed/bonk").iterdir()).write_bytes(b"PK broken")
    one.go(0.1, {"t": "policy", "name": "taught"})
    assert one.app.policy is None and "did not work" in one.app.note


def test_switching_a_policy_off_during_a_nudge_leaves_the_arm_there(lab):
    one = lab(scene())
    one.go(0.05, {"t": "nudge", "on": True}, {"t": "policy", "name": "script"})
    for _ in range(40):
        one.go(0.05, {"t": "hand", "hold": True, "move": [0, 0.05, 0]})
    at = one.at()
    one.go(0.4, {"t": "hand"}, {"t": "policy", "name": ""})
    assert np.linalg.norm(one.at() - at) < 0.02


def test_nonsense_commands_are_ignored(lab):
    one = lab(scene())
    nonsense = [
        {}, {"t": None}, {"t": "mode"}, {"t": "mode", "name": "../x"}, {"t": "setup", "robot": "/etc", "task": "cube"},
        {"t": "hand", "move": "x"}, {"t": "hand", "move": [1]}, {"t": "hand", "move": [float("nan")] * 3, "hold": True},
        {"t": "scale", "value": "big"}, {"t": "scale", "value": float("nan")}, {"t": "view", "turn": {}}, {"t": "arm", "name": 3}, {"t": "policy"},
        {"t": "view", "elevation": float("nan")}, {"t": "policy", "name": "learned"}, {"t": "save"},
    ]  # fmt: skip
    at = one.at()
    one.go(0.4, *nonsense)
    assert np.isfinite(one.app.scale) and np.isfinite(list(one.app.view.values())).all()
    assert np.allclose(one.at(), at, atol=1e-3) and one.app.world.robot.name == "panda"


def test_the_lab_view_is_only_drawn_for_someone(lab):
    one = lab(scene())
    one.go(0.2)
    assert not one.link._views
    one.link._watchers["lab"] += 1
    one.go(0.2)
    assert one.link._views["lab"].shape == (720, 960, 3) and "phone" not in one.link._views


# ---- demonstrations ----


@pytest.fixture(scope="module")
def shown(tmp_path_factory):
    """One recorded episode each of a few tasks."""
    from bonk_teleop.demo import perform

    root = tmp_path_factory.mktemp("shown")
    for i, (robot, task) in enumerate([("panda", "cube"), ("panda", "stack"), ("panda", "handover")]):
        link = PhoneLink(port=18765 + i, key=bytes(16), host_ip="127.0.0.1")
        app = SimApp(link, scene(robot, task, seed=1), root / task)
        with link:
            results, phone = perform(app, 1)
            assert results == [True]
            if phone:
                phone.stop()
        app.close()
    return root


@pytest.mark.parametrize("task,robot", [("cube", "panda"), ("stack", "panda"), ("handover", "panda"), ("cube", "ur5e"), ("stack", "gen3")])
def test_one_demonstration_works_on_new_layouts_and_other_arms(shown, task, robot):
    demo = Demo.all(shown / task)[0]
    world = scene(robot, task, seed=50)
    done = 0
    for _ in range(10):
        world.reset()
        done += run(Replay(demo, world), world)
    assert done >= 9


def test_a_missed_grasp_is_left_behind_and_recovered_from(shown):
    demos, empty = Demo.all(shown / "cube"), 0
    for seed in range(4):
        world = scene(seed=seed)
        missed(world, seed)
        arm, cube = world.arms[0], world.data.body("cube").xpos
        away = np.linalg.norm(world.commanded()[0][0][:2] - cube[:2])
        empty += arm.grip == 1 and not arm.touching(world.data) and 0.02 < away < 0.12
        policy = Taught(demos)
        policy.begin(world)
        assert run(policy.replay, world), seed
    assert empty >= 3


@pytest.mark.parametrize("push", [False, True])
def test_multiplying_makes_a_dataset_that_does_the_task(shown, tmp_path, push):
    assert multiply(shown / "cube", tmp_path / "many", 3, seed=7, jobs=2, push=push) == (3, 3)
    info = json.loads((tmp_path / "many/meta/info.json").read_text())
    rows = pq.read_table(tmp_path / "many/data").to_pydict()
    assert info["total_episodes"] == 3 and info["total_frames"] == len(rows["action"])
    assert info["features"].keys() == json.loads((shown / "cube/meta/info.json").read_text())["features"].keys()
    actions, episode = np.array(rows["action"]), np.array(rows["episode_index"])
    for e in range(3):  # the recorded actions, on the same layout, do it again
        world = scene()
        world.rng = np.random.default_rng(7 + e)
        world.reset()
        for a in actions[episode == e]:
            for _ in range(4):
                world.play(a)
        assert world.progress() >= 1
        # Shoved or not, those are the right commands. Only the arm in the recording was off course.
        states = np.array(rows["observation.state"])[episode == e]
        ik = world.arms[0].ik
        went, path = (np.array([ik.forward(q[:-1])[0] for q in rows_]) for rows_ in (states, actions[episode == e]))
        off = max(np.linalg.norm(path - p, axis=1).min() for p in went)
        assert off > 0.012 if push else off < 0.006, off
    assert len(Demo.all(tmp_path / "many")) == 3
    with pytest.raises(ValueError, match="where things were"):
        multiply(tmp_path, tmp_path / "x", 1)


def test_recordings_of_your_own_arm_are_multiplied(shown, tmp_path, monkeypatch):
    mine = tmp_path / "my_arm.xml"
    folder = fetch(ROBOTS["panda"].folder)
    text = (folder / ROBOTS["panda"].xml).read_text()
    mine.write_text(text.replace('meshdir="assets"', f'meshdir="{folder / "assets"}"'))
    monkeypatch.setattr("bonk_teleop.sim.robots.ROBOTS", dict(ROBOTS))
    source = tmp_path / "source"
    shutil.copytree(shown / "cube", source)
    for path in (source / "bonk").iterdir():
        columns = dict(np.load(path))
        columns["about"] = np.array(json.dumps(json.loads(str(columns["about"])) | {"robot": "my_arm"}))
        np.savez_compressed(path, **columns)
    with pytest.raises(ValueError, match="--robot"):
        multiply(source, tmp_path / "many", 1)
    assert multiply(source, tmp_path / "many", 2, robot=str(mine), jobs=2)[0] == 2


@pytest.mark.parametrize("robot", ["so101", "g1"])
def test_one_recording_works_on_robots_of_other_sizes(shown, robot):
    demo = Demo.all(shown / "cube")[0]
    world = scene(robot)
    for seed in range(4):
        world.rng = np.random.default_rng(seed)
        world.reset()
        assert run(Replay(demo, world), world), seed


def test_nothing_is_left_behind_when_nothing_worked(shown, tmp_path):
    source = tmp_path / "source"
    shutil.copytree(shown / "cube", source)
    for path in (source / "bonk").iterdir():
        columns = dict(np.load(path))
        columns["grip"] = np.zeros_like(columns["grip"])  # it never closes
        np.savez_compressed(path, **columns)
    assert multiply(source, tmp_path / "many", 1, jobs=4)[0] == 0
    assert not list((tmp_path / "many").iterdir())


def test_recordings_are_multiplied_in_the_room_they_were_made_in(tmp_path, lab):
    task = next(n for n in enter(THINGS).tasks() if "red" in n)
    room = Room.load(THINGS)
    one = lab(scene("panda", task, seed=1, room=room), dataset=tmp_path / "one")
    one.go(0.2, {"t": "record"}, {"t": "policy", "name": "script"})
    one.go(one.app.policy.seconds + 0.5)
    one.go(0.5, {"t": "save"})
    one.app.close()
    assert multiply(tmp_path / "one", tmp_path / "many", 2, jobs=2, room=THINGS)[0] == 2
    with np.load(tmp_path / "many/bonk/episode_000000.npz") as f:
        assert json.loads(str(f["about"]))["room"] == room.sha
    TASKS.pop(task)
    with pytest.raises(ValueError, match="--room"):
        multiply(tmp_path / "one", tmp_path / "more", 1)
    enter(THINGS)


# ---- scans ----


def splat(world, at, size, rgba=(1, 0, 1, 1)):
    """One splat with these half-lengths along x, y and z, or many if `at` is a list."""
    at = np.atleast_2d(at).astype(float)
    world.splats = Splats(at, np.tile(np.diag(np.square(size)), (len(at), 1, 1)), np.tile(rgba, (len(at), 1)), (np.array([0.4, 0, 0.1]), 1.0))
    return world.render("front").astype(int)


def test_a_splat_is_drawn_where_it_is_and_as_large_as_it_is():
    world = scene()
    at, size = np.array([0.45, 0.1, 0.3]), np.array([0.01, 0.03, 0.01])
    seen = splat(world, at, size)
    y, x = np.nonzero((seen[..., 0] > seen[..., 1] + 60) & (seen[..., 2] > seen[..., 1] + 60))
    camera = world.data.camera("front")
    turn, focal = camera.xmat.reshape(3, 3), 240 / np.tan(np.radians(world.model.camera("front").fovy[0]) / 2)

    def pixel(p):
        right, up, back = turn.T @ (p - camera.xpos)
        return np.array([320 - focal * right / back, 240 + focal * up / back])

    assert np.allclose([x.mean(), y.mean()], pixel(at), atol=1.5)
    wide = np.linalg.norm(pixel(at + [0, 0.03, 0]) - pixel(at))
    assert np.hypot(x.std(), y.std()) == pytest.approx(wide * 0.8, rel=0.35)


def test_the_robot_hides_splats_and_splats_hide_the_robot():
    world = scene()
    bare = world.render("front").astype(int)
    camera, link = world.data.camera("front").xpos, world.data.body("robot/link5").xpos
    ahead = (link - camera) / np.linalg.norm(link - camera)
    front, behind = (splat(world, link + d * ahead, [0.03] * 3) for d in (-0.3, 0.3))
    pink = lambda seen: (np.abs(seen - bare).max(2) > 60).sum()  # noqa: E731
    assert pink(front) > 4 * pink(behind)


def test_the_robot_throws_a_shadow_on_a_scan():
    world = scene()
    x, y = np.meshgrid(np.arange(0.1, 0.8, 0.01), np.arange(-0.35, 0.35, 0.01))
    floor = np.stack([x.ravel(), y.ravel(), np.full(x.size, 0.01)], 1)
    seen = splat(world, floor, [0.008, 0.008, 0.001], (0.8, 0.8, 0.8, 1))
    lit = np.abs(seen - 204).max(2) < 12
    dark = np.abs(seen - 0.55 * 204).max(2) < 12
    assert lit.sum() > 5000 and dark.sum() > 500


def test_an_arm_does_its_task_in_a_scanned_room():
    room = Room.load(SCAN)
    assert room.occupied.sum() == 31400 and len(room.splats["pos"]) == 77005
    world = scene("so101", room=room)
    assert world.room_sha == room.sha
    assert attempt(world)[0]
    seen = world.render("front")
    assert np.abs(seen.astype(int) - scene("so101").render("front")).mean() > 10


def test_nothing_in_the_scan_is_where_the_arm_works():
    world = scene("so101", room=Room.load(SCAN))
    m, d = world.model, world.data
    mujoco.mj_forward(m, d)
    boxes = [g for g in range(m.ngeom) if m.geom_group[g] == 3 and m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and not m.geom(g).name]
    assert len(boxes) > 50
    table = m.geom("table").id
    for g in boxes:
        low, high = m.geom_pos[g] - m.geom_size[g], m.geom_pos[g] + m.geom_size[g]
        inside = np.minimum(high, m.geom_pos[table] + [*m.geom_size[table][:2], 0.4]) - np.maximum(low, m.geom_pos[table] - [*m.geom_size[table][:2], -0.03])
        assert not (inside > 0.021).all()


def flat_desk(height, size=(1.6, 1.4)):
    """A bare desk on a floor, 2 cm voxels."""
    solid = np.zeros((200, 200, 100), bool)
    solid[:, :, :2] = True
    a, b = (int(s / 0.02) for s in size)
    solid[60 : 60 + a, 50 : 50 + b, int(height / 0.02) - 2 : int(height / 0.02)] = True
    splats = {"pos": np.zeros((1, 3)), "alpha": np.ones(1), "rgb": np.ones((1, 3)), "size": np.full((1, 3), 0.01), "rot": np.array([[0, 0, 0, 1.0]])}
    return Room("made up", "0" * 64, solid, np.array([-2.0, -2, 0]), 0.02, splats)


def test_a_clear_desk_is_used_and_otherwise_the_floor():
    room = flat_desk(0.76)
    spot = room.place((-0.1, 0.4), 0.27, 0.5, np.array([-0.1, -0.5, 0.4]), np.array([0.3, 0, 0]))
    assert not spot.stand and spot.pos[2] == pytest.approx(-0.76, abs=0.021)
    spot = room.place((-0.2, 0.9), 0.85, 0.5, np.array([-0.1, -0.5, 0.4]), np.array([0.3, 0, 0]))
    assert spot.stand
    room.occupied[:, :, 30:] = True
    with pytest.raises(ValueError, match="No (free|clear)"):
        room.place((-0.2, 0.9), 0.75, 0.8, np.zeros(3), np.ones(3))


def test_a_damaged_or_foreign_scan_is_refused(tmp_path):
    data = bytearray(SCAN.read_bytes())
    data[-10] ^= 1
    (tmp_path / "a.bonk").write_bytes(data)
    with pytest.raises(ValueError, match="damaged"):
        Room.load(tmp_path / "a.bonk")
    (tmp_path / "b.bonk").write_bytes(b"hello, this is not a scan")
    with pytest.raises(ValueError, match="not a Bonk scan"):
        Room.load(tmp_path / "b.bonk")


# ---- things in a scan ----


@pytest.fixture(scope="module")
def room():
    return enter(THINGS)


def scripted(world, before=None):
    policy = Script()
    policy.begin(world)
    for i in range(int((policy.seconds + 0.5) / world.CONTROL_DT)):
        if before:
            before(i * world.CONTROL_DT)
        policy.step(world)
    return world.progress() >= 1


def test_the_things_in_a_scan_are_tasks_but_furniture_and_cloth_are_not(room):
    tasks = {t.prompt: t for t in room.tasks().values()}
    assert {"Put the red object in the tray", "Put the ball in the tray"} <= tasks.keys()  # a mug nobody has named, and a ball
    assert not any("fabric" in p for p in tasks) and all(t.thing.long < 0.5 and t.name in TASKS for t in tasks.values())
    assert len(room.objects) == 10 and len(tasks) == 4  # two socks, a keyboard, a monitor and two scraps of wall are not


@pytest.mark.parametrize("robot,thing", [("panda", "red-object"), ("panda", "ball"), ("panda", "white-object-10"), ("so101", "red-object"), ("g1", "ball"), ("ur5e", "red-object")])
def test_a_scanned_thing_can_be_picked_up(room, robot, thing):
    world = scene(robot, f"room-{thing}", room=room)
    for seed in range(2):
        world.rng = np.random.default_rng(seed)
        world.reset()
        assert scripted(world), seed


def test_a_scanned_thing_can_be_picked_up_by_hand(room):
    """With help, too: the way to hold it is one of the goals."""
    for mode in ("follow", "assist"):
        assert attempt(scene(task="room-red-object", room=room), mode, misjudge=0.01)[0]


def test_a_thing_is_drawn_where_it_is_and_no_longer_where_it_was(room):
    world = scene(task="room-red-object", room=room)
    thing, splats = world.task.small, world.splats
    own = splats.pos[splats.fixed :]
    assert len(own) == (room.splats["object"] == thing.id).sum() and splats.fixed + len(own) <= len(room.splats["pos"])
    assert room.without(thing).occupied.sum() < room.occupied.sum()
    camera = world.data.camera("front")

    def red():
        """Where it is seen, and where it should be, in pixels."""
        seen = world.render("front").astype(int)
        y, x = np.nonzero(seen[..., 0] > 2.2 * seen[..., 1:].max(2) + 20)
        right, up, back = camera.xmat.reshape(3, 3).T @ (world.data.body("thing").xpos - camera.xpos)
        focal = 240 / np.tan(np.radians(world.model.camera("front").fovy[0]) / 2)
        return np.array([x.mean(), y.mean()]), np.array([320 - focal * right / back, 240 + focal * up / back])

    first, should = red()
    assert np.linalg.norm(first - should) < 12
    world.task._place(world.model, world.data, "thing", 0.42, 0.05, 0.25, 2.0)
    mujoco.mj_forward(world.model, world.data)
    second, should = red()
    assert np.linalg.norm(second - should) < 12 and np.linalg.norm(second - first) > 60


def test_a_carried_thing_is_blended_in_the_right_order(room):
    """Sorting it by itself and slipping it in gives the same order as sorting everything."""
    world = scene(task="room-ball", room=room)
    world.render("front")
    splats, order = world.splats, None
    view, slopes = splats._orders[-1][:2]
    order = splats._order(view, slopes)[::4] // 4
    at = splats.pos.copy()
    at[splats.fixed :] = at[splats.fixed :] @ splats._carried[:3, :3].T + splats._carried[:3, 3]
    z = -(at @ view[:3, :3].T + view[:3, 3])[order, 2]
    assert (order >= splats.fixed).sum() > 100 and (np.diff(z) < 1e-3 * z[1:]).all()


def ring(radius, height, seen=360):
    """A can, of which the lower half was only seen from some sides."""
    a, z = np.meshgrid(np.radians(np.arange(0, 360, 5)), np.linspace(0, height, 40))
    keep = (z > height / 2) | (a <= np.radians(seen))
    return np.stack([radius * np.cos(a[keep]), radius * np.sin(a[keep]), z[keep]], 1)


def test_a_thing_is_gripped_across_its_narrow_side_and_made_smaller_only_if_it_must_be():
    panda = ROBOTS["panda"]
    can = Thing.seen(1, "can", 0.3, np.zeros(3), ring(0.03, 0.1))
    small, at, _, wide = fit(can, panda)
    assert small.scale == 1 and wide == pytest.approx(0.06, abs=0.003) and np.abs(at[:2]).max() < 0.003 and 0.04 < at[2] < 0.07
    box = Thing.seen(2, "box", 0.3, np.zeros(3), ring(0.03, 0.05) * [1, 2.2, 1])
    small, _, angle, _ = fit(box, panda)
    assert small.scale == 1 and np.degrees(angle) == pytest.approx(0, abs=8)
    big, _, _, wide = fit(Thing.seen(3, "tin", 1.0, np.zeros(3), ring(0.06, 0.1)), panda)
    assert 0.4 < big.scale < 0.6 and wide <= 0.8 * panda.opens and big.mass == pytest.approx(big.scale**3)
    assert fit(Thing.seen(4, "panel", 1.0, np.zeros(3), ring(0.03, 0.3) * [1, 0.1, 1]), panda) is None


def test_a_side_that_was_not_seen_is_filled_in():
    half = Thing.seen(1, "can", 0.3, np.zeros(3), ring(0.03, 0.1, seen=90))
    assert np.ptp(half.slices[0][2], 0).min() > 0.04


def test_colours_have_names():
    names = {(0.8, 0.1, 0.1): "red", (0.9, 0.9, 0.88): "white", (0.05, 0.05, 0.05): "black", (0.45, 0.28, 0.15): "brown", (0.1, 0.2, 0.8): "blue"}
    assert {rgb: colour(rgb) for rgb in names} == names


def test_a_thing_needs_its_scan(room):
    with pytest.raises(ValueError, match="--room"):
        scene(task="room-ball")
    with pytest.raises(ValueError, match="pick up"):
        scene("so101", "room-ball", room=room)


@pytest.mark.parametrize("robot", ROBOTS)
def test_every_tool_points_out_of_its_gripper(robot):
    """z is out, and the fingers close along y. First person relies on it, and so does every grip that is not square."""
    arm = scene(robot).arms[0]
    m, d = arm.model, arm.ik.data
    rot = arm.ik.forward()[1]
    assert rot[2, 2] < -0.9
    d.qpos[arm.gripper_qadr] = arm.model.qpos0[arm.gripper_qadr]
    tips = []
    for unit in (0.0, 1.0):
        lo, hi = arm.robot.grip_qpos
        d.qpos[arm.grip_qadr] = lo + unit * (hi - lo)
        mujoco.mj_kinematics(m, d)
        body = m.jnt_bodyid[[j for j in range(m.njnt) if m.jnt_qposadr[j] == arm.grip_qadr][0]]
        geoms = [g for g in arm.finger_geoms if m.geom_bodyid[g] == body] or [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]
        tips.append(np.mean([d.geom_xpos[g] for g in geoms], 0))
    moved = np.abs(rot.T @ (tips[1] - tips[0]))
    assert moved[1] > moved[0]


# ---- your own arm ----


@pytest.mark.parametrize("name", ["panda", "so100", "wx250s"])
def test_an_arm_is_understood_from_its_file_alone(name):
    known = ROBOTS[name]
    robot = from_file(fetch(known.folder) / known.xml)
    assert np.sign(np.diff(robot.grip_ctrl)) == np.sign(np.diff(known.grip_ctrl))
    assert attempt(World(robot, TASKS["cube"], seed=0))[0]


def test_a_file_without_a_gripper_is_explained():
    with pytest.raises(ValueError, match="gripper"):
        from_file(fetch("universal_robots_ur5e") / "ur5e.xml")
