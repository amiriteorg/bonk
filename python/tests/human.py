"""An operator who watches the gripper, unlike demo.Operator, which plays back a fixed movement:
sees it late, misjudges where things are, has a shaky hand, and corrects as they go. That is what
it takes to compare control modes, most of which change how far the gripper moves."""

from collections import deque

import numpy as np
from bonk_teleop.demo import plan
from bonk_teleop.geometry import mat_to_quat, mat_to_rotvec, rotvec_to_mat
from bonk_teleop.modes import MODES, Assist, Drift, FirstPerson
from bonk_teleop.protocol import PoseSample
from bonk_teleop.teleop import TeleopMapper

HZ = 120


def attempt(world, mode="follow", misjudge=0.0, tremor=0.0015, delay=0.2, patience=60.0, seed=0, turns=True) -> tuple[bool, float]:
    """Do the world's task by hand, turning the gripper only if `turns`. Returns whether it worked, and the seconds it took."""
    arm, dt = world.arms[0], 1 / HZ
    mapper = TeleopMapper(world.forward, limits=arm.limits)
    mapper.reset(*world.commanded()[0])
    goals = lambda: world.task.goals(world.data, mapper.target.rot, arm.grip > 0.5 and arm.touching(world.data))  # noqa: E731
    mapper.use({"assist": lambda: Assist(goals), "tool": lambda: FirstPerson(arm.view)}.get(mode, MODES[mode])())
    rng = np.random.default_rng(seed)
    angle, phase = rng.uniform(0, 2 * np.pi), rng.uniform(0, 6, 3)
    error = misjudge * np.array([np.cos(angle), np.sin(angle), 0])
    path = plan(world)[0]
    seen = deque([(mapper.target.pos, mapper.target.rot)] * max(1, round(delay * HZ)), maxlen=max(1, round(delay * HZ)))
    hand, turned = np.zeros(3), np.eye(3)  # since taking hold, in the robot's frame
    speed, spin = np.zeros(3), np.zeros(3)
    k, since, grip, t = 0, 0.0, 0.0, 0.0
    robot = np.eye(3)
    while t < patience and k < len(path):
        want = path[k]
        pos, rot = seen[0]
        off, twist = want.pos + error - pos, mat_to_rotvec(want.rot @ rot.T) * turns
        change = abs(want.grip - grip)
        near = np.linalg.norm(off) < 0.004 and np.linalg.norm(twist) < 0.06
        since += dt
        if (near and change < 1e-3 and since > 0.25) or since > 5:
            k, since = k + 1, 0.0
        if change and (near or since > 3):
            grip += np.clip(want.grip - grip, -2.5 * dt, 2.5 * dt)
        # Slows down as it gets close, so that what is seen late does no harm.
        v, w = 1.6 * off, 1.6 * twist
        v *= min(1, 0.25 / max(np.linalg.norm(v), 1e-9))
        w *= min(1, 1.2 / max(np.linalg.norm(w), 1e-9))
        speed += (v - speed) * dt / 0.08
        spin += (w - spin) * dt / 0.08
        if mode == "tool":  # push where the gripper should go as seen from the gripper
            robot = mapper.mode.to_tool.T if hasattr(mapper.mode, "to_tool") else np.eye(3)
        if mode == "drift":
            lean = lambda x, dead, gain: x / max(np.linalg.norm(x), 1e-9) * (np.linalg.norm(x) / gain + dead) if np.linalg.norm(x) > 1e-3 else x * 0  # noqa: E731
            hand, turned = lean(speed, Drift.DEAD, Drift.GAIN), rotvec_to_mat(lean(spin, Drift.DEAD_TURN, Drift.GAIN_TURN))
        else:
            hand = hand + robot @ speed * dt
            turned = rotvec_to_mat(robot @ spin * dt) @ turned
        if t == 0:  # takes hold before moving
            hand, turned = np.zeros(3), np.eye(3)
        shake = tremor * np.sin(2 * np.pi * np.array([7, 8, 9]) * t + phase)
        a = mapper._robot_axes  # the phone starts upright, so its axes are right, up, and back
        axes = np.column_stack([a[:, 2], a[:, 1], -a[:, 0]])
        phone, attitude = axes.T @ (hand + shake), axes.T @ turned @ axes
        packet = PoseSample(int(t * HZ), t, phone, np.roll(mat_to_quat(attitude), -1), grip, np.zeros(3), True, True)
        world.step(mapper.step(packet, 0.0, t))
        seen.append((mapper.target.pos, mapper.target.rot))
        t += dt
    for _ in range(60):
        world.advance()
    return world.progress() >= 1, t
