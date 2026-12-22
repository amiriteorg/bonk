"""Works out how to drive an arm from its MJCF: where the fingertips are, which way they
close, how far it reaches, and a pose to start from. The built-in robots in robots.json were
made with this, and `--robot my_arm.xml` runs it on yours."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from ..geometry import mat_to_quat
from .ik import IK
from .robots import Robot, mount

PROBE = 0.002
P = "fit/"
# Of the work area, in units of its size: where the tasks put things.
CORNERS = ((-0.1, -0.2, 0.02), (0.1, -0.2, 0.02), (0.1, 0.24, 0.07), (-0.1, 0.24, 0.07), (0, 0.2, 0.2), (0, -0.1, 0.02))


def _alone(robot: Robot) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    mount(spec, robot, prefix=P)
    return spec


def _points(model: mujoco.MjModel, geom: int) -> np.ndarray:
    """Points on the outside of a collision geom, in its own frame."""
    kind, size = model.geom_type[geom], model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        return model.mesh_vert[start : start + n].astype(float)
    half = {
        mujoco.mjtGeom.mjGEOM_SPHERE: [size[0]] * 3,
        mujoco.mjtGeom.mjGEOM_CAPSULE: [size[0], size[0], size[0] + size[1]],
        mujoco.mjtGeom.mjGEOM_CYLINDER: [size[0], size[0], size[1]],
    }.get(kind, size)
    corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
    return corners * half


def _solid(model: mujoco.MjModel, body: int) -> list[int]:
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_contype[g]]


def _in_frame(model, data, geoms: list[int], body: int) -> np.ndarray:
    r = data.xmat[body].reshape(3, 3)
    out = [_points(model, g) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] for g in geoms]
    return (np.concatenate(out) - data.xpos[body]) @ r


def fit(robot: Robot) -> Robot:
    """Fill in `grip_joint`, `grip_qpos`, `finger_bodies`, `hand_body`, `tool`, `yaw`, `size`,
    `center` and `home`. `robot` must have `joints`, `grip_actuator` and `grip_ctrl`."""
    seed = np.array(robot.home or np.zeros(len(robot.joints)))
    width = 0.085 if robot.gripper else 0.0
    if not robot.gripper:
        robot, width = _fit_gripper(robot, seed)
    m = _alone(robot).compile()
    d, tool = mujoco.MjData(m), m.site(P + "tool").id
    qadr = [m.joint(P + j).qposadr[0] for j in robot.joints]
    low, high = _limits(m, robot)
    base = m.jnt_bodyid[m.joint(P + robot.joints[0]).id]
    rng, far = np.random.default_rng(0), 0.0
    for _ in range(4000):
        d.qpos[qadr] = rng.uniform(low, high)
        mujoco.mj_kinematics(m, d)
        far = max(far, float(np.linalg.norm(d.site_xpos[tool][:2] - d.xpos[base][:2])))
    d.qpos[qadr] = seed
    mujoco.mj_kinematics(m, d)
    p = d.site_xpos[tool]
    turns = round(math.atan2(p[1], p[0]) / (math.pi / 2)) if np.linalg.norm(p[:2]) > 0.05 else 0
    size = min(far / 0.85, 0.75 * width / 0.044, 1.0)
    options = []
    for turn in (turns, turns + 2):  # some arms are folded up in their keyframe, and look backwards
        try:
            options.append(_place(replace(robot, yaw=round(-(turn % 4) * math.pi / 2, 5), size=size, opens=round(min(width, 0.085), 3)), far, seed))
        except ValueError:
            pass
    if not options:
        raise ValueError(f"{robot.name}: cannot point its gripper down over the table")
    return max(options, key=lambda r: r.size)


def _fit_gripper(robot: Robot, seed: np.ndarray) -> tuple[Robot, float]:
    """The gripper's fields, and how wide it opens."""
    spec = _alone(robot)
    probe = spec.worldbody.add_body(name="probe", mocap=True)
    probe.add_geom(name="probe", size=[PROBE, 0, 0], contype=0, conaffinity=0)
    spec.option.gravity = [0, 0, 0]
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    m = spec.compile()
    probe_id = m.geom("probe").id

    # Hold the arm at its keyframe and work the gripper.
    qadr = [m.joint(P + j).qposadr[0] for j in robot.joints]
    act = m.actuator(P + robot.grip_actuator).id
    ends = []
    for ctrl in (*robot.grip_ctrl, sum(robot.grip_ctrl) / 2):
        d = mujoco.MjData(m)
        for _ in range(2500):
            d.qpos[qadr] = seed
            d.qvel[[m.joint(P + j).dofadr[0] for j in robot.joints]] = 0
            d.ctrl[act] = ctrl
            mujoco.mj_step(m, d)
        d.qpos[qadr] = seed
        mujoco.mj_forward(m, d)
        ends.append(d)
    opened, closed, half = ends

    wrist = m.joint(P + robot.joints[-1])
    hand = int(wrist.bodyid[0])
    under = {hand}
    for b in range(hand + 1, m.nbody):
        if m.body_parentid[b] in under:
            under.add(b)

    # The gripper joint that moves most, and the solid parts that move with it.
    moving = [j for j in range(m.njnt) if m.jnt_bodyid[j] in under and j != wrist.id]
    travel = {j: closed.qpos[m.jnt_qposadr[j]] - opened.qpos[m.jnt_qposadr[j]] for j in moving}
    if not travel:
        raise ValueError(f"{robot.name}: there is no gripper after its last joint")
    grip_joint = max(travel, key=lambda j: abs(travel[j]))
    fingers = {}
    for b in under - {hand}:
        geoms = _solid(m, b)
        if geoms:
            shift = _in_frame(m, closed, geoms, hand) - _in_frame(m, opened, geoms, hand)
            if np.linalg.norm(shift, axis=1).max() > 0.004:
                fingers[b] = geoms

    if not fingers:
        raise ValueError(f"{robot.name}: working its gripper does not move anything solid")

    # The last joint rolls the hand about the way it approaches things.
    approach = np.array(m.jnt_axis[wrist.id])
    centre = np.concatenate([_in_frame(m, opened, g, hand) for g in fingers.values()]).mean(0)
    anchor = np.array(m.jnt_pos[wrist.id])
    if approach @ (centre - anchor) < 0:
        approach = -approach

    def tip(b, d):
        p = _in_frame(m, d, fingers[b], hand)
        return p[p @ approach > (p @ approach).max() - 0.01].mean(0)

    reach_of = {b: (_in_frame(m, closed, g, hand) @ approach).max() for b, g in fingers.items()}
    longest = max(reach_of.values())
    fingers = {b: g for b, g in fingers.items() if reach_of[b] > longest - 0.012}  # not the linkage behind them
    moves = {b: tip(b, closed) - tip(b, opened) for b in fingers}
    first = max(fingers, key=lambda b: np.linalg.norm(moves[b]))
    across = moves[first] - (moves[first] @ approach) * approach
    across /= np.linalg.norm(across)
    a_side = [b for b in fingers if moves[b] @ across > 0]
    b_side = [b for b in fingers if moves[b] @ across < 0] or [hand]  # one jaw closes on the hand itself
    side = np.cross(across, approach)

    # Between the fingers, a centimetre back from the tips, halfway shut.
    depth = min(reach_of[b] for b in fingers) - (0.01 if b_side != [hand] else 0.015)
    near = np.concatenate([_in_frame(m, half, fingers[b], hand) for b in fingers])
    near = near[near @ approach > longest - 0.02]
    middle = depth * approach + ((near @ side).min() + (near @ side).max()) / 2 * side
    middle = middle + (near @ across).mean() * across
    solid = [g for b in {*a_side, *b_side} for g in _solid(m, b)]

    def gap(d) -> tuple[float, float]:
        """Free space between the two sides, as offsets along `across`."""
        r = d.xmat[hand].reshape(3, 3)
        x = np.arange(-0.06, 0.0605, 0.001)
        free = []
        for offset in x:
            d.mocap_pos[0] = d.xpos[hand] + r @ (middle + offset * across)
            mujoco.mj_kinematics(m, d)
            free.append(all(mujoco.mj_geomDistance(m, d, probe_id, g, 0.01, None) > 0 for g in solid))
        free = np.array(free)
        if not free.any():
            raise ValueError(f"{robot.name}: could not find the inside of the gripper")
        i = j = min(np.flatnonzero(free), key=lambda k: abs(x[k]))
        while i > 0 and free[i - 1]:
            i -= 1
        while j < len(x) - 1 and free[j + 1]:
            j += 1
        return x[i] - PROBE, x[j] + PROBE

    lo, hi = gap(half)
    middle = middle + (lo + hi) / 2 * across
    tool = np.column_stack([np.cross(across, approach), across, approach])
    if b_side == [hand]:
        if (_in_frame(m, opened, fingers[first], hand) @ approach).max() > reach_of[first]:
            raise ValueError(f"{robot.name}: its jaw reaches further open than closed")  # open and closed are swapped
        # Aim beside the jaw that stays put, so that closing does not shove things.
        shut = (_in_frame(m, closed, fingers[first], hand) @ across).max()  # touching the other jaw
        middle = middle + (shut - 0.0125 - middle @ across) * across
        width = float(np.linalg.norm(moves[first]))
    else:
        lo, hi = gap(opened)
        width = hi - lo

    robot = replace(
        robot,
        grip_joint=m.joint(grip_joint).name.removeprefix(P),
        grip_qpos=tuple(round(float(e.qpos[m.jnt_qposadr[grip_joint]]), 4) for e in (opened, closed)),
        finger_bodies=tuple(m.body(b).name.removeprefix(P) for b in [*a_side, *b_side]),
        hand_body=m.body(hand).name.removeprefix(P),
        tool=(tuple(np.round(middle, 4).tolist()), tuple(np.round(mat_to_quat(tool), 5).tolist())),
    )
    return robot, width


def _limits(model, robot: Robot) -> tuple[np.ndarray, np.ndarray]:
    ids = [model.joint(P + j).id for j in robot.joints]
    free = ~model.jnt_limited[ids].astype(bool)
    low, high = model.jnt_range[ids, 0].copy(), model.jnt_range[ids, 1].copy()
    low[free], high[free] = -math.pi, math.pi
    return low, high


def _place(robot: Robot, reach: float, seed: np.ndarray) -> Robot:
    """Choose the middle of the work area, its size, and a pose above it: the largest area whose
    corners the arm can reach with its gripper pointing down, away from its joint limits."""
    m = _alone(robot).compile()
    joints = [m.joint(P + j).id for j in robot.joints]
    low, high = _limits(m, robot)
    low, high = np.maximum(low, -math.pi), np.minimum(high, math.pi)
    ik = IK(m, m.site(P + "tool").id, joints, seed, robot.rot_weight, 0.25)
    rng = np.random.default_rng(0)
    starts = [seed, *(rng.uniform(low, high) for _ in range(7))]
    level = -0.99 if len(robot.joints) >= 6 else -0.6
    close = 4e-3 if len(robot.joints) >= 6 else 0.01  # five joints cannot hold a full pose

    # Links next to each other always touch in some models, so look for links further apart.
    rank = np.zeros(m.nbody, int)
    for b in range(1, m.nbody):
        rank[b] = rank[m.body_parentid[b]] + sum(m.jnt_bodyid[j] == b for j in joints)

    def clash(data) -> bool:
        pairs = m.geom_bodyid[data.contact.geom[: data.ncon]]
        return any(c < -0.001 and abs(rank[a] - rank[b]) > 2 for (a, b), c in zip(pairs, data.contact.dist))

    def go(q, home, pos, goal, steps):
        ik.q, ik.home = np.clip(q, ik.low, ik.high), home
        for _ in range(steps):
            ik.solve(pos, goal, 1.0)
        p, r = ik.forward()
        return float(np.linalg.norm(p - pos)), r[2, 2]

    for size in (robot.size * f for f in (1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)):
        best, best_score = None, -np.inf
        for cx in np.arange(0.3, 0.76, 0.05) * reach:
            if cx < 0.4 * size + 0.05:
                continue  # leave room between the base and the task
            above = np.array([cx, 0, 0.28 * size])
            for start in starts:
                for flip in (1, -1):  # the hand is the same turned round, but the wrist is not
                    goal = np.diag([flip, -flip, -1.0])
                    error, tilt = go(start, start, above, goal, 40)
                    if error > 0.02 or tilt > level + 0.05:
                        continue
                    error, tilt = go(ik.q, ik.q, above, goal, 20)
                    home = ik.q.copy()
                    if error > close / 2 or tilt > level:
                        continue
                    mujoco.mj_forward(m, ik.data)
                    if clash(ik.data):
                        continue
                    worst, room = 0.0, np.inf
                    for dx, dy, z in CORNERS:
                        error, tilt = go(home, home, np.array([cx + dx * size, dy * size, z * size]), goal, 30)
                        worst = max(worst, error, 0.02 * max(0.0, tilt - level))
                        room = min(room, float(np.min(np.minimum(ik.q - low, high - ik.q))))
                    if worst < close:
                        score = min(room, 0.4) - 0.02 * np.abs(home - seed).sum() - 0.05 * np.abs(home).max()
                        if score > best_score:
                            best_score = score
                            best = replace(
                                robot,
                                size=round(float(size), 2),
                                center=(round(float(cx), 3), 0.0),
                                home=tuple(np.round(home, 4).tolist()),
                            )
        if best:
            return best
    raise ValueError(f"{robot.name}: cannot point its gripper down over the table")


def from_file(path: Path) -> Robot:
    """Any arm with a gripper, from its MJCF. The last actuator must be the gripper's and the
    others position actuators, one for each joint of the arm."""
    path = path.resolve()
    m = mujoco.MjModel.from_xml_path(str(path))
    if m.nu < 4 or any(m.actuator_trntype[: m.nu - 1] != mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError(f"{path.name}: needs a position actuator for each joint, and then one for the gripper")
    home = m.key_qpos[0] if m.nkey else m.qpos0
    joints = [int(j) for j in m.actuator_trnid[: m.nu - 1, 0]]
    grip = m.nu - 1
    ends = m.actuator_ctrlrange[grip] if m.actuator_ctrllimited[grip] else m.jnt_range[m.actuator_trnid[grip, 0]]
    robot = Robot(
        name=path.stem,
        title=path.stem.replace("_", " "),
        folder=str(path.parent),
        xml=path.name,
        joints=tuple(m.joint(j).name for j in joints),
        grip_actuator=m.actuator(grip).name,
        grip_ctrl=(float(ends[1]), float(ends[0])),
        home=tuple(float(home[m.jnt_qposadr[j]]) for j in joints),
        rot_weight=0.3 if len(joints) > 5 else 0.05,
    )
    found, why = [], ""
    for ctrl in (robot.grip_ctrl, robot.grip_ctrl[::-1]):  # which end is open?
        try:
            found.append(fit(replace(robot, grip_ctrl=ctrl)))
        except ValueError as error:
            why = str(error) if path.stem in str(error) else f"{path.stem}: could not make sense of its gripper"
    if not found:
        raise ValueError(why)
    return max(found, key=lambda r: r.size)
