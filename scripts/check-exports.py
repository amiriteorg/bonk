#!/usr/bin/env python3
"""Load Bonk's scene exports in the programs they are for, and try them.

    pip install mujoco usd-core
    python3 scripts/check-exports.py kitchen.xml kitchen.usda kitchen.urdf

MJCF and URDF run in MuJoCo: nothing may blow up or leave the room, loose things
left alone must stay where they were scanned (on a real scan a few are badly
cut out and slip: up to one in ten is only reported), and every door and drawer
must open and close when pushed. USD goes through OpenUSD's own physics parser, which must find
the same bodies, joints and limits as the MJCF of the same name next to it.
Exits 1 if anything fails.
"""

import sys
import time
from pathlib import Path

import mujoco
import numpy as np

SECONDS = 3.0
MAX_DRIFT = 0.05  # m


def names(m, kind, n):
    return [mujoco.mj_id2name(m, kind, i) or "" for i in range(n)]


def flexes(m):
    return names(m, mujoco.mjtObj.mjOBJ_FLEX, m.nflex)


def check_mujoco(path):
    bad = []
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    joints = [j for j in range(m.njnt) if m.jnt_limited[j]]
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    floor = d.geom_xpos[:, 2].min()  # the slab under the room
    start, verts = d.xipos.copy(), d.flexvert_xpos.copy()
    steps = int(SECONDS / m.opt.timestep)
    t = time.time()
    for _ in range(steps):
        mujoco.mj_step(m, d)
    speed = SECONDS / (time.time() - t)
    drift = {m.body(m.jnt_bodyid[j]).name: np.linalg.norm(d.xipos[m.jnt_bodyid[j]] - start[m.jnt_bodyid[j]]) for j in free}
    moved = {k: v for k, v in drift.items() if v > MAX_DRIFT}
    if moved:
        text = "moved by themselves: " + ", ".join(f"{k} {v:.2f} m" for k, v in moved.items())
        if len(moved) > 0.1 * len(free):
            bad.append(text)
        else:
            print(f"  note: {text}")
    lost = [k for k in drift if d.body(k).xipos[2] < floor]
    if lost:
        bad.append("fell out of the room: " + ", ".join(lost))
    for j in joints:
        if d.qpos[m.jnt_qposadr[j]] > 0.05 * m.jnt_range[j][1]:
            bad.append(f"{m.joint(j).name} opened by itself")
    for f in range(m.nflex):
        a, n = m.flex_vertadr[f], m.flex_vertnum[f]
        sag = np.linalg.norm(d.flexvert_xpos[a : a + n].mean(0) - verts[a : a + n].mean(0))
        if sag > 2 * MAX_DRIFT:
            bad.append(f"{flexes(m)[f]} moved {sag:.2f} m")
    # Pull each front open, then push it shut, with a hand's force.
    for j in joints:
        dof, q, top = m.jnt_dofadr[j], m.jnt_qposadr[j], m.jnt_range[j][1]
        reached = []
        for force in (15.0, -15.0):
            for _ in range(int(2.0 / m.opt.timestep)):
                d.qfrc_applied[dof] = force
                mujoco.mj_step(m, d)
            reached.append(d.qpos[q] / top)
        d.qfrc_applied[dof] = 0.0
        if reached[0] < 0.9 or reached[1] > 0.1:
            bad.append(f"{m.joint(j).name} opened to {reached[0]:.0%}, shut to {reached[1]:.0%}")
    warnings = sum(int(w.number) for w in d.warning)
    if warnings or not np.isfinite(d.qpos).all():
        bad.append(f"{warnings} solver warnings")
    worst = max(drift.values(), default=0.0)
    print(
        f"{path.name}: {len(free)} loose, {m.nflex} cloth, {len(joints)} doors/drawers, {m.ngeom} geoms; "
        f"worst drift {100 * worst:.1f} cm in {SECONDS:.0f} s; {speed:.1f}x real time"
    )
    return bad


def check_usd(path):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    bad = []
    stage = Usd.Stage.Open(str(path))
    if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        bad.append("not z up in metres")
    found = UsdPhysics.LoadUsdPhysicsFromRange(stage, [Sdf.Path("/")])
    kinds = {}
    for kind, (paths, descs) in found.items():
        kinds[kind] = list(zip(paths, descs))
        bad += [f"{p} is not valid" for p, x in kinds[kind] if not x.isValid]
    ot = UsdPhysics.ObjectType
    bodies = {p.name for p, _ in kinds.get(ot.RigidBody, [])}
    hinges = kinds.get(ot.RevoluteJoint, [])
    slides = kinds.get(ot.PrismaticJoint, [])
    # A joint's two frames must meet, or the solver snaps the part away.
    cache = UsdGeom.XformCache()
    for p, x in hinges + slides:
        body = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(x.body1))
        a = np.array(x.localPose0Position)
        b = np.array(body.Transform(x.localPose1Position))
        if np.linalg.norm(a - b) > 1e-4:
            bad.append(f"{p.name} frames are {np.linalg.norm(a - b):.3f} m apart")
    twin = path.with_suffix(".xml")
    if twin.exists():
        m = mujoco.MjModel.from_xml_path(str(twin))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        want = {b for b in names(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody) if b in bodies}
        flex = set(flexes(m))
        if want | flex != bodies:
            bad.append(f"bodies differ from the MJCF: {sorted((want | flex) ^ bodies)}")
        n = sum(m.jnt_limited)
        if n != len(hinges + slides):
            bad.append(f"{len(hinges + slides)} joints, MJCF has {n}")
        for p, x in hinges + slides:
            j = m.joint(p.name)
            top = x.limit.upper if (p, x) in slides else np.radians(x.limit.upper)
            axis = np.array(x.localPose0Orientation.GetImaginary()), x.localPose0Orientation.GetReal()
            u, w = axis
            ex = np.array([1.0, 0, 0])
            turned = ex + 2 * np.cross(u, np.cross(u, ex) + w * ex)
            if abs(top - j.range[1]) > 1e-3 or np.linalg.norm(turned - d.xaxis[j.id]) > 1e-3:
                bad.append(f"{p.name} axis or limit differs from the MJCF")
    print(f"{path.name}: {len(bodies)} bodies, {len(hinges)} hinges, {len(slides)} slides, {len(kinds.get(ot.CubeShape, []))} cubes")
    return bad


failed = False
for arg in sys.argv[1:]:
    path = Path(arg)
    for problem in check_usd(path) if path.suffix == ".usda" else check_mujoco(path):
        failed = True
        print(f"  FAIL {problem}")
sys.exit(failed)
