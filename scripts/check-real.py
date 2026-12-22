#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Hold the Lab against 570 real throws of a real cube.

    scripts/check-real.py path/to/contact-nets/data/tosses_processed --bonk target/release/bonk

The throws are DAIR Lab's (github.com/DAIRLab/contact-nets, BSD-3-Clause; Pfrommer, Halm &
Posa 2020): a 10 cm acrylic cube tossed onto a wooden table, tracked by three cameras at
148 Hz. Acosta, Yang & Posa (2022, arxiv.org/abs/2110.00541) weighed it, measured its
friction by tilting, and ran Drake, MuJoCo and Bullet on the same throws; the errors here
are the ones of their table V (mean distance as a share of the cube's width, mean angle, over
the whole flight and slide), so the numbers can be put side by side. They fitted and judged on
the same 550 throws; here none is used for both.

How it is done, settled before the first result was seen:

- Every fifth throw (0, 5, …) is there to learn from. Only the other 456 are judged.
- A throw starts at its first frame. The tracked velocity is that of the frame gap before
  it (it matches the backward difference), so half a frame of gravity is added.
- The Lab's defaults: 480 steps a second, a floor of 2 cm voxels baked from splats.
- One run a throw: with the published friction (0.18) and bounce (0.125), nothing fitted;
  then with the pair that does best on the throws to learn from.
- 100 trials a throw: how often is the real cube's resting place in the range the Lab says
  nine in ten fall in, and how often is it right about the face that comes up, for the
  chance it gives? Once knowing only "plastic on wood"; once with the friction and bounce
  that `seen` learns from the throws to learn from. The release is drawn too, as far off
  as the tracking is: 1 mm, 1 cm/s, 0.1 rad/s.
"""

import argparse
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HALF = 0.0524  # the data's unit of length, m: half the cube
DT = 1 / 148
G = 9.80665
MASS, FRICTION, BOUNCE = 0.37, 0.18, 0.125  # Acosta et al., table I
RIVALS = {"Drake": (13.5, 16.5), "MuJoCo": (25.1, 21.7), "Bullet": (14.9, 16.5)}  # table V
TO_ROOM = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # z up → y up


class Tensors(pickle.Unpickler):
    """Reads old torch files, and refuses anything in them that is not a tensor."""

    TYPES = {"FloatStorage": "<f4", "DoubleStorage": "<f8"}

    def find_class(self, module, name):
        if module == "torch" and name in self.TYPES:
            return name
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
            return lambda *a: a[:4]
        if (module, name) == ("collections", "OrderedDict"):
            return dict
        raise pickle.UnpicklingError(f"refused {module}.{name}")

    def persistent_load(self, pid):
        return pid[2], self.TYPES[pid[1]]


def read_toss(path):
    """Positions (m), rotations, velocities, spins; in a room with y up."""
    with open(path, "rb") as f:
        for _ in range(3):
            Tensors(f).load()  # magic, version, machine
        (key, kind), offset, size, stride = Tensors(f).load()
        if Tensors(f).load() != [key]:
            raise ValueError(f"{path}: more than one tensor")
        (n,) = struct.unpack("<q", f.read(8))
        raw = np.frombuffer(f.read(n * int(kind[-1])), kind)
    at = offset + sum(np.arange(s).reshape([-1] + [1] * (len(size) - i - 1)) * t for i, (s, t) in enumerate(zip(size, stride)))
    rows = raw[at].reshape(-1, size[-1]).astype(float)
    turn = TO_ROOM @ matrix(rows[:, [4, 5, 6, 3]]) @ TO_ROOM.T
    spin = np.einsum("nij,nj->ni", turn, rows[:, 10:13] @ TO_ROOM.T)  # was about the cube's axes
    return {"p": rows[:, :3] @ TO_ROOM.T * HALF, "R": turn, "v": rows[:, 7:10] @ TO_ROOM.T * HALF, "w": spin}


def matrix(q):
    x, y, z, w = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]).transpose(2, 0, 1)


def angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def rotation_vector(R):
    """Degrees."""
    # From the quaternion, as that also works near half a turn.
    k = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)],
    ])
    q = np.linalg.eigh(k)[1][:, -1]
    q = q if q[3] >= 0 else -q
    s = np.linalg.norm(q[:3])
    return q[:3] / max(s, 1e-12) * np.degrees(2 * np.arctan2(s, q[3]))


def up_face(R):
    """The cube's own direction (a signed axis) that is up."""
    a = int(np.argmax(np.abs(R[1])))
    return a, float(np.sign(R[1, a]))


def relabel(face):
    """A turn of the cube onto itself that brings its y axis to `face`."""
    a, sign = face
    P = np.zeros((3, 3))
    P[a, 1] = sign
    P[(a + 1) % 3, 2] = 1
    P[(a + 2) % 3, 0] = sign
    return P


def floor(folder, bonk):
    """A bare level floor, 2.4 m across, the way a scan becomes one: splats, then voxels."""
    side = np.arange(-1.2, 1.2, 0.01) + 0.005
    x, z = (a.ravel() for a in np.meshgrid(side, side))
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
    names += ["scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    row = np.zeros((len(x), len(names)), "<f4")
    row[:, 0], row[:, 2], row[:, 6] = x, z, 5
    row[:, 7:10] = np.log([0.006, 0.001, 0.006])
    row[:, 10] = 1
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(x)}\n"
    head += "".join(f"property float {n}\n" for n in names) + "end_header\n"
    (folder / "floor.ply").write_bytes(head.encode() + row.tobytes())
    subprocess.run([bonk, "import", "floor.ply", "--up=+y", "-o", "floor.bonk"], cwd=folder, check=True, stdout=subprocess.DEVNULL)


class Check:
    def __init__(self, folder, bonk, tosses, lift):
        self.folder, self.bonk, self.tosses, self.lift = folder, bonk, tosses, lift

    def experiment(self, i, relabelled=np.eye(3), wobble=False, **more):
        t = self.tosses[i]
        v = t["v"][0] - [0, 0.5 * G * DT, 0]
        turn = rotation_vector(t["R"][0] @ relabelled)
        axis = lambda name, k, x: f"{x:.6f} + {name}{k}" if wobble else x
        p = t["p"][0]
        x, y, z = (axis("d", k, a) for k, a in enumerate([p[0], p[1] + self.lift, p[2]]))
        throw = {
            "shape": "box", "size": [2 * HALF] * 3, "material": "plastic", "mass": MASS,
            "from": [x, f"height_at({p[0]:.4f}, {p[2]:.4f}) + {y}", z],
            "velocity": [axis("v", k, a) for k, a in enumerate(v)],
            "turn": list(turn),
            "spin": [axis("w", k, a) for k, a in enumerate(t["w"][0])],
        }
        spec = {
            "scene": str(self.folder / "floor.bonk"), "seconds": (len(t["p"]) - 1) * DT,
            "values": {}, "do": [{"throw": throw}], "measure": {"moved": "moved(box)"},
        }
        if wobble:
            for name, sd in ("d", 0.001), ("v", 0.01), ("w", 0.1):
                spec["values"] |= {f"{name}{k}": {"mean": 0, "sd": sd} for k in range(3)}
        for k, v in more.items():
            spec[k] = spec[k] | v if k == "values" else v
        return spec

    def surfaces(self, spec, friction, bounce):
        """Of the pair: the engine takes the mean of the two."""
        spec["do"][0]["throw"] |= {"friction": friction, "bounce": bounce}
        spec["room"] = {"friction": friction, "bounce": bounce}
        return spec

    def lab(self, *args, spec):
        r = subprocess.run([self.bonk, "lab", *args], input=json.dumps(spec), capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"{r.stderr}\n{json.dumps(spec)}")
        return r.stdout

    def path(self, i, friction, bounce):
        """Where the Lab has the cube at each frame of the camera."""
        spec = self.surfaces(self.experiment(i, trials=1), friction, bounce)
        out = self.folder / f"{i}-{friction}-{bounce}.csv"
        self.lab("trace", "-", "--per-second", "480", "-o", str(out), spec=spec)
        rows = np.genfromtxt(out, delimiter=",", skip_header=1, usecols=(0, 2, 3, 4, 7, 8, 9, 10))
        out.unlink()
        when, q = np.arange(len(self.tosses[i]["p"])) * DT, rows[:, 4:]
        q = q * np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])[:, None]
        at = lambda col: np.interp(when, rows[:, 0], col)
        p = np.stack([at(rows[:, k]) for k in (1, 2, 3)], 1)
        return p - p[0] + self.tosses[i]["p"][0], matrix(np.stack([at(c) for c in q.T], 1))

    def errors(self, i, friction, bounce):
        """Position (% of the cube), rotation (degrees), both in one to fit by; right face up?"""
        p, R = self.path(i, friction, bounce)
        t = self.tosses[i]
        off = np.linalg.norm(p - t["p"], axis=1)
        turned = angle(np.einsum("nji,njk->nik", t["R"], R))
        e = np.mean((off / HALF) ** 2 + np.radians(turned) ** 2)
        return [100 * off.mean() / (2 * HALF), turned.mean(), e, up_face(R[-1]) == up_face(t["R"][-1]),
                1000 * np.linalg.norm((p - t["p"])[-1])]

    def ahead(self, i):
        """The way it was thrown, and across."""
        v = self.tosses[i]["v"][0]
        u = np.array([v[0], v[2]]) / np.hypot(v[0], v[2])
        return u, np.array([-u[1], u[0]])

    def rest(self, i):
        """Measures of where it rests, and what they really were."""
        end, m, real = self.tosses[i]["p"][-1], {}, {}
        for name, d in zip(("along", "across"), self.ahead(i)):
            m[name] = f"x(box) * {d[0]:.6f} + z(box) * {d[1]:.6f}"
            real[name] = float(end[0] * d[0] + end[2] * d[1])
        return m, real

    def learn(self, i):
        """What this one throw says about friction and bounce."""
        m, real = self.rest(i)
        spec = self.experiment(
            i, wobble=True, trials=400, measure=m,
            values={"grip": {"from": 0.02, "to": 0.6}, "spring": {"from": 0, "to": 0.5}},
            seen={k: {"value": v, "sd": 0.01} for k, v in real.items()},
        )
        r = json.loads(self.lab("run", "-", "--json", "--no-half-step", "-j", "1", spec=self.surfaces(spec, "grip", "spring")))
        l = r["learned"]
        return [l["fitting"], *l["unknowns"]["grip"]["after"], *l["unknowns"]["spring"]["after"]]

    def foretell(self, i, learned):
        """Is what really happened in the range? What chance does its best guess get, and was it right?"""
        friction, bounce = (learned["friction"][0], learned["bounce"][0]) if learned else (0.425, None)
        m, real = self.rest(i)
        if learned:
            guess = self.path(i, friction, bounce)[1][-1]
        else:
            spec = self.experiment(i, trials=1, unknowns="best_guess")
            out = self.folder / f"{i}-guess.csv"
            self.lab("trace", "-", "-o", str(out), spec=spec)
            guess = matrix(np.array([[float(v) for v in out.read_text().split("\n")[-2].split(",")[7:]]]))[0]
            out.unlink()
        face = up_face(guess)
        spec = self.experiment(i, relabel(face), wobble=True, trials=100, measure=m | {"face": "tilt(box) < 45"})
        if learned:
            spec["values"] |= {n: {"mean": a, "sd": s} for n, (a, s) in (("grip", learned["friction"]), ("spring", learned["bounce"]))}
            spec = self.surfaces(spec, "abs(grip)", "abs(spring)")
        c = json.loads(self.lab("run", "-", "--json", "--no-half-step", "-j", "1", spec=spec))["conditions"][0]["measured"]
        row = []
        for k in "along", "across":
            a = c[k]
            row += [a["p5"] <= real[k] <= a["p95"], real[k] - a["mean"], a["p95"] - a["p5"]]
        return row + [c["face"]["chance"], up_face(self.tosses[i]["R"][-1]) == face]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("tosses", type=Path)
    a.add_argument("--bonk", default="bonk")
    a.add_argument("--only", type=int, help="this many throws, to try it out")
    a.add_argument("-o", "--out", type=Path, help="write the numbers as JSON")
    a = a.parse_args()
    bonk = os.path.abspath(a.bonk) if os.path.exists(a.bonk) else a.bonk
    files = sorted(a.tosses.glob("*.pt"), key=lambda p: int(p.stem))[: a.only]
    tosses = [read_toss(f) for f in files]
    study = [i for i in range(len(tosses)) if i % 5 == 0]
    judge = [i for i in range(len(tosses)) if i % 5]
    # The table is not quite where the data has it: a cube at rest is 1 mm in it.
    lift = HALF - float(np.median([tosses[i]["p"][-1][1] for i in study]))
    print(f"{len(tosses)} real throws: {len(study)} to learn from, {len(judge)} to be judged by; table {1000 * lift:.1f} mm down")
    result = {}
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(os.cpu_count()) as pool:
        floor(Path(d), bonk)
        c = Check(Path(d), bonk, tosses, lift)
        each = lambda f, over: np.array(list(pool.map(f, over)), float)

        def judged(name, friction, bounce):
            e = each(lambda i: c.errors(i, friction, bounce), judge)
            m, s = e.mean(0), e.std(0)
            print(f"{name:<34} {m[0]:5.1f} ± {s[0]:4.1f}   {m[1]:5.1f} ± {s[1]:4.1f}   {100 * m[3]:3.0f} %   {np.median(e[:, 4]):4.0f} mm")
            result[name] = {"friction": friction, "bounce": bounce, "position_percent": m[0], "rotation_degrees": m[1], "right_face": m[3], "rest_off_mm_median": float(np.median(e[:, 4]))}

        print(f"\n{'':<34} position, %    rotation, °    face    rest off by")
        for n, (p, r) in RIVALS.items():
            print(f"{n + ' (published, fitted)':<34} {p:5.1f}          {r:5.1f}")
        judged("Bonk, published friction, bounce", FRICTION, BOUNCE)

        best, step = (0.2, 0.2), (0.08, 0.1)
        tried = {}
        for _ in range(4):
            around = [(round(best[0] + a * step[0], 4), round(best[1] + b * step[1], 4)) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)]
            around = [x for x in around if x not in tried and x[0] >= 0 and 0 <= x[1] <= 1]
            e = each(lambda job: c.errors(job[1], *job[0])[2], [(x, i) for x in around for i in study])
            tried |= dict(zip(around, e.reshape(len(around), -1).mean(1)))
            best, step = min(tried, key=tried.get), (step[0] / 2, step[1] / 2)
        judged(f"Bonk, fitted ({best[0]:.3f}, {best[1]:.3f})", *best)

        learnt = each(c.learn, study)
        ok = learnt[learnt[:, 0] >= 10]
        spread = lambda m, s: (float(m.mean()), float(np.sqrt(m.var() + (s**2).mean())))
        learned = {"friction": spread(ok[:, 1], ok[:, 2]), "bounce": spread(ok[:, 3], ok[:, 4])}
        result["learned"] = learned | {"throws": len(ok)}
        print(f"\nlearned from {len(ok)} of {len(study)} throws, one by one: friction {learned['friction'][0]:.3f} ± {learned['friction'][1]:.3f} (tilting said {FRICTION}), bounce {learned['bounce'][0]:.3f} ± {learned['bounce'][1]:.3f} (published {BOUNCE})")

        for name, l in ("knowing only plastic on wood", None), ("having learned", learned):
            r = each(lambda i: c.foretell(i, l), judge)
            sure = r[:, 6]
            bins = [(lo, hi, (sure >= lo) & (sure < hi)) for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01))]
            table = [{"from": lo, "to": min(hi, 1), "throws": int(b.sum()), "said": float(sure[b].mean()), "right": float(r[b, 7].mean())} for lo, hi, b in bins if b.any()]
            result[name] = {"along_in_range": r[:, 0].mean(), "across_in_range": r[:, 3].mean(), "along_bias_mm": 1000 * r[:, 1].mean(), "along_range_mm": 1000 * np.median(r[:, 2]), "across_range_mm": 1000 * np.median(r[:, 5]), "face": table}
            print(f"\n{name}: said to hold nine in ten, the range held")
            print(f"  along the throw   {100 * r[:, 0].mean():3.0f} % of real throws (it is {1000 * np.median(r[:, 2]):.0f} mm wide; the real cube went {1000 * r[:, 1].mean():+.0f} mm further)")
            print(f"  across it         {100 * r[:, 3].mean():3.0f} % ({1000 * np.median(r[:, 5]):.0f} mm wide)")
            for b in table:
                print(f"  face, when {100 * b['from']:3.0f}–{100 * b['to']:3.0f} % sure: said {100 * b['said']:3.0f} %, right {100 * b['right']:3.0f} % of {b['throws']}")
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
