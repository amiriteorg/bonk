"""Your own room as the background: reads a `.bonk` scan and finds a place in it for the arm.

What you see is the scan's splats, drawn as small flat patches because MuJoCo has no splat
renderer. What the arm bumps into is the scan's voxels, merged into boxes. The task's own
objects are added on top; the things in the scan stay part of the room.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

TABLE_HEIGHT = 0.72
SHOWN = 110_000  # patches: about 8 ms of drawing per 30 Hz frame. The rest are thinned out, far ones first.
UPRIGHT = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # Bonk is y up, robots are z up


@dataclass
class Spot:
    """Where the arm goes: `rot @ p + pos` takes the room to the arm's frame, whose table top is z = 0."""

    rot: np.ndarray
    pos: np.ndarray
    stand: bool  # brings its own table, because it is on the floor


class Room:
    def __init__(self, name: str, sha: str, occupied: np.ndarray, origin: np.ndarray, cell: float, splats: dict):
        self.name, self.sha, self.occupied, self.origin, self.cell, self.splats = name, sha, occupied, origin, cell, splats

    @classmethod
    def load(cls, path: Path) -> Room:
        """`occupied` is indexed [x, y, z] with z up, and `origin` is its low corner."""
        data = Path(path).read_bytes()
        if data[:8] != b"BONKBNDL" or len(data) < 16:
            raise ValueError(f"{path} is not a Bonk scan")
        version, length = struct.unpack("<II", data[8:16])
        if version != 1:
            raise ValueError(f"{path} was made by a newer Bonk (container version {version})")
        manifest = json.loads(data[16 : 16 + length])

        def chunk(section: dict, encoding: str) -> bytes:
            if section["encoding"] != encoding:
                raise ValueError(f"{path}: cannot read {section['encoding']!r}")
            at = 16 + length + section["chunk"]["offset"]
            raw = data[at : at + section["chunk"]["length"]]
            if hashlib.sha256(raw).hexdigest() != section["chunk"]["sha256"]:
                raise ValueError(f"{path} is damaged")
            return raw

        if not manifest.get("voxels"):
            raise ValueError(f"{path} has no solid surfaces, only a picture. Make it again with `bonk import` or `bonk fuse`.")
        v = manifest["voxels"]
        nx, ny, nz = v["dims"]
        bits = np.frombuffer(zlib.decompress(chunk(v, "bitset-u64le-deflate"), -15), np.uint8)
        grid = np.unpackbits(bits, bitorder="little")[: nx * ny * nz].reshape(nz, ny, nx).astype(bool)
        x0, y0, z0 = v["origin"]
        cell = float(v["voxel_size"])
        occupied = grid.transpose(2, 0, 1)[:, ::-1, :]  # (x, y, z) -> (x, -z, y)
        origin = np.array([x0, -(z0 + nz * cell), y0])
        splats = read_splats(gzip.decompress(chunk(manifest["splats"], "spz-v3")))
        return cls(Path(path).stem, hashlib.sha256(data).hexdigest(), occupied, origin, cell, splats)

    # ---- finding a place ----

    def place(self, reach: tuple[float, float], width: float, height: float, eye: np.ndarray, look: np.ndarray, standing: float | None = None) -> Spot:
        """A clear place for an arm that works from x = `reach[0]` to `reach[1]`, `width` either
        side, up to `height`: on a table or desk in the scan if one has room, else on the floor
        with a table of its own. `eye` is where its camera will be. A robot with legs is `standing`
        with its feet this far below the table's surface."""
        k = max(1, round(0.04 / self.cell))
        n = np.array(self.occupied.shape)
        padded = np.pad(self.occupied, [(0, int(-a % k)) for a in n])
        a, b, c = np.array(padded.shape) // k
        grid = padded.reshape(a, k, b, k, c, k).any((1, 3, 5))
        cell = self.cell * k
        layers = grid.sum((0, 1))
        floor = int(np.argmax(layers[: max(1, c // 2)]))
        cx = self.origin[0] + (np.arange(a) + 0.5) * cell
        cy = self.origin[1] + (np.arange(b) + 0.5) * cell
        xs, ys = np.meshgrid(cx, cy, indexing="ij")
        middle = np.array([xs[grid[:, :, floor]].mean(), ys[grid[:, :, floor]].mean()])
        stand = floor + 1 + round((standing or TABLE_HEIGHT) / cell)
        tops = [] if standing else [z for z in range(floor + round(0.35 / cell), min(floor + round(1.2 / cell), c)) if layers[z] * cell**2 > 0.15]

        found = []
        for turn in range(4):
            g, gx, gy = (np.rot90(q, turn) for q in (grid, xs, ys))
            total = np.pad(g, ((1, 0), (1, 0), (1, 0))).astype(np.int32).cumsum(0).cumsum(1).cumsum(2)
            lx, ly = math.ceil((reach[1] - reach[0]) / cell), math.ceil(2 * width / cell)
            if lx > g.shape[0] or ly > g.shape[1]:
                continue

            def count(z0: int, z1: int) -> np.ndarray:
                """Solid cells over each possible footprint, between two layers."""
                z0, z1 = np.clip([z0, z1], 0, c)
                t = total[:, :, z1] - total[:, :, z0]
                return t[lx:, ly:] - t[:-lx, ly:] - t[lx:, :-ly] + t[:-lx, :-ly]

            up = math.ceil(height / cell)
            options = [(top + 1, count(top + 1, top + 1 + up), count(top, top + 1), 0.9, False) for top in tops]
            options.append((stand, count(floor + 2, stand + up), count(floor - 1, floor + 2), 0.7, True))
            for level, clutter, under, enough, own in options:
                good = (clutter <= 0.002 * lx * ly * up) & (under >= enough * lx * ly)
                for i, j in np.argwhere(good):
                    # The arm's base, in the room.
                    corner = np.array([gx[i, j], gy[i, j]])
                    ahead = np.array([gx[i + 1, j] - gx[i, j], gy[i + 1, j] - gy[i, j]]) / cell
                    left = np.array([gx[i, j + 1] - gx[i, j], gy[i, j + 1] - gy[i, j]]) / cell
                    base = corner + ahead * (-reach[0] - cell / 2) + left * (width - cell / 2)
                    far = np.linalg.norm(base + ahead * (reach[1] + reach[0]) / 2 - middle)
                    found.append((own, far + 0.02 * int(clutter[i, j]), base, ahead, level))
        if not found:
            raise ValueError(f"No free spot for this arm in {self.name}. A smaller one may fit.")
        found.sort(key=lambda f: (f[0], f[1]))
        height = standing or TABLE_HEIGHT
        spots = [self._spot(base, ahead, (floor + 1 if own else level) * cell, cell, height if own else 0.0) for own, _, base, ahead, level in found[:: max(1, len(found) // 300)]]
        flat = [s for s in spots if s.stand or self._flat(s, reach, width)]
        if not flat:
            raise ValueError(f"No clear, flat spot for this arm in {self.name}. A smaller one may fit.")
        return next((s for s in flat if self._sees(s, eye, look)), flat[0])

    def _flat(self, spot: Spot, reach: tuple[float, float], width: float) -> bool:
        """Nothing lying about, not even a keyboard: the first voxels above the surface are empty."""
        x, y = np.arange(reach[0], reach[1], self.cell), np.arange(-width, width, self.cell)
        p = np.stack([*np.meshgrid(x, y), np.zeros((len(y), len(x)))], -1).reshape(-1, 3)
        above, under = p + [0, 0, 0.6 * self.cell], p - [0, 0, 0.6 * self.cell]
        solid = [self._solid((q - spot.pos) @ spot.rot).mean() for q in (above, under)]
        return solid[0] < 0.01 and solid[1] > 0.95

    def _spot(self, base: np.ndarray, ahead: np.ndarray, level: float, cell: float, own: float) -> Spot:
        """`level` is roughly how high the scanned surface is; `own` is the height of a table to put on it."""
        i, j = ((base + 0.15 * ahead - self.origin[:2]) / self.cell).astype(int)
        near = self.occupied[max(i - 3, 0) : i + 4, max(j - 3, 0) : j + 4]
        k = round(level / self.cell)
        low = max(k - round(2 * cell / self.cell), 0)
        column = np.flatnonzero(near[:, :, low : k + 1].any((0, 1)))
        z = self.origin[2] + (low + column[-1] + 1 if len(column) else k) * self.cell + own
        rot = np.array([[ahead[0], ahead[1], 0], [-ahead[1], ahead[0], 0], [0, 0, 1]])
        return Spot(rot, -rot @ [*base, z], own > 0)

    def _sees(self, spot: Spot, eye: np.ndarray, look: np.ndarray) -> bool:
        line = eye + np.linspace(-0.1, 0.8, 40)[:, None] * (look - eye)
        return not self._solid((line - spot.pos) @ spot.rot).any()

    def _solid(self, points: np.ndarray) -> np.ndarray:
        """Which of these places in the room are inside something."""
        k = np.floor((points - self.origin) / self.cell).astype(int)
        ok = ((k >= 0) & (k < self.occupied.shape)).all(1)
        out = np.zeros(len(points), bool)
        out[ok] = self.occupied[tuple(k[ok].T)]
        return out

    # ---- adding it to a scene ----

    def furnish(self, spec: mujoco.MjSpec, spot: Spot, clear: tuple[np.ndarray, np.ndarray], reach: float) -> None:
        """Draw the room, and make what is within `reach` of the arm solid, except inside the
        box `clear`, which is where the arm works."""
        for low, high in self.boxes(spot, clear, reach):
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, pos=(low + high) / 2, size=(high - low) / 2, group=3, friction=[0.8, 0.005, 0.0001]
            )
        vert, normal, colour = self.patches(spot, clear)
        n = len(vert)
        quad = np.arange(n)[:, None] * 4
        # Every patch has one colour, looked up in a picture that holds all of them, 5 bits each.
        levels = (np.arange(32) * 255 / 31).round().astype(np.uint8)
        picture = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), -1).reshape(128, 256, 3)
        index = (colour * 31).round().astype(int) @ [1024, 32, 1]
        at = np.stack([(index % 256 + 0.5) / 256, (index // 256 + 0.5) / 128], -1)
        spec.add_texture(
            name="room", type=mujoco.mjtTexture.mjTEXTURE_2D, width=256, height=128, nchannel=3, data=picture.reshape(-1).tolist()
        )
        material = spec.add_material(name="room", emission=0.75, specular=0, shininess=0, rgba=[0.62, 0.62, 0.62, 1])
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "room"
        spec.add_mesh(
            name="room",
            uservert=vert.reshape(-1).astype(np.float32),
            usernormal=np.repeat(normal, 4, 0).reshape(-1).astype(np.float32),
            usertexcoord=np.repeat(at, 4, 0).reshape(-1).astype(np.float32),
            userface=np.concatenate([quad + [0, 1, 2], quad + [0, 2, 3]]).reshape(-1).astype(np.int32),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        spec.worldbody.add_geom(
            name="room", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="room", material="room", contype=0, conaffinity=0, group=1
        )

    def boxes(self, spot: Spot, clear: tuple[np.ndarray, np.ndarray], reach: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """The solid parts near the arm, in its frame, as few boxes as is easy."""
        at = np.argwhere(self.occupied)
        p = (self.origin + (at + 0.5) * self.cell) @ spot.rot.T + spot.pos
        near = (np.linalg.norm(p[:, :2], axis=1) < reach) & (p[:, 2] < reach) & ~_within(p, *clear)
        left = np.zeros_like(self.occupied)
        left[tuple(at[near].T)] = True
        out = []
        for i, j, k in at[near]:
            if not left[i, j, k]:
                continue
            a, b, c = i + 1, j + 1, k + 1
            while c < left.shape[2] and left[i, j, c]:
                c += 1
            while b < left.shape[1] and left[i, b, k:c].all():
                b += 1
            while a < left.shape[0] and left[a, j:b, k:c].all():
                a += 1
            left[i:a, j:b, k:c] = False
            ends = (self.origin + np.array([[i, j, k], [a, b, c]]) * self.cell) @ spot.rot.T + spot.pos
            out.append((ends.min(0), ends.max(0)))
        return out

    def patches(self, spot: Spot, clear: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each splat as a flat square: corners (n, 4, 3), normals and colours, in the arm's frame."""
        s = self.splats
        pick = np.flatnonzero(s["alpha"] > 0.3)
        grow = np.ones(len(pick))
        if len(pick) > SHOWN:
            away = np.linalg.norm(s["pos"][pick] @ UPRIGHT.T @ spot.rot.T + spot.pos, axis=1)
            wanted = 1 / np.clip(away, 0.6, None) ** 2
            low, high = 0.0, 1e3
            for _ in range(40):  # the share to keep at each distance that adds up to SHOWN
                k = (low + high) / 2
                low, high = (k, high) if np.minimum(k * wanted, 1).sum() < SHOWN else (low, k)
            share = np.minimum(k * wanted, 1)
            keep = np.random.default_rng(0).random(len(pick)) < share
            pick, grow = pick[keep], share[keep] ** -0.5
        pos, size = s["pos"][pick] @ UPRIGHT.T, s["size"][pick]
        x, y, z, w = s["rot"][pick].T
        axes = np.stack(
            [
                1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
            ], -1,
        ).reshape(-1, 3, 3)  # fmt: skip
        axes = np.einsum("ij,njk->nik", UPRIGHT, axes)
        order = np.argsort(size, 1)
        rows = np.arange(len(pick))
        normal, u, v = (axes[rows, :, order[:, i]] for i in range(3))
        # Faces look away from what they are the surface of, so walls vanish when seen from behind.
        step = 2.5 * self.cell * normal
        flip = self._solid(pos + step) & ~self._solid(pos - step)
        normal = np.where(flip[:, None], -normal, normal)
        v = np.cross(normal, u)
        half = 1.35 * grow[:, None] * np.sort(size, 1)[:, 1:]
        u, v = u * half[:, :1], v * half[:, 1:]
        vert = np.stack([pos - u - v, pos + u - v, pos + u + v, pos - u + v], 1) @ spot.rot.T + spot.pos
        keep = ~_within(vert.mean(1), *clear)
        return vert[keep], (normal @ spot.rot.T)[keep], s["rgb"][pick][keep]


def _within(p: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return ((p > low) & (p < high)).all(1)


def read_splats(raw: bytes) -> dict[str, np.ndarray]:
    """SPZ version 3, unzipped. The same rules as crates/bonk-scene/src/spz.rs."""
    magic, version, n, _degree, bits, _flags, _ = struct.unpack("<IIIBBBB", raw[:16])
    if magic != 0x5053474E or version != 3:
        raise ValueError("not version 3 splats")
    at = 16

    def take(width: int) -> np.ndarray:
        nonlocal at
        out = np.frombuffer(raw, np.uint8, n * width, at).reshape(n, width)
        at += n * width
        return out

    b = take(9).reshape(n, 3, 3).astype(np.int32)
    pos = b[..., 0] | b[..., 1] << 8 | b[..., 2] << 16
    pos = np.where(pos & 0x800000, pos - (1 << 24), pos) / (1 << bits)
    alpha = take(1)[:, 0] / 255
    rgb = np.clip(0.5 + 0.2820948 * (take(3) / 255 - 0.5) / 0.15, 0, 1)
    size = np.exp(take(3) / 16.0 - 10)
    packed = take(4).copy().view("<u4")[:, 0]
    largest = packed >> 30
    rot = np.zeros((n, 4))
    left = packed.copy()
    for j in (3, 2, 1, 0):
        small = largest != j
        value = math.sqrt(0.5) * (left & 511) / 511 * np.where(left >> 9 & 1, -1, 1)
        rot[small, j] = value[small]
        left = np.where(small, left >> 10, left)
    rot[np.arange(n), largest] = np.sqrt(np.clip(1 - (rot**2).sum(1), 0, None))
    return {"pos": pos, "alpha": alpha, "rgb": rgb, "size": size, "rot": rot}
