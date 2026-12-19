#!/usr/bin/env python3
"""Measure a scan: how thick, how dense, how complete, how noisy.

    python3 scripts/analyze-scan.py scan.bonk [more.bonk ...] [--png out_dir]

Exports each bundle's world-frame splats with `bonk export` (+Y up, metres)
and prints one JSON object per scan. Standard library only (PIL optional,
for --png top-down views). Nothing leaves the machine.

What the numbers mean:
  levels          share of surfels at each fused size (6 / 12 / 24 mm cells)
  floor.thickness robust sd of floor-surfel heights (want < 4 mm)
  floor.layered_cells_pct  10 cm floor cells holding two layers > 2.5 cm
                  apart (tracker height drift); want ~0
  floor.coverage  share of the floor's footprint (5 cm grid, inside the
                  scan's floor outline) with surfels — holes are the rest
  thickness_mm    median surface thickness over all 3 cm voxels with ≥ 8
                  surfels (smallest PCA axis, sd) — noise smeared across
                  surfaces; 1–2 mm is clean, > 5 mm is fuzzy/doubled
  doubled_pct     share of those voxels whose thickness > 8 mm (two layers:
                  drift, or noise not merged)
  floaters_pct    surfels alone in their 5 cm cell (flying noise)
  dark_pct        surfels with luma < 0.08 (missing/black colour)
"""

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SH_C0 = 0.28209479177387814


def bonk_bin():
    for p in (os.path.join(ROOT, "target/release/bonk"), shutil.which("bonk")):
        if p and os.path.exists(p):
            return p
    sys.exit("build the CLI first: cargo build --release -p bonk-cli")


def read_ply(path):
    with open(path, "rb") as f:
        props, n = [], 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property float"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        rec = struct.Struct("<" + "f" * len(props))
        data = f.read(rec.size * n)
    idx = {p: i for i, p in enumerate(props)}
    rows = [rec.unpack_from(data, i * rec.size) for i in range(n)]
    return rows, idx


def sym_eig_min(a, b, c, d, e, f):
    """Smallest eigenvalue of [[a,d,e],[d,b,f],[e,f,c]] (trigonometric method)."""
    p1 = d * d + e * e + f * f
    if p1 < 1e-30:
        return min(a, b, c)
    q = (a + b + c) / 3
    p2 = (a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2 + 2 * p1
    p = math.sqrt(p2 / 6)
    if p < 1e-30:
        return q
    B = [[(a - q) / p, d / p, e / p], [d / p, (b - q) / p, f / p], [e / p, f / p, (c - q) / p]]
    det = (B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1])
           - B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0])
           + B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0]))
    r = max(-1.0, min(1.0, det / 2))
    phi = math.acos(r) / 3
    return q + 2 * p * math.cos(phi + 2 * math.pi / 3)


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def analyze(path, png_dir=None):
    tmp = tempfile.mkdtemp()
    ply = os.path.join(tmp, "s.ply")
    subprocess.run([bonk_bin(), "export", path, "-o", ply], check=True, capture_output=True)
    rows, ix = read_ply(ply)
    shutil.rmtree(tmp)
    n = len(rows)
    P = [(r[ix["x"]], r[ix["y"]], r[ix["z"]]) for r in rows]
    # Splat size: the larger tangential sigma (scales are log sigma).
    sig = [math.exp(max(r[ix["scale_0"]], r[ix["scale_1"]], r[ix["scale_2"]])) for r in rows]
    rgb = [tuple(max(0.0, min(1.0, 0.5 + SH_C0 * r[ix[f"f_dc_{k}"]])) for k in range(3)) for r in rows]
    lo = [min(p[k] for p in P) for k in range(3)]
    hi = [max(p[k] for p in P) for k in range(3)]

    # Fused cell sizes: sigma = 0.7 * cell.
    levels = defaultdict(int)
    for s in sig:
        cell = s / 0.7 * 1000
        levels["6mm" if cell < 9 else "12mm" if cell < 18 else "24mm" if cell < 36 else "other"] += 1
    levels = {k: round(100 * v / n, 1) for k, v in sorted(levels.items())}

    # Floor: the densest 1 cm height bin in the lowest 30 cm.
    ys = [p[1] for p in P]
    y0 = min(ys)
    hist = defaultdict(int)
    for y in ys:
        if y < y0 + 0.3:
            hist[int((y - y0) / 0.01)] += 1
    fb = max(hist, key=hist.get)
    fy = y0 + (fb + 0.5) * 0.01
    near = [p for p in P if abs(p[1] - fy) < 0.03]
    med = pct([p[1] for p in near], 0.5)
    mad = pct([abs(p[1] - med) for p in near], 0.5)
    floor_cells = {(int(math.floor(p[0] / 0.05)), int(math.floor(p[2] / 0.05))) for p in near}
    # Footprint = cells between the floor's extreme cells per row (outline fill).
    rows_x = defaultdict(list)
    for cx, cz in floor_cells:
        rows_x[cz].append(cx)
    outline = sum(max(v) - min(v) + 1 for v in rows_x.values())
    # Doubled floor: 10 cm cells whose floor surfels split into layers more
    # than 3 cm apart (tracker height drift between passes).
    band = defaultdict(list)
    for p in P:
        if abs(p[1] - med) < 0.08:
            band[(int(math.floor(p[0] / 0.1)), int(math.floor(p[2] / 0.1)))].append(p[1])
    cells = [sorted(v) for v in band.values() if len(v) >= 20]
    def two_layers(v):
        # A gap of > 2.5 cm with at least a quarter of the points on each side
        # (a sock on the floor is a few points above, not a second layer).
        n = len(v)
        return any(v[i + 1] - v[i] > 0.025 for i in range(n // 4, n - n // 4 - 1))
    layered = sum(1 for v in cells if two_layers(v))
    floor = {
        "height_m": round(med, 4),
        "layered_cells_pct": round(100 * layered / max(1, len(cells)), 1),
        "thickness_mm": round(1.4826 * mad * 1000, 2),
        "surfels": len(near),
        "area_m2": round(len(floor_cells) * 0.0025, 2),
        "coverage_pct": round(100 * len(floor_cells) / max(1, outline), 1),
    }

    # Surface thickness per 3 cm voxel.
    vox = defaultdict(list)
    for i, p in enumerate(P):
        vox[tuple(int(math.floor(c / 0.03)) for c in p)].append(i)
    thick = []
    for ids in vox.values():
        if len(ids) < 8:
            continue
        m = [sum(P[i][k] for i in ids) / len(ids) for k in range(3)]
        acc = [0.0] * 6
        for i in ids:
            dx, dy, dz = (P[i][k] - m[k] for k in range(3))
            acc[0] += dx * dx; acc[1] += dy * dy; acc[2] += dz * dz
            acc[3] += dx * dy; acc[4] += dx * dz; acc[5] += dy * dz
        acc = [a / len(ids) for a in acc]
        thick.append(math.sqrt(max(0.0, sym_eig_min(*acc))) * 1000)

    cells5 = defaultdict(int)
    for p in P:
        cells5[tuple(int(math.floor(c / 0.05)) for c in p)] += 1
    floaters = sum(1 for p in P if cells5[tuple(int(math.floor(c / 0.05)) for c in p)] == 1)

    luma = [0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] for c in rgb]
    out = {
        "file": os.path.basename(path),
        "surfels": n,
        "bounds_m": [round(h - l, 2) for l, h in zip(lo, hi)],
        "levels": levels,
        "sigma_mm_median": round(pct(sig, 0.5) * 1000, 1),
        "floor": floor,
        "thickness_mm": {"p50": round(pct(thick, 0.5), 2), "p90": round(pct(thick, 0.9), 2)} if thick else None,
        "doubled_pct": round(100 * sum(t > 8 for t in thick) / max(1, len(thick)), 1),
        "floaters_pct": round(100 * floaters / n, 2),
        "dark_pct": round(100 * sum(l < 0.08 for l in luma) / n, 1),
        "luma_median": round(pct(luma, 0.5), 3),
    }
    if png_dir:
        out["png"] = top_down(P, rgb, lo, hi, os.path.join(png_dir, os.path.basename(path) + ".top.png"))
    return out


def top_down(P, rgb, lo, hi, path, px=0.01):
    try:
        from PIL import Image
    except ImportError:
        return "PIL not installed"
    w = int((hi[0] - lo[0]) / px) + 1
    h = int((hi[2] - lo[2]) / px) + 1
    img = Image.new("RGB", (w, h), (20, 22, 28))
    top = {}
    for p, c in zip(P, rgb):
        k = (int((p[0] - lo[0]) / px), int((p[2] - lo[2]) / px))
        if k not in top or p[1] > top[k][0]:
            top[k] = (p[1], c)
    for (x, z), (_, c) in top.items():
        img.putpixel((x, z), tuple(int(v * 255) for v in c))
    img.save(path)
    return path


def main():
    args = sys.argv[1:]
    png = None
    if "--png" in args:
        i = args.index("--png")
        png = args[i + 1]
        os.makedirs(png, exist_ok=True)
        del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    for a in args:
        print(json.dumps(analyze(a, png)))


if __name__ == "__main__":
    main()
