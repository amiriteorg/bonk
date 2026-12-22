#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.6", "torchvision", "transformers>=4.57", "numpy", "scipy", "pillow"]
# ///
"""Find the things in a scan's photos and carry their names onto the scan.

    bonk dataset scan.bonkcap -o data/        # photos, poses, scan points
    python/label_scan.py data/ -o scan.things
    bonk fuse scan.bonkcap -o scan.bonk       # reads scan.things

Two EoMT models (MIT) outline what each photo shows. Every scan point then
takes the name most photos give it, and touching points with one name are one
thing unless the photos show them as two. Runs on this machine; only the
model weights are downloaded. File layout: crates/bonk-scene/src/things.rs.
"""

import argparse
import json
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Model and the revision this was tested with.
MODELS = {
    "tue-mps/ade20k_panoptic_eomt_large_640": "4d0ace83675d88497d6c4a10e17a0f46047685a5",
    "tue-mps/coco_panoptic_eomt_large_640": "dcd130bed9b1ebda7041fd660fddb16f905b9c3b",
}
W, H = 640, 480  # labels are kept at this size
VOXEL = 0.02
TOUCH = 0.045
# Our name: what the two models call it.
ROOM = {
    "wall": "wall, wall-wood, wall-other-merged, wall-brick, wall-stone, wall-tile, painting, column",
    "floor": "floor, floor-wood, floor-other-merged, rug-merged, rug",
    "ceiling": "ceiling, ceiling-merged",
    "door": "door, door-stuff",
    "window": "windowpane, window-other, window-blind, curtain, blind",
}
FURNITURE = {
    "bed": "bed, blanket",
    "sofa": "couch, sofa",
    "chair": "chair, armchair, seat, stool, ottoman, swivel chair, bench",
    "table": "table-merged, table, desk, coffee table, dining table, counter, counter-merged, countertop",
    "cabinet": "cabinet-merged, cabinet, wardrobe, chest of drawers, buffet",
    "shelf": "shelf, bookcase",
    "refrigerator": "refrigerator",
    "oven": "oven, stove",
    "washer": "washer",
}
LOOSE = {
    "pillow": "pillow, cushion",
    "clothes": "apparel, towel, towel-merged, tie",
    "bag": "bag, backpack, handbag, suitcase",
    "laptop": "laptop, computer",
    "monitor": "tv, monitor, crt screen, television receiver, screen",
    "box": "box, cardboard",
    "basket": "basket",
    "dish": "bowl, plate, tray",
    "cup": "cup, glass, wine glass",
    "bottle": "bottle",
    "lamp": "lamp, light, sconce",
    "book": "book, paper-merged",
    "plant": "plant, potted plant, pot, flower",
    "vase": "vase",
    "keyboard": "keyboard",
    "mouse": "mouse",
    "remote": "remote",
    "phone": "cell phone",
    "ball": "sports ball, ball",
    "toy": "plaything, teddy bear",
    "shoe": "shoe",
}
NAMES = [*ROOM, *FURNITURE, *LOOSE]
CALLED = {
    word: NAMES.index(name)
    for name, words in {**ROOM, **FURNITURE, **LOOSE}.items()
    for word in words.split(", ")
}


def read_points(path):
    """`bonk dataset`'s points.ply, one point per voxel."""
    raw = path.read_bytes()
    head, body = raw.split(b"end_header\n", 1)
    count = int(head.split(b"element vertex ")[1].split()[0])
    kind = np.dtype([("p", "<f4", 3), ("rgb", "u1", 3)])
    p = np.frombuffer(body, kind, count)["p"].astype(float)
    _, at = np.unique(np.floor(p / VOXEL).astype(int), axis=0, return_inverse=True)
    n = np.bincount(at.ravel())
    return np.stack([np.bincount(at.ravel(), p[:, k]) / n for k in range(3)], 1)


def look(frames, folder):
    """Per model and photo: which outline each pixel is in, and their names."""
    import torch
    from transformers import AutoImageProcessor, EomtForUniversalSegmentation

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    for name, revision in MODELS.items():
        prepare = AutoImageProcessor.from_pretrained(name, revision=revision)
        model = EomtForUniversalSegmentation.from_pretrained(name, revision=revision).eval().to(device)
        started = time.time()
        for i, f in enumerate(frames):
            # The models know rooms the right way up; phones are held any way.
            up = np.array(f["transform_matrix"])[1, :3]
            turn = int(np.argmax([up[1], up[0], -up[1], -up[0]]))
            image = np.rot90(np.array(Image.open(folder / f["file_path"]).convert("RGB")), turn)
            size = (W, H) if turn % 2 else (H, W)
            x = prepare(images=Image.fromarray(image.copy()), return_tensors="pt")
            with torch.no_grad():
                y = model(pixel_values=x["pixel_values"].to(device))
            s = prepare.post_process_panoptic_segmentation(y, target_sizes=[size])[0]
            outlines = [
                (q["id"], model.config.id2label[q["label_id"]].split(",")[0].strip(), q["score"])
                for q in s["segments_info"]
            ]
            yield i, np.rot90(s["segmentation"].cpu().numpy(), -turn).astype(int), outlines
        print(f"{name}: {len(frames)} photos in {time.time() - started:.0f} s", file=sys.stderr)


def visible(points, f):
    """The points a photo shows (nearest per few pixels), and their pixels."""
    m = np.linalg.inv(np.array(f["transform_matrix"]))
    q = points @ m[:3, :3].T + m[:3, 3]
    z = -q[:, 2]
    i = np.nonzero(z > 0.15)[0]
    s = W / f["w"]
    x = np.floor((q[i, 0] / z[i] * f["fl_x"] + f["cx"]) * s).astype(int)
    y = np.floor((-q[i, 1] / z[i] * f["fl_y"] + f["cy"]) * s).astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    i, x, y = i[ok], x[ok], y[ok]
    fine, coarse = np.full((H // 4, W // 4), 99.0), np.full((H // 8, W // 8), 99.0)
    np.minimum.at(fine, (y // 4, x // 4), z[i])
    np.minimum.at(coarse, (y // 8, x // 8), z[i])
    front = np.minimum(fine[y // 4, x // 4], coarse[y // 8, x // 8] + 0.04)
    ok = z[i] < front + 0.05
    return i[ok], x[ok], y[ok]


def label(points, frames, folder):
    """Name of each point (-1: none) and which thing it is on (-1: none)."""
    n = len(points)
    room = len(ROOM)
    pairs = cKDTree(points).query_pairs(TOUCH, output_type="ndarray")
    a, b = pairs.T
    votes = np.zeros((n, len(NAMES)), np.float32)
    one, two = np.zeros(len(pairs), np.int32), np.zeros(len(pairs), np.int32)
    unknown = Counter()
    seen = [visible(points, f) for f in frames]
    for i, outline, outlines in look(frames, folder):
        v, x, y = seen[i]
        name = np.full(outline.max() + 2, -1)  # the last for "in no outline"
        score = np.zeros(len(name), np.float32)
        for k, word, s in outlines:
            if word in CALLED:
                name[k], score[k] = CALLED[word], s
            else:
                unknown[word] += 1
        # Not on an outline's edge: a pixel off there is another thing.
        inner = np.zeros_like(outline, bool)
        mid = outline[1:-1, 1:-1]
        inner[1:-1, 1:-1] = (
            (mid == outline[:-2, 1:-1]) & (mid == outline[2:, 1:-1])
            & (mid == outline[1:-1, :-2]) & (mid == outline[1:-1, 2:])
        )
        k = outline[y, x]
        ok = inner[y, x] & (name[k] >= 0)
        np.add.at(votes, (v[ok], name[k[ok]]), score[k[ok]])
        which, called = np.full(n, -1), np.full(n, -1)
        which[v[ok]], called[v[ok]] = k[ok], name[k[ok]]
        both = (called[a] == called[b]) & (called[a] >= room)
        one += both & (which[a] == which[b])
        two += both & (which[a] != which[b])
    if unknown:
        print("no name of ours for:", dict(unknown.most_common(8)), file=sys.stderr)

    # Settle on names together with the points around.
    around = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
    degree = np.maximum(np.asarray(around.sum(1)), 1)
    total = votes.sum(1, keepdims=True)
    share = votes / np.maximum(total, 1e-6) * np.minimum(total, 3)
    for _ in range(3):
        share = (share + around @ share / degree) / 2
    named = share.argmax(1)
    named[share.max(1) < 0.35] = -1

    def things():
        k = (named[a] == named[b]) & (named[a] >= room) & (two <= one)
        g = coo_matrix((np.ones(k.sum()), (a[k], b[k])), (n, n))
        return connected_components(g, directed=False)[1]

    # A few points are not a thing: they are whatever is around them.
    on = things()
    for _ in range(2):
        small = (np.bincount(on)[on] < 25) & (named >= room)
        keep = ~small & (named >= 0)
        if not small.any() or not keep.any():
            break
        d, j = cKDTree(points[keep]).query(points[small])
        named[small] = np.where(d < 0.08, named[keep][j], -1)
        on = things()
    return named, np.where(named >= room, on, -1), share


def furniture_makes_sense(name, lo, hi, floor):
    """Photos also call a curtain a bed, and a plank a cabinet."""
    wide = max(hi[0] - lo[0], hi[2] - lo[2])
    if name == "bed" and wide < 1.0 or wide < 0.3:
        return False
    return lo[1] - floor < 0.9 or name in ("cabinet", "shelf")


def join_tops(points, on, named):
    """A desk whose middle is hidden under a screen is still one desk."""
    table = NAMES.index("table")
    tops = [t for t in np.unique(on[named == table]) if t >= 0 and (on == t).sum() >= 200]
    for i, s in enumerate(tops):
        for t in tops[i + 1 :]:
            p, q = points[on == s], points[on == t]
            level = abs(np.percentile(p[:, 1], 80) - np.percentile(q[:, 1], 80)) < 0.05
            if level and cKDTree(p).query(q)[0].min() < 0.5:
                on[on == t] = s
                tops[tops.index(t)] = s


def write(path, names, points, on):
    out = [b"BONKTHG1", struct.pack("<I", len(names))]
    for name, confidence in names:
        out.append(struct.pack("<B", len(name)) + name.encode() + struct.pack("<f", confidence))
    body = np.empty(len(points), np.dtype([("p", "<f4", 3), ("t", "<u2")]))
    body["p"], body["t"] = points, on
    out += [struct.pack("<I", len(points)), body.tobytes()]
    path.write_bytes(b"".join(out))


def main():
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("data", type=Path, help="folder from `bonk dataset`")
    args.add_argument("-o", "--out", type=Path, required=True, help="<scan>.things, next to the .bonkcap")
    args = args.parse_args()
    frames = json.loads((args.data / "transforms.json").read_text())["frames"]
    points = read_points(args.data / "points.ply")
    named, on, share = label(points, frames, args.data)
    floor = points[named == NAMES.index("floor"), 1]
    floor = np.median(floor) if len(floor) else points[:, 1].min()
    join_tops(points, on, named)

    names, out = [], np.full(len(points), -1)
    for name in ROOM:
        out[named == NAMES.index(name)] = len(names)
        names.append((name, 1.0))
    found = Counter()
    for t in np.unique(on[on >= 0]):
        m = on == t
        if m.sum() < 25:
            continue
        name = NAMES[named[m][0]]
        lo, hi = np.percentile(points[m], [2, 98], axis=0)
        if name in FURNITURE and not furniture_makes_sense(name, lo, hi, floor):
            continue
        confidence = float(np.clip(share[m, named[m][0]].mean() / 3, 0, 1))
        out[m] = len(names)
        names.append((name, confidence))
        found[name] += 1
    write(args.out, names, points[out >= 0], out[out >= 0])
    print(f"{args.out}: " + ", ".join(f"{c} {n}" for n, c in found.most_common()), file=sys.stderr)


if __name__ == "__main__":
    main()
