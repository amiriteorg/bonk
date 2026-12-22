#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.6", "torchvision", "transformers>=4.57", "numpy", "scipy", "pillow"]
# ///
"""From a phone's raw scan to the best twin of it a computer can make.

    python/polish_scan.py scan.bonkcap -o scan.bonk --brush path/to/brush

Names the things in the photos (label_scan.py), evens out the photos'
exposure, trains the look on them with Brush, and fuses it all. An hour or so
on a Mac, nearly all of it training (--steps). Everything stays on this
machine; only the labelling models are downloaded. Work files are kept in
--work, and steps whose files are there are not done again.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import label_scan
from label_scan import H, W


def gains(points, frames, folder):
    """How much brighter than usual each photo shows things (log, per colour).

    A phone's camera changes exposure and white balance as it looks around;
    training then paints the differences on as stains. The same spot in all
    the photos that show it says by how much.
    """
    photo, spot, value = [], [], []
    for i, f in enumerate(frames):
        v, x, y = label_scan.visible(points, f)
        image = Image.open(folder / f["file_path"]).convert("RGB").resize((W, H), Image.BOX)
        rgb = np.asarray(image, float)[y, x]
        ok = (rgb.max(1) < 240) & (rgb.min(1) > 14)  # neither burnt out nor black
        photo.append(np.full(ok.sum(), i))
        spot.append(v[ok])
        value.append(np.log(rgb[ok]))
    photo, spot, value = map(np.concatenate, (photo, spot, value))
    count = np.bincount(spot, minlength=len(points))

    def mean(by, x, w, n):
        total = np.maximum(np.bincount(by, w, n), 1e-6)
        return np.stack([np.bincount(by, w * x[:, k], n) / total for k in range(3)], 1)

    def disagreement(g):
        r = value - g[photo]
        e = r - mean(spot, r, np.ones(len(r)), len(points))[spot]
        return 100 * np.expm1(np.median(np.abs(e[count[spot] >= 4]), axis=0))

    g, w = np.zeros((len(frames), 3)), np.ones(len(photo))
    before = disagreement(g)
    for _ in range(60):
        colour = mean(spot, value - g[photo], w, len(points))
        g = mean(photo, value - colour[spot], w, len(frames))
        g -= np.median(g, 0)
        # Glare and shadows are not the camera's doing: they count for less.
        w = 1 / (1 + ((value - g[photo] - colour[spot]) ** 2).sum(1) / 0.05)
    text = ["/".join(f"{x:.1f}" for x in d) for d in (before, disagreement(g))]
    print(f"photos of one spot differ by {text[0]} % (red/green/blue), evened out {text[1]} %", file=sys.stderr)
    return g


def even(folder, out):
    frames = json.loads((folder / "transforms.json").read_text())["frames"]
    g = gains(label_scan.read_points(folder / "points.ply"), frames, folder)
    for f, gain in zip(frames, g):
        rgb = np.asarray(Image.open(folder / f["file_path"]).convert("RGB"), np.float32)
        k = np.exp(-np.clip(gain, -0.7, 0.7))
        burnt = np.clip((rgb.max(2, keepdims=True) - 225) / 30, 0, 1)
        rgb = rgb * (k * (1 - burnt) + np.maximum(k, 1) * burnt)  # white stays white
        to = out / f["file_path"]
        to.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(rgb, 0, 255).round().astype(np.uint8)).save(to, quality=95)
    shutil.copy(folder / "points.ply", out)
    shutil.copy(folder / "transforms.json", out)  # last: it says the folder is done


def run(*command):
    print("$", *command, file=sys.stderr)
    subprocess.run([str(c) for c in command], check=True)


def main():
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("scan", type=Path, help="the phone's .bonkcap")
    args.add_argument("-o", "--out", type=Path, required=True, help="the .bonk to write")
    args.add_argument("--brush", default="brush", help="Brush's command line (github.com/ArthurBrussee/brush)")
    args.add_argument("--bonk", default="bonk")
    args.add_argument("--steps", type=int, default=15000, help="training steps")
    args.add_argument("--work", type=Path, help="folder for work files (default: next to the output)")
    args = args.parse_args()
    for tool in (args.brush, args.bonk):
        if not shutil.which(tool):
            sys.exit(f"{tool}: no such program")
    if args.out.resolve() == args.scan.resolve():
        sys.exit("the output would overwrite the scan")
    work = (args.work or args.out.with_suffix(".work")).resolve()
    work.mkdir(parents=True, exist_ok=True)

    # `bonk fuse` looks for the names next to the capture; the scan's own
    # folder is left as it is.
    scan = work / "scan.bonkcap"
    for kind in (".bonkcap", ".photos", ".semantic"):
        there, here = args.scan.resolve().with_suffix(kind), scan.with_suffix(kind)
        if there.exists() and not here.exists():
            here.symlink_to(there)
    photos, evened = work / "photos", work / "evened"
    if not (photos / "transforms.json").exists():
        run(args.bonk, "dataset", scan, "-o", photos)
    names = work / "scan.things"
    if not names.exists():
        run(sys.executable, Path(label_scan.__file__), photos, "-o", names)
    if not (evened / "transforms.json").exists():
        even(photos, evened)
    look = work / f"export_{args.steps}.ply"
    if not look.exists():
        run(args.brush, evened, "--sh-degree", 0, "--max-splats", 2_500_000,
            "--total-train-iters", args.steps, "--growth-stop-iter", args.steps * 3 // 5,
            "--export-every", args.steps, "--export-path", work, "--export-name", f"export_{args.steps}.ply")
    run(args.bonk, "fuse", scan, "--look", look, "-o", args.out)


if __name__ == "__main__":
    main()
