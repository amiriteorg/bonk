#!/usr/bin/env python3
"""Measure a raw capture (.bonkcap), frame by frame: what the phone actually sent.

    python3 scripts/analyze-capture.py scan.bonkcap [--png out_dir] [--frames 8]

Standard library only (PIL optional for --png). Prints one JSON summary:
  timing   keyframe rate, gaps, fused share (frames the live fusion got)
  motion   path length, speed and turn rate (median / p90)
  depth    valid share, range percentiles, confidence mix (0 low, 1 mid, 2 high)
  colour   luma percentiles, clipped-dark / clipped-bright share, saturation
  camera   intrinsics, ARKit light estimate and exposure (if recorded)
With --png, writes for a few evenly spaced frames:
  NNN-rgb.png        the colour image as recorded
  NNN-depth.png      depth (near = bright), invalid = black
  NNN-overlay.png    depth edges (red) on the colour: they must sit on the
                     colour edges, or colour and depth are misregistered
"""

import json
import math
import os
import struct
import sys
import zlib


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def r3(x):
    return None if x is None else round(x, 3)


def load(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"BONKCAP1":
        sys.exit(f"{path}: not a .bonkcap")
    (n,) = struct.unpack_from("<I", data, 8)
    manifest = json.loads(data[12:12 + n])
    return manifest, data, 12 + n


def frame(meta, data, base):
    raw = zlib.decompress(data[base + meta["offset"]: base + meta["offset"] + meta["length"]], -15)
    w, h = meta["width"], meta["height"]
    cw, ch = meta.get("color_width") or w, meta.get("color_height") or h
    n = w * h
    depth = struct.unpack_from(f"<{n}H", raw, 0)
    o = 2 * n
    conf = None
    if meta["has_confidence"]:
        conf = raw[o:o + n]
        o += n
    rgb = raw[o:o + cw * ch * 3]
    return depth, conf, rgb, (w, h, cw, ch)


def rot_fwd(pose):
    # Column-major camera-to-world; camera looks down -Z.
    return (-pose[8], -pose[9], -pose[10])


def main():
    args = sys.argv[1:]
    png, nframes = None, 8
    if "--png" in args:
        i = args.index("--png"); png = args[i + 1]; del args[i:i + 2]
    if "--frames" in args:
        i = args.index("--frames"); nframes = int(args[i + 1]); del args[i:i + 2]
    if len(args) != 1:
        sys.exit(__doc__)
    path = args[0]
    m, data, base = load(path)
    frames = m["frames"]
    N = len(frames)

    # Timing and motion.
    ts = [f["timestamp"] for f in frames]
    dts = [b - a for a, b in zip(ts, ts[1:])]
    eyes = [f["pose"][12:15] for f in frames]
    fwds = [rot_fwd(f["pose"]) for f in frames]
    speeds, turns, path_len = [], [], 0.0
    for i in range(1, N):
        d = math.dist(eyes[i], eyes[i - 1])
        path_len += d
        dt = max(1e-3, ts[i] - ts[i - 1])
        speeds.append(d / dt)
        c = max(-1.0, min(1.0, sum(a * b for a, b in zip(fwds[i], fwds[i - 1]))))
        turns.append(math.degrees(math.acos(c)) / dt)
    extra = [f.get("extra", {}) for f in frames]
    fused = sum(1 for e in extra if e.get("fused"))

    # Per-frame image statistics (subsampled pixels for speed).
    valid, d_all, conf_counts = [], [], [0, 0, 0]
    luma_all, dark, bright, sat_all = [], 0, 0, []
    pix = 0
    picks = sorted({int(i * (N - 1) / max(1, nframes - 1)) for i in range(nframes)}) if png else []
    if png:
        os.makedirs(png, exist_ok=True)
    for i, f in enumerate(frames):
        depth, conf, rgb, (w, h, cw, ch) = frame(f, data, base)
        good = sum(1 for d in depth if d > 0)
        valid.append(good / len(depth))
        d_all.extend(d / 1000 for d in depth[::97] if d > 0)
        if conf:
            for c in conf[::31]:
                if c < 3:
                    conf_counts[c] += 1
        for k in range(0, len(rgb) - 2, 3 * 53):
            r, g, b = rgb[k], rgb[k + 1], rgb[k + 2]
            y = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
            luma_all.append(y)
            mx, mn = max(r, g, b), min(r, g, b)
            sat_all.append(0 if mx == 0 else (mx - mn) / mx)
            dark += y < 0.04
            bright += y > 0.97
            pix += 1
        if i in picks:
            dump(png, i, depth, conf, rgb, w, h, cw, ch)

    k = frames[0]["intrinsics"]
    cc = sum(conf_counts) or 1
    out = {
        "file": os.path.basename(path),
        "device": m.get("device"),
        "frames": N,
        "size": {"depth": [frames[0]["width"], frames[0]["height"]],
                 "colour": [frames[0].get("color_width"), frames[0].get("color_height")]},
        "intrinsics": {kk: round(v, 2) for kk, v in k.items()},
        "timing": {
            "duration_s": r3(ts[-1] - ts[0]) if N > 1 else 0,
            "keyframes_per_s": r3((N - 1) / (ts[-1] - ts[0])) if N > 1 and ts[-1] > ts[0] else None,
            "dt_median_s": r3(pct(dts, 0.5)), "dt_p90_s": r3(pct(dts, 0.9)),
            "gaps_over_1s": sum(1 for d in dts if d > 1.0),
            "fused_pct": round(100 * fused / N, 1) if extra[0] else None,
        },
        "motion": {
            "path_m": r3(path_len),
            "speed_mps_p50": r3(pct(speeds, 0.5)), "speed_mps_p90": r3(pct(speeds, 0.9)),
            "turn_dps_p50": r3(pct(turns, 0.5)), "turn_dps_p90": r3(pct(turns, 0.9)),
            "bounds_m": [r3(max(e[a] for e in eyes) - min(e[a] for e in eyes)) for a in range(3)],
        },
        "depth": {
            "valid_pct_p50": round(100 * pct(valid, 0.5), 1), "valid_pct_p10": round(100 * pct(valid, 0.1), 1),
            "range_m_p10": r3(pct(d_all, 0.1)), "range_m_p50": r3(pct(d_all, 0.5)), "range_m_p90": r3(pct(d_all, 0.9)),
            "confidence_pct": [round(100 * c / cc, 1) for c in conf_counts],
        },
        "colour": {
            "luma_p10": r3(pct(luma_all, 0.1)), "luma_p50": r3(pct(luma_all, 0.5)), "luma_p90": r3(pct(luma_all, 0.9)),
            "dark_clip_pct": round(100 * dark / max(1, pix), 1), "bright_clip_pct": round(100 * bright / max(1, pix), 1),
            "saturation_p50": r3(pct(sat_all, 0.5)),
        },
        "camera": {
            "depth_kind": sorted({e.get("depth_kind") for e in extra if e.get("depth_kind")}),
            "tracking": sorted({e.get("tracking") for e in extra if e.get("tracking")}),
            "ambient_lux_p50": r3(pct([e["ambient_lux"] for e in extra if e.get("ambient_lux") is not None], 0.5)),
            "colour_temp_k_p50": r3(pct([e["color_temperature_k"] for e in extra if e.get("color_temperature_k") is not None], 0.5)),
            "exposure_ms_p50": r3(1000 * (pct([e["exposure_s"] for e in extra if e.get("exposure_s") is not None], 0.5) or 0)),
            "exposure_ms_p90": r3(1000 * (pct([e["exposure_s"] for e in extra if e.get("exposure_s") is not None], 0.9) or 0)),
        },
    }
    if png:
        out["png"] = png
    print(json.dumps(out, indent=1))


def dump(out, i, depth, conf, rgb, w, h, cw, ch):
    try:
        from PIL import Image, ImageFilter
    except ImportError:
        return
    img = Image.frombytes("RGB", (cw, ch), bytes(rgb))
    img.save(os.path.join(out, f"{i:03d}-rgb.png"))
    ds = [d for d in depth if d > 0]
    hi = pct(ds, 0.98) or 1
    dimg = Image.new("L", (w, h))
    dimg.putdata([0 if d == 0 else max(20, int(255 * (1 - min(1, d / hi)))) for d in depth])
    dimg.save(os.path.join(out, f"{i:03d}-depth.png"))
    # Depth discontinuities (> 3 % + 1 cm jump), upsampled onto the colour image.
    edge = Image.new("L", (w, h))
    px = []
    for v in range(h):
        for u in range(w):
            d = depth[v * w + u]
            e = 0
            if u + 1 < w and v + 1 < h:
                for dn in (depth[v * w + u + 1], depth[(v + 1) * w + u]):
                    if d and dn and abs(dn - d) > 0.03 * d + 10:
                        e = 255
            px.append(e)
    edge.putdata(px)
    edge = edge.resize((cw, ch), Image.NEAREST)
    over = img.copy()
    red = Image.new("RGB", (cw, ch), (255, 0, 0))
    over.paste(red, mask=edge)
    over.save(os.path.join(out, f"{i:03d}-overlay.png"))


if __name__ == "__main__":
    main()
