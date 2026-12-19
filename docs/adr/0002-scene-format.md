# ADR-0002: Scene format — the `.bonk` bundle

- Status: accepted
- Date: 2026-12-19

## Context

Principle 4 says a scene is stored once and derived twice: splats for
rendering, and a 2–5 cm voxel/SDF field for collision. Drift between the two
counts as a data-loss bug. Principle 5 says gravity defines the world frame
and must never be guessed. Interop targets are SPZ (Niantic; v4 is the
current default and uses zstd) and SuperSplat/PlayCanvas `.voxel.json`.

## Decision

### World frame

Every scene is stored in a **gravity frame**: metres, +Y up, gravity along
−Y. Importers rotate the source data into it with the shortest arc from the
measured or stated "down" vector, which keeps yaw. The original vector and
its source are kept in the bundle:

`GravitySource = imu{samples} | user_axis | user_plane | synthetic`

There is no default up axis. `bonk import` refuses to run without
`--up` or `--gravity`. The web runtime shows a "which way is up?" prompt
(name an axis, or tap three floor points) and keeps physics off until the
user answers.

### Container

```
0      "BONKBNDL"                 magic
8      u32 LE  container version  (1)
12     u32 LE  manifest length M
16     manifest (UTF-8 JSON)
16+M   chunk payloads
```

Manifest fields:
- `format`: "bonk-bundle/1"
- `generator`
- `frame`: `{units, up, gravity}`
- `splats`: `{encoding: "spz-v3", count, chunk}`
- `voxels`: `{encoding: "bitset-u64le-deflate", origin, voxel_size, dims, occupied, derived_from, provenance, chunk}`
- `object_ids`: `{encoding: "u16le-deflate", chunk}`, optional
- `objects`: `[SceneObject]`
- `materials`: `[PhysicalMaterial]`

Every `chunk` is `{offset, length, sha256}`.

- **Splats** are stored as SPZ v3 (gzip), in the world frame, quantised to a
  fixed point first (`spz::quantize`). This makes encode→decode the identity,
  so digests are stable. We chose v3 over v4 for the bundle because every
  SPZ reader handles v3. We read v2, v3 and v4, and write v3 and v4.
- **Voxels**: a dense occupancy bitset, deflate-compressed. A desk scene at
  2 cm is about 10 KB. `derived_from` holds the SHA-256 of the exact splat
  chunk. `provenance` is either `baked{params}` or
  `imported{tool, note}`.
- **Objects and materials**: every physical number is an
  `Estimate{mean, std}`. Each object can carry `mass_override_kg`, and
  materials record their `source` (`prior | model | user_override`).
  Principle 3: overrides always win.

### Registration is enforced, not hoped for

1. **Writers** refuse a scene whose `derived_from` ≠ digest(splats), so
   stale voxels can't be written.
2. **Readers** refuse:
   - a bundle whose voxel `derived_from` ≠ the splat chunk's hash;
   - any chunk whose hash doesn't match;
   - a bundle that fails the geometric check.
3. **Geometric check** (`registration::check_geometry`):
   - At least 80% of opaque, compact splat centres must fall inside solid
     voxels (strict) and at least 95% within one voxel (near).
   - Shifting the splats ±1…3 voxels along any axis must not improve the
     strict coverage by 2 points or more.
   - The shift search catches drift even in dilated fields. PlayCanvas pads
     its voxels, so a 2-voxel shift still shows 99.5% "near" coverage.
     Fields imported from other tools are held to the near bar plus the
     alignment search. Our own baked fields must also pass the strict bar,
     which catches drift as small as 1 voxel.

### Interop

- `.spz` and `.ply` (INRIA 3DGS layout) in and out. Values are raw, with
  no axis conversion, matching the SPZ spec default and splat-transform.
- PlayCanvas `.voxel.json` + `.voxel.bin` (Laine–Karras sparse octree, 4³
  leaves) in. splat-transform writes it in the PlayCanvas **engine frame**:
  the data frame rotated 180° about Z, so x and y are negated. We convert
  explicitly with `voxel::playcanvas_to_data_frame`. We found this when our
  registration check refused the first import, which is the check doing its
  job.

## Consequences

- One file carries everything needed to play. Opening a bundle needs no
  network access and no account.
- Re-baking voxels changes no splat bytes, and changing splats forces a
  re-bake.
- A dense bitset is fine for rooms up to roughly 6×6×3 m at 2 cm (1.7 MB
  uncompressed). Multi-room scenes (post-MVP) will need a sparse layout and
  a container version bump.
- SH bands above degree 0 are kept but not rotated when the gravity frame
  is applied. See GAPS.md.
