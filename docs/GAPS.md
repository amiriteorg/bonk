# Gaps

Every claim in the README is backed by a test or a benchmark. Everything
that isn't backed yet is listed here. Be specific; delete an item only when
CI or a recording proves it.

## Phase 0: Skeleton + formats

| item | status |
|---|---|
| A **real Scaniverse export** renders in Chrome from a clean checkout | **Open.** CI and the local checks use the synthetic fixture, which is an SPZ produced by the SuperSplat toolchain. Loading a real Scaniverse `.spz`/`.ply` (drag and drop, pick gravity) is wired up but hasn't been run here. Real scans must not be committed, so this check is manual. |
| 60 fps on a **mid-range** desktop GPU | **Open.** Measured only on an Apple M5 Pro (BENCH.md). |
| Browser test in CI | **Open.** CI builds the WASM, syntax-checks the JS and uploads the playground as an artifact, but doesn't render it. GitHub runners have no WebGPU. A self-hosted GPU runner, or SwiftShader WebGPU, would close this. |
| SPZ v4 extensions (TLV records, skippable frames) | Skipped on read, never written. |
| Higher SH bands under the gravity rotation | SH degree 1–3 is preserved but **not rotated** when a scene is aligned to gravity, so view-dependent colour is slightly off for tilted captures. The renderer uses only DC colour today. |
| Multi-LOD splat streaming | Not started. One LOD, fully resident. Fine up to about 2M splats. |
| GPU sort | The sort runs in a worker (16-bit counting sort). It lags fast orbits by a frame. |

## Phase 1: The magic moment

| item | status |
|---|---|
| Dominoes demo on a scan of **the developer's own desk**, as a README GIF | **Open.** The README GIF uses the synthetic desk fixture and says so. Needs a real scan by a human. |
| Rapier native `Voxels` collider | **Blocked upstream.** It panics with two balls (repro in `docs/repro/`). We use a compound of greedy boxes instead (ADR-0003). Box seams can cause small "ghost" bumps for rolling bodies; none were measured on the fixture. |
| Tunnelling in **pile-ups** | Rapier CCD and the swept guard stop single-step tunnelling (0/50,000 and 0/2,010). A dense pile at 30 m/s can still push bodies through a thin surface over several steps (33–42 of 300 in our first stress test). Needs depenetration against the voxel SDF. |
| Collision surface accuracy | Grid phase alignment puts horizontal tops within about 4 mm of the true surface and vertical walls mid-voxel. Other surfaces are off by up to 1 voxel (2 cm), and slanted surfaces are staircased. A sub-voxel SDF would fix this. |
| Per-surface friction | The whole static scene uses one material (wood prior). The object table has materials, but contacts with the static scene don't use them yet. That needs Rapier contact-modification hooks keyed by voxel → object id. |
| Throw on touch devices | Pointer events work, but it hasn't been tested on a phone. Two-finger orbit and pinch aren't implemented; right-drag orbit is mouse-only. |
| Floaters in real scans | The voxelizer keeps any opaque splat cluster, so floaters become invisible obstacles. Needs a connected-component or floater filter. splat-transform's `--filter-floaters` is an option at import time. |

## Phase 2: Capture (not started)

- `bonk-capture` (fork of Afterfield): guided capture, IMU gravity, on-device bake, `.bonk` export, "open playground" handoff.
- Thermal and latency matrix for the full capture → train → export → play loop on LiDAR iPhones.
- `bonk-lan`: mDNS discovery and chunked transfer to the user's own GPU, storing nothing. The crate isn't created yet (ADR-0001).

## Phase 3: Understanding (partially started)

- Started: `bonk-material` has a material prior table, envelope-volume Monte Carlo → mass with σ, inverse-variance fusion with category priors, and user overrides (`bonk override`). These are stored in the bundle.
- Missing:
  - open-vocabulary segmentation;
  - VoMP inference (offline, CUDA; ADR-0003);
  - the knock-the-mug demo with fracture;
  - the RC car;
  - an in-playground override UI (today it's CLI only);
  - the 5-person blind test;
  - measured masses of five real objects.
- Object segmentation today comes from bounding boxes in `objects.json`. Fixture objects are static scenery: they can't yet be "freed" into rigid bodies.

## Phase 4 (not started)

GPU MPM particles (flood, sand, fire), FPV drone (port ShramkoGSFPV's flight model, credited), WebHID radio, WebXR hands, standalone-HTML export and PWA, the launch video.

## Brief inputs we didn't have

- `/opt/data/live-digital-twin-brief.md` (the companion research doc) was not on the build machine. Upstream facts in ADR-0003 were re-verified from the projects' own repos on 2026-12-19.
