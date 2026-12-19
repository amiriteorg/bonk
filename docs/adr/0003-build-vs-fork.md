# ADR-0003: Build vs fork, per upstream part

- Status: accepted
- Date: 2026-12-19
- Facts checked against upstream repos and READMEs on 2026-12-19.

Principle 8 says to reuse before inventing. Each decision below gives a
reason, and anything we reimplement says why.

## Afterfield — capture (Phase 2)

<https://github.com/Sixxxb/Afterfield>. MIT. Swift and Metal, iOS 17+, and
needs a LiDAR iPhone or iPad Pro.

- **What it does:** live 3DGS SLAM using ARKit poses, map refinement and
  LiDAR ICP loop closure. It exports a 3DGS `.ply`.
- **Maturity:** very young. The repo was created 2026-12-08 and has 13
  commits and no releases.
- **Known limits:** it degrades beyond ~2 m and past ~70 keyframes, and on
  glossy or black surfaces. It has only been benchmarked on an iPhone 17
  Pro. Its settings UI is in Chinese.

**Decision: fork it** into `amiriteorg/bonk-capture` in Phase 2, with
attribution. We add:
- the guided capture UI;
- IMU gravity written into the export (it already has ARKit gravity — we
  write it into `GravityFrame { source: imu }`);
- `.bonk` export with voxels baked on the device;
- the "open playground" handoff.

Until then, any Afterfield, Scaniverse or Scantic export loads through
`.ply` or `.spz`, with the user stating gravity.

## PlayCanvas splat-transform / SuperSplat — formats and voxels

<https://github.com/playcanvas/splat-transform> (v3.13.1, 2026-12-02),
SuperSplat v3.10.2 and supersplat-viewer v1.44.0. All are MIT and written
in TypeScript.

**Decision: interoperate, don't vendor.**
- We read its SPZ v4 and its `.voxel.json` octree natively in Rust
  (`spz.rs`, `voxel::read_playcanvas`).
- Our committed fixtures *are* its output, and the interop tests pin that
  behaviour.
- We don't run it at runtime. It is TS with GPU voxelization through Dawn,
  and our core is Rust/WASM.
- We kept our own voxelizer (`voxel::voxelize`) because the bundle needs a
  bake that is deterministic, CPU-only and reproducible from recorded
  `params`. Its field is ~70% larger and dilated; ours is a 1-voxel shell
  aligned to horizontal surfaces (see BENCH.md).
- Its documented engine-frame flip (x and y negated) is handled explicitly.

## ShramkoGSFPV — swept collision and drone (Phases 1 and 4)

<https://github.com/AndriiShramko/ShramkoGSFPV>. MIT, and the author asks
for credit. TypeScript on PlayCanvas.

- Its swept test against the voxel octree uses 1 ms sub-steps. That code is
  copied unmodified from supersplat-viewer v1.35.0.
- It uses Rapier for crash debris.

**Decision for Phase 1: reimplement the idea in Rust, don't port the TS.**
- `bonk-physics::sweep::sweep_sphere` advances conservatively by ≤ r/2 or
  ≤ half a voxel and bisects the contact. That is the same "never move
  without asking the voxels" guarantee, and it needs no fixed 1 ms clock.
- The brief's "50k-pass test" is ported as `bonk bench tunnel`, which is a
  CI gate.
- After every Rapier step, a swept guard (`PhysicsScene::guard_tunnelling`)
  replays the same test for fast rigid bodies.

**Phase 4 (FPV drone):** port the quadcopter model and Betaflight rates
with attribution in the file headers. That code is genuinely theirs; the
voxel test is not.

## Rapier — rigid bodies

Rapier 0.36.1 (Apache-2.0).

**Decision: depend on it**, via `PhysicsWorld`. It has CCD and builds
to WASM.
- We do **not** use its native `Voxels` shape. On both 0.35.3 and 0.36.1 it
  panics ("stale ContactRef manifold ordinal") as soon as two balls touch a
  `Voxels` collider; cuboids are unaffected. The 30-line repro is
  `docs/repro/rapier-voxels-ball-panic.rs`.
- The scene collider is instead one static compound of greedy-merged boxes
  (`VoxelGrid::greedy_boxes`, exact cover). The desk fixture becomes
  175 boxes.
- **Revisit** when upstream fixes the panic. Native voxels treat internal
  edges better than a box compound.

## VoMP — learned materials (Phase 3)

<https://github.com/nv-tlabs/VoMP>. Code is Apache-2.0. Weights are under
the NVIDIA Open Model License (commercial use allowed) and are 3.4 GB.

- It needs PyTorch and CUDA, was tested on A100 and RTX A6000, and installs
  only on Linux.

**Decision: an optional offline step on the user's own GPU** (the LAN
refinement path). It never runs in the browser or on the phone. Its output
lands in the bundle as `MaterialSource::Model { model: "vomp-1.1" }`,
alongside priors and user overrides.

Today `bonk-material` ships the prior table and volume→mass estimation with
uncertainty.

## PhysMap — not used

<https://github.com/Lab-of-AI-and-Robotics/PhysMap>. The repo is labelled
MIT, but:
- it bundles the Inria Gaussian-Splatting rasterizer, which is
  non-commercial;
- it requires gated DINOv3 weights;
- it is CUDA-only.

**Decision: read the paper, copy no code.**

## Fracture-GS — Phase 3/4, reimplement

ICLR 2026. No public code found (checked 2026-12-19). The nearest code,
GaussianFluent, has no license, so treat it as all rights reserved.

**Decision: implement MPM fracture from the paper** in `bonk-physics`
(WGSL compute) when we get there.

## Niantic spz — format

<https://github.com/nianticlabs/spz>. MIT, C++. Library v3.0.0. Format v4
(zstd) is the default.

**Decision: a native Rust reader and writer** (`bonk-scene::spz`). We read
v2, v3 and v4, and write v3 and v4. We use pure-Rust `ruzstd`, so there is
no C toolchain in the WASM build.

Interop is pinned by `tests/interop.rs` against an upstream-encoded v4 file.
v4 extension records (TLV) are skipped, not interpreted. See GAPS.md.
