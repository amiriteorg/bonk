# Phase 0 retro: skeleton + formats

## Done-when, checked

| Criterion | Result |
|---|---|
| ADR-0001 repo layout | Done ([ADR-0001](adr/0001-repo-layout.md)), with the rename Mirrorverse → Bonk |
| ADR-0002 scene format | Done ([ADR-0002](adr/0002-scene-format.md)) |
| ADR-0003 build vs fork | Done ([ADR-0003](adr/0003-build-vs-fork.md)) |
| `bonk-scene` round-trips a SuperSplat SPZ + voxel export | Yes. `tests/interop.rs` reads splat-transform's SPZ v4 and `.voxel.json`, matches them to our generator and re-encodes as v3/v4 |
| A headless test registers splat↔voxel fields and fails on drift | Yes. `drift_between_fields_is_detected` (2–3 voxel shifts, wrong frame) and `baked_field_detects_one_voxel_drift_strictly` |
| `bonk-web` renders a scene in WebGPU at 60 fps, orbit camera, gravity shown | Yes, at 60 fps on an M5 Pro in Chrome 148. A mid-range GPU is still open (GAPS) |
| `bonk-cli inspect` prints splat count, voxel resolution, objects and materials | Yes, for `.bonk`, `.spz`, `.ply` and `.voxel.json` |
| CI: fmt, `clippy -D warnings`, test | `.github/workflows/ci.yml` (native and wasm32 clippy) |
| A reference **Scaniverse** scene renders in Chrome from a clean checkout | **Open**: synthetic SuperSplat-toolchain fixture only (GAPS) |

## What surprised us

1. **SPZ moved to v4 (zstd) while we weren't looking.** splat-transform
   writes v4 by default. We decode it with pure-Rust `ruzstd`, so the WASM
   build has no C toolchain.
2. **SPZ's smallest-three rotation packing isn't idempotent.** On a
   near-tie, re-encoding a decoded quaternion can pick a different "largest"
   component, so encode→decode→encode drifts. Since our bundle hashes splat
   bytes, that broke digest stability. The fix is in the decoder: keep the
   largest component strictly largest. `spz::quantize` then reaches a fixed
   point.
3. **PlayCanvas voxels live in its engine frame**, which is 180° about Z
   from the data. Our own registration check refused the first import with
   1.8% coverage. That was the best kind of failure: the guard did its job
   before we knew the convention.
4. **Coverage alone can't see drift in dilated fields.** PlayCanvas pads its
   voxels, so a 2-voxel shift still had 99.5% near-coverage. Searching
   ±3 voxels per axis for a better alignment catches it no matter how thick
   the field is.
5. **Splat-sampled voxels need to respect thinness.** Summing Gaussian
   densities evaluated at voxel centres thickened a dense desk top by
   1–2 voxels, putting it 3 cm too high. Depositing each splat's opacity
   along its own footprint gives a one-voxel shell.
6. **There is no WebGPU in the agent's preview browser.** Rendering was
   verified with Chrome for Testing driven by Puppeteer. The WASM physics
   was also checked in the preview browser, which has no GPU.
