# ADR-0004: Web runtime — Rust/WASM core, hand-written WebGPU renderer

- Status: accepted
- Date: 2026-12-19

## Context

The brief allows either "Rust→WASM wgpu, or a PlayCanvas fork". We need:
- 60 fps splats;
- virtual objects that are depth-correctly occluded by real surfaces;
- physics in the same gravity frame as the scene, with one source of truth
  for scene logic.

## Decision

- **Everything with physical meaning is Rust**, compiled to WASM
  (`bonk-web`): parsing, the gravity frame, voxel baking, registration,
  Rapier and the swept guard. The browser and the CLI run the same code.
- **Rendering is ~600 lines of plain JS + WGSL** (`web/renderer.js`), not
  wgpu and not a PlayCanvas fork.
  - The renderer is small and owned by us. It has no engine to fight over
    depth ordering.
  - wgpu-on-WASM would add a large binary and a second abstraction over the
    same WebGPU calls.
  - The JS is limited to GPU, input and worker code (principle 6).
- **Splats:** EWA projection in the vertex shader, ±3σ quads, premultiplied
  alpha, back-to-front order from a worker that runs a 16-bit counting sort
  (O(n)).
- **Depth-correct occlusion with three passes and two depth buffers:**
  - **A.** The collision proxy (greedy boxes) is drawn depth-only and
    pushed 1.5 voxels away from the camera. Lit meshes are then drawn
    against it, so a ball behind the real desk is hidden even though splats
    write no depth.
  - **B.** Splats are tested only against mesh depth. We first tested them
    against the proxy too, which punched dark halos behind objects at
    grazing angles (caught in screenshot review).
  - **C.** Contact shadows and the debug voxel overlay are tested against
    the full scene depth.
- **Local only:**
  - `bonk serve` binds 127.0.0.1.
  - Files arrive through a file picker or drag-and-drop.
  - "Save .bonk" produces a local blob download.
  - Nothing is fetched from any other origin.

## Consequences

- No GPU radix sort yet. Worker sorting lags the camera by a frame on fast
  orbits, which is fine for scenes up to ~2M splats. See GAPS.md.
- WebXR and the standalone-HTML export (Phase 4) build on this renderer, not
  on an engine.
