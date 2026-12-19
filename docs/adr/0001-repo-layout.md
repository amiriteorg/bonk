# ADR-0001: Repository layout and name

- Status: accepted
- Date: 2026-12-19

## Context

The build brief ("MIRRORVERSE") proposes:
- the repo `amiriteorg/mirrorverse`;
- crates `mv-scene`, `mv-physics`, `mv-material`, `mv-web`, `mv-lan` and `mv-cli`;
- a separate Swift repo for iOS capture.

The owner asked for a shorter, more distinctive name. They first considered
"Knockabout", then chose **Bonk**.

## Decision

**Name: Bonk.** You film your room, then bonk things around in it. The
codename "Mirrorverse" survives only in the brief and the history.

| Brief | Bonk |
|---|---|
| `amiriteorg/mirrorverse` | `amiriteorg/bonk` |
| `mv-scene` | `bonk-scene` |
| `mv-physics` | `bonk-physics` |
| `mv-material` | `bonk-material` |
| `mv-web` | `bonk-web` (Rust/WASM host) + `web/` (WebGPU renderer, JS) |
| `mv-cli` | `bonk-cli` (binary `bonk`) |
| `mv-lan` | not created yet (Phase 2) |
| `.mirrorverse` bundle | `.bonk` bundle (ADR-0002) |
| `amiriteorg/mirrorverse-capture` | `amiriteorg/bonk-capture` (Phase 2) |

```
crates/bonk-scene     splats, voxels, gravity frame, objects, .bonk bundle, registration, fixtures
crates/bonk-material  material priors, volume→mass with uncertainty, user overrides
crates/bonk-physics   Rapier world against the voxel field, swept-sphere guard, spawners
crates/bonk-web       wasm-bindgen API the browser calls (no rendering)
crates/bonk-cli       `bonk`: inspect / import / export / check / override / fixture / bench / serve
web/                  index.html, app.js, renderer.js (WGSL), camera.js, sort-worker.js
fixtures/             small synthetic scenes + upstream-tool outputs (no real scans, ever)
docs/                 ADRs, GAPS, BENCH, phase retros
```

Rules:
- The workspace sets `unsafe_code = "forbid"` and `clippy -D warnings`
  everywhere. The only `unsafe` in the build is code that `wasm-bindgen`
  generates inside a dependency.
- A crate is created only once it has real code. `mv-lan` and the capture
  repo are deferred to Phase 2 and listed in `docs/GAPS.md`.
- There is no bundler and no TypeScript toolchain. `web/` is plain ES
  modules served as-is, and JS is used only where the browser requires it
  (WebGPU, input, workers), per principle 6.

## Consequences

- Wherever the brief says `mv-*`, read it as `bonk-*` using the table above.
- One repo holds everything except the iOS app, which has its own Xcode
  toolchain and release cadence.
