<img src="assets/icon.svg" width="64" height="64" alt="">

# Bonk

**Your room, mirrored — then bonked.** Film a desk, a kitchen or a street
with your phone. Seconds later the same place is a physics playground in
your browser: drop balls on your real desk, run dominoes across your real
keyboard, throw things off your real table.

Everything runs locally. There's no cloud, no account and no upload.

**Try it: [bonk.science](https://bonk.science)** (Chrome or Edge with WebGPU).
It is a static page. Its Content-Security-Policy only allows connections
back to its own origin, so a scan you drop on it cannot be sent anywhere.

![Bonk playground: 150 bodies rained onto the synthetic desk fixture](docs/playground.jpg)

> The images here use the repo's **synthetic** desk fixture, not a real
> scan. A GIF of the demo on a real desk scan is still open, see
> [GAPS](docs/GAPS.md).

<img src="docs/dominoes-fixture.gif" width="640" alt="50 dominoes cascading across the keyboard of the synthetic desk (4× slow motion)">

## What works today

Each line below is backed by the test or benchmark named. Anything else is
in [docs/GAPS.md](docs/GAPS.md).

- **Formats.**
  - SPZ v2, v3 and v4 (zstd) in; v3 and v4 out.
  - 3DGS `.ply` in and out.
  - PlayCanvas `.voxel.json` collision octrees in.
  - Tests: `bonk-scene` unit tests and `tests/interop.rs`. The interop test
    uses real splat-transform 3.13.1 output.
- **One source of truth.**
  - The `.bonk` bundle stores splats, a voxel field derived from them, the
    gravity frame, objects and materials.
  - Readers and writers refuse stale or drifted voxels. The drift check
    looks for any 2–3 voxel shift on any axis, and our own bakes are held
    to a 1-voxel bar.
  - Tests: `bundle::tests`, `tests/interop.rs`.
- **Gravity is never guessed.**
  - The world frame comes from the capture's gravity vector, or from the
    user naming the up axis or tapping three floor points.
  - Physics stays off until one of these happens.
  - Tests: `gravity::tests`, `fixture::tests`.
- **Rigid bodies against the real scene.**
  - Balls land on the desk and roll off onto the floor.
  - 50 dominoes stand on the keyboard (within 1.2 cm of the true key-top
    height) and all fall.
  - Tests: the `bonk-physics` tests.
- **No tunnelling at 30 m/s.**
  - 0 of 50,000 swept passes through a one-voxel slab (CI gate).
  - 0 of 2,010 rigid throws.
  - Source: [BENCH](docs/BENCH.md).
- **500 rigid bodies at 60 fps** in Chrome WebGPU, with 3.5 ms of physics
  per frame.
  - Measured on an Apple M5 Pro. A mid-range desktop GPU hasn't been
    measured yet.
  - Natively, the p95 frame is 2.8 ms (CI gate: < 12 ms).
  - Source: [BENCH](docs/BENCH.md).
- **Masses come with uncertainty, and you can override them.**
  - Mass comes from envelope volume × density × solidity, fused with
    category priors.
  - `bonk override --object mug --mass-kg 0.35` wins over any estimate.
  - Tests: `bench mass`, `bonk-material` tests.
- **Depth-correct occlusion.** A ball behind the real mug is hidden by the
  mug ([ADR-0004](docs/adr/0004-web-runtime.md)).

## Quick start

You need Rust ≥ 1.99, `wasm-bindgen-cli` 0.2.130 and a WebGPU browser
(Chrome or Edge 113+).

```sh
cargo install wasm-bindgen-cli --version 0.2.130 --locked
./scripts/build-web.sh                 # WASM + web/scenes/desk.bonk from fixtures/
./target/release/bonk serve web        # http://127.0.0.1:8787 — bound to localhost only
```

In the playground:

| Input | Action |
|---|---|
| Click | Drop a ball |
| Drag | Throw |
| Right-drag | Orbit |
| Wheel | Zoom |
| Shift-drag | Pan |
| 1 / 2 / 3 / 4 | Ball / crate / dominoes / look |
| V | Show the collision voxels |
| R | Rain 100 bodies |
| C | Clear |
| Space | Pause |

**Keyboard dominoes** runs the Phase 1 demo. Drop your own `.spz`, `.ply`
or `.bonk` file onto the page: it is processed in the tab and never leaves
the machine. Add `?bench=500` to the URL to reproduce the performance
numbers.

Headless use:

```sh
bonk inspect scan.spz
bonk import scan.spz --up +y -o scan.bonk                      # or --gravity capture.json
bonk import scan.ply --up +y --pc-voxels scan.voxel.json -o scan.bonk   # use SuperSplat voxels
bonk check scan.bonk                                           # registration report, exit 1 on drift
bonk override scan.bonk --object mug --material ceramic --mass-kg 0.35 -o scan.bonk
bonk bench physics --bodies 500 | bench tunnel | bench mass | bench voxelize
```

## Deploy

`bonk.science` is an assets-only Cloudflare Worker ([wrangler.jsonc](wrangler.jsonc)),
with headers in [web/_headers](web/_headers).

```sh
./scripts/build-web.sh && npx wrangler@4 deploy
```

CI redeploys on every push to `main` once the repo secret
`CLOUDFLARE_API_TOKEN` is set.

## Layout

| Path | What |
|---|---|
| `crates/bonk-scene` | splats, SPZ/PLY/PlayCanvas I/O, voxel bake, gravity frame, `.bonk` bundle, registration, fixtures |
| `crates/bonk-material` | material priors, volume → mass with σ, user overrides |
| `crates/bonk-physics` | Rapier world against the voxel field, swept-sphere guard, domino spawner |
| `crates/bonk-web` | the wasm-bindgen API the browser calls |
| `crates/bonk-cli` | the `bonk` tool |
| `web/` | WebGPU splat + mesh renderer (WGSL), input, depth-sort worker |
| `docs/` | [ADRs](docs/adr), [BENCH](docs/BENCH.md), [GAPS](docs/GAPS.md), [Phase 0](docs/PHASE-0.md) and [Phase 1](docs/PHASE-1.md) retros |

## Roadmap

1. ~~Formats~~
2. ~~Drop a ball on your desk~~
3. Phone capture in under 60 s (fork of Afterfield)
4. Segmentation and learned materials (VoMP offline), plus the mug-shatter
   demo
5. Water, sand and an FPV drone (ShramkoGSFPV flight model)

See [ADR-0003](docs/adr/0003-build-vs-fork.md) for what we reuse and why.

## Principles

- Local-first.
- Physics honesty over visual honesty.
- One source of truth, derived twice.
- Gravity is sacred.
- Rust core with no `unsafe`.
- Every claim backed by a test, or listed as a gap.

## License

MIT. Upstream credits: PlayCanvas splat-transform and SuperSplat (MIT),
Niantic spz (MIT), Rapier (Apache-2.0), ShramkoGSFPV by Andrii Shramko (MIT;
the approach behind our swept collision) and Afterfield (MIT; planned
capture base).
