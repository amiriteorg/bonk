# Benchmarks

Numbers or it didn't happen. Every row below can be reproduced with the
command shown. Rows marked **CI gate** fail the build if they regress.

## Machine

- **Native and browser runs:** Apple M5 Pro (18 cores), macOS 27.2.
  - Native: Rust 1.99.1, release profile.
  - Browser: Chrome for Testing 148 with WebGPU on Metal, canvas
    1280×800 at DPR 1.
- **Not yet measured:**
  - **The brief's "mid-range desktop GPU".** The browser figures below
    come from a high-end laptop SoC. Re-run `?bench=500` on a GTX 1660 or
    RX 6600-class machine before calling the Phase 1 performance gate
    closed (see GAPS.md).
  - **GitHub CI runners** only run the native gates, with looser limits.

## Scene: synthetic desk fixture

`fixtures/desk.spz`:
- 77,005 splats, SPZ v4 from splat-transform 3.13.1;
- a 2.6 × 1.9 × 1.5 m desk corner;
- 2 cm voxels: 31,990 solid voxels, packed into 159 collider boxes.

## Physics (native)

### Rigid bodies on the desk

`bonk bench physics --bodies N --seconds 10`. Bodies are half balls, half
boxes, rained onto the desk and floor; ms per 60 Hz frame (two 120 Hz steps).

| bodies | mean | p50 | p95 | max | gate |
|---|---|---|---|---|---|
| 500 | 1.57 ms | 1.26 ms | 2.75 ms | 3.53 ms | **CI gate: p95 < 12 ms** |
| 1000 | 3.72 ms | 3.05 ms | 8.17 ms | 10.78 ms | — |

### Physics against textbook answers

`bonk lab verify`; also `cargo test -p bonk-lab`. How far off each check is:

| check | at 120 steps/s | at 480 steps/s | limit | |
|---|---|---|---|---|
| Falling for 0.9 s | 0.0092 | 0.0023 | 0.02 | m |
| Range of a throw | 0.0000 | 0.0000 | 0.02 | m |
| Bounce, restitution 0.3 | 0.0004 | 0.0002 | 0.003 | m |
| Bounce, restitution 0.6 | 0.0013 | 0.0001 | 0.003 | m |
| Bounce, restitution 0.9 | 0.0051 | 0.0007 | 0.006 | m |
| Sinks in, landing at 4.4 m/s | 0.0007 | 0.0033 | 0.005 | m |
| Lost to a skid while bouncing | 0.0163 | 0.0041 | 0.02 | m/s |
| Sliding to a stop, friction 0.2 | 0.0021 | 0.0005 | 0.01 | m |
| Sliding to a stop, friction 0.5 | 0.0021 | 0.0005 | 0.01 | m |
| Sliding turns into rolling | 0.0140 | 0.0109 | 0.02 | m/s |
| Rolling without slipping | 0.0081 | 0.0005 | 0.01 | m/s |
| Momentum in a collision | 0.0000 | 0.0000 | 0.001 | kg m/s |
| The struck ball's speed | 0.0000 | 0.0000 | 0.01 | m/s |
| Pushed with 0.9 of its grip | 0.0010 | 0.0002 | 0.01 | m/s² |
| Pushed with 1.5 of its grip | 0.0000 | 0.0000 | 0.01 | m/s² |
| Ten stacked blocks after 5 s | 0.0027 | 0.0027 | 0.004 | m |
| A pile-up of 40 balls, run twice | 0.0000 | 0.0000 | 0 | m |

The pile-up compares two runs bit by bit.

### Physics against real throws

`scripts/check-real.py <tosses_processed> --bonk target/release/bonk` (2 min on
12 cores), run 2026-12-22. The data is DAIR Lab's
[contact-nets](https://github.com/DAIRLab/contact-nets) (BSD-3-Clause, not in
this repository). Friction, bounce and the other simulators' errors are from
[Acosta, Yang and Posa](https://arxiv.org/abs/2110.00541), tables I and V.
456 throws are judged; 114 others were for fitting.

| one run a throw | position, % of the cube | rotation | right face up | rests off by (median) |
|---|---|---|---|---|
| Drake, fitted (published) | 13.5 | 16.5° | | |
| MuJoCo, fitted (published) | 25.1 | 21.7° | | |
| Bullet, fitted (published) | 14.9 | 16.5° | | |
| Bonk, friction 0.18 and bounce 0.125 as published, nothing fitted | 13.8 ± 9.0 | 20.8 ± 20.7° | 80 % | 22 mm |
| Bonk, fitted: 0.20 and 0.375 | 18.5 ± 10.2 | 20.2 ± 19.6° | 80 % | 34 mm |

The others were fitted to and judged by the same 550 throws. Bonk's own fit
does worse than the measured numbers: it goes by position and rotation
together, and a few throws that end on the wrong face outweigh the rest. The
rule was set beforehand, so it stays. The others were given the cube's measured
inertia; the Lab takes it as solid, which cost about 1° before the repair
below. Why the rest of the rotation is worse is not known. (Also tried before
the repair, without a difference clear of the ± 2° noise: Coulomb friction per
contact point, four times the solver iterations, stiffer or softer contacts,
corners rounded by 3 or 8 mm.)

| 100 trials a throw | told "plastic on wood" | having learned |
|---|---|---|
| Real throws in the nine-in-ten range, along the throw | 20 % (107 mm wide) | 100 % (278 mm) |
| The same, across it | 52 % (87 mm) | 69 % (32 mm) |
| Face up, when 95–100 % sure | right 64 % of 152 | right 95 % of 258 |
| when 80–95 % sure | 45 % of 109 | 79 % of 105 |
| when 50–80 % sure | 43 % of 149 | 56 % of 82 |

Learned one throw at a time with `seen`, from the 83 of 114 throws that at
least ten trials fit: friction 0.200 ± 0.058 (a tilt test said 0.18), bounce
0.23 ± 0.13.

**What the throws found.** A finer time step used to make the match worse.
Rapier gives the push of a bounce no friction, and the finer the step, the more
of a landing is left to that push. The Lab now does that push itself, with
friction (`crates/bonk-physics/src/bounce.rs`); the game does not. Position
error on the 114 throws to learn from, in % of the cube, friction 0.2:

| steps a second | bounce 0.175 before | after | bounce 0.25 before | after |
|---|---|---|---|---|
| 240 | 14.7 | 18.6 | 14.7 | 18.2 |
| 480 (the Lab's) | 14.2 | 18.2 | 15.0 | 17.7 |
| 960 | 16.3 | 18.1 | 17.1 | 17.2 |
| 1920 | 18.2 | 18.0 | 19.9 | 17.2 |

At this friction the missing part had made up for a number that is too high.
With bounce 0.125 the measured 0.18 is now the best of three, at 480, 960 and
1920 steps alike: 13.2–13.4 %, against 17.3 % for 0.16 and 18.5–18.7 % for 0.20.
Half the step now moves a resting place by 0.1 mm on average; it was 13 mm.

### Tunnelling at 30 m/s

| test | command | result |
|---|---|---|
| Swept sphere (r 5–50 mm) through a **one-voxel** (2 cm) slab, 0.5 m per frame | `bonk bench tunnel --passes 50000` | **0 / 50,000** tunnelled, 7.5 µs per sweep — **CI gate** |
| Rigid balls and 4 mm-thick dominoes thrown down at the desk | `bonk bench tunnel-rigid --bodies 2000` | 0 / 2,010 without the swept guard, 0 / 2,010 with it |
| The same, as a unit test | `cargo test -p bonk-physics no_tunnelling` | 30 isolated bodies, 0 through |

What these numbers do not show:
- Rapier's CCD alone handles *isolated* throws.
- When 300 balls at 30 m/s land in a 12 cm strip, the pile-up pushes some
  of them through over several steps. We measured 33–42 of 300 before the
  swept guard, which only catches single-step jumps.
- Recorded in GAPS.md.

## Physics (browser, WASM)

`http://127.0.0.1:8787/?bench=N` rains N bodies, then measures 10 s.
`window.__bench` and the console carry the JSON.

| bodies | fps (mean) | frame p95 | physics mean | physics p95 |
|---|---|---|---|---|
| 500 | **60.0** (vsync) | 16.8 ms | 3.55 ms | 6.3 ms |
| 1000 | 60.0 (vsync) | 16.7 ms | 9.31 ms | 14.0 ms |

The same page on https://bonk.science, with its production CSP and 550 bodies:
60.0 fps, 3.8 ms physics mean, 7.3 ms p95.

Phase 1's performance gate is "500 active rigid bodies at 60 fps on a
mid-range desktop". It **passes on the M5 Pro, with about 10 ms of
headroom**. It is unverified on a mid-range discrete GPU.

## Scene pipeline

| step | command | result |
|---|---|---|
| Voxel bake, 77k splats | `bonk bench voxelize` | 2 cm: 31,437 voxels, 159 boxes, **17 ms** · 3 cm: 14,199 / 46 / 9.5 ms · 5 cm: 5,020 / 21 / 7.9 ms |
| Bundle load in the browser (parse + verify + registration + physics world) | preview harness | 147 ms |
| Registration of the upstream SPZ against upstream PlayCanvas voxels | `cargo test --test interop` | 100% within one voxel; a 2–3 voxel shift on any axis is detected |
| Same scene baked from our encoder vs upstream SPZ | interop test | within 1.7% (was 29% before grid phase alignment, see PHASE-1.md) |
| Domino resting height vs true keyboard top | `fifty_dominoes_fall_across_the_keyboard` | within 1.2 cm (bound: 1 voxel) |

## Scan → twin → robots (native)

`bonk bench pipeline` uses a synthetic 48-frame LiDAR walk-around of the messy room: 256×192 depth with realistic range noise (σ ≈ 4 mm + 0.4 % of range), 512×384 colour, iPhone-like intrinsics:

| stage | result |
|---|---|
| RGB-D fusion (6 / 12 / 24 mm surfels by range, one bilinear depth sample per colour pixel, drift alignment) | 1.5 s total, **32 ms per frame** (≈12 ms fusing, ≈20 ms aligning) → 185k surfels |
| Voxel bake (2 cm) | 504 ms (includes SPZ quantisation of the surfels) |
| Segmentation + materials | 82 ms → 8 objects (2 cloth socks, ball, shoe, keyboard, books, mug, monitor) |
| Physics world (static field minus objects, hulls, cloth) | 5 ms |
| 10 s with rover (lidar wander) + arm + drone (setpoint), 8 objects, 2 cloths | 2.39 s wall time → **4.2× real time**; reading all 3 robots' sensors costs 1.83 ms |

Browser (Chrome 148, M5 Pro): the messy room with rover, arm and a user-coded drone ran at 60 fps with 6 ms of physics per frame.

Fusion got ~4× slower than the earlier noise-free, 1×-colour, 1 cm version (2.6 ms/frame) because it now takes 4× the samples. That density is what averages LiDAR noise out of thin surfaces: sampling once per depth pixel instead (`FuseParams { stride: 0 }`) is no faster in practice and leaves the floor ~7 mm thick, which breaks segmentation. Bonk Scan sends ≤ 5 frames/s, so the budget per frame is 200 ms.

Drone flight (tests `drone_*`): a 0.3 m square at 0.6 m altitude is tracked within **5 cm** by:
- the 120 Hz autopilot;
- raw-thrust control at 60 Hz with a frame of latency;
- setpoints from 60 Hz code.

## Mass vs ground truth — synthetic only

`bonk bench mass`. The fixture's "true" masses are values we chose, not
measurements.

| object | estimate | ±1σ | truth | error | within 2σ |
|---|---|---|---|---|---|
| mug | 0.364 kg | 0.073 | 0.350 | +4% | yes |
| keyboard | 0.759 kg | 0.228 | 0.620 | +22% | yes |
| books | 1.300 kg | 0.389 | 1.100 | +18% | yes |

The brief's benchmark is real measured masses of five household objects.
It needs real scans and a kitchen scale, so it remains open in GAPS.md.
Today, category priors dominate these estimates.
