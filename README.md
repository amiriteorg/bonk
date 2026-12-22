<img src="assets/brand/bonk-3d.png" width="120" alt="Bonk: a shiba getting bonked by a mallet">

# Bonk

**Scan your room with your phone. Get a physics-true digital twin where your
robots and experiments run.** Bonk turns a LiDAR walk-around into a metric,
gravity-aligned twin:
- the socks on the floor become separate objects, simulated as cloth;
- the mug becomes a ceramic rigid body.

Then drop in a rover, an arm or a drone, or your own URDF robot, and drive
it from JavaScript in the browser or Python on your machine. Everything
runs locally. There is no cloud, no account and no upload.

**Try it: [bonk.science](https://bonk.science)** (Chrome or Edge with
WebGPU). The page's Content-Security-Policy only allows connections back to
its own origin, so a scan you open there can't be sent anywhere.

![Bonk playground: 150 bodies rained onto the synthetic desk fixture](docs/playground.jpg)

> The images are of the repo's **synthetic** scenes, not a real scan. The
> first real-phone scan is the top open item in [GAPS](docs/GAPS.md).

## The loop

1. **Scan.** Bonk Scan for iPhone/iPad (`apps/ios`) records ARKit LiDAR
   depth, colour and pose. The phone fuses it into a twin in seconds, with
   gravity from the IMU.
   - While you scan you see what you have: quality tiles (red → amber →
     green) painted onto the room in the camera view, a live 3D
     picture-in-picture that follows the phone, a % good / detail (mm) / area
     readout and a hint ("Move closer for more detail").
   - On the web, **Replay phone scan** streams a recorded capture through
     the exact same fusion path, with the same quality readout.
2. **Understand.**
   - Support planes (floor, desk) are found.
   - Everything resting on them becomes an object, with a convex hull for
     rigid things and a particle-spring cloth for fabric.
   - Apple Vision on the phone names each object, and you can relabel
     anything. The physics follows the label.
3. **Play and experiment.**
   - Throw things.
   - Run 50 dominoes across your keyboard.
   - Add robots: their lidar and cameras see the scanned room and its
     loose objects.
   - Write controllers in the browser, or run headless experiments from
     Python.
   - On the phone, switch to **AR**: the simulation is drawn over the
     camera, registered to the real room.
4. **Drive.** [Bonk Teleop](docs/TELEOP.md) turns your phone into the
   controller for a simulated robot arm, and saves what you do as a LeRobot
   training dataset.
   - [Bonk Lab](docs/LAB.md) has 17 robots, 8 tasks and 6 ways to drive, with a
     phone, keyboard or gamepad, on a bare table or in your own scan, where the
     arm can pick up the things you scanned.
   - Show a task once, and it is repeated on new layouts, multiplied into a
     dataset, and used to train a policy you can take over from.

## What works today

Each line is backed by the test or benchmark named. Anything not listed is
in [docs/GAPS.md](docs/GAPS.md).

**Scanning**
- **RGB-D fusion.** 48 noisy synthetic LiDAR frames (512×384 colour) fuse
  to 185k surfels (6 / 12 / 24 mm by range) at ~12 ms per frame.
  - Noise along the surface normal is snapped back onto the surface, so the
    floor stays one surfel thick (σ < 6 mm) under realistic LiDAR noise.
  - The twin registers with ground truth.
  - Desk and floor heights match the ground-truth bake within 1 cm.
  - Tests: `fuse::tests`, `bench pipeline`.
- **The iOS app is installed on an iPhone 18 Pro Max** (wireless, `devicectl`).
  - Real-LiDAR scan quality is **not** measured yet: all numbers here are synthetic.
  - Details: `apps/ios/README.md`.

**Understanding**
- **Segmentation** of a messy room. Two socks, a shoe and a ball on the
  floor, plus keyboard, mug, books and monitor on the desk, each become
  one object (IoU > 0.6).
  - No desk legs become objects.
  - The floor under a sock stays floor.
  - On a synthetic phone scan, both socks come out as fabric.
  - Tests: `segment::tests`.
- **Rigid and cloth bodies with splats that move with them.**
  - A kicked ball rolls away.
  - A steel ball crumples a sock without tearing it or falling through.
  - Untouched objects don't drift.
  - Tests: `scanned_objects`.
- **Identification.** Phone classifier labels map to physics categories,
  the most confident usable label wins, and user labels beat everything.
  - Tests: `bonkcap_becomes_a_playable_twin_with_objects`, `priors::tests`.

**Robots** (URDF + Bonk sensor tags, Rapier multibodies)
- **Rover:**
  - its lidar measures a known wall within 4 cm;
  - it wanders the messy room for 15 s without tipping or leaving the
    scan (cliff sensor);
  - from Python: 1.96 m in 20 s.
- **Arm:** reaches commanded joint poses within 0.05 rad on the desk.
- **Drone:** holds a hover within 8 cm, and flies a 0.3 m square within
  5 cm from raw thrusts or setpoints, even at 60 Hz with a frame of
  latency.
- **Speed:** 6.7× real time headless with three robots, 9 objects and
  2 cloths.
- Tests: `tests::robots`, `bench pipeline`, `python/examples/rover_explore.py`.

**Teleop** (simulated arms; driven once from a real iPhone, never from Android)
- **[Bonk Lab](docs/LAB.md):** a scripted phone completes 90 of the 136 pairs of
  17 robots and 8 tasks in all of 4 random layouts, from an SO-101 to a Unitree
  G1's two arms. Tests: `python/tests/test_sim.py` with `BONK_TELEOP_ALL=1`.
- **Six ways to drive**, taking over from a policy, driving in a scan, picking up
  the things in it, and multiplying one demonstration. Tests: `python/tests/test_lab.py`.
- **LeRobot reads and batches the recordings.** Tests: `test_lerobot_compat.py`.
- **The iPhone app's own connection code** drives and records in the
  simulator. Tests: `apps/ios-teleop/test.sh`.

**Foundations** (Phases 0–1)
- **Formats:** SPZ v2–v4, PLY, PlayCanvas `.voxel.json`, and the `.bonk`
  bundle with SHA-256 provenance. Splat↔voxel drift is refused.
- **Gravity is never guessed.**
- **No tunnelling at 30 m/s** (0 / 50,000).
- **500 bodies at 60 fps** in the browser.
- Details: [BENCH](docs/BENCH.md).

## Quick start

You need Rust ≥ 1.99, `wasm-bindgen-cli` 0.2.130 and a WebGPU browser.

```sh
cargo install wasm-bindgen-cli --version 0.2.130 --locked
./scripts/build-web.sh                 # WASM + demo scenes (desk, messy room, recorded phone scan)
./target/release/bonk serve web        # http://127.0.0.1:8787 — localhost only
```

- **Messy room:** loads a scanned, segmented room.
- **Replay phone scan:** watch the fusion happen.
- **+ Rover / + Arm / + Drone,** then click in the scene to place it.
- **Controller code…** to drive it yourself.

| Input | Action |
|---|---|
| Click | Drop a ball |
| Drag | Throw |
| Right-drag | Orbit |
| Arrow keys | Drive the selected rover |
| L | Lidar view |

### Scan with your iPhone

```sh
./scripts/build-web.sh && cd apps/ios && xcodegen && open BonkScan.xcodeproj
```

Run on a LiDAR iPhone or iPad Pro. Walk slowly around the room, tap
**Finish**, then **AR** to see the simulation in your room. See
[apps/ios/README.md](apps/ios/README.md).

### Robots from Python

```python
from bonk_sim import Sim                       # python/bonk_sim.py, stdlib only
with Sim("room") as sim:                       # or a .bonk scan of your own room
    rover = sim.add_robot("rover", at=(0.2, 0.75))
    drone = sim.add_robot("drone", at=(-0.6, 0.3))
    obs = sim.step(120, {rover: {"joints": {"left_wheel_joint": {"velocity": 8},
                                            "right_wheel_joint": {"velocity": 8}}},
                         drone: {"setpoint": {"position": [-0.6, 0.7, 0.3]}}})
    print(min(obs[rover]["lidar"]["lidar"]), obs[drone]["lidar"]["altimeter"])
```

- `python3 python/examples/rover_explore.py` runs a full example.
- Your own robot: `sim.add_robot("urdf", urdf=open("my_robot.urdf").read(), at=(x, z))`.
- Sensors and actuators are declared with `<bonk_lidar>`, `<bonk_camera>`,
  `<bonk_imu>` and `<bonk_rotor>` tags. See [robots/](robots/) and
  [ADR-0007](docs/adr/0007-robotics.md).

### Headless tools

```sh
bonk fuse capture.bonkcap -o room.bonk    # phone capture → segmented twin
bonk import scan.spz --up +y -o scan.bonk  # Scaniverse/SuperSplat splats → twin
bonk inspect room.bonk                     # stats, objects, masses, registration
bonk override room.bonk --object 3 --material ceramic --mass-kg 0.35 -o room.bonk
bonk sim room.bonk                         # JSON-lines simulation server
bonk bench pipeline | physics | tunnel | mass | voxelize
```

## Layout

| Path | What |
|---|---|
| `crates/bonk-scene` | splats, SPZ/PLY/PlayCanvas I/O, **RGB-D fusion**, voxel bake, gravity, **segmentation**, `.bonk` bundle, registration, fixtures |
| `crates/bonk-material` | material and category priors, volume → mass with σ, classifier-label mapping, overrides |
| `crates/bonk-physics` | Rapier world, **scanned objects (rigid and cloth)**, **robots (URDF, sensors, controllers)**, swept guard |
| `crates/bonk-web` | the WASM API: playground, scanner, robots |
| `crates/bonk-cli` | the `bonk` tool, including `sim` |
| `web/` | WebGPU renderer (WGSL), scan module, robot controller sandbox |
| `apps/ios` | **Bonk Scan**: ARKit LiDAR capture, AR viewer, Vision identification |
| `apps/ios-teleop`, `apps/android` | **[Bonk Teleop](docs/TELEOP.md)**: drive a robot arm with your phone |
| `robots/` | built-in robots as URDF |
| `python/` | `bonk_sim.py` client and examples; `bonk-teleop`: arm simulator, LeRobot recorder, ROS 2 and Isaac Lab adapters |
| `protocol/` | what the Teleop phone and computer say to each other |
| `docs/` | [ADRs](docs/adr), [consolidation plan](docs/CONSOLIDATION.md), [BENCH](docs/BENCH.md), [GAPS](docs/GAPS.md), retros ([0](docs/PHASE-0.md), [1](docs/PHASE-1.md), [2–3](docs/PHASE-2-3.md)) |

## Deploy

`bonk.science` is an assets-only Cloudflare Worker ([wrangler.jsonc](wrangler.jsonc)):

```sh
./scripts/build-web.sh && npx wrangler@4 deploy
```

CI redeploys on every push to `main` once the repo secret
`CLOUDFLARE_API_TOKEN` is set.

## Principles

- Local-first.
- Physics honesty over visual honesty.
- One source of truth, derived twice.
- Gravity is sacred.
- Rust core with no `unsafe`.
- Every claim backed by a test, or listed as a gap.

## License

MIT. Upstream credits:
- PlayCanvas splat-transform and SuperSplat (MIT);
- Niantic spz (MIT);
- Rapier (Apache-2.0);
- ShramkoGSFPV by Andrii Shramko (MIT; the approach behind swept
  collision);
- Afterfield (MIT; future on-device 3DGS).
