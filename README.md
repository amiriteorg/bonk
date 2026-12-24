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
   - Cupboard doors and drawers are found by the gaps between them, and open.
3. **Play and experiment.**
   - Throw things.
   - Run 50 dominoes across your keyboard.
   - Add robots: their lidar and cameras see the scanned room and its
     loose objects.
   - Write controllers in the browser, or run headless experiments from
     Python.
   - On the phone, switch to **AR**: the simulation is drawn over the
     camera, registered to the real room.
4. **Rearrange.** Drag the sofa, take the bookshelf away, and try the room
   by lamplight. Physics runs in the new room.
5. **Find out.** Ask how hard you can knock the mug before it falls. Bonk
   Lab runs hundreds of trials over what the scan cannot know, and answers
   with a chance or a range.
6. **Take it elsewhere.** Export the room to MuJoCo, OpenUSD or URDF.
7. **Drive.** [Bonk Teleop](docs/TELEOP.md) turns your phone into the
   controller for a simulated robot arm, and saves what you do as a LeRobot
   training dataset.
   - The arm stands at its own table for now, not in your scan. Joining the
     two is next in the [plan](docs/CONSOLIDATION.md).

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

- **Doors and drawers.** In a synthetic phone scan of a kitchen, both doors
  and all three drawers are found, open and close.
  - Tests: `articulate::tests`, `tests::objects`.

**Rearranging**
- **Pieces of furniture** can be moved, turned, removed and put back, with
  what stands on them. The floor and wall they hid are filled in (made up
  from what surrounds them).
  - Tests: `arrange::tests`, `arrange_path`.
- **See inside** leaves out ceiling and walls seen from behind.
  - Tests: `facing::tests`.
- **Lamps** cast shadows in the scan.
  - Tests: `light::tests`.

**Bonk Lab** ([manual](docs/LAB.md))
- **Experiments** are small JSON files, run in the browser, on the command
  line or from Python, with the same numbers in each.
  - Mass, friction and bounce are drawn anew in each trial. The report gives
    chances and ranges, and the unknown they hang on most.
  - A measurement in the real room narrows the unknowns.
  - Tests: `bonk-lab`; browser against native: `scripts/check-lab-web.mjs`
    (not in CI).
- **The physics holds up** against 17 textbook answers.
  - Check: `bonk lab verify`; results: [BENCH](docs/BENCH.md).
- **Compared with 456 real throws** of a cube: in position about as close as
  Drake, in rotation worse. Its ranges are too sure of themselves until you
  measure friction.
  - Check: `scripts/check-real.py` (needs the
    [data](https://github.com/DAIRLab/contact-nets); not in CI).

**Other simulators**
- **MJCF, OpenUSD and URDF** with rigid objects, cloth, doors, drawers, and
  mass and friction with their uncertainty.
  - The synthetic kitchen loads in MuJoCo 4.2 and OpenUSD 26.11. Loose
    things stay within 1 mm for 3 s and every front opens and closes.
  - Check: `scripts/check-exports.py`; tests: `export::tests`.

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
- **A scripted phone completes three tasks** with a Panda arm: cube in tray,
  pouring beans, folding a towel. Tests: `python/tests/test_sim.py`.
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
- **Living room**, then **Rearrange:** tap the sofa and drag it.
- **Kitchen:** tap a door or a drawer.

| Input | Action |
|---|---|
| Click | Drop a ball |
| Drag | Throw |
| Right-drag | Orbit |
| Arrow keys | Drive the selected rover |
| L | Lidar view |
| I | See inside, past ceiling and near walls |
| 5 | Rearrange: tap to pick, drag to move, Q / E turn, Delete, Z undo |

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

### A better-looking twin

```sh
python/polish_scan.py scan.bonkcap -o scan.bonk --brush path/to/brush
```

Names the things in your photos, trains the look on them with
[Brush](https://github.com/ArthurBrussee/brush) and fuses it all, on your own
machine. The photos never leave it; only the labelling models are downloaded.

### Headless tools

```sh
bonk fuse capture.bonkcap -o room.bonk    # phone capture → segmented twin
bonk import scan.spz --up +y -o scan.bonk  # Scaniverse/SuperSplat splats → twin
bonk inspect room.bonk                     # stats, objects, masses, registration
bonk override room.bonk --object 3 --material ceramic --mass-kg 0.35 -o room.bonk
bonk joints room.bonk --set 7=hinge_left -o room.bonk        # doors and drawers
bonk arrange room.bonk --move 3=0.5,0,90 --remove 5 -o new.bonk
bonk export room.bonk -o room.xml          # or .usda, .urdf (.spz, .ply: splats)
bonk sim room.bonk                         # JSON-lines simulation server
bonk lab run experiments/mug-off-the-desk.json -o out      # experiment → report
bonk lab verify                            # physics against textbook answers
bonk bench pipeline | physics | tunnel | mass | voxelize
```

## Layout

| Path | What |
|---|---|
| `crates/bonk-scene` | splats, SPZ/PLY/PlayCanvas I/O, **RGB-D fusion**, voxel bake, gravity, **segmentation**, `.bonk` bundle, registration, fixtures |
| `crates/bonk-material` | material and category priors, volume → mass with σ, classifier-label mapping, overrides |
| `crates/bonk-physics` | Rapier world, **scanned objects (rigid and cloth)**, **robots (URDF, sensors, controllers)**, swept guard |
| `crates/bonk-lab` | **experiments**: trials, statistics, checks against theory |
| `crates/bonk-web` | the WASM API: playground, scanner, robots |
| `crates/bonk-cli` | the `bonk` tool, including `sim` |
| `web/` | WebGPU renderer (WGSL), scan module, robot controller sandbox |
| `apps/ios` | **Bonk Scan**: ARKit LiDAR capture, AR viewer, Vision identification |
| `apps/ios-teleop`, `apps/android` | **[Bonk Teleop](docs/TELEOP.md)**: drive a robot arm with your phone |
| `robots/` | built-in robots as URDF |
| `python/` | `bonk_sim.py` client and examples; `bonk-teleop`: arm simulator, LeRobot recorder, ROS 2 and Isaac Lab adapters |
| `protocol/` | what the Teleop phone and computer say to each other |
| `experiments/` | example experiments for Bonk Lab |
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
