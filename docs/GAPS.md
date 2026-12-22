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

## Scanner (Phase 2) — built, not yet run on hardware

| item | status |
|---|---|
| **First scan on a real LiDAR iPhone** | **Open, top priority.** The app is installed on an iPhone 18 Pro Max (wireless, from the MacBook), but every fusion, quality and segmentation number here still comes from synthetic frames: the live coverage overlay, the quality HUD, 2× colour capture, the 3D picture-in-picture and the AR joystick are untested on real LiDAR. |
| Scan-to-play time and thermals on device | The user's phone ran out of memory and overheated on 5-minute scans: the live fusion reached 2 million 6 mm surfels; every second the preview rebuilt all of them (~150 bytes each in copies); the preview re-sorted at 60 fps while the follow camera moved; ~100k coverage numbers per message went to native as NSNumbers; and ARKit ran environment probes and person segmentation the scan didn't need. Now, as other LiDAR scanners do (record raw, preview coarse, process after): live fusion is 12 mm (4× fewer surfels), one sample per depth pixel, preview drawn straight from the map (≤ 250k splats), drawn at 12 fps and re-sorted once a second while scanning, coverage sent as raw floats every 2 s (≤ 15k tiles), environment probes and person masks off while scanning, and fewer keyframes plus no overlay when iOS reports the phone warm. Browser measurement on the synthetic room: fusion 25.6 → 6.8 ms/frame, preview 56 → 5 ms, coverage 136 → 16 ms. The phone's own twin is coarser (12 mm); full detail comes from re-fusing the raw capture (`bonk fuse`). Not yet measured on the phone. |
| Surfel splats vs trained 3DGS | The surfel twin looks mushy and streaky on real scans (one colour disc per 8–32 mm cell). Training a look on the scan's photos works on the Mac: `bonk dataset` → Brush (Apache-2.0, Rust/WebGPU; `brush-cli <dir>`) → `bonk fuse --look`. Geometry and physics stay the LiDAR's. Trained splats more than a voxel off the measured surfaces are dropped (floaters, fog), and scan splats fill where the look is next to nothing (`--fill`, default 0.25). On a real scan (30k steps, 20 min on an M3 Pro, PSNR 27.5) trained at 512×384, the look is more natural from the scanned path but soft up close, and the fill shows as patches. Bonk Scan now keeps full-resolution photos (`.photos`, ~1 Hz) for training: **untested, no scan taken with it yet.** Training on the phone (Brush has a C API) is not started. |
| Colour resolution | Colour is now captured at 2× depth resolution (512×384) and each colour pixel gets its own bilinear depth sample. On the synthetic room this shows **no measurable colour gain** (its textures are coarser than a surfel); the real gain, if any, is on real camera images, unmeasured. The denser sampling does measurably average depth noise. |
| Scan quality score | Per-surfel quality = how often × how close × how square-on it was seen. It is a heuristic, not tied to measured error on real scans yet; the thresholds (good ≥ 0.6) are tuned on synthetic data. |
| Soft furnishings | Lumps of duvet and pillows on a bed are segmented as objects (the bed is a support plane). On the third real scan, at best 2 of 11 objects were real separate things. |
| Fabric vs rigid guess | Geometric only: low, wide, and wrinkled beyond the sensor noise measured on the bare surface beside it. A flat towel or a crumpled paper bag will be guessed wrong until the phone's classifier (or you) relabels it. |
| Loop closure / drift | Measured on five real captures (attic room, 2–5 min each). ARKit drift doubled walls on second passes by 6–16° and 8–15 cm, and in one scan sank the floor 6 cm. Five online (frame-by-frame) correction variants each fixed one scan and broke another, so drift is now corrected offline for a whole capture (`refine.rs`, used by `bonk fuse` and by opening a .bonkcap in the browser). The capture is cut into 10 s pieces, each fused at the tracker's poses. Overlapping pairs are aligned on same-side surfaces, taking height only from level ones. One correction per piece is solved with each pair weighted by what it can see, dropping misfits until all fit, and pieces tied in only by < 12 % slivers stay put. Heights are re-levelled to the floor when the reference piece barely sees it. Results (v10): the clean 5-minute scan stays clean, with its floor within 1 cm. Scan 1's 6° doubling is largely fixed. The latest scan's floor is single, with three walls fixed and one segment better than v9 but not as good as earlier versions. One older scan (133738) was made worse by a single 8 % pair; that case is now excluded, but not yet re-measured. Live fusion on the phone uses the tracker's poses, so the phone's own twin is not drift-corrected. Re-fuse cost is 1.0–1.2× a plain fuse with parallel pieces. |
| Moving people | Bonk Scan masks people out of the depth with ARKit person segmentation, but only for regions touching the frame edge or covering ≥ 8 % of it. On the third real scan the raw mask caught the scanner's own feet, and also clothes, bags and a laundry bag in the middle of the view. |
| Exposure | Real indoor scans came out about 2 EV under, with the shutter pinned at 1/60 s. Bonk Scan now asks for +1 EV while scanning, fusion lifts under-exposed frames to the camera's target (×4 at most), and a dark scan is brightened as a whole (×3 at most). That fixes viewing, not sensor noise. |
| Pets and moving objects during a scan | No free-space carving: only people are masked, so anything else that moves leaves a ghost. |
| Android | WebXR depth-sensing scan page not built. It would feed the same `Scanner` API. |
| Physics on real scans | Bodies are each object's voxels merged into boxes (a fitted sphere only for a round ball), never the splats, so a look does not change physics. An object nothing holds up, and a rigid one a voxel thick, stays part of the room. An object takes back the room voxels it touches within its footprint, up to half its size. A scanned object 30 cm below the room's lowest voxel goes back to where it was scanned. On scan 211229 (233 objects): 0 below the room at 25 s (was 1; 39–42 before the support rule), 3 move more than 50 cm on their own (was 8), physics 1.1 ms/step (was 3.7), and no object is worse than before except a 2-voxel floor sheet that dips 1.5 mm for a few seconds. 113 objects are held: most "objects" on real scans are still segmentation junk. |
| Holes under moved objects | The floor under a sock was never seen, so moving the sock shows a hole in the splats (physics floor stays solid). Needs inpainting. |

## Understanding (Phase 3) — partly built

| item | status |
|---|---|
| Segmentation | Geometric, on every scan (ADR-0006). Tested on the fixture and a synthetic phone scan. Two touching objects merge; objects thinner than a voxel stay part of their support. |
| Identification | Apple Vision on device, plus geometric guess, plus user relabel. **Vision's label vocabulary has not been checked against real crops**: `category_for_label` maps by keyword, and real identifiers may need more synonyms. |
| VoMP (E, ν, ρ) | Not integrated: offline, CUDA (ADR-0003). Priors plus volume × density stand in. |
| Measured-mass benchmark (5 real objects), blind "looks right" test | Open: needs real scans. |
| Fracture (Fracture-GS style MPM) | Not started. |
| Cloth | Particle-spring cloth from the scanned surface. No self-collision within a cloth, no bending model beyond 2-ring springs, no wrinkles in the splats (translation-only skinning). |

## Robots — built

| item | status |
|---|---|
| URDF meshes (STL/DAE) | Not loaded; collision must use primitives. |
| Camera RGB | Depth only. |
| ROS 2 bridge | Not built. `bonk sim` JSON lines is the seam. |
| Actuator realism | No joint friction, backlash, motor current or thermal models; wheels are ideal velocity servos with a torque limit. |
| Closed chains | Not supported (multibody trees only). |
| Robots after relabeling | Relabeling an object rebuilds the physics world, which removes placed robots. |
| Teleop | Arrow keys drive the selected rover only. |
| FPV with radio (WebHID) | Not started. |

## Brief inputs we didn't have

- `/opt/data/live-digital-twin-brief.md` (the companion research doc) was not on the build machine. Upstream facts in ADR-0003 were re-verified from the projects' own repos on 2026-12-19.

## Bonk Teleop — run once on an iPhone, never on Android

| item | status |
|---|---|
| First run on a real iPhone | **Done 2026-12-22** (18 Pro Max): QR pairing, ARKit tracking, the hold pad, recording; about 60 poses/s at 30–43 ms. Not tried: `--phone-camera`. |
| **Second run, with the 0.1.1 fixes** | **Open, top priority.** The first run showed short freezes, a grip that loosened while carrying, a gripper that started closed after a reset, and fingertips jammed against the table. All four are fixed in tests, not yet tried by hand. |
| Cause of the short freezes | Unproven. Poses stopped for 30–100 ms about every 0.52 s. The host does not do this over loopback, and 0.524 s is the period of Apple's peer-to-peer Wi-Fi (AWDL). The host now counts gaps and names their cause. |
| First run on a real Android phone | **Open.** ARCore tracking, camera video, QR scanning and haptics are unmeasured. |
| Android app | Builds, and its wire format and gripper logic pass unit tests. **Never started**, not even in an emulator. |
| A person completing a task | The cube, twice, on a real iPhone; once it slipped, once it took a second grasp. Pouring and folding have only been done by a scripted phone. "Pour coffee in five minutes" is a goal, not a measurement. |
| Real robots | None driven. The ROS 2 node publishes correct topics on Jazzy; MoveIt Servo has not been connected to it. |
| Isaac Lab | `Se3Phone` is tested for its output, not inside Isaac Lab. |
| A policy trained on the data | Three, in simulation: the cube, the stack and a mug from a synthetic scan, 50, 49 and 50 of 50 ([LAB](LAB.md#from-one-demonstration-to-a-policy)). The mug policy recovers from a 3.5 cm nudge only half the time. The one demonstration came from a script; nothing recorded by a person has been trained on. |
| Robots and tasks that do not go together | 46 of the 136 pairs fail at least 1 of 4 layouts, mostly small arms ([grid](LAB.md#robots-and-tasks)). Some may work by hand; the page marks them. |
| Lab, tried by people | **None yet.** Control modes were compared with a simulated operator. The keyboard and a simulated gamepad were tested in a headless browser, a real gamepad not at all. |
| Assisted mode on a real robot | Uses the simulator's object positions. A camera would have to find them. |
| Lab in a real scan | None made with Bonk Scan has been tried, only synthetic ones and three public captures of real rooms (by hand, at a guessed scale). A cluttered room may have no free spot. At most 400,000 splats are drawn. |
| Things picked up from a scan | Only synthetic scans tried. On real ones most "objects" are still segmentation scraps, so the list will have odd entries. Rigid only: socks and towels are left out. Hollows are filled, so nothing can be poured from a scanned mug, or held by its rim. The solid shape was never compared with a real object's. The spot where the thing was scanned shows as a hole. |
| Humanoid | The G1's arms only: no walking or balance, and two-finger grippers instead of its hands. |
| Two phones, one for each hand | Not started. One phone drives one arm at a time, or both mirrored. |
| Modes on the phone | The control mode is chosen on the computer. |
| Store releases | None. Both apps must be built from source. |
| Tests in CI | The computer side and ROS 2. The iOS and Android checks are run by hand. |
