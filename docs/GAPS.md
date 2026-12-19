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
| Scan-to-play time and thermals on device | Unmeasured. Native fusion is ~12 ms per frame (256×192 depth, 512×384 colour) on an M5 Pro; WASM on a phone will be slower, and the budget is 200 ms (5 frames/s). |
| Surfel splats vs trained 3DGS | By design for now (ADR-0005). They look coarser than a trained scan. On-device 3DGS training (the Afterfield path) or a LAN GPU (`bonk-lan`, not built) would replace the render layer. |
| Colour resolution | Colour is now captured at 2× depth resolution (512×384) and each colour pixel gets its own bilinear depth sample. On the synthetic room this shows **no measurable colour gain** (its textures are coarser than a surfel); the real gain, if any, is on real camera images, unmeasured. The denser sampling does measurably average depth noise. |
| Scan quality score | Per-surfel quality = how often × how close × how square-on it was seen. It is a heuristic, not tied to measured error on real scans yet; the thresholds (good ≥ 0.6) are tuned on synthetic data. |
| Soft furnishings | Lumps of duvet and pillows on a bed are segmented as objects (the bed is a support plane). On the third real scan, at best 2 of 11 objects were real separate things. |
| Fabric vs rigid guess | Geometric only: low, wide, and wrinkled beyond the sensor noise measured on the bare surface beside it. A flat towel or a crumpled paper bag will be guessed wrong until the phone's classifier (or you) relabels it. |
| Loop closure / drift | Real scans showed ARKit drift doubling walls by 6–16° / 8–9 cm on a second pass, plus a start where poses slid 1.35 m while tracking reported "normal". Now: Bonk Scan waits for tracking plus world mapping to settle for 1.5 s before taking keyframes, and fusion aligns every frame to the established map. That alignment is point-to-plane ICP over yaw and horizontal shift, moves the pose only when the median of recent estimates passes a 12 mm deadband, and leaves out frames that disagree. On a synthetic two-pass scan with a 6°/9 cm offset it recovers 5.9° and matches a drift-free scan. A third real scan (5 min, slow, well lit, tracker right throughout) showed the first version of this harming a good scan: the correction walked 2.5° during the first pass and doubled a wall by about 10 cm. A version that anchored only to surfaces first seen ≥ 20 s earlier, voting on single-frame estimates, protected that scan but no longer fixed the first two: single-frame estimates on real data are noisy by several cm, and it held a fifth of the frames out. Now each estimate comes from a window of the last 12 frames (~10k samples) against surfaces ≥ 20 s old, searched coarse to fine from 30 cm. Frames are fused 12 frames late, so a revisit's first frames get the settled correction. A long clean synthetic scan and a two-pass 6°/9 cm one are regression tests. It is not a pose graph: drift accumulated through a part of the room seen only once is not undone, and alignment adds ~20 ms per frame natively. On the two real captures, it removed the doubled walls in scan 1 (5.75°/125 mm and 5°/96 mm copies down to one line, with the share of wall points within 1.5 cm going from 33–37% to 53–57%), fixed one wall in scan 2 and reduced another (5°/73 mm to 2.25°/29 mm). One wall in scan 2 still has 3–4 copies (offset 153 mm to 81 mm). A sliding start, where the tracker snaps ≥ 0.5 m within the first fifth of the capture, is now dropped automatically. |
| Moving people | Bonk Scan masks people out of the depth with ARKit person segmentation, but only for regions touching the frame edge or covering ≥ 8 % of it. On the third real scan the raw mask caught the scanner's own feet, and also clothes, bags and a laundry bag in the middle of the view. |
| Exposure | Real indoor scans came out about 2 EV under, with the shutter pinned at 1/60 s. Bonk Scan now asks for +1 EV while scanning, fusion lifts under-exposed frames to the camera's target (×4 at most), and a dark scan is brightened as a whole (×3 at most). That fixes viewing, not sensor noise. |
| Pets and moving objects during a scan | No free-space carving: only people are masked, so anything else that moves leaves a ghost. |
| Android | WebXR depth-sensing scan page not built. It would feed the same `Scanner` API. |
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
