# ADR-0005: The scanner — LiDAR RGB-D fusion in Rust, native app as a thin shell

- Status: accepted (supersedes ADR-0003's "fork Afterfield first" for the MVP capture path)
- Date: 2026-12-19

## Context

Bonk needs to be a real scanner: point a phone at your room and get a
metric, gravity-aligned twin that physics and robots can use, seconds
later and fully on device. The owner scans with an iPhone 18 Pro Max,
which has LiDAR.

ADR-0003 planned to fork Afterfield, an on-device 3DGS SLAM app.
Afterfield is ten days old, Chinese-language and Swift-only, and
optimising Gaussians takes minutes. What physics needs first is metric
surfaces, available immediately.

## Decision

1. **Fusion lives in Rust** (`bonk-scene::fuse`), shared by every front-end
   and testable headlessly:
   - Each depth pixel is back-projected using the frame's intrinsics and
     its ARKit camera pose. The pose is camera-to-world in the
     gravity-aligned world (`worldAlignment = .gravity`), so the IMU fixes
     the world frame: `GravitySource::Imu`.
   - Pixels that sit on a depth edge, are below confidence 1 or are seen at
     a grazing angle are rejected.
   - Each pixel gets a normal from its neighbours and is averaged into a
     1 cm hashed surfel cell.
   - A cell seen at least twice becomes one flat Gaussian ("surfel
     splat"): tangent σ = 0.7 × cell size, normal σ = 1 mm.
2. **Captures are data.** `.bonkcap` (`capture.rs`) stores the raw frames:
   - depth as u16 mm, confidence, RGB, intrinsics and pose, each frame
     deflate-compressed.
   - It is replayable through exactly the same API: the browser's "Replay
     phone scan" and `bonk fuse` both do this.
   - Tests render synthetic LiDAR frames of the fixture
     (`fixture::render_rgbd` intersects every pixel ray with the splat
     disks exactly) and check that the fused twin registers against ground
     truth.
3. **The iOS app (`apps/ios`, "Bonk Scan") is a thin native shell:**
   - ARKit LiDAR capture, keyframe selection (3 cm / 3° / 0.2 s, tracking
     state normal), and packing depth, confidence, colour, intrinsics and
     pose.
   - It hosts the **same web playground** (served offline from the app
     bundle over a `bonk://` scheme). The WASM does the fusion, so phone
     and browser share one implementation.
   - The bridge contract is in `apps/ios/README.md`.
4. **After the scan, play happens where you are:**
   - The full 3D playground on the phone.
   - An **AR viewer**: the twin is already in ARKit's world frame, so
     physics bodies and robots stream to RealityKit at up to 60 Hz and are
     drawn over the camera. Real surfaces occlude them via ARKit scene
     reconstruction.
5. **Object identification on the phone** uses Apple Vision's on-device
   `VNClassifyImageRequest` on each segment's best keyframe crop (see
   ADR-0006). It needs no model download and sends nothing off the device.

## Consequences

- **What you get:** surfel splats, not optimised 3DGS. They look coarser
  than a trained scan, but they are metric and immediate. Optimised splats
  (Afterfield / LAN GPU) can later replace the render layer without
  touching the collision field.
- **Colour resolution:** colour is sampled at LiDAR depth resolution
  (256×192). Classification uses a separate 640×480 keyframe JPEG.
- **Android / WebXR depth sensing:** not built. It would feed the same
  `Scanner` API (GAPS.md).
- **Unverified:** the whole capture path has run only against synthetic
  frames and in the simulator (where ARKit is unavailable). The first
  hardware run is the open item in GAPS.md.
