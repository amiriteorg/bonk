# Retro: scanner, objects and robots

Scope moved from the brief's phases. Phase 2 (capture) and part of Phase 3
(understanding) were built together with a new goal: **robots and
experiments running inside your scanned room**.

## What exists now

- **Bonk Scan for iPhone** (`apps/ios`):
  - ARKit LiDAR capture, fused into a twin on the phone, in the same WASM
    as the web;
  - an AR viewer;
  - Apple Vision object identification.
  - It builds for simulator and device. **It has not run on a real phone
    yet.**
- **Fusion** (`bonk-scene::fuse`): RGB-D → surfel splats, gravity from the
  IMU. Tested against synthetic LiDAR frames with exact ray–disk rendering.
- **Segmentation** (`bonk-scene::segment`): support planes plus
  components. Socks, balls and mugs become objects, not floor.
- **Objects as bodies:**
  - rigid convex hulls from each object's own surfels;
  - fabric simulated as cloth;
  - splats skinned to bones on the GPU.
- **Robots:** URDF, Rapier multibodies, lidar/camera/IMU, built-in rover,
  arm and drone, a JS controller sandbox in the browser, and a
  `bonk sim` + Python client headless.

## What surprised us

1. **A silent no-op edit cost an hour.** A scripted replacement didn't
   match after `rustfmt` had reformatted the target, so segmentation
   never ran in the browser path. Every scripted edit now asserts that its
   anchor exists.
2. **The keyboard looked like fabric.** It is thin and flat, exactly like
   a sock lying down. The tell is the top surface: fabric is lumpy and
   curved, a keyboard is flat right to its edge.
3. **Desk legs became "objects" in a real-looking scan.** The leg's top
   hides under the table and never connects to the plane in the voxels.
   Tall posts now get a 16 cm gap tolerance.
4. **The rover drove off the edge of the world.** A scan ends where you
   stopped scanning. Real robots have cliff sensors, and now so does ours.
5. **The quad that "needed a kHz inner loop" didn't.**
   - Rapier keeps torques until `reset_torques`; we only reset forces.
     Rotor torque accumulated, which put an integrator in the attitude
     loop.
   - A clean step-response experiment showed the body accelerating
     against the commanded torque, and that exposed it.
   - With the fix, the drone flies a square within 3 cm even from 60 Hz
     code with a frame of latency.
6. **Apple Vision doesn't run in the simulator** ("Failed to create
   espresso context"), so the app forces CPU there.
