# ADR-0007: Robots in the twin — URDF, multibodies, sensors, three ways to control

- Status: accepted
- Date: 2026-12-19

## Context

The owner wants to run their robots and experiments inside their scanned
room: "you should be able to sim anything". That means:

- standard robot descriptions;
- articulated dynamics;
- sensors that see the *real* scanned geometry;
- control from code they already write, mostly Python, without giving up
  the browser or the phone.

## Decision

### URDF in, with small extensions

`bonk-physics::robot::parse_urdf` reads:
- links, with `inertial/mass`;
- box, cylinder and sphere geometry, with origins and materials;
- joints: `revolute`, `continuous`, `prismatic`, `fixed`, with limits,
  effort and velocity.

Bonk-specific tags, which other URDF tools ignore:

| Tag | What it adds |
|---|---|
| `bonk_lidar` | planar scan, or a single-ray rangefinder |
| `bonk_camera` | depth image |
| `bonk_imu` | IMU |
| `bonk_rotor` | thrust along the link's +z, with reaction torque |
| `bonk_friction` | per-collider friction |
| `bonk_fixed_base` | bolts the base to the world |

Built-in robots are plain URDF files in `robots/`:
- `rover`: diff drive, 360° lidar, cliff sensor;
- `arm`: 5-DOF plus a gripper, wrist camera;
- `drone`: X quad, IMU, altimeter, FPV depth camera.

### Dynamics

- Rapier **reduced-coordinate multibodies**, the right tool for arms: no
  joint drift.
- Position joints use acceleration-based PD motors, stiff enough that the
  arm sags under 0.03 rad at full reach.
- Wheels use a force-based velocity servo, so `effort` is a real torque
  limit.
- Robot bodies don't collide with themselves.
- URDF z-up maps to world y-up.

### Sensors see the twin

- Lidar and camera rays are cast through Rapier (dynamic bodies,
  including scanned objects and cloth, excluding the robot itself) *and*
  through the exact voxel DDA of the static scan.
- The IMU reports gyro and specific force in the body frame (+9.81 on z
  when level).

### Three ways to control, the same action format

```json
{"joints": {"left_wheel_joint": {"velocity": 8}, "shoulder": {"position": 0.6}},
 "rotors": [0.9, 0.9, 0.9, 0.9],
 "setpoint": {"position": [x, y, z]} }
```

1. **Built-in autopilots** run at the 120 Hz physics rate:
   - rover: lidar wander with cliff avoidance;
   - arm: a pick-and-place routine;
   - drone: a hover / position controller.
2. **Your JavaScript in the browser:**
   - a sandboxed blob Web Worker; the page CSP lets it reach nothing
     outside the page;
   - it gets the observation every frame and returns an action, one
     frame late, like a real robot.
3. **Your Python (or anything) headless:**
   - `bonk sim` speaks JSON lines on stdin/stdout;
   - `python/bonk_sim.py` wraps it with stdlib only;
   - about 6.7× real time with three robots in the scanned room.

### Drones get an onboard flight controller

- `setpoint` hands position or velocity goals to a controller that runs
  inside every physics step, the way PX4/Betaflight separate the inner
  loop from companion code.
- Attitude is designed by ω = 18 rad/s and ζ = 1, scaled by the
  airframe's real inertia read from Rapier.
- Raw `rotors` remain for people writing their own.

## Consequences

- **A bug we found and fixed:** Rapier keeps torques until
  `reset_torques`. Rotor forces applied with `add_force_at_point` were
  accumulating torque, which put an integrator inside every attitude loop.
  - For a while that looked like "quads need kHz inner loops". It was the
    bug: with torques reset, raw thrust control flies a square within
    3 cm even at 60 Hz with a frame of latency.
  - A regression test guards it.
- **Not yet:**
  - mesh collision geometry (STL/DAE);
  - joint friction and backlash, motor current models;
  - camera RGB (depth only);
  - a ROS 2 bridge — the JSON-lines protocol is the seam for one;
  - closed-chain mechanisms.
