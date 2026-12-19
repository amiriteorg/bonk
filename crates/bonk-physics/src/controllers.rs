//! Reference controllers for the built-in robots. They use only what a real
//! robot would have (lidar, IMU, encoders) except where noted, and double as
//! the default code in the playground's controller editor (`web/robots.js`
//! carries the same logic in JavaScript).

use std::collections::HashMap;

use crate::robot::{JointCommand, RobotAction, RobotObs};

/// Rover: drive forward, steer away from the nearer side, turn in place when
/// something is closer than `stop` in front, back away from drop-offs.
/// Uses only the lidar and the cliff rangefinder.
pub fn rover_wander(obs: &RobotObs, stop: f32) -> RobotAction {
    let scan = obs.lidar.get("lidar").map(Vec::as_slice).unwrap_or(&[]);
    let n = scan.len().max(1);
    // Ray i points at angle −π + i·2π/n (0 = straight ahead, + = left).
    let sector = |from: f32, to: f32| {
        scan.iter()
            .enumerate()
            .filter(|(i, _)| {
                let a = -std::f32::consts::PI + *i as f32 / n as f32 * std::f32::consts::TAU;
                a >= from && a <= to
            })
            .map(|(_, &r)| r)
            .fold(f32::INFINITY, f32::min)
    };
    let front = sector(-0.45, 0.45);
    let left = sector(0.3, 1.4);
    let right = sector(-1.4, -0.3);
    // Cliff: the down-looking rangefinder normally reads ~5 cm; much more
    // means a drop (desk edge, stairs, or the edge of the scan). Back off.
    let cliff = obs
        .lidar
        .get("cliff")
        .and_then(|c| c.first().copied())
        .unwrap_or(0.0);
    let (l, r) = if cliff > 0.15 {
        (-8.0, -3.0)
    } else if front < stop {
        // Turn towards the side with more room.
        if left > right {
            (-6.0, 6.0)
        } else {
            (6.0, -6.0)
        }
    } else {
        let steer = ((left.min(1.0) - right.min(1.0)) * 4.0).clamp(-3.0, 3.0);
        (10.0 - steer, 10.0 + steer)
    };
    let mut joints = HashMap::new();
    joints.insert("left_wheel_joint".to_string(), JointCommand::Velocity(l));
    joints.insert("right_wheel_joint".to_string(), JointCommand::Velocity(r));
    RobotAction {
        joints,
        ..Default::default()
    }
}

/// Quadcopter position hold. Altitude from the downward rangefinder; level
/// from the IMU-derived attitude; horizontal position from the base pose
/// (ground truth — a real drone would use optical flow or VIO here).
#[derive(Debug, Clone)]
pub struct DroneHover {
    pub target: [f32; 3],
    /// When set, the target moves at this velocity (m/s, world frame).
    pub target_velocity: Option<[f32; 3]>,
    pub integral: f32,
    /// Attitude loop: natural frequency ω (rad/s) and damping ratio ζ.
    /// Torque = I·(ω²·error − 2ζω·rate) with I the frame's real inertia.
    pub attitude: (f32, f32),
    /// Roll/pitch inertia of the airframe (kg·m²); set from the physics body.
    pub inertia: f32,
    /// Horizontal position gains: (P, D) in m/s² per m and per m/s.
    pub pos_gains: (f32, f32),
}

impl DroneHover {
    pub fn new(target: [f32; 3]) -> Self {
        Self {
            target,
            target_velocity: None,
            integral: 0.0,
            attitude: (ATT_OMEGA, ATT_ZETA),
            inertia: 0.0007,
            pos_gains: (H_KP, H_KD),
        }
    }

    pub fn step(&mut self, obs: &RobotObs, mass: f32, dt: f32) -> RobotAction {
        let b = &obs.base;
        let rotors = self.rotors(
            b.position,
            b.orientation,
            b.linear_velocity,
            b.angular_velocity,
            mass,
            dt,
        );
        RobotAction {
            rotors,
            ..Default::default()
        }
    }

    /// The flight-controller core: body state in, four rotor thrusts out.
    /// Tracks a 0.3 m square within ~3 cm whether run at 120 Hz or at 60 Hz
    /// with a frame of latency (tests: `drone_*`).
    pub fn rotors(
        &mut self,
        p: [f32; 3],
        q: [f32; 4],
        vel: [f32; 3],
        w: [f32; 3],
        mass: f32,
        dt: f32,
    ) -> Vec<f32> {
        if let Some(v) = self.target_velocity {
            for (t, v) in self.target.iter_mut().zip(v) {
                *t += v * dt;
            }
        }
        // Body axes in the world (URDF x fwd, y left, z up).
        let rot = |v: [f32; 3]| bonk_scene::math::quat_rotate(q, v);
        let (bx, by, bz) = (
            rot([1.0, 0.0, 0.0]),
            rot([0.0, 1.0, 0.0]),
            rot([0.0, 0.0, 1.0]),
        );
        // Altitude loop (world y).
        let ez = self.target[1] - p[1];
        self.integral = (self.integral + ez * dt).clamp(-1.0, 1.0);
        let az = 8.0 * ez - 4.0 * vel[1] + 2.0 * self.integral;
        let thrust = (mass * (9.81 + az) / bz[1].max(0.5)).clamp(0.0, 4.0 * 2.5);
        // Horizontal loop → desired tilt of the body z axis (world x/z).
        let ax = (self.pos_gains.0 * (self.target[0] - p[0]) - self.pos_gains.1 * vel[0])
            .clamp(-3.0, 3.0);
        let a_z = (self.pos_gains.0 * (self.target[2] - p[2]) - self.pos_gains.1 * vel[2])
            .clamp(-3.0, 3.0);
        let want = bonk_scene::math::normalize([ax / 9.81, 1.0, a_z / 9.81]);
        // Attitude error: rotate bz towards `want`; express about body x/y; yaw hold on body z.
        let err = bonk_scene::math::cross(bz, want);
        let roll_err = bonk_scene::math::dot(err, bx);
        let pitch_err = bonk_scene::math::dot(err, by);
        let wb = [
            bonk_scene::math::dot(w, bx),
            bonk_scene::math::dot(w, by),
            bonk_scene::math::dot(w, bz),
        ];
        let (om, ze) = self.attitude;
        let (kp, kd) = (self.inertia * om * om, self.inertia * 2.0 * ze * om);
        let tau_x = kp * roll_err - kd * wb[0];
        let tau_y = kp * pitch_err - kd * wb[1];
        let tau_z = -0.004 * wb[2];
        // X mixer: rotors at (+x+y, −x−y, +x−y, −x+y), dirs (+, +, −, −).
        let arm = 0.0707;
        let k = 0.016;
        let t = thrust / 4.0;
        let rx = tau_x / (4.0 * arm);
        let ry = tau_y / (4.0 * arm);
        let rz = tau_z / (4.0 * k);
        let rotors = [
            t + rx - ry - rz, // +x +y, dir +
            t - rx + ry - rz, // −x −y, dir +
            t - rx - ry + rz, // +x −y, dir −
            t + rx + ry + rz, // −x +y, dir −
        ];
        rotors.iter().map(|r| r.clamp(0.0, 2.5)).collect()
    }
}

/// Attitude loop design point: ω·dt ≈ 0.15 at 120 Hz, well damped.
const ATT_OMEGA: f32 = 18.0;
const ATT_ZETA: f32 = 1.0;

/// Horizontal position loop (per s², per s): critically damped at ω ≈ 2 rad/s,
/// a factor of ~5 below the attitude loop's bandwidth.
const H_KP: f32 = 4.0;
const H_KD: f32 = 4.0;

/// Arm: cycle through a few joint-space poses (reach, grab, lift, place).
pub fn arm_routine(t: f32) -> RobotAction {
    const POSES: [[f32; 6]; 5] = [
        // yaw, shoulder, elbow, wrist, roll, gripper(+open/−close)
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.01],
        [0.6, 0.7, 1.2, 0.9, 0.0, 0.01],
        [0.6, 0.7, 1.2, 0.9, 0.0, -0.015],
        [-0.6, 0.2, 0.8, 0.6, 1.0, -0.015],
        [-0.6, 0.7, 1.2, 0.9, 1.0, 0.01],
    ];
    let p = POSES[((t / 2.0) as usize) % POSES.len()];
    let names = ["base_yaw", "shoulder", "elbow", "wrist_pitch", "wrist_roll"];
    let mut joints: HashMap<String, JointCommand> = names
        .iter()
        .zip(p)
        .map(|(n, v)| (n.to_string(), JointCommand::Position(v)))
        .collect();
    joints.insert("finger_left_joint".into(), JointCommand::Position(p[5]));
    joints.insert("finger_right_joint".into(), JointCommand::Position(p[5]));
    RobotAction {
        joints,
        ..Default::default()
    }
}
