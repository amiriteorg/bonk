// Robots in the twin: placement, autopilot, your own controller code, teleop.
//
// Your controller runs in a Web Worker built from a blob of your code: it
// can compute but cannot reach the network (the page's CSP allows
// connections to its own origin only). Every frame it receives the robot's
// observation and returns an action; one frame of latency, like a real robot.

export const DEFAULT_CODE = {
  rover: `// Rover (differential drive). Called every frame.
// obs.lidar.lidar: 180 ranges (m); ray i points at angle -π + i·2π/180
//   (0 = straight ahead, positive = left). obs.lidar.cliff[0]: down-looking
//   rangefinder, ~0.05 m on the floor, larger at a drop-off.
// obs.base: {position, orientation, linear_velocity, angular_velocity, yaw}
// obs.joints.left_wheel_joint: {position, velocity}  (rad, rad/s)
// Return {joints: {name: {velocity: rad/s} | {position: rad}}}
function control(obs, dt, memory) {
  const scan = obs.lidar.lidar, n = scan.length;
  const sector = (a0, a1) => {
    let m = Infinity;
    for (let i = 0; i < n; i++) {
      const a = -Math.PI + (i * 2 * Math.PI) / n;
      if (a >= a0 && a <= a1) m = Math.min(m, scan[i]);
    }
    return m;
  };
  const front = sector(-0.45, 0.45), left = sector(0.3, 1.4), right = sector(-1.4, -0.3);
  let l, r;
  if (obs.lidar.cliff[0] > 0.15) [l, r] = [-8, -3];          // drop-off ahead: back away
  else if (front < 0.3) [l, r] = left > right ? [-6, 6] : [6, -6]; // wall: turn to the open side
  else {
    const steer = Math.max(-3, Math.min(3, (Math.min(left, 1) - Math.min(right, 1)) * 4));
    [l, r] = [10 - steer, 10 + steer];
  }
  return { joints: { left_wheel_joint: { velocity: l }, right_wheel_joint: { velocity: r } } };
}`,
  arm: `// 5-DOF arm with a gripper. Joint targets are angles in radians
// (fingers: metres, + open / - closed). obs.camera.wrist_cam is a 32×24 depth image.
function control(obs, dt, memory) {
  memory.t = (memory.t ?? 0) + dt;
  const t = memory.t;
  return {
    joints: {
      base_yaw: { position: 0.9 * Math.sin(0.5 * t) },
      shoulder: { position: 0.5 + 0.3 * Math.sin(0.8 * t) },
      elbow: { position: 1.0 + 0.4 * Math.sin(0.8 * t + 1) },
      wrist_pitch: { position: 0.6 },
      wrist_roll: { position: Math.sin(t) },
      finger_left_joint: { position: Math.sin(2 * t) > 0 ? 0.01 : -0.015 },
      finger_right_joint: { position: Math.sin(2 * t) > 0 ? 0.01 : -0.015 },
    },
  };
}`,
  drone: `// Quadcopter. The onboard flight controller (attitude + altitude, runs
// every physics step like a real flight controller) takes setpoints:
//   {setpoint: {position: [x, y, z]}}      hold a world position (m, y = up)
//   {setpoint: {velocity: [vx, vy, vz]}}   fly at a world velocity (m/s)
// Or fly it raw: {rotors: [t0, t1, t2, t3]} thrusts in N (0 … 2.5), X layout
// [front-left, back-right, front-right, back-left]; the first two spin CCW.
// Sensors: obs.imu.imu {gyro, accel}, obs.lidar.altimeter[0], obs.camera.fpv.
function control(obs, dt, memory) {
  const p = obs.base.position;
  memory.home ??= [p[0], p[1] + 0.6, p[2]];
  memory.t = (memory.t ?? 0) + dt;
  const a = 0.4 * memory.t;
  // Climb, then circle 30 cm around the take-off point.
  return { setpoint: { position: [memory.home[0] + 0.3 * Math.cos(a), memory.home[1], memory.home[2] + 0.3 * Math.sin(a)] } };
}`,
};

const WRAPPER = `
let memory = {};
onmessage = (e) => {
  try {
    const action = control(e.data.obs, e.data.dt, memory);
    postMessage({ id: e.data.id, action });
  } catch (err) {
    postMessage({ id: e.data.id, error: String(err && err.stack || err) });
  }
};`;

/** A user controller in a sandboxed worker. */
export class Controller {
  constructor(code, onError) {
    const blob = new Blob([code, '\n', WRAPPER], { type: 'text/javascript' });
    this.url = URL.createObjectURL(blob);
    this.worker = new Worker(this.url);
    this.pending = false;
    this.latest = null;
    this.worker.onmessage = (e) => {
      this.pending = false;
      if (e.data.error) onError(e.data.error);
      else this.latest = e.data.action;
    };
    this.worker.onerror = (e) => {
      this.pending = false;
      onError(e.message || 'controller crashed');
    };
  }

  /** Send the newest observation (dropped if the last one is still being computed). */
  tick(obs, dt) {
    if (this.pending) return;
    this.pending = true;
    this.worker.postMessage({ obs, dt, id: performance.now() });
  }

  takeAction() {
    const a = this.latest;
    this.latest = null;
    return a;
  }

  stop() {
    this.worker.terminate();
    URL.revokeObjectURL(this.url);
  }
}
