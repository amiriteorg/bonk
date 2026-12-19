// Orbit camera + the few matrix helpers the renderer needs (column-major, WebGPU clip z in [0, 1]).

export function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = far / (near - far);
  m[11] = -1;
  m[14] = (near * far) / (near - far);
  return m;
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export function lookAt(eye, target, up) {
  const z = norm(sub(eye, target));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}

export class OrbitCamera {
  constructor() {
    this.target = [0, 0.75, -0.3];
    this.yaw = 0.35;
    this.pitch = 0.55;
    this.distance = 1.6;
    this.fovy = (50 * Math.PI) / 180;
    this.near = 0.01;
    this.far = 200;
    this.version = 0;
  }

  /** Frame a box so it fits the view — in portrait (phones) too, where the width is the limit. */
  frame(min, max, aspect = 16 / 10) {
    this.target = [(min[0] + max[0]) / 2, min[1] + (max[1] - min[1]) * 0.4, (min[2] + max[2]) / 2];
    const r = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2;
    const tanY = Math.tan(this.fovy / 2);
    const tan = Math.min(tanY, tanY * aspect);
    this.distance = Math.max(0.3, (r * 0.78) / tan);
    this.yaw = 0.35;
    this.pitch = 0.62;
    this.version++;
  }

  get eye() {
    const cp = Math.cos(this.pitch);
    return [
      this.target[0] + this.distance * cp * Math.sin(this.yaw),
      this.target[1] + this.distance * Math.sin(this.pitch),
      this.target[2] + this.distance * cp * Math.cos(this.yaw),
    ];
  }

  orbit(dx, dy) {
    this.yaw -= dx * 0.006;
    this.pitch = Math.min(1.5, Math.max(-1.2, this.pitch + dy * 0.006));
    this.version++;
  }

  zoom(factor) {
    this.distance = Math.min(50, Math.max(0.08, this.distance * factor));
    this.version++;
  }

  pan(dx, dy) {
    const v = this.view();
    const s = this.distance * 0.0015;
    for (let i = 0; i < 3; i++) this.target[i] += (-dx * v[i * 4] + dy * v[i * 4 + 1]) * s;
    this.version++;
  }

  view() {
    return lookAt(this.eye, this.target, [0, 1, 0]);
  }

  proj(aspect) {
    return perspective(this.fovy, aspect, this.near, this.far);
  }

  /** World-space ray through a pixel (CSS px, origin top-left). */
  ray(px, py, width, height) {
    const v = this.view();
    const t = Math.tan(this.fovy / 2);
    const aspect = width / height;
    const x = ((2 * px) / width - 1) * t * aspect;
    const y = (1 - (2 * py) / height) * t;
    // Camera basis = rows of the rotation part of the view matrix.
    const right = [v[0], v[4], v[8]];
    const up = [v[1], v[5], v[9]];
    const back = [v[2], v[6], v[10]];
    const d = norm([
      right[0] * x + up[0] * y - back[0],
      right[1] * x + up[1] * y - back[1],
      right[2] * x + up[2] * y - back[2],
    ]);
    return { origin: this.eye, dir: d };
  }

  /** Project a world point to CSS pixels (null if behind the camera). */
  project(p, width, height) {
    const v = this.view();
    const m = this.proj(width / height);
    const vx = v[0] * p[0] + v[4] * p[1] + v[8] * p[2] + v[12];
    const vy = v[1] * p[0] + v[5] * p[1] + v[9] * p[2] + v[13];
    const vz = v[2] * p[0] + v[6] * p[1] + v[10] * p[2] + v[14];
    if (vz > -this.near) return null;
    const cx = m[0] * vx, cy = m[5] * vy, cw = -vz;
    return [((cx / cw + 1) / 2) * width, ((1 - cy / cw) / 2) * height];
  }
}
