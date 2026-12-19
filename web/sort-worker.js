// Back-to-front depth sort for Gaussian splats, off the main thread.
// 16-bit counting sort on view-space depth: O(n), ~5 ms for 1M splats.

let positions = null;
let bones = null; // per-splat bone index + 1 (0 = static)
let count = 0;
let depths = null;
let counts = new Uint32Array(65536);

onmessage = (e) => {
  const msg = e.data;
  if (msg.positions) {
    positions = msg.positions;
    bones = msg.bones && msg.bones.length === msg.positions.length / 3 ? msg.bones : null;
    count = positions.length / 3;
    depths = new Float32Array(count);
    return;
  }
  if (!positions || !msg.view) return;
  const v = msg.view; // column-major view matrix
  const r0 = v[2], r1 = v[6], r2 = v[10], r3 = v[14];
  let min = Infinity, max = -Infinity;
  const xf = msg.boneData; // 12 floats per bone, same layout as the GPU buffer
  for (let i = 0; i < count; i++) {
    let x = positions[3 * i], y = positions[3 * i + 1], z0 = positions[3 * i + 2];
    const b = bones && xf ? bones[i] : 0;
    if (b > 0) {
      const o = (b - 1) * 12;
      const dx = x - xf[o], dy = y - xf[o + 1], dz = z0 - xf[o + 2];
      const qx = xf[o + 8], qy = xf[o + 9], qz = xf[o + 10], qw = xf[o + 11];
      // v + 2w(q×v) + 2q×(q×v)
      const tx = 2 * (qy * dz - qz * dy), ty = 2 * (qz * dx - qx * dz), tz = 2 * (qx * dy - qy * dx);
      x = xf[o + 4] + dx + qw * tx + (qy * tz - qz * ty);
      y = xf[o + 5] + dy + qw * ty + (qz * tx - qx * tz);
      z0 = xf[o + 6] + dz + qw * tz + (qx * ty - qy * tx);
    }
    const z = r0 * x + r1 * y + r2 * z0 + r3;
    depths[i] = z;
    if (z < min) min = z;
    if (z > max) max = z;
  }
  // Ascending view z = farthest first (camera looks down -z).
  const scale = max > min ? 65535 / (max - min) : 0;
  counts.fill(0);
  const keys = new Uint16Array(count);
  for (let i = 0; i < count; i++) {
    const k = ((depths[i] - min) * scale) | 0;
    keys[i] = k;
    counts[k]++;
  }
  let sum = 0;
  for (let k = 0; k < 65536; k++) {
    const c = counts[k];
    counts[k] = sum;
    sum += c;
  }
  const order = new Uint32Array(count);
  for (let i = 0; i < count; i++) order[counts[keys[i]]++] = i;
  postMessage({ order, id: msg.id }, [order.buffer]);
};
