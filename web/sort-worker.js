// Back-to-front depth sort for Gaussian splats, off the main thread.
// 16-bit counting sort on view-space depth: O(n), ~5 ms for 1M splats.

let positions = null;
let count = 0;
let depths = null;
let counts = new Uint32Array(65536);

onmessage = (e) => {
  const msg = e.data;
  if (msg.positions) {
    positions = msg.positions;
    count = positions.length / 3;
    depths = new Float32Array(count);
    return;
  }
  if (!positions || !msg.view) return;
  const v = msg.view; // column-major view matrix
  const r0 = v[2], r1 = v[6], r2 = v[10], r3 = v[14];
  let min = Infinity, max = -Infinity;
  for (let i = 0; i < count; i++) {
    const z = r0 * positions[3 * i] + r1 * positions[3 * i + 1] + r2 * positions[3 * i + 2] + r3;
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
