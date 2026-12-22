// WebGPU renderer: Gaussian splats + virtual rigid bodies with depth-correct occlusion.
//
// Frame order (three passes, two depth buffers):
//   A [sceneDepth]  proxy  — the collision boxes, depth only, pushed back 1.5
//                            voxels along the view axis. Gives the real scene a
//                            depth so virtual objects behind real surfaces are
//                            hidden (splats themselves write no depth).
//                   meshes — balls, boxes, gravity arrow (lit, depth write).
//   B [meshDepth]   meshes depth-only, then splats back-to-front (premultiplied
//                   alpha) tested against *meshes only* — testing splats against
//                   the proxy punched dark holes behind objects at grazing angles.
//   C [sceneDepth]  shadows (soft contact blobs) and the optional voxel overlay.

const CAMERA_WGSL = /* wgsl */ `
struct Camera {
  view: mat4x4f,
  proj: mat4x4f,
  viewport: vec2f,
  focal: vec2f,
  eye: vec4f,
  params: vec4f, // x: proxy depth bias (m), y: overlay alpha, z: floor height, w: grid radius (0 = off)
  inv_view_proj: mat4x4f,
  style: vec4f, // x: 0 photo, 1 toon, 2 toy; y: 1 = rearranging (glow on what is picked), z: 1 = look past what is seen from behind
  mood: vec4f, // rgb: light left from the scan, w: 0 = exactly as scanned
  lamp_rgb: array<vec4f, 4>,
  lamp_pos: array<vec4f, 4>,
};

// A colour as scanned, under other light: e = 1 is the light of the scan.
fn relit(c: vec3f, e: vec3f) -> vec3f {
  let x = pow(c, vec3f(2.2)) * e;
  return pow(x / (1.0 + 0.12 * x), vec3f(1.0 / 2.2));
}

// Game look: richer colour, flattened into a few bands, as cel shading does.
fn stylize(c: vec3f) -> vec3f {
  let l = dot(c, vec3f(0.299, 0.587, 0.114));
  var s = clamp(mix(vec3f(l), c, 1.45), vec3f(0.0), vec3f(1.0));
  // Lift the darks (scans of rooms are dim) before banding.
  s = pow(s, vec3f(0.8));
  return floor(s * 5.0 + 0.5) / 5.0;
}
@group(0) @binding(0) var<uniform> cam: Camera;

// Light on something that is not a splat (balls, robots, blocks): the lamps
// without shadows, by the formula of bonk-scene's light.rs.
fn mood_light(p: vec3f, n: vec3f) -> vec3f {
  var e = cam.mood.rgb;
  for (var i = 0u; i < 4u; i++) {
    let to = cam.lamp_pos[i].xyz - p;
    let d = max(length(to), 0.001);
    e += cam.lamp_rgb[i].rgb * max(0.25 + 0.75 * dot(n, to) / d, 0.0) * 1.6 / (0.3 + d * d);
  }
  return e;
}

fn quat_rotate(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
`;

const SPLAT_WGSL = CAMERA_WGSL + /* wgsl */ `
// bone: low 20 bits; the 12 above are the splat's normal, 0 = unknown.
struct Splat { p: vec3f, rgba: u32, ca: vec3f, bone: u32, cb: vec3f, light: u32 };
// A bone moves the splats of one scanned object (or one cloth particle):
// p' = pos + R (p - rest). Bone 0 = static scenery.
struct Bone { rest: vec4f, pos: vec4f, q: vec4f };
@group(0) @binding(3) var<storage, read> bones: array<Bone>;

fn oct_normal(v: u32) -> vec3f {
  let xy = (vec2f(f32(v & 63u), f32(v >> 6u)) - 32.0) / 31.0;
  let z = 1.0 - abs(xy.x) - abs(xy.y);
  let t = max(-z, 0.0);
  return normalize(vec3f(xy - select(vec2f(-t), vec2f(t), xy >= vec2f(0.0)), z));
}

fn quat_mat(q: vec4f) -> mat3x3f {
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  return mat3x3f(
    vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
    vec3f(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
    vec3f(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)));
}
@group(0) @binding(1) var<storage, read> splats: array<Splat>;
@group(0) @binding(2) var<storage, read> order: array<u32>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) color: vec4f,
  @location(1) uv: vec2f,
};

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var out: VOut;
  out.pos = vec4f(0.0, 0.0, 2.0, 1.0);
  let s = splats[order[ii]];
  let bone = s.bone & 0xfffffu;
  let facing = s.bone >> 20u;
  var p = s.p;
  var R = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  if (bone > 0u) {
    let b = bones[bone - 1u];
    R = quat_mat(b.q);
    p = b.pos.xyz + R * (s.p - b.rest.xyz);
  }
  if (cam.style.z > 0.5 && facing > 0u) {
    // Same limit as bonk-scene's facing.rs.
    if (dot(R * oct_normal(facing), normalize(cam.eye.xyz - p)) < -0.15) { return out; }
  }
  let c = cam.view * vec4f(p, 1.0);
  let clip = cam.proj * c;
  let d = -c.z;
  if (d < 0.01 || abs(clip.x) > 1.3 * clip.w || abs(clip.y) > 1.3 * clip.w) { return out; }
  let sigma0 = mat3x3f(
    vec3f(s.ca.x, s.ca.y, s.ca.z),
    vec3f(s.ca.y, s.cb.x, s.cb.y),
    vec3f(s.ca.z, s.cb.y, s.cb.z));
  let sigma = R * sigma0 * transpose(R);
  let J = mat3x3f(
    vec3f(cam.focal.x / d, 0.0, 0.0),
    vec3f(0.0, cam.focal.y / d, 0.0),
    vec3f(cam.focal.x * c.x / (d * d), cam.focal.y * c.y / (d * d), 0.0));
  let W = mat3x3f(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
  let T = J * W;
  let cov = T * sigma * transpose(T);
  let a = cov[0][0] + 0.3;
  let b = cov[0][1];
  let cc = cov[1][1] + 0.3;
  let mid = 0.5 * (a + cc);
  let rad = length(vec2f(0.5 * (a - cc), b));
  let l1 = mid + rad;
  let l2 = max(mid - rad, 0.1);
  var v1 = vec2f(b, l1 - a);
  if (length(v1) < 1e-6) { v1 = vec2f(1.0, 0.0); } else { v1 = normalize(v1); }
  let v2 = vec2f(-v1.y, v1.x);
  let r1 = min(sqrt(l1), 2048.0);
  let r2 = min(sqrt(l2), 2048.0);
  let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2.0 - 1.0;
  let k = 3.0;
  let px = (corner.x * r1 * v1 + corner.y * r2 * v2) * k;
  let ndc = clip.xy / clip.w + px * 2.0 / cam.viewport;
  out.pos = vec4f(ndc, clip.z / clip.w, 1.0);
  out.uv = corner * k;
  out.color = unpack4x8unorm(s.rgba);
  if (cam.mood.w > 0.5) {
    let l = unpack4x8unorm(s.light) * 4.0;
    let e = cam.mood.rgb + cam.lamp_rgb[0].rgb * l.x + cam.lamp_rgb[1].rgb * l.y
      + cam.lamp_rgb[2].rgb * l.z + cam.lamp_rgb[3].rgb * l.w;
    out.color = vec4f(relit(out.color.rgb, e), out.color.a);
  }
  if (cam.style.y > 0.5 && bone > 0u) {
    out.color = vec4f(mix(out.color.rgb, vec3f(1.0, 0.74, 0.18), 0.35), out.color.a);
  }
  return out;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  var alpha = min(0.99, in.color.a * exp(-0.5 * dot(in.uv, in.uv)));
  var rgb = in.color.rgb;
  if (cam.style.x > 0.5) {
    // Toon: flat colour bands and a crisper disc edge.
    rgb = stylize(rgb);
    alpha = select(0.0, min(0.99, in.color.a), dot(in.uv, in.uv) < 4.0);
  }
  if (alpha < 1.0 / 255.0) { discard; }
  return vec4f(rgb * alpha, alpha);
}
`;

// Backdrop: a soft studio gradient and an endless floor grid at the scan's
// floor height (ray-cast per pixel, so it writes true depth). Scanned floor
// splats paint over it; past the scan's edge the grid keeps you oriented.
const BACKDROP_WGSL = CAMERA_WGSL + /* wgsl */ `
struct VOut { @builtin(position) pos: vec4f, @location(0) ndc: vec2f };
struct FOut { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 };

@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)) * 2.0 - 1.0;
  var out: VOut;
  out.pos = vec4f(xy, 1.0, 1.0);
  out.ndc = xy;
  return out;
}

fn grid_line(p: vec2f, step: f32, width: f32) -> f32 {
  let g = p / step;
  let w = fwidth(g) * width;
  let d = abs(fract(g - 0.5) - 0.5);
  return 1.0 - min(min(d.x / max(w.x, 1e-5), d.y / max(w.y, 1e-5)), 1.0);
}

@fragment fn fs(in: VOut) -> FOut {
  let near = cam.inv_view_proj * vec4f(in.ndc, 0.0, 1.0);
  let far = cam.inv_view_proj * vec4f(in.ndc, 1.0, 1.0);
  let o = near.xyz / near.w;
  let dir = normalize(far.xyz / far.w - o);
  // Studio sky: lighter towards the horizon, deep below it.
  let h = dir.y;
  var c = mix(vec3f(0.16, 0.17, 0.215), vec3f(0.07, 0.075, 0.1), smoothstep(0.0, 0.8, h));
  c = mix(c, vec3f(0.06, 0.064, 0.08), smoothstep(0.0, -0.4, h));
  var out: FOut;
  out.depth = 1.0;
  let radius = cam.params.w;
  // Grid lines need derivatives in uniform control flow: compute them for every pixel.
  let t = (cam.params.z - o.y) / select(dir.y, -1e-4, abs(dir.y) < 1e-4);
  let p = o + dir * t;
  let minor = grid_line(p.xz, 0.1, 1.0) * 0.35;
  let major = grid_line(p.xz, 1.0, 1.6);
  if (radius > 0.0 && t > 0.0) {
    let r = length(p.xz - cam.eye.xz);
    let fade = exp(-r / radius);
    c = mix(c, vec3f(0.11, 0.115, 0.14), 0.9 * fade);
    c = c + vec3f(0.6, 0.65, 0.75) * max(minor, major) * fade * 0.55;
    let clip = cam.proj * cam.view * vec4f(p, 1.0);
    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
  }
  out.color = vec4f(c, 1.0);
  return out;
}
`;

// Toy: the scan as chunky blocks, cel-lit, with dark edges. Each block rides
// its bone (a scanned object's or a cloth particle's), like the splats do.
const TOY_WGSL = CAMERA_WGSL + /* wgsl */ `
struct Block { c: vec3f, half: f32, rgb: vec3f, bone: f32 };
struct Bone { rest: vec4f, pos: vec4f, q: vec4f };
@group(0) @binding(1) var<storage, read> blocks: array<Block>;
@group(0) @binding(2) var<storage, read> bones: array<Bone>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) normal: vec3f,
  @location(1) color: vec3f,
  @location(2) local: vec3f,
  @location(3) world: vec3f,
  @location(4) @interpolate(flat) loose: f32,
};

@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @builtin(instance_index) ii: u32) -> VOut {
  let b = blocks[ii];
  var w = b.c + p * b.half * 0.98;
  var nn = n;
  let bi = u32(b.bone);
  if (bi > 0u) {
    let bone = bones[bi - 1u];
    w = bone.pos.xyz + quat_rotate(bone.q, w - bone.rest.xyz);
    nn = quat_rotate(bone.q, n);
  }
  var out: VOut;
  out.pos = cam.proj * cam.view * vec4f(w, 1.0);
  out.normal = nn;
  // The room is calm clay; the things you can knock about keep their colour.
  let c = stylize(b.rgb);
  let loose = select(0.0, 1.0, bi > 0u);
  out.color = mix(mix(c, vec3f(0.93, 0.90, 0.86), 0.45), c, loose);
  out.local = p;
  out.world = w;
  out.loose = loose;
  return out;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let n = normalize(in.normal);
  let l = normalize(vec3f(0.45, 1.0, 0.3));
  // Two-band key light, sky fill from above, warm bounce from below.
  let d = max(dot(n, l), 0.0);
  let band = select(0.55, 1.0, d > 0.35);
  let sky = 0.25 + 0.15 * n.y;
  var c = in.color * (0.45 * band + sky + 0.12);
  // Dark edge where two of the local coordinates reach the cube's rim.
  let a = abs(in.local);
  let rim = a.x + a.y + a.z - max(a.x, max(a.y, a.z)) - min(a.x, min(a.y, a.z));
  c = c * select(1.0, 0.62, rim > 0.86);
  // Loose things glow Bonk-orange at their silhouette.
  let v = normalize(cam.eye.xyz - in.world);
  let fres = pow(1.0 - max(dot(n, v), 0.0), 2.5);
  c = c + in.loose * fres * vec3f(1.0, 0.55, 0.12) * 0.55;
  if (cam.mood.w > 0.5) { c = relit(c, mood_light(in.world, n)); }
  return vec4f(c, 1.0);
}
`;

const MESH_WGSL = CAMERA_WGSL + /* wgsl */ `
struct Inst { a: vec4f, b: vec4f, q: vec4f, color: vec4f }; // a: pos+kind, b: half+shadow_y
@group(0) @binding(1) var<storage, read> insts: array<Inst>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) normal: vec3f,
  @location(1) color: vec4f,
  @location(2) local: vec3f,
  @location(3) world: vec3f,
  @location(4) @interpolate(flat) kind: f32,
};

override KIND: f32 = 0.0;

@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @builtin(instance_index) ii: u32) -> VOut {
  var out: VOut;
  let inst = insts[ii];
  if (abs(inst.a.w - KIND) > 0.5) { out.pos = vec4f(0.0, 0.0, 2.0, 1.0); return out; }
  let w = inst.a.xyz + quat_rotate(inst.q, p * inst.b.xyz);
  out.world = w;
  out.pos = cam.proj * cam.view * vec4f(w, 1.0);
  out.normal = quat_rotate(inst.q, n);
  out.color = inst.color;
  out.local = p;
  out.kind = inst.a.w;
  return out;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let n = normalize(in.normal);
  let l = normalize(vec3f(0.35, 1.0, 0.45));
  let v = normalize(cam.eye.xyz - in.world);
  var base = in.color.rgb;
  if (in.kind < 0.5 && abs(in.local.y) < 0.18) { base = base * 0.35; } // stripe so rolling is visible
  if (in.kind < 0.5 && abs(in.local.x) < 0.12) { base = mix(base, vec3f(1.0), 0.6); }
  if (abs(in.kind - 2.0) < 0.5) { return vec4f(base, 1.0); } // gravity arrow: unlit
  let diff = max(dot(n, l), 0.0);
  let sky = 0.5 + 0.5 * n.y;
  let spec = pow(max(dot(reflect(-l, n), v), 0.0), 40.0) * 0.35;
  let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.15;
  var c = base * (0.28 + 0.22 * sky + 0.62 * diff) + vec3f(spec + rim);
  if (cam.mood.w > 0.5) { c = relit(c, mood_light(in.world, n)); }
  return vec4f(c, 1.0);
}
`;

const PROXY_WGSL = CAMERA_WGSL + /* wgsl */ `
struct Box { c: vec3f, _p: f32, h: vec3f, _q: f32 };
@group(0) @binding(1) var<storage, read> boxes: array<Box>;
struct VOut { @builtin(position) pos: vec4f, @location(0) n: vec3f };

@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @builtin(instance_index) ii: u32) -> VOut {
  let b = boxes[ii];
  var v = cam.view * vec4f(b.c + p * b.h, 1.0);
  v.z -= cam.params.x; // push the proxy behind the splat surface it stands for
  var out: VOut;
  out.pos = cam.proj * v;
  out.n = n;
  return out;
}

@fragment fn fs_depth() -> @location(0) vec4f { return vec4f(0.0); }

@vertex fn vs_overlay(@location(0) p: vec3f, @location(1) n: vec3f, @builtin(instance_index) ii: u32) -> VOut {
  let b = boxes[ii];
  var out: VOut;
  out.pos = cam.proj * cam.view * vec4f(b.c + p * (b.h + vec3f(0.001)), 1.0);
  out.n = n;
  return out;
}

@fragment fn fs_overlay(in: VOut) -> @location(0) vec4f {
  let shade = 0.6 + 0.4 * abs(dot(normalize(in.n), normalize(vec3f(0.3, 1.0, 0.5))));
  let a = cam.params.y;
  return vec4f(vec3f(0.15, 0.85, 1.0) * shade * a, a);
}
`;

const SHADOW_WGSL = CAMERA_WGSL + /* wgsl */ `
struct Inst { a: vec4f, b: vec4f, q: vec4f, color: vec4f };
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) strength: f32 };

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var out: VOut;
  let inst = insts[ii];
  let ground = inst.b.w;
  out.pos = vec4f(0.0, 0.0, 2.0, 1.0);
  if (ground < -1e8) { return out; }
  let r = max(max(inst.b.x, inst.b.y), inst.b.z);
  let height = max(inst.a.y - ground - r, 0.0);
  let radius = r * 1.25 + height * 0.35;
  let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2.0 - 1.0;
  let w = vec3f(inst.a.x + corner.x * radius, ground + 0.002, inst.a.z + corner.y * radius);
  var v = cam.view * vec4f(w, 1.0);
  v.z += 0.004; // nudge towards the camera so the blob wins against the proxy
  out.pos = cam.proj * v;
  out.uv = corner;
  out.strength = 0.55 * clamp(1.0 - height / (6.0 * r + 0.3), 0.0, 1.0);
  return out;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let d = length(in.uv);
  let a = in.strength * (1.0 - smoothstep(0.25, 1.0, d));
  return vec4f(0.0, 0.0, 0.0, a);
}
`;

function sphereMesh(seg = 20, rings = 14) {
  const v = [];
  const idx = [];
  for (let r = 0; r <= rings; r++) {
    const th = (r / rings) * Math.PI;
    for (let s = 0; s <= seg; s++) {
      const ph = (s / seg) * 2 * Math.PI;
      const x = Math.sin(th) * Math.cos(ph), y = Math.cos(th), z = Math.sin(th) * Math.sin(ph);
      v.push(x, y, z, x, y, z);
    }
  }
  for (let r = 0; r < rings; r++)
    for (let s = 0; s < seg; s++) {
      const a = r * (seg + 1) + s, b = a + seg + 1;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
  return { vertices: new Float32Array(v), indices: new Uint32Array(idx) };
}

function boxMesh() {
  const v = [];
  const idx = [];
  const faces = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  ];
  for (const [n, u, w] of faces) {
    const base = v.length / 6;
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      v.push(n[0] + a * u[0] + b * w[0], n[1] + a * u[1] + b * w[1], n[2] + a * u[2] + b * w[2], ...n);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return { vertices: new Float32Array(v), indices: new Uint32Array(idx) };
}

/** Unit cylinder along Y: radius 1, y in [−1, 1], with caps. */
function cylinderMesh(seg = 24) {
  const v = [];
  const idx = [];
  for (let s = 0; s <= seg; s++) {
    const a = (s / seg) * 2 * Math.PI;
    const x = Math.cos(a), z = Math.sin(a);
    v.push(x, -1, z, x, 0, z, x, 1, z, x, 0, z);
  }
  for (let s = 0; s < seg; s++) {
    const a = s * 2, b = (s + 1) * 2;
    idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  for (const y of [-1, 1]) {
    const c = v.length / 6;
    v.push(0, y, 0, 0, y, 0);
    for (let s = 0; s <= seg; s++) {
      const a = (s / seg) * 2 * Math.PI;
      v.push(Math.cos(a), y, Math.sin(a), 0, y, 0);
    }
    for (let s = 0; s < seg; s++) idx.push(c, c + 1 + s, c + 2 + s);
  }
  return { vertices: new Float32Array(v), indices: new Uint32Array(idx) };
}

/** Unit arrow along +Y from 0 to 1 (shaft radius 1, head radius 2.6 in local units). */
function arrowMesh(seg = 18) {
  const v = [];
  const idx = [];
  const ring = (y, r, ny) => {
    const base = v.length / 6;
    for (let s = 0; s <= seg; s++) {
      const a = (s / seg) * 2 * Math.PI;
      const x = Math.cos(a), z = Math.sin(a);
      const nl = Math.hypot(1, ny);
      v.push(x * r, y, z * r, x / nl, ny / nl, z / nl);
    }
    return base;
  };
  const strip = (a, b) => {
    for (let s = 0; s < seg; s++) idx.push(a + s, b + s, a + s + 1, b + s, b + s + 1, a + s + 1);
  };
  strip(ring(0, 1, 0), ring(0.72, 1, 0));
  strip(ring(0.72, 2.6, 0.4), ring(1.0, 0.001, 0.4));
  return { vertices: new Float32Array(v), indices: new Uint32Array(idx) };
}

/** Column-major 4×4 helpers for the backdrop's inverse view-projection. */
function mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
  return o;
}

function invert(m) {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  const i = det ? 1 / det : 0;
  return new Float32Array([
    (a11 * b11 - a12 * b10 + a13 * b09) * i, (a02 * b10 - a01 * b11 - a03 * b09) * i,
    (a31 * b05 - a32 * b04 + a33 * b03) * i, (a22 * b04 - a21 * b05 - a23 * b03) * i,
    (a12 * b08 - a10 * b11 - a13 * b07) * i, (a00 * b11 - a02 * b08 + a03 * b07) * i,
    (a32 * b02 - a30 * b05 - a33 * b01) * i, (a20 * b05 - a22 * b02 + a23 * b01) * i,
    (a10 * b10 - a11 * b08 + a13 * b06) * i, (a01 * b08 - a00 * b10 - a03 * b06) * i,
    (a30 * b04 - a31 * b02 + a33 * b00) * i, (a21 * b02 - a20 * b04 - a23 * b00) * i,
    (a11 * b07 - a10 * b09 - a12 * b06) * i, (a00 * b09 - a01 * b07 + a02 * b06) * i,
    (a31 * b01 - a30 * b03 - a32 * b00) * i, (a20 * b03 - a21 * b01 + a22 * b00) * i,
  ]);
}

export class Renderer {
  static async create(canvas) {
    if (!navigator.gpu) throw new Error('WebGPU is not available in this browser (try Chrome or Edge 113+).');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter found.');
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize },
    });
    return new Renderer(canvas, device, adapter);
  }

  constructor(canvas, device, adapter) {
    this.canvas = canvas;
    this.device = device;
    this.adapterInfo = adapter.info || {};
    this.ctx = canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.splatCount = 0;
    this.instanceCount = 0;
    this.boxCount = 0;
    this.showVoxels = false;
    this.voxelSize = 0.02;
    this.arrow = null;
    this.floorY = 0;
    this.gridRadius = 0;
    this.style = 0; // 0 photo, 1 toon, 2 toy
    this.arranging = false;
    this.inside = false;
    this.mood = null; // { ambient: rgb, lamps: [{ at, rgb }] }, or null = as scanned
    this.blockCount = 0;

    this.camBuf = device.createBuffer({ size: 400, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.instBuf = this.#storage(16 * 4 * 16);
    this.boxBuf = this.#storage(32);
    this.splatBuf = this.#storage(48);
    this.orderBuf = this.#storage(4);
    this.boneBuf = this.#storage(48);
    this.blockBuf = this.#storage(32);

    this.meshes = {
      sphere: this.#mesh(sphereMesh()),
      box: this.#mesh(boxMesh()),
      arrow: this.#mesh(arrowMesh()),
      cylinder: this.#mesh(cylinderMesh()),
    };
    this.#pipelines();
    this.#rebindAll();
  }

  #storage(size) {
    return this.device.createBuffer({ size: Math.max(64, size), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  }

  #mesh({ vertices, indices }) {
    const d = this.device;
    const vb = d.createBuffer({ size: vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(vb, 0, vertices);
    const ib = d.createBuffer({ size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(ib, 0, indices);
    return { vb, ib, count: indices.length };
  }

  #pipelines() {
    const d = this.device;
    const depth = (write, compare = 'less') => ({ format: 'depth24plus', depthWriteEnabled: write, depthCompare: compare });
    const vertexLayout = [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }] }];
    const premul = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
    const straight = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };

    const splat = d.createShaderModule({ code: SPLAT_WGSL });
    this.splatPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: splat, entryPoint: 'vs' },
      fragment: { module: splat, entryPoint: 'fs', targets: [{ format: this.format, blend: premul }] },
      primitive: { topology: 'triangle-strip' },
      depthStencil: depth(false),
    });

    const mesh = d.createShaderModule({ code: MESH_WGSL });
    const meshPipe = (kind) =>
      d.createRenderPipeline({
        layout: 'auto',
        vertex: { module: mesh, entryPoint: 'vs', buffers: vertexLayout, constants: { KIND: kind } },
        fragment: { module: mesh, entryPoint: 'fs', targets: [{ format: this.format }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: depth(true),
      });
    this.ballPipe = meshPipe(0);
    this.boxPipe = meshPipe(1);
    this.arrowPipe = meshPipe(2);
    this.cylPipe = meshPipe(3);
    const meshDepthPipe = (kind) =>
      d.createRenderPipeline({
        layout: 'auto',
        vertex: { module: mesh, entryPoint: 'vs', buffers: vertexLayout, constants: { KIND: kind } },
        fragment: { module: mesh, entryPoint: 'fs', targets: [{ format: this.format, writeMask: 0 }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: depth(true),
      });
    this.ballDepthPipe = meshDepthPipe(0);
    this.boxDepthPipe = meshDepthPipe(1);
    this.arrowDepthPipe = meshDepthPipe(2);
    this.cylDepthPipe = meshDepthPipe(3);

    const proxy = d.createShaderModule({ code: PROXY_WGSL });
    this.proxyPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: proxy, entryPoint: 'vs', buffers: vertexLayout },
      fragment: { module: proxy, entryPoint: 'fs_depth', targets: [{ format: this.format, writeMask: 0 }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: depth(true),
    });
    this.overlayPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: proxy, entryPoint: 'vs_overlay', buffers: vertexLayout },
      fragment: { module: proxy, entryPoint: 'fs_overlay', targets: [{ format: this.format, blend: premul }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: depth(false, 'always'),
    });

    const toy = d.createShaderModule({ code: TOY_WGSL });
    this.toyPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: toy, entryPoint: 'vs', buffers: vertexLayout },
      fragment: { module: toy, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: depth(true),
    });

    const backdrop = d.createShaderModule({ code: BACKDROP_WGSL });
    this.backdropPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: backdrop, entryPoint: 'vs' },
      fragment: { module: backdrop, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
      depthStencil: depth(true, 'always'),
    });

    const shadow = d.createShaderModule({ code: SHADOW_WGSL });
    this.shadowPipe = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: shadow, entryPoint: 'vs' },
      fragment: { module: shadow, entryPoint: 'fs', targets: [{ format: this.format, blend: straight }] },
      primitive: { topology: 'triangle-strip' },
      depthStencil: depth(false),
    });
  }

  #bind(pipe, buf) {
    return this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        ...(buf ? [{ binding: 1, resource: { buffer: buf } }] : []),
      ],
    });
  }

  #rebindAll() {
    this.splatBG = this.device.createBindGroup({
      layout: this.splatPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.splatBuf } },
        { binding: 2, resource: { buffer: this.orderBuf } },
        { binding: 3, resource: { buffer: this.boneBuf } },
      ],
    });
    this.backdropBG = this.#bind(this.backdropPipe, null);
    this.toyBG = this.device.createBindGroup({
      layout: this.toyPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.blockBuf } },
        { binding: 2, resource: { buffer: this.boneBuf } },
      ],
    });
    this.ballBG = this.#bind(this.ballPipe, this.instBuf);
    this.boxBG = this.#bind(this.boxPipe, this.instBuf);
    this.ballDepthBG = this.#bind(this.ballDepthPipe, this.instBuf);
    this.boxDepthBG = this.#bind(this.boxDepthPipe, this.instBuf);
    this.cylBG = this.#bind(this.cylPipe, this.instBuf);
    this.cylDepthBG = this.#bind(this.cylDepthPipe, this.instBuf);
    this.shadowBG = this.#bind(this.shadowPipe, this.instBuf);
    this.proxyBG = this.#bind(this.proxyPipe, this.boxBuf);
    this.overlayBG = this.#bind(this.overlayPipe, this.boxBuf);
    if (this.arrowBuf) {
      this.arrowBG = this.#bind(this.arrowPipe, this.arrowBuf);
      this.arrowDepthBG = this.#bind(this.arrowDepthPipe, this.arrowBuf);
    }
  }

  /** words: Uint32Array, 12 words per splat (see bonk-web). */
  setSplats(words) {
    this.splatCount = words.length / 12;
    // A live scan re-uploads a growing cloud every fraction of a second: grow the GPU
    // buffers geometrically and reuse them, instead of reallocating each time.
    let rebind = false;
    if (words.byteLength > this.splatBuf.size) {
      this.splatBuf.destroy();
      this.splatBuf = this.#storage(Math.ceil(words.byteLength * 1.5 / 48) * 48);
      rebind = true;
    }
    if (this.splatCount * 4 > this.orderBuf.size) {
      this.orderBuf.destroy();
      this.orderBuf = this.#storage(Math.ceil(this.splatCount * 1.5) * 4);
      rebind = true;
    }
    if (words.byteLength) this.device.queue.writeBuffer(this.splatBuf, 0, words);
    const identity = new Uint32Array(this.splatCount);
    for (let i = 0; i < identity.length; i++) identity[i] = i;
    if (identity.length) this.device.queue.writeBuffer(this.orderBuf, 0, identity);
    if (rebind) this.#rebindAll();
  }

  /** bones: Float32Array, 12 floats each ([rest xyz 0, pos xyz 0, q xyzw]). */
  setBones(f32) {
    if (!f32.length) return;
    if (f32.byteLength > this.boneBuf.size) {
      this.boneBuf.destroy();
      this.boneBuf = this.#storage(f32.byteLength);
      this.#rebindAll();
    }
    this.device.queue.writeBuffer(this.boneBuf, 0, f32);
  }

  setOrder(order) {
    if (order.length === this.splatCount) this.device.queue.writeBuffer(this.orderBuf, 0, order);
  }

  /** boxes: Float32Array of [cx cy cz hx hy hz]*. */
  setColliderBoxes(boxes, voxelSize) {
    this.voxelSize = voxelSize;
    this.boxCount = boxes.length / 6;
    const padded = new Float32Array(this.boxCount * 8);
    for (let i = 0; i < this.boxCount; i++) {
      padded.set(boxes.subarray(i * 6, i * 6 + 3), i * 8);
      padded.set(boxes.subarray(i * 6 + 3, i * 6 + 6), i * 8 + 4);
    }
    this.boxBuf.destroy();
    this.boxBuf = this.#storage(padded.byteLength);
    this.device.queue.writeBuffer(this.boxBuf, 0, padded);
    this.#rebindAll();
  }

  /** Look: 'photo' (splats as scanned), 'toon' (flat colour bands), 'toy' (blocks). */
  setStyle(name) {
    this.style = { photo: 0, toon: 1, toy: 2 }[name] ?? 0;
  }

  /** Toy blocks: Float32Array of [cx cy cz half r g b bone]* (see Playground::toy_blocks). */
  setBlocks(f32) {
    this.blockCount = f32.length / 8;
    if (f32.byteLength > this.blockBuf.size) {
      this.blockBuf.destroy();
      this.blockBuf = this.#storage(f32.byteLength);
      this.#rebindAll();
    }
    if (f32.byteLength) this.device.queue.writeBuffer(this.blockBuf, 0, f32);
  }

  /** Floor grid at height `y` (world, +Y up), fading out over `radius` metres; radius 0 hides it. */
  setFloor(y, radius) {
    this.floorY = y;
    this.gridRadius = radius;
  }

  /** Gravity arrow: base point, direction (unit), length, radius. */
  setArrow(base, dir, length, radius) {
    if (!base) {
      this.arrow = null;
      return;
    }
    // Quaternion taking +Y to dir.
    const [x, y, z] = dir;
    let q;
    if (y < -0.99999) q = [1, 0, 0, 0];
    else {
      const w = 1 + y;
      const l = Math.hypot(z, 0, -x, w);
      q = [z / l, 0, -x / l, w / l];
    }
    const data = new Float32Array([...base, 2, radius, length, radius, -1e9, ...q, 1.0, 0.74, 0.18, 1]);
    if (!this.arrowBuf) this.arrowBuf = this.#storage(64);
    this.device.queue.writeBuffer(this.arrowBuf, 0, data);
    this.arrowBG = this.#bind(this.arrowPipe, this.arrowBuf);
    this.arrowDepthBG = this.#bind(this.arrowDepthPipe, this.arrowBuf);
    this.arrow = true;
  }

  setInstances(f32) {
    this.instanceCount = f32.length / 16;
    if (f32.byteLength > this.instBuf.size) {
      this.instBuf.destroy();
      this.instBuf = this.#storage(f32.byteLength * 2);
      this.#rebindAll();
    }
    if (f32.byteLength) this.device.queue.writeBuffer(this.instBuf, 0, f32);
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h || !this.depthTex) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.depthTex?.destroy();
      this.meshDepthTex?.destroy();
      const tex = () => this.device.createTexture({ size: [w, h], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
      this.depthTex = tex();
      this.meshDepthTex = tex();
    }
  }

  render(camera) {
    this.resize();
    const { width: w, height: h } = this.canvas;
    const view = camera.view();
    const proj = camera.proj(w / h);
    const fy = h / (2 * Math.tan(camera.fovy / 2));
    const u = new Float32Array(100);
    u.set(view, 0);
    u.set(proj, 16);
    u.set([w, h, fy, fy], 32);
    u.set([...camera.eye, 1], 36);
    u.set([1.5 * this.voxelSize, this.showVoxels ? 0.28 : 0, this.floorY, this.gridRadius], 40);
    u.set(invert(mul(proj, view)), 44);
    u.set([this.style, this.arranging ? 1 : 0, this.inside ? 1 : 0, 0], 60);
    if (this.mood) {
      u.set([...this.mood.ambient, 1], 64);
      this.mood.lamps.slice(0, 4).forEach(({ at, rgb }, i) => {
        u.set(rgb, 68 + 4 * i);
        u.set(at, 84 + 4 * i);
      });
    }
    this.device.queue.writeBuffer(this.camBuf, 0, u);

    const enc = this.device.createCommandEncoder();
    const colorView = this.ctx.getCurrentTexture().createView();
    const begin = (clearColor, depthTex, clearDepth) =>
      enc.beginRenderPass({
        colorAttachments: [{ view: colorView, clearValue: { r: 0.055, g: 0.06, b: 0.075, a: 1 }, loadOp: clearColor ? 'clear' : 'load', storeOp: 'store' }],
        depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1, depthLoadOp: clearDepth ? 'clear' : 'load', depthStoreOp: 'store' },
      });
    let pass;
    const drawMesh = (pipe, bg, mesh, n) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.setVertexBuffer(0, mesh.vb);
      pass.setIndexBuffer(mesh.ib, 'uint32');
      pass.drawIndexed(mesh.count, n);
    };
    // A: proxy depth + lit meshes, occluded by the real scene.
    pass = begin(true, this.depthTex, true);
    pass.setPipeline(this.backdropPipe);
    pass.setBindGroup(0, this.backdropBG);
    pass.draw(3);
    const toy = this.style === 2 && this.blockCount > 0;
    if (toy) drawMesh(this.toyPipe, this.toyBG, this.meshes.box, this.blockCount);
    else if (this.boxCount) drawMesh(this.proxyPipe, this.proxyBG, this.meshes.box, this.boxCount);
    if (this.instanceCount) {
      drawMesh(this.ballPipe, this.ballBG, this.meshes.sphere, this.instanceCount);
      drawMesh(this.boxPipe, this.boxBG, this.meshes.box, this.instanceCount);
      drawMesh(this.cylPipe, this.cylBG, this.meshes.cylinder, this.instanceCount);
    }
    if (this.arrow) drawMesh(this.arrowPipe, this.arrowBG, this.meshes.arrow, 1);
    pass.end();
    // B: splats, occluded only by virtual meshes in front of them.
    pass = begin(false, this.meshDepthTex, true);
    if (this.instanceCount) {
      drawMesh(this.ballDepthPipe, this.ballDepthBG, this.meshes.sphere, this.instanceCount);
      drawMesh(this.boxDepthPipe, this.boxDepthBG, this.meshes.box, this.instanceCount);
      drawMesh(this.cylDepthPipe, this.cylDepthBG, this.meshes.cylinder, this.instanceCount);
    }
    if (this.arrow) drawMesh(this.arrowDepthPipe, this.arrowDepthBG, this.meshes.arrow, 1);
    if (this.splatCount && !toy) {
      pass.setPipeline(this.splatPipe);
      pass.setBindGroup(0, this.splatBG);
      pass.draw(4, this.splatCount);
    }
    pass.end();
    // C: contact shadows and the voxel overlay against the full scene depth.
    pass = begin(false, this.depthTex, false);
    if (this.instanceCount) {
      pass.setPipeline(this.shadowPipe);
      pass.setBindGroup(0, this.shadowBG);
      pass.draw(4, this.instanceCount);
    }
    if (this.showVoxels && this.boxCount) drawMesh(this.overlayPipe, this.overlayBG, this.meshes.box, this.boxCount);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
