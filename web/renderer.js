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
  params: vec4f, // x: proxy depth bias (m), y: overlay alpha
};
@group(0) @binding(0) var<uniform> cam: Camera;

fn quat_rotate(q: vec4f, v: vec3f) -> vec3f {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}
`;

const SPLAT_WGSL = CAMERA_WGSL + /* wgsl */ `
struct Splat { p: vec3f, rgba: u32, ca: vec3f, bone: u32, cb: vec3f, _b: u32 };
// A bone moves the splats of one scanned object (or one cloth particle):
// p' = pos + R (p - rest). Bone 0 = static scenery.
struct Bone { rest: vec4f, pos: vec4f, q: vec4f };
@group(0) @binding(3) var<storage, read> bones: array<Bone>;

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
  var p = s.p;
  var R = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  if (s.bone > 0u) {
    let b = bones[s.bone - 1u];
    R = quat_mat(b.q);
    p = b.pos.xyz + R * (s.p - b.rest.xyz);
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
  return out;
}

@fragment fn fs(in: VOut) -> @location(0) vec4f {
  let alpha = min(0.99, in.color.a * exp(-0.5 * dot(in.uv, in.uv)));
  if (alpha < 1.0 / 255.0) { discard; }
  return vec4f(in.color.rgb * alpha, alpha);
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
  let c = base * (0.28 + 0.22 * sky + 0.62 * diff) + vec3f(spec + rim);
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

    this.camBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.instBuf = this.#storage(16 * 4 * 16);
    this.boxBuf = this.#storage(32);
    this.splatBuf = this.#storage(48);
    this.orderBuf = this.#storage(4);
    this.boneBuf = this.#storage(48);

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
    this.splatBuf.destroy();
    this.splatBuf = this.#storage(words.byteLength);
    this.device.queue.writeBuffer(this.splatBuf, 0, words);
    this.orderBuf.destroy();
    this.orderBuf = this.#storage(this.splatCount * 4);
    const identity = new Uint32Array(this.splatCount);
    for (let i = 0; i < identity.length; i++) identity[i] = i;
    this.device.queue.writeBuffer(this.orderBuf, 0, identity);
    this.#rebindAll();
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
    const u = new Float32Array(64);
    u.set(view, 0);
    u.set(proj, 16);
    u.set([w, h, fy, fy], 32);
    u.set([...camera.eye, 1], 36);
    u.set([1.5 * this.voxelSize, this.showVoxels ? 0.28 : 0, 0, 0], 40);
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
    if (this.boxCount) drawMesh(this.proxyPipe, this.proxyBG, this.meshes.box, this.boxCount);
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
    if (this.splatCount) {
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
