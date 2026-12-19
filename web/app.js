// Bonk playground: input, UI and the frame loop. Physics and scene
// logic live in Rust (pkg/bonk_web.js); the GPU work lives in renderer.js.

import init, { Playground, material_names, category_names } from './pkg/bonk_web.js';
import { Renderer } from './renderer.js';
import { OrbitCamera } from './camera.js';
import { Controller, DEFAULT_CODE } from './robots.js';

const $ = (id) => document.getElementById(id);
const canvas = $('view');
const params = new URLSearchParams(location.search);

const state = {
  pg: null,
  name: '',
  tool: 'ball',
  paused: false,
  dominoStart: null,
  robots: [], // {id, kind, controller, code}
  selected: -1,
  showLidar: false,
  keys: new Set(),
  arMode: false,
  planePoints: null,
  fps: 0,
  physicsMs: 0,
  steps: 0,
  sortPending: false,
  sortedVersion: -1,
  statsCache: null,
};

const camera = new OrbitCamera();
let renderer;
const sorter = new Worker(new URL('./sort-worker.js', import.meta.url));

function showError(msg) {
  const e = $('error');
  e.textContent = msg;
  e.hidden = !msg;
  if (msg) setTimeout(() => (e.hidden = true), 6000);
}

function hint(html) {
  $('hint').hidden = !html;
  $('hint').innerHTML = html;
}

function defaultHint() {
  const tool = {
    ball: '<b>Click</b> to drop a ball · <b>drag</b> to throw',
    box: '<b>Click</b> to drop a crate · <b>drag</b> to throw',
    domino: '<b>Click</b> start, then end, of a domino run on any surface',
    orbit: '<b>Drag</b> to look around',
  }[state.tool];
  hint(`${tool} · <b>right-drag</b> orbit · <b>wheel</b> zoom · <b>shift-drag</b> pan`);
}

// ---------------------------------------------------------------- loading

async function loadBytes(bytes, name) {
  showError('');
  let pg;
  try {
    pg = new Playground(bytes, name);
  } catch (e) {
    showError(`Could not load ${name}: ${e.message ?? e}`);
    return;
  }
  adopt(pg, name);
}

/** Make `pg` the live playground (from a file, a phone scan or a replay). */
function adopt(pg, name, reframe = true) {
  if (state.pg && state.pg !== pg) state.pg.free();
  state.pg = pg;
  state.name = name;
  state.dominoStart = null;
  state.planePoints = null;
  uploadScene(reframe);
}

function uploadScene(reframe) {
  const pg = state.pg;
  for (const r of state.robots) r.controller?.stop();
  state.robots = [];
  state.selected = -1;
  renderRobots();
  renderer.setSplats(pg.splat_buffer());
  state.hasBones = pg.splat_bones().some((b) => b > 0);
  sorter.postMessage({ positions: pg.positions(), bones: state.hasBones ? pg.splat_bones() : null });
  if (state.hasBones) renderer.setBones(pg.bones());
  state.sortedVersion = -1;
  renderer.setColliderBoxes(pg.collider_boxes(), pg.voxel_size());
  renderer.setInstances(new Float32Array(0));
  if (reframe) {
    const b = pg.view_bounds();
    camera.frame([b[0], b[1], b[2]], [b[3], b[4], b[5]]);
  }
  state.statsCache = JSON.parse(pg.stats_json());
  const needs = pg.needs_gravity();
  $('gravity').hidden = !needs;
  updateArrow();
  updateStats();
  renderObjects();
  defaultHint();
}

// ---------------------------------------------------------------- scanned objects

/** The object list: what segmentation (or the phone's classifier) found, with a relabel picker. */
function renderObjects() {
  const box = $('objects');
  const objs = (state.statsCache?.objects ?? []).filter((o) => o.segmented);
  box.hidden = !objs.length;
  if (!objs.length) return;
  const cats = category_names();
  const src = (o) => ({ geometry: 'shape guess', model: `phone: ${Math.round((o.label_source.confidence ?? 0) * 100)}%`, user: 'you', given: 'scene' }[o.label_source?.kind] ?? '');
  box.innerHTML = '<div class="small">Objects in this scan — fix a label and its physics follow</div>' +
    objs.map((o) => {
      const opts = [...new Set([o.label, ...cats])].map((c) => `<option ${c === o.label ? 'selected' : ''}>${c}</option>`).join('');
      const mass = o.mass_kg ? `${Math.round(o.mass_kg.mean * 1000)} g` : '?';
      return `<div class="obj"><select data-id="${o.id}">${opts}</select><span>${o.soft ? 'cloth' : 'rigid'} · ${mass}</span><em>${src(o)}</em></div>`;
    }).join('');
  box.querySelectorAll('select').forEach((sel) =>
    sel.addEventListener('change', () => {
      try {
        state.pg.relabel(parseInt(sel.dataset.id, 10), sel.value);
        uploadScene(false);
        hint(`Object #${sel.dataset.id} is now a <b>${sel.value}</b> — its material, mass and body follow`);
      } catch (e) {
        showError(e.message ?? String(e));
      }
    }));
}

function updateArrow() {
  const pg = state.pg;
  if (!pg || pg.needs_gravity()) {
    renderer.setArrow(null);
    return;
  }
  const b = pg.view_bounds();
  const len = Math.max(0.12, (b[4] - b[1]) * 0.2);
  const base = [b[0] + 0.22 * (b[3] - b[0]), b[1] + 0.8 * (b[4] - b[1]), b[2] + 0.35 * (b[5] - b[2])];
  state.arrowBase = base;
  state.arrowTip = [base[0], base[1] - len, base[2]];
  renderer.setArrow(base, [0, -1, 0], len, len * 0.035);
}

async function loadUrl(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  await loadBytes(new Uint8Array(await res.arrayBuffer()), url.split('/').pop());
}

// ---------------------------------------------------------------- tools

const materialColors = {
  rubber: [0.92, 0.22, 0.2, 1], steel: [0.75, 0.77, 0.8, 1], wood: [0.78, 0.55, 0.3, 1],
  ceramic: [0.95, 0.93, 0.88, 1], plastic: [0.2, 0.55, 0.95, 1], glass: [0.6, 0.85, 0.9, 1],
  aluminium: [0.85, 0.86, 0.88, 1], paper: [0.95, 0.95, 0.9, 1], cardboard: [0.7, 0.55, 0.35, 1],
  foam: [0.95, 0.85, 0.3, 1], stone: [0.55, 0.55, 0.52, 1],
};

function spawn(pos, vel, tool = state.tool) {
  const material = $('material').value;
  const r = parseFloat($('size').value);
  const color = materialColors[material] ?? [0.9, 0.9, 0.9, 1];
  try {
    const mass = tool === 'box'
      ? state.pg.spawn_box(pos, vel, [r, r * 0.8, r], material, color)
      : state.pg.spawn_ball(pos, vel, r, material, color);
    $('massinfo').textContent = `last: ${(mass * 1000).toFixed(mass < 1 ? 0 : 0)} g`;
  } catch (e) {
    showError(e.message ?? String(e));
  }
}

function pickRay(ev) {
  const rect = canvas.getBoundingClientRect();
  return camera.ray(ev.clientX - rect.left, ev.clientY - rect.top, rect.width, rect.height);
}

function hitAt(ev) {
  const { origin, dir } = pickRay(ev);
  const h = state.pg.raycast(origin, dir);
  return h.length ? { p: [h[0], h[1], h[2]], n: [h[3], h[4], h[5]], ray: { origin, dir } } : { ray: { origin, dir } };
}

function onToolClick(ev, drag) {
  const pg = state.pg;
  if (!pg) return;
  if (state.planePoints) return pickPlanePoint(ev);
  if (pg.needs_gravity()) {
    showError('Set gravity first — physics only runs once “up” is known.');
    return;
  }
  const hit = hitAt(ev);
  if (state.tool.startsWith('robot:')) {
    if (!hit.p) return;
    const kind = state.tool.slice(6);
    const d = [camera.target[0] - camera.eye[0], 0, camera.target[2] - camera.eye[2]];
    const yaw = Math.atan2(-d[2], d[0]);
    try {
      const id = pg.add_robot(kind, '', hit.p[0], hit.p[2], yaw);
      state.robots.push({ id, kind, controller: null, code: DEFAULT_CODE[kind] });
      state.selected = id;
      renderRobots();
      hint(`${kind} #${id + 1} is running its built-in controller — open <b>Controller code…</b> to drive it yourself`);
    } catch (e) {
      showError(e.message ?? String(e));
    }
    selectTool('ball');
    return;
  }
  if (state.tool === 'ball' || state.tool === 'box') {
    if (drag && drag.dist > 6) {
      // Throw: from just in front of the camera towards the release point.
      const { origin, dir } = hit.ray;
      const start = [origin[0] + dir[0] * 0.25, origin[1] + dir[1] * 0.25, origin[2] + dir[2] * 0.25];
      const speed = Math.min(30, 2 + drag.dist * 0.05);
      spawn(start, dir.map((d) => d * speed));
    } else if (hit.p) {
      const r = parseFloat($('size').value);
      spawn([hit.p[0] + hit.n[0] * (r + 0.01), hit.p[1] + 0.3, hit.p[2] + hit.n[2] * (r + 0.01)], [0, 0, 0]);
    }
  } else if (state.tool === 'domino' && hit.p) {
    if (!state.dominoStart) {
      state.dominoStart = hit.p;
      hint('Now <b>click the end</b> of the domino run');
    } else {
      try {
        const n = pg.spawn_dominoes(state.dominoStart, hit.p, 50);
        hint(`${n} dominoes placed — the first one is already tipping`);
      } catch (e) {
        showError(e.message ?? String(e));
      }
      state.dominoStart = null;
    }
  }
}

function pickPlanePoint(ev) {
  const hit = hitAt(ev);
  if (!hit.p) return;
  state.planePoints.push(...hit.p);
  const k = state.planePoints.length / 3;
  if (k < 3) {
    hint(`Floor point ${k}/3 — tap ${3 - k} more on the same flat surface`);
    return;
  }
  try {
    state.pg.set_floor_plane(new Float32Array(state.planePoints), new Float32Array(camera.eye));
    state.planePoints = null;
    uploadScene(true);
    hint('Gravity set from your floor — go ahead and bonk things');
  } catch (e) {
    state.planePoints = [];
    showError(e.message ?? String(e));
  }
}

function keyboardDominoes() {
  const pg = state.pg;
  const b = pg?.object_bounds('keyboard');
  if (!b || !b.length) {
    showError('This scene has no object labelled “keyboard”. Use the Dominoes tool and click two points instead.');
    return;
  }
  const y = b[4];
  const z = (b[2] + b[5]) / 2;
  try {
    pg.spawn_dominoes([b[0] + 0.03, y, z], [b[3] - 0.03, y, z], 50);
    hint('50 dominoes across the real keyboard');
  } catch (e) {
    showError(e.message ?? String(e));
  }
}

function rain(n = 100) {
  const pg = state.pg;
  if (!pg || pg.needs_gravity()) return;
  const b = pg.view_bounds();
  const cx = camera.target[0], cz = camera.target[2];
  const spread = Math.min(0.6, Math.max(0.2, (b[3] - b[0]) * 0.25));
  const mats = ['rubber', 'wood', 'plastic', 'steel'];
  for (let i = 0; i < n; i++) {
    const x = cx + (Math.random() - 0.5) * 2 * spread;
    const z = cz + (Math.random() - 0.5) * 2 * spread;
    const y = b[4] + 0.2 + Math.random() * 0.6;
    const m = mats[i % mats.length];
    const r = 0.012 + Math.random() * 0.02;
    if (i % 2) pg.spawn_box([x, y, z], [0, 0, 0], [r, r * 0.7, r], m, materialColors[m]);
    else pg.spawn_ball([x, y, z], [0, 0, 0], r, m, materialColors[m]);
  }
}

// ---------------------------------------------------------------- robots

function renderRobots() {
  const list = $('robotList');
  if (!list) return;
  list.innerHTML = state.robots
    .map((r) => `<div>${r.id === state.selected ? '▶' : '·'} ${r.kind} #${r.id + 1} — ${r.controller ? 'your code' : 'autopilot'}</div>`)
    .join('');
  const sel = $('codeRobot');
  sel.innerHTML = state.robots.map((r) => `<option value="${r.id}" ${r.id === state.selected ? 'selected' : ''}>${r.kind} #${r.id + 1}</option>`).join('');
}

function selectedRobot() {
  return state.robots.find((r) => r.id === state.selected) ?? state.robots[state.robots.length - 1];
}

function openCode() {
  const r = selectedRobot();
  if (!r) {
    showError('Add a robot first (+ Rover, + Arm or + Drone).');
    return;
  }
  state.selected = r.id;
  $('codeText').value = r.code;
  $('codePanel').hidden = false;
  renderRobots();
}

function runCode() {
  const r = selectedRobot();
  if (!r) return;
  r.code = $('codeText').value;
  r.controller?.stop();
  r.controller = new Controller(r.code, (msg) => showError(`${r.kind} #${r.id + 1}: ${msg}`));
  state.pg.set_autopilot(r.id, false);
  renderRobots();
  hint(`${r.kind} #${r.id + 1} is running <b>your code</b>`);
}

function autopilot() {
  const r = selectedRobot();
  if (!r) return;
  r.controller?.stop();
  r.controller = null;
  state.pg.set_autopilot(r.id, true);
  renderRobots();
}

/** Per frame: feed controllers, apply their actions, teleop. */
function driveRobots(dt) {
  const pg = state.pg;
  for (const r of state.robots) {
    if (r.controller) {
      const a = r.controller.takeAction();
      if (a) {
        try {
          pg.robot_act(r.id, JSON.stringify(a));
        } catch (e) {
          showError(`${r.kind} #${r.id + 1}: ${e.message ?? e}`);
        }
      }
      r.controller.tick(JSON.parse(pg.robot_obs(r.id)), dt);
    }
  }
  // Arrow keys drive the selected rover when it is not under code control.
  const sel = selectedRobot();
  if (sel && sel.kind === 'rover' && !sel.controller && state.keys.size) {
    const k = state.keys;
    const fwd = (k.has('arrowup') ? 12 : 0) - (k.has('arrowdown') ? 8 : 0);
    const turn = (k.has('arrowleft') ? 6 : 0) - (k.has('arrowright') ? 6 : 0);
    pg.set_autopilot(sel.id, false);
    pg.robot_act(sel.id, JSON.stringify({ joints: { left_wheel_joint: { velocity: fwd - turn }, right_wheel_joint: { velocity: fwd + turn } } }));
  }
}

function lidarInstances() {
  const pts = state.pg.lidar_points();
  const out = new Float32Array((pts.length / 3) * 16);
  for (let i = 0; i < pts.length / 3; i++) {
    out.set([pts[3 * i], pts[3 * i + 1], pts[3 * i + 2], 0, 0.005, 0.005, 0.005, -1e9, 0, 0, 0, 1, 1, 0.15, 0.25, 1], i * 16);
  }
  return out;
}

document.querySelectorAll('#robotTools button').forEach((b) =>
  b.addEventListener('click', () => {
    if (!state.pg || state.pg.needs_gravity()) {
      showError('Set gravity first — robots need to know which way is down.');
      return;
    }
    selectTool(`robot:${b.dataset.robot}`);
    hint(`Click where the <b>${b.dataset.robot}</b> should go`);
  }));
$('code').onclick = openCode;
$('closeCode').onclick = () => ($('codePanel').hidden = true);
$('runCode').onclick = runCode;
$('autoCode').onclick = autopilot;
$('resetCode').onclick = () => {
  const r = selectedRobot();
  if (r) $('codeText').value = DEFAULT_CODE[r.kind] ?? '';
};
$('codeRobot').onchange = () => {
  const cur = selectedRobot();
  if (cur) cur.code = $('codeText').value;
  state.selected = parseInt($('codeRobot').value, 10);
  $('codeText').value = selectedRobot()?.code ?? '';
  renderRobots();
};
$('lidar').onclick = () => {
  state.showLidar = !state.showLidar;
  $('lidar').classList.toggle('on', state.showLidar);
};
$('clearRobots').onclick = () => {
  for (const r of state.robots) r.controller?.stop();
  state.robots = [];
  state.pg?.remove_robots();
  renderRobots();
};
$('codeText').addEventListener('keydown', (e) => {
  if (e.key === 'Tab') {
    e.preventDefault();
    const t = e.target, p = t.selectionStart;
    t.value = t.value.slice(0, p) + '  ' + t.value.slice(t.selectionEnd);
    t.selectionStart = t.selectionEnd = p + 2;
  }
  e.stopPropagation();
});

// ---------------------------------------------------------------- input

let drag = null;
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  const mode = e.button === 2 || state.tool === 'orbit' ? 'orbit' : e.button === 1 || e.shiftKey ? 'pan' : 'tool';
  drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, mode, dist: 0, t: performance.now() };
});
canvas.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX;
  drag.y = e.clientY;
  drag.dist = Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0);
  if (drag.mode === 'orbit') camera.orbit(dx, dy);
  else if (drag.mode === 'pan') camera.pan(dx, dy);
});
canvas.addEventListener('pointerup', (e) => {
  if (drag?.mode === 'tool') onToolClick(e, drag);
  drag = null;
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  camera.zoom(Math.exp(e.deltaY * 0.0012));
}, { passive: false });

document.querySelectorAll('#tools button').forEach((b) =>
  b.addEventListener('click', () => selectTool(b.dataset.tool)));
function selectTool(t) {
  state.tool = t;
  state.dominoStart = null;
  document.querySelectorAll('#tools button').forEach((b) => b.classList.toggle('on', b.dataset.tool === t));
  defaultHint();
}

$('demo').onclick = keyboardDominoes;
$('rain').onclick = () => rain(100);
$('room').onclick = () => loadUrl('scenes/room.bonk').catch((e) => showError(String(e)));
$('clear').onclick = () => state.pg?.clear_bodies();
$('voxels').onclick = () => {
  renderer.showVoxels = !renderer.showVoxels;
  $('voxels').classList.toggle('on', renderer.showVoxels);
};
$('pause').onclick = () => {
  state.paused = !state.paused;
  $('pause').classList.toggle('on', state.paused);
};
$('open').onclick = () => $('file').click();
$('file').onchange = async () => {
  const f = $('file').files[0];
  if (f) await loadBytes(new Uint8Array(await f.arrayBuffer()), f.name);
};
$('save').onclick = () => {
  try {
    const bytes = state.pg.export_bundle();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([bytes], { type: 'application/octet-stream' }));
    a.download = state.name.replace(/\.(spz|ply|bonk)$/i, '') + '.bonk';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch (e) {
    showError(e.message ?? String(e));
  }
};
document.querySelectorAll('#axes button').forEach((b) =>
  b.addEventListener('click', () => {
    try {
      state.pg.set_up_axis(b.dataset.axis);
      uploadScene(true);
    } catch (e) {
      showError(e.message ?? String(e));
    }
  }));
$('plane').onclick = () => {
  state.planePoints = [];
  $('gravity').hidden = true;
  hint('Tap <b>3 points</b> on the floor or a table top');
};

window.addEventListener('keyup', (e) => state.keys.delete(e.key.toLowerCase()));
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
  if (e.key.startsWith('Arrow')) {
    state.keys.add(e.key.toLowerCase());
    e.preventDefault();
    return;
  }
  if (e.key.toLowerCase() === 'l') $('lidar').click();
  const k = e.key.toLowerCase();
  if (k === '1') selectTool('ball');
  else if (k === '2') selectTool('box');
  else if (k === '3') selectTool('domino');
  else if (k === '4') selectTool('orbit');
  else if (k === 'v') $('voxels').click();
  else if (k === 'c') $('clear').click();
  else if (k === 'r') rain(100);
  else if (k === ' ') { e.preventDefault(); $('pause').click(); }
});

window.addEventListener('dragover', (e) => { e.preventDefault(); $('drop').style.display = 'flex'; });
window.addEventListener('dragleave', () => ($('drop').style.display = 'none'));
window.addEventListener('drop', async (e) => {
  e.preventDefault();
  $('drop').style.display = 'none';
  const f = e.dataTransfer.files[0];
  if (f) await loadBytes(new Uint8Array(await f.arrayBuffer()), f.name);
});

// ---------------------------------------------------------------- sorting + loop

sorter.onmessage = (e) => {
  state.sortPending = false;
  renderer.setOrder(e.data.order);
  state.sortedVersion = e.data.id;
};

function requestSort() {
  if (state.sortPending || !state.pg) return;
  // Re-sort when the camera moves, and continuously while scanned objects can move.
  if (state.sortedVersion === camera.version && !state.hasBones) return;
  state.sortPending = true;
  sorter.postMessage({ view: camera.view(), id: camera.version, boneData: state.hasBones ? state.pg.bones() : null });
}

function updateStats() {
  const pg = state.pg;
  if (!pg) return;
  const s = state.statsCache;
  const lines = [];
  lines.push(`<b>${state.name}</b>`);
  lines.push(`splats   ${pg.splat_count().toLocaleString()}`);
  if (s?.stats) {
    const st = s.stats;
    lines.push(`voxels   ${st.voxel_occupied?.toLocaleString()} @ ${(st.voxel_size * 100).toFixed(1)} cm`);
    const reg = s.registration;
    if (reg) lines.push(`register <span class="${reg.passed ? 'ok' : 'warn'}">${reg.passed ? 'ok' : 'DRIFT'}</span> ${(reg.coverage_strict * 100).toFixed(1)}%`);
    lines.push(`gravity  <span class="ok">${st.gravity_source}</span>`);
  } else {
    lines.push(`gravity  <span class="warn">not set — physics off</span>`);
  }
  lines.push(`bodies   ${pg.body_count()} (${pg.awake_count()} awake)`);
  lines.push(`physics  ${state.physicsMs.toFixed(2)} ms/frame`);
  lines.push(`fps      ${state.fps.toFixed(0)}`);
  $('stats').innerHTML = lines.join('\n');
}

function updateOverlays() {
  const rect = canvas.getBoundingClientRect();
  const v = camera.view();
  // Gravity compass: world −Y in camera space, projected to the screen plane.
  const gx = -v[4], gy = -v[5];
  const len = Math.hypot(gx, gy);
  const s = 30 * Math.min(1, len / 0.98);
  const ex = len > 1e-3 ? (gx / len) * s : 0, ey = len > 1e-3 ? (-gy / len) * s : 0;
  const known = state.pg && !state.pg.needs_gravity();
  $('compass').style.opacity = known ? 1 : 0.25;
  $('garrow').setAttribute('x2', ex);
  $('garrow').setAttribute('y2', ey);
  $('gtip').setAttribute('cx', ex);
  $('gtip').setAttribute('cy', ey);
  const label = $('glabel');
  const p = known && state.arrowTip ? camera.project(state.arrowBase, rect.width, rect.height) : null;
  label.hidden = !p;
  if (p) {
    label.style.left = `${p[0]}px`;
    label.style.top = `${p[1]}px`;
    label.textContent = 'g = 9.81 m/s²';
  }
}

let last = performance.now();
let frames = 0, fpsT = last, statsT = last;
const bench = { n: parseInt(params.get('bench') ?? '0', 10), samples: [], phys: [], start: 0 };

function frame(now) {
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  const pg = state.pg;
  if (pg) {
    if (!state.paused) {
      const t0 = performance.now();
      state.steps = pg.step(dt);
      const ms = performance.now() - t0;
      state.physicsMs = state.physicsMs * 0.9 + ms * 0.1;
      if (bench.start) { bench.phys.push(ms); bench.samples.push(dt * 1000); }
    }
    if (state.robots.length) driveRobots(dt);
    let inst = pg.instances();
    if (state.showLidar && state.robots.length) {
      const l = lidarInstances();
      const all = new Float32Array(inst.length + l.length);
      all.set(inst);
      all.set(l, inst.length);
      inst = all;
    }
    renderer.setInstances(inst);
    if (state.arMode) window.webkit?.messageHandlers?.bonk?.postMessage({ type: 'ar', t: now, instances: Array.from(inst) });
    if (state.hasBones) renderer.setBones(pg.bones());
    if (state.robots.length && !$('codePanel').hidden && now - (state.obsT ?? 0) > 300) {
      state.obsT = now;
      const r = selectedRobot();
      if (r) {
        const o = JSON.parse(pg.robot_obs(r.id));
        for (const k of Object.keys(o.lidar)) if (o.lidar[k].length > 8) o.lidar[k] = `[${o.lidar[k].length} ranges, nearest ${Math.min(...o.lidar[k]).toFixed(2)} m]`;
        for (const k of Object.keys(o.camera)) o.camera[k] = `[${o.camera[k].width}×${o.camera[k].height} depth image]`;
        $('obsView').textContent = 'obs = ' + JSON.stringify(o, (key, v) => (typeof v === 'number' ? Math.round(v * 1000) / 1000 : v), 1);
      }
    }
    requestSort();
    renderer.render(camera);
    updateOverlays();
  }
  frames++;
  if (now - fpsT > 500) {
    state.fps = (frames * 1000) / (now - fpsT);
    frames = 0;
    fpsT = now;
  }
  if (now - statsT > 250) {
    updateStats();
    statsT = now;
  }
  if (bench.start && now - bench.start > 10000) finishBench();
  requestAnimationFrame(frame);
}

function finishBench() {
  const pct = (a, p) => [...a].sort((x, y) => x - y)[Math.round((a.length - 1) * p)];
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const result = {
    bench: 'browser', bodies: state.pg.body_count(), splats: state.pg.splat_count(),
    frames: bench.samples.length, fps_mean: 1000 / mean(bench.samples),
    frame_ms_p95: pct(bench.samples, 0.95), physics_ms_mean: mean(bench.phys), physics_ms_p95: pct(bench.phys, 0.95),
    gpu: renderer.adapterInfo?.description || renderer.adapterInfo?.vendor || 'unknown',
    canvas: [canvas.width, canvas.height],
  };
  bench.start = 0;
  window.__bench = result;
  console.log('BENCH', JSON.stringify(result));
  hint(`bench: ${result.bodies} bodies · ${result.fps_mean.toFixed(1)} fps · physics ${result.physics_ms_mean.toFixed(2)} ms`);
}

async function main() {
  try {
    renderer = await Renderer.create(canvas);
  } catch (e) {
    $('stats').textContent = '';
    showError(e.message ?? String(e));
    $('error').hidden = false;
    return;
  }
  await init();
  for (const m of material_names()) {
    const o = document.createElement('option');
    o.value = o.textContent = m;
    if (m === 'rubber') o.selected = true;
    $('material').append(o);
  }
  const scanCtx = {
    renderer, camera, sorter, adopt, hint, showError, state,
    refresh: () => uploadScene(false),
    addRobot(kind, p, yaw) {
      const id = state.pg.add_robot(kind, '', p[0], p[2], yaw);
      state.robots.push({ id, kind, controller: null, code: DEFAULT_CODE[kind] });
      renderRobots();
      return id;
    },
  };
  $('replay').onclick = async () => (await import('./scan.js')).replay('scenes/room.bonkcap', scanCtx);
  if (params.get('mode') === 'native-scan') {
    (await import('./scan.js')).startNative(scanCtx);
  }
  try {
    await loadUrl(params.get('scene') ?? 'scenes/desk.bonk');
  } catch (e) {
    showError(`${e.message ?? e} — run scripts/build-web.sh, or open your own file.`);
  }
  requestAnimationFrame(frame);
  if (bench.n && state.pg && !state.pg.needs_gravity()) {
    // Spawn in waves so bodies don't start interpenetrating.
    const waves = Math.ceil(bench.n / 100);
    for (let w = 0; w < waves; w++) setTimeout(() => rain(Math.min(100, bench.n - w * 100)), w * 250);
    setTimeout(() => (bench.start = performance.now()), waves * 250 + 500);
  }
  // Hooks for automated browser tests (and the curious).
  window.__bonk = {
    state, camera, renderer,
    addRobot: scanCtx.addRobot,
    runCode(id) {
      state.selected = id;
      $('codeText').value = selectedRobot().code;
      runCode();
    },
  };
}

main();
