// Scanning: turn a stream of RGB-D frames into a playable twin, live.
//
// Two front-ends feed the same Rust fusion (Scanner, in WASM):
// - Bonk Scan for iPhone/iPad (ARKit LiDAR) loads this page with
//   ?mode=native-scan and calls window.bonkNative.frame(id, meta);
// - "Replay phone scan" streams a recorded .bonkcap through the exact same path.
//
// While scanning you see what you have: the surfel cloud grows live, the 3D
// view follows the phone, and quality (how close, how often, how square-on each
// patch was seen) is a number, a ring, a hint and — on demand — a colour.

import { Scanner, CaptureReader, Sharpener } from './pkg/bonk_web.js';

const native = () => window.webkit?.messageHandlers?.bonk;
const post = (msg) => native()?.postMessage(msg);
const $ = (id) => document.getElementById(id);

/** Finest surfel size (m): 6 mm up close, 12 mm and 24 mm further away. */
const CELL = 0.006;
/**
 * Live on the phone, 8 / 16 / 32 mm, one sample per depth pixel. At 6 mm,
 * every colour pixel, a 5-minute scan reached 2 million surfels and the phone
 * ran out of memory and overheated (alongside a costly preview, since fixed).
 * At 12 mm a 6-minute scan fused every frame with no thermal back-off, which
 * left room to win detail back. The raw capture keeps everything: `bonk fuse`
 * (or opening the .bonkcap) rebuilds the twin at full detail, with drift
 * correction.
 */
const LIVE_CELL = 0.008;
/**
 * After Finish, the phone rebuilds the twin from its raw capture with drift
 * correction, streaming the file frame by frame, at the finest cell it can
 * afford for the scan's length (Sharpener.cell_for: 6 mm, 8 mm, or none).
 * The alignment pieces are fused at PIECE_CELL: they are only targets for
 * matching pieces to each other, and at full detail they alone would hold
 * hundreds of MB.
 */
const PIECE_CELL = 0.012;
/** Set while a full-detail pass runs: still set on load = it crashed the page. */
const SHARPEN_MARK = 'bonk.sharpen.running';
/** Splats drawn in the live preview at most (sparser, larger beyond that). */
const PREVIEW_MAX = 250_000;
/** Coverage tiles for the phone's AR overlay. */
const TILE = 0.03;
const MAX_TILES = 15000;

function scanSession(ctx, device, cell = CELL) {
  const scanner = new Scanner(device, cell, false);
  let frames = 0;
  let lastPreview = 0;
  /** Preview cost grows with the map; keep it under ~15% of the main thread. */
  let previewGap = 400;
  let pose = null;
  let quality = null;
  let done = false;
  return {
    showQuality: false,
    /** False once finished: frames still in flight are dropped (the scanner is freed). */
    get live() {
      return !done;
    },
    add(id, meta, depth, confidence, rgb) {
      if (done) return;
      scanner.add_frame(
        id, meta.width, meta.height,
        new Float32Array(meta.intrinsics), new Float32Array(meta.pose),
        depth, confidence, rgb, meta.colorWidth ?? 0, meta.colorHeight ?? 0, meta.timestamp ?? 0,
        meta.exposureOffset ?? 0,
      );
      pose = meta.pose;
      quality = null;
      frames++;
    },
    /** Show the growing surfel cloud (throttled), coloured or by quality. */
    preview(force = false) {
      if (done) return false;
      const now = performance.now();
      if (!force && now - lastPreview < previewGap) return false;
      const words = this.showQuality
        ? scanner.preview_quality_buffer(PREVIEW_MAX)
        : scanner.preview_buffer(PREVIEW_MAX);
      ctx.renderer.setSplats(words);
      // Positions are the first three words of each 12-word splat: no second pass in WASM.
      const f = new Float32Array(words.buffer, words.byteOffset, words.length);
      const positions = new Float32Array((words.length / 12) * 3);
      for (let i = 0, j = 0; i < f.length; i += 12, j += 3) {
        positions[j] = f[i];
        positions[j + 1] = f[i + 1];
        positions[j + 2] = f[i + 2];
      }
      ctx.sorter.postMessage({ positions, bones: null }, [positions.buffer]);
      ctx.state.sortedVersion = -1;
      ctx.state.hasBones = false;
      follow(ctx, f, pose, 12);
      lastPreview = performance.now();
      previewGap = Math.max(400, 7 * (lastPreview - now));
      return true;
    },
    quality() {
      quality ??= JSON.parse(scanner.quality_json());
      return quality;
    },
    coverage: () => scanner.coverage(TILE, MAX_TILES),
    get frames() {
      return frames;
    },
    surfels: () => scanner.surfel_count(),
    /** ARKit's scene labels (.semantic bytes) for segmentation on finish. */
    semantics(bytes) {
      if (!done) scanner.set_semantics(bytes);
    },
    finish() {
      done = true;
      const pg = scanner.finish(0.02);
      scanner.free();
      return pg;
    },
  };
}

/** Write bytes into the app's Documents (bonk://app/__save); `share` opens the share sheet. */
export async function saveNative(bytes, name, { dir = '', share = true } = {}) {
  const q = new URLSearchParams({ name, share: share ? '1' : '0', ...(dir ? { dir } : {}) });
  const res = await fetch(`bonk://app/__save?${q}`, { method: 'POST', body: bytes });
  if (!res.ok) throw new Error(`save failed: HTTP ${res.status}`);
}

// ---------------------------------------------------------------- follow cam

/**
 * Keep the growing scan in view, seen from behind the phone so left is left.
 * Hands off for a few seconds whenever you touch the view yourself.
 */
function follow(ctx, positions, pose, stride0 = 3) {
  const { camera, state } = ctx;
  if (!positions.length) return;
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  const stride = Math.max(1, Math.floor(positions.length / stride0 / 20000)) * stride0;
  for (let i = 0; i < positions.length; i += stride)
    for (let k = 0; k < 3; k++) {
      const v = positions[i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  // Gravity is known while scanning (+Y up), the floor is the lowest surface so far.
  ctx.renderer.setFloor(min[1], Math.max(2, 2 * Math.hypot(max[0] - min[0], max[2] - min[2])));
  if (performance.now() - (state.lastUserCamera ?? 0) < 4000) return;
  const aspect = ctx.renderer.canvas.clientWidth / Math.max(1, ctx.renderer.canvas.clientHeight);
  const goal = { yaw: camera.yaw, pitch: camera.pitch };
  const before = { target: [...camera.target], distance: camera.distance };
  camera.frame(min, max, aspect);
  const to = { target: [...camera.target], distance: Math.max(1.2, camera.distance) };
  camera.target = before.target;
  camera.distance = before.distance;
  if (pose) {
    // ARKit camera looks down its −Z (column 2); put the orbit eye behind it.
    const fx = -pose[8], fz = -pose[10];
    if (Math.hypot(fx, fz) > 0.2) goal.yaw = Math.atan2(-fx, -fz);
  }
  goal.pitch = 0.75;
  ctx.animateCamera?.(to.target, to.distance, goal.yaw, goal.pitch);
}

// ---------------------------------------------------------------- HUD

const RING = 2 * Math.PI * 22;

function showHud(q) {
  const hud = $('scanHud');
  if (!hud) return;
  hud.hidden = !q;
  if (!q) return;
  const good = Math.round(q.goodPct);
  $('qRing').setAttribute('stroke-dasharray', `${((RING * q.goodPct) / 100).toFixed(1)} ${RING.toFixed(1)}`);
  $('qRing').setAttribute('stroke', good >= 70 ? '#38d161' : good >= 40 ? '#ebb82e' : '#eb382e');
  $('qNum').textContent = `${good}%`;
  $('qDetail').textContent = q.detailMm ? `${q.detailMm.toFixed(0)} mm` : '–';
  $('qArea').textContent = `${q.areaM2.toFixed(1)} m²`;
  $('qSurfels').textContent = q.surfels.toLocaleString();
  $('qFrames').textContent = q.frames;
  $('qHint').textContent = q.hint;
}

function bindQualityToggle(session) {
  const b = $('qToggle');
  if (!b) return;
  const sync = () => {
    b.classList.toggle('on', session.showQuality);
    b.textContent = session.showQuality ? 'Show colour' : 'Show quality';
  };
  b.onclick = () => {
    session.showQuality = !session.showQuality;
    sync();
    session.preview(true);
  };
  sync();
}

function describe(pg) {
  const objs = JSON.parse(pg.stats_json()).objects ?? [];
  const n = (l) => objs.filter((o) => o.label === l).length;
  return `${objs.length} objects found${n('fabric') ? ` · ${n('fabric')} fabric (cloth)` : ''}${n('ball') ? ` · ${n('ball')} ball` : ''} — knock them about`;
}

/** Replay a recorded capture frame by frame through the live fusion path. */
export async function replay(url, ctx) {
  ctx.showError('');
  let reader;
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    reader = new CaptureReader(new Uint8Array(await res.arrayBuffer()));
  } catch (e) {
    ctx.showError(`Could not load the scan: ${e.message ?? e}`);
    return;
  }
  const session = scanSession(ctx, reader.device());
  bindQualityToggle(session);
  ctx.state.pg?.clear_bodies?.();
  ctx.state.scanning = true;
  ctx.renderer.setArrow(null);
  for (let i = 0; i < reader.len(); i++) {
    const meta = JSON.parse(reader.meta_json(i));
    // Frames recorded while tracking was limited are diagnostics, not geometry.
    if (meta.trackingOk === false) continue;
    session.add(i, meta, reader.depth(i), reader.confidence(i), reader.rgb(i));
    if (session.preview(i === 0)) showHud(session.quality());
    ctx.hint(`Fusing LiDAR frame <b>${i + 1}/${reader.len()}</b>`);
    await new Promise((r) => requestAnimationFrame(r));
  }
  reader.free();
  showHud(session.quality());
  // Let the finished scan sit in quality colours for a moment before it becomes a playground.
  if (!session.showQuality) {
    $('qToggle').click();
    ctx.hint('Quality: <b>green</b> = sharp and well covered · <b>amber</b> = ok · <b>red</b> = seen once, far or at a glancing angle');
    await new Promise((r) => setTimeout(r, 1600));
  }
  ctx.state.scanning = false;
  try {
    const pg = session.finish();
    ctx.adopt(pg, 'replayed phone scan', false);
    ctx.hint(describe(pg));
  } catch (e) {
    ctx.showError(e.message ?? String(e));
  }
  setTimeout(() => showHud(null), 5000);
}

/**
 * Full detail: rebuild the finished twin from the phone's raw capture
 * (Captures/<name>.bonkcap) at CELL with drift correction, one frame at a
 * time, then swap it in. Runs while you play; the live twin stays until then.
 */
async function sharpen(ctx, name, live) {
  let crashed = null;
  try {
    crashed = localStorage.getItem(SHARPEN_MARK);
  } catch {
    // No storage: no crash guard.
  }
  if (crashed) {
    // The last attempt took the page down (out of memory): don't loop.
    post({ type: 'sharpen', state: 'skipped', message: 'Full detail ran out of memory last time; the raw scan is kept' });
    try {
      localStorage.removeItem(SHARPEN_MARK);
    } catch {
      // Ignore.
    }
    return;
  }
  const get = async (o, n) => {
    const res = await fetch(`bonk://app/__capture?name=${encodeURIComponent(name)}&o=${o}&n=${n}`);
    if (!res.ok) throw new Error(`capture: HTTP ${res.status}`);
    return new Uint8Array(await res.arrayBuffer());
  };
  const still = () => ctx.state.pg === live;
  let sh = null;
  try {
    // The recorder writes the capture after Finish; wait for it (≤ 2 min).
    let prefix = null;
    for (let t = 0; !prefix; t++) {
      try {
        prefix = await get(0, 12);
      } catch (e) {
        if (t >= 240 || !still()) throw e;
        await new Promise((r) => setTimeout(r, 500));
      }
    }
    const head = await get(0, Sharpener.head_len(prefix));
    const frames = Sharpener.frame_count(head);
    const cell = Sharpener.cell_for(frames);
    if (!cell) {
      post({ type: 'sharpen', state: 'skipped', message: `Long scan (${frames} frames): full detail is for the Mac (bonk fuse)` });
      return;
    }
    sh = new Sharpener(head, cell, PIECE_CELL);
    try {
      localStorage.setItem(SHARPEN_MARK, name);
    } catch {
      // Ignore.
    }
    const t0 = performance.now();
    let shown = -1;
    let rest = performance.now();
    for (let r = sh.next_range(); r.length; r = sh.next_range()) {
      if (!still()) return;
      sh.push(await get(r[0], r[1]));
      const pct = Math.floor(sh.progress() * 100);
      if (pct !== shown) {
        shown = pct;
        post({ type: 'sharpen', state: 'running', progress: sh.progress() });
        ctx.hint(`Sharpening to ${cell * 1000} mm detail… <b>${pct}%</b> — play on meanwhile`);
      }
      // Leave the page room to draw: a short breather every ~50 ms of work.
      if (performance.now() - rest > 50) {
        await new Promise((res) => setTimeout(res, 16));
        rest = performance.now();
      }
    }
    if (!still()) return;
    let semantic = new Uint8Array(0);
    try {
      const res = await fetch('bonk://app/__semantic');
      if (res.ok) semantic = new Uint8Array(await res.arrayBuffer());
    } catch {
      // Geometry alone.
    }
    const pg = sh.finish(0.02, semantic, live);
    const report = JSON.parse(sh.report_json() || '{}');
    console.info('sharpen', { seconds: (performance.now() - t0) / 1000, pieces: report.pieces, kept: report.pairs_kept });
    if (!still()) {
      pg.free();
      return;
    }
    const bundle = pg.export_bundle();
    if (ctx.state.arranging || ctx.state.rearranged) {
      // Never swap a room away under someone who has moved its furniture.
      pg.free();
      ctx.hint('The full-detail scan is saved; the room you rearranged stays as it is');
    } else {
      ctx.adopt(pg, 'my room', false);
      ctx.hint(`Full detail · ${describe(pg)}`);
      post({ type: 'classify', items: JSON.parse(pg.classification_requests()) });
    }
    saveNative(bundle, `${name}.bonk`, { dir: 'captures', share: false })
      .catch((e) => post({ type: 'error', message: String(e.message ?? e) }));
    post({ type: 'sharpen', state: 'done', seconds: (performance.now() - t0) / 1000 });
  } catch (e) {
    post({ type: 'sharpen', state: 'failed', message: String(e.message ?? e) });
    if (still()) ctx.hint(`Full detail failed (${e.message ?? e}); the live twin stays`);
  } finally {
    sh?.free();
    try {
      localStorage.removeItem(SHARPEN_MARK);
    } catch {
      // Ignore.
    }
  }
}

/** Bonk Scan (iOS) drives this page: frames in, a playable twin out. */
export function startNative(ctx) {
  document.body.classList.add('native');
  $('stats').textContent = 'scanning…';
  let session = scanSession(ctx, 'Bonk Scan (ARKit LiDAR)', LIVE_CELL);
  let lastCoverage = 0;
  let coverageGap = 2000;
  let refreshTimer = 0;
  ctx.state.scanning = true;
  /** Quality stats + coverage tiles for the phone's HUD and AR overlay (≤ 1 Hz, slower as the map grows). */
  const sendCoverage = (force = false) => {
    const now = performance.now();
    if (!force && now - lastCoverage < coverageGap) return;
    const cov = session.coverage();
    post({ type: 'coverage', tile: cov[0], stats: session.quality() });
    // The tiles as raw floats: as a JS array they became ~100k NSNumbers per message.
    fetch(`bonk://app/__coverage?tile=${cov[0]}`, { method: 'POST', body: cov.subarray(1) }).catch(() => {});
    lastCoverage = performance.now();
    coverageGap = Math.max(2000, 10 * (lastCoverage - now));
  };
  /** Preview + stats, coalesced: fusing the next frame always wins over redrawing. */
  const scheduleRefresh = () => {
    if (refreshTimer) return;
    refreshTimer = setTimeout(() => {
      refreshTimer = 0;
      if (!session.live) return;
      session.preview();
      post({ type: 'stats', surfels: session.surfels(), frames: session.frames });
      sendCoverage();
    }, 30);
  };
  window.bonkNative = {
    async frame(id, meta) {
      const s = session;
      try {
        if (!s.live) return;
        const res = await fetch(`bonk://app/__frame/${id}`);
        const buf = await res.arrayBuffer();
        const n = meta.width * meta.height;
        const cn = (meta.colorWidth || meta.width) * (meta.colorHeight || meta.height);
        const depth = new Float32Array(buf, 0, n);
        let o = n * 4;
        const confidence = meta.hasConfidence ? new Uint8Array(buf, o, n) : new Uint8Array(0);
        if (meta.hasConfidence) o += n;
        const rgb = new Uint8Array(buf, o, cn * 3);
        // Finish may have run while this frame was being fetched.
        if (!s.live) return;
        s.add(id, meta, depth, confidence, rgb);
        // Free the phone's slot before any drawing, so it can send the next keyframe.
        post({ type: 'frameDone', id });
        id = -1;
        scheduleRefresh();
      } catch (e) {
        post({ type: 'error', message: String(e.message ?? e) });
      } finally {
        if (id >= 0) post({ type: 'frameDone', id });
      }
    },
    /** `name`: file stem shared with the phone's raw capture (Captures/<name>.bonkcap). */
    async finish(name) {
      if (!session.live) return;
      // The phone's scene labels (walls, doors… from ARKit), if it has them.
      try {
        const res = await fetch('bonk://app/__semantic');
        if (res.ok) session.semantics(new Uint8Array(await res.arrayBuffer()));
      } catch {
        // No labels: geometry alone.
      }
      if (!session.live) return;
      try {
        clearTimeout(refreshTimer);
        refreshTimer = 0;
        sendCoverage(true);
        ctx.state.scanning = false;
        const pg = session.finish();
        ctx.adopt(pg, 'my room', true);
        ctx.hint(describe(pg));
        // Keep the twin next to its raw capture, so every scan can be inspected and re-fused later.
        const saved = name
          ? saveNative(pg.export_bundle(), `${name}.bonk`, { dir: 'captures', share: false })
              .catch((e) => post({ type: 'error', message: String(e.message ?? e) }))
          : Promise.resolve();
        // Ask the phone to identify each object from its best keyframe.
        post({ type: 'classify', items: JSON.parse(pg.classification_requests()) });
        post({ type: 'finished' });
        // Then sharpen it: the live twin is coarse (8 mm) to keep the phone cool.
        if (name) saved.then(() => sharpen(ctx, name, pg));
      } catch (e) {
        post({ type: 'error', message: String(e.message ?? e) });
      }
    },
    /** 'pip': a small 3D card over the camera (just the view); 'full': the playground. */
    setLayout(layout) {
      document.body.classList.toggle('pip', layout === 'pip');
      // The native view animates to its new size; re-fit once it has settled.
      for (const t of [0, 400, 900]) setTimeout(() => ctx.renderer.resize(), t);
    },
    /** Preview colours while scanning: 'color' or 'quality'. */
    setPreview(mode) {
      if (!session.live) return;
      session.showQuality = mode === 'quality';
      session.preview(true);
    },
    /** Classifier results: [{objectId, identifier, confidence, model}]. */
    labels(list) {
      const pg = ctx.state.pg;
      if (!pg) return;
      const changed = pg.apply_classifier_labels(JSON.stringify(list));
      if (changed) {
        ctx.refresh();
        ctx.hint(`The phone recognised ${changed} object${changed === 1 ? '' : 's'}`);
      }
    },
    /** AR mode: the page streams its instances to the native AR view every frame. */
    arStart() {
      ctx.state.arMode = true;
    },
    arStop() {
      ctx.state.arMode = false;
    },
    /** Throw a ball along a camera ray (AR tap). */
    arThrow(o, d) {
      const pg = ctx.state.pg;
      if (!pg || pg.needs_gravity()) return;
      const p = [o[0] + d[0] * 0.15, o[1] + d[1] * 0.15, o[2] + d[2] * 0.15];
      pg.spawn_ball(p, d.map((x) => x * 4), 0.03, 'rubber', [0.92, 0.22, 0.2, 1]);
    },
    /** Put a robot where the camera ray meets the scanned surface. */
    arRobot(kind, o, d) {
      const pg = ctx.state.pg;
      if (!pg || pg.needs_gravity()) return;
      const h = pg.raycast(o, d);
      if (!h.length) return;
      try {
        ctx.addRobot(kind, [h[0], h[1], h[2]], Math.atan2(-d[2], d[0]));
      } catch (e) {
        post({ type: 'error', message: String(e.message ?? e) });
      }
    },
    /** AR joystick: drive the selected rover (or the first one). forward, turn in [−1, 1]. */
    arDrive(forward, turn) {
      ctx.drive(forward, turn);
    },
    /** Start a fresh scan without reloading the page. */
    reset() {
      session = scanSession(ctx, 'Bonk Scan (ARKit LiDAR)', LIVE_CELL);
      ctx.state.scanning = true;
      lastCoverage = 0;
    },
  };
  post({ type: 'ready' });
}
