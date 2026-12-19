// Scanning: turn a stream of RGB-D frames into a playable twin, live.
//
// Two front-ends feed the same Rust fusion (Scanner, in WASM):
// - Bonk Scan for iPhone/iPad (ARKit LiDAR) loads this page with
//   ?mode=native-scan and calls window.bonkNative.frame(id, meta);
// - "Replay phone scan" streams a recorded .bonkcap through the exact same path.

import { Scanner, CaptureReader } from './pkg/bonk_web.js';

const native = () => window.webkit?.messageHandlers?.bonk;
const post = (msg) => native()?.postMessage(msg);

function scanSession(ctx, device) {
  const scanner = new Scanner(device, 0.01, false);
  let frames = 0;
  let lastPreview = 0;
  return {
    add(id, meta, depth, confidence, rgb) {
      scanner.add_frame(
        id, meta.width, meta.height,
        new Float32Array(meta.intrinsics), new Float32Array(meta.pose),
        depth, confidence, rgb, meta.timestamp ?? 0,
      );
      frames++;
    },
    /** Show the growing surfel cloud (throttled). */
    preview(force = false) {
      const now = performance.now();
      if (!force && now - lastPreview < 400) return;
      lastPreview = now;
      ctx.renderer.setSplats(scanner.preview_buffer());
      ctx.sorter.postMessage({ positions: scanner.preview_positions(), bones: null });
      ctx.state.sortedVersion = -1;
    },
    get frames() {
      return frames;
    },
    surfels: () => scanner.surfel_count(),
    finish() {
      const pg = scanner.finish(0.02);
      scanner.free();
      return pg;
    },
  };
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
  ctx.state.pg?.clear_bodies?.();
  for (let i = 0; i < reader.len(); i++) {
    const meta = JSON.parse(reader.meta_json(i));
    session.add(i, meta, reader.depth(i), reader.confidence(i), reader.rgb(i));
    session.preview(i === 0);
    ctx.hint(`Fusing LiDAR frame <b>${i + 1}/${reader.len()}</b> · ${session.surfels().toLocaleString()} surfels`);
    await new Promise((r) => requestAnimationFrame(r));
  }
  reader.free();
  try {
    const pg = session.finish();
    ctx.adopt(pg, 'replayed phone scan', false);
    ctx.hint(describe(pg));
  } catch (e) {
    ctx.showError(e.message ?? String(e));
  }
}

/** Bonk Scan (iOS) drives this page: frames in, a playable twin out. */
export function startNative(ctx) {
  let session = scanSession(ctx, 'Bonk Scan (ARKit LiDAR)');
  window.bonkNative = {
    async frame(id, meta) {
      try {
        const res = await fetch(`bonk://app/__frame/${id}`);
        const buf = await res.arrayBuffer();
        const n = meta.width * meta.height;
        const depth = new Float32Array(buf, 0, n);
        let o = n * 4;
        const confidence = meta.hasConfidence ? new Uint8Array(buf, o, n) : new Uint8Array(0);
        if (meta.hasConfidence) o += n;
        const rgb = new Uint8Array(buf, o, n * 3);
        session.add(id, meta, depth, confidence, rgb);
        session.preview();
        post({ type: 'stats', surfels: session.surfels(), frames: session.frames });
      } catch (e) {
        post({ type: 'error', message: String(e.message ?? e) });
      } finally {
        post({ type: 'frameDone', id });
      }
    },
    finish() {
      try {
        const pg = session.finish();
        ctx.adopt(pg, 'my room', true);
        ctx.hint(describe(pg));
        // Ask the phone to identify each object from its best keyframe.
        post({ type: 'classify', items: JSON.parse(pg.classification_requests()) });
        post({ type: 'finished' });
      } catch (e) {
        post({ type: 'error', message: String(e.message ?? e) });
      }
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
    /** Start a fresh scan without reloading the page. */
    reset() {
      session = scanSession(ctx, 'Bonk Scan (ARKit LiDAR)');
    },
  };
  post({ type: 'ready' });
}
