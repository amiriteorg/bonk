//! RGB-D fusion: depth frames from a LiDAR phone (or WebXR depth sensing)
//! → a surfel splat cloud in the device's gravity-aligned world frame, with a
//! quality score for every surfel so the scanner can show what is done.
//!
//! - **Detail where you are close.** Surfels live on three grids chosen by
//!   distance: 6 mm within 1 m, 12 mm within 2.2 m, 24 mm beyond. A finer
//!   surfel replaces the coarser ones over the same spot.
//! - **Sharper colour.** Phones send colour at 2× the depth resolution. Each
//!   colour pixel gets a sub-pixel depth by bilinear interpolation between four
//!   consistent depth pixels, so colour detail is not thrown away. Colour is
//!   averaged with weight², favouring the most head-on, closest view instead
//!   of blurring every view together.
//! - **Quality.** Each surfel tracks how often it was seen, its closest
//!   observation distance and its best viewing angle. From those come a 0–1
//!   quality, the achieved detail (mm) and scanning hints.
//!
//! These are **surfel splats**, not optimised 3DGS (ADR-0005). They are
//! metric and immediate; trained splats can replace the render layer later.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

/// Multiply-rotate hasher for small integer keys (the surfel map does a few
/// lookups per colour pixel; SipHash dominated fusion time). Not DoS-safe,
/// which is fine: keys come from our own sensor geometry.
#[derive(Default, Clone, Copy)]
pub struct CellHasher(u64);

impl Hasher for CellHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(i as u64);
    }
    fn write_i32(&mut self, i: i32) {
        self.write_u64(i as u32 as u64);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

type CellMap<K, V> = HashMap<K, V, BuildHasherDefault<CellHasher>>;

use serde::{Deserialize, Serialize};

use crate::capture::Frame;
use crate::math::{Vec3, add, cross, dot, length, normalize, quat_from_basis, scale, sub};
use crate::splat::SplatCloud;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FuseParams {
    /// Finest surfel edge, metres (used within `near`).
    pub cell: f32,
    /// Distance limits for the fine and medium grids (metres).
    pub near: f32,
    pub mid: f32,
    pub min_depth: f32,
    pub max_depth: f32,
    /// Minimum ARKit confidence (0–2) for a pixel to count.
    pub min_confidence: u8,
    /// Samples per cell before it becomes a splat (rejects sensor noise).
    pub min_observations: u32,
    /// One surfel sample per `stride`×`stride` block of colour pixels, its
    /// colour the block average. 1 (default) samples every colour pixel:
    /// each is a bilinear sub-pixel depth sample, and that density is what
    /// averages LiDAR noise out of thin surfaces. 0 = one sample per depth
    /// pixel (≈4× faster with 2× colour, measurably noisier).
    pub stride: u32,
    /// Colour averaging weight = view weight^sharpness (1 = plain average;
    /// higher favours the closest, most head-on view).
    pub color_sharpness: f32,
}

impl Default for FuseParams {
    fn default() -> Self {
        Self {
            cell: 0.006,
            near: 1.0,
            mid: 2.2,
            min_depth: 0.15,
            max_depth: 5.0,
            min_confidence: 1,
            min_observations: 2,
            stride: 1,
            color_sharpness: 2.0,
        }
    }
}

impl FuseParams {
    fn level_for(&self, d: f32) -> u8 {
        if d < self.near {
            0
        } else if d < self.mid {
            1
        } else {
            2
        }
    }

    fn cell_at(&self, level: u8) -> f32 {
        self.cell * (1 << level) as f32
    }
}

#[derive(Debug, Clone, Copy)]
struct Cell {
    pos: [f64; 3],
    normal: [f32; 3],
    color: [f32; 3],
    color_w: f32,
    weight: f32,
    count: u32,
    /// Closest observation (m) and its pixel footprint (m per colour pixel).
    best_depth: f32,
    best_footprint: f32,
    /// Most head-on observation (cos of view angle).
    best_cos: f32,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            normal: [0.0; 3],
            color: [0.0; 3],
            color_w: 0.0,
            weight: 0.0,
            count: 0,
            best_depth: f32::MAX,
            best_footprint: f32::MAX,
            best_cos: 0.0,
        }
    }
}

/// Running statistics for UI and benches.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct FuseStats {
    pub frames: u32,
    pub pixels_used: u64,
    pub pixels_rejected: u64,
    pub cells: usize,
}

/// What the scanner shows while you scan.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScanQuality {
    pub frames: u32,
    pub surfels: usize,
    /// Surface area covered, m².
    pub area_m2: f32,
    /// Share of that area with quality ≥ 0.67 (0–100).
    pub good_pct: f32,
    /// Area-weighted mean quality (0–1).
    pub quality: f32,
    /// Median achieved detail (mm): the larger of surfel size and pixel footprint.
    pub detail_mm: f32,
    /// Suggestion for the person scanning.
    pub hint: String,
}

#[derive(Debug, Clone, Copy)]
struct FrameSummary {
    t: f64,
    eye: Vec3,
    fwd: Vec3,
    median_depth: f32,
}

type Key = (u8, [i32; 3]);

#[derive(Debug, Clone)]
pub struct SurfelMap {
    pub params: FuseParams,
    cells: CellMap<Key, Cell>,
    stats: FuseStats,
    recent: VecDeque<FrameSummary>,
}

fn quality_of(c: &Cell, p: &FuseParams) -> f32 {
    let q_obs = 1.0 - (-(c.count as f32) / 4.0).exp();
    let q_dist = ((p.mid - c.best_depth) / (p.mid - 0.6)).clamp(0.0, 1.0);
    let q_ang = ((c.best_cos - 0.2) / 0.6).clamp(0.0, 1.0);
    q_obs * (0.35 + 0.65 * q_dist) * (0.5 + 0.5 * q_ang)
}

/// Red → amber → green for 0 → 0.5 → 1.
pub fn quality_color(q: f32) -> Vec3 {
    let q = q.clamp(0.0, 1.0);
    if q < 0.5 {
        let t = q / 0.5;
        [0.92, 0.22 + 0.5 * t, 0.18]
    } else {
        let t = (q - 0.5) / 0.5;
        [0.92 - 0.7 * t, 0.72 + 0.1 * t, 0.18 + 0.2 * t]
    }
}

impl SurfelMap {
    pub fn new(params: FuseParams) -> Self {
        Self {
            params,
            cells: CellMap::default(),
            stats: FuseStats::default(),
            recent: VecDeque::new(),
        }
    }

    pub fn stats(&self) -> FuseStats {
        FuseStats {
            cells: self.cells.len(),
            ..self.stats
        }
    }

    fn valid_depth(&self, f: &Frame, u: i64, v: i64) -> Option<f32> {
        if u < 0 || v < 0 || u >= f.width as i64 || v >= f.height as i64 {
            return None;
        }
        let i = v as usize * f.width as usize + u as usize;
        let d = f.depth[i];
        if !(d.is_finite() && d >= self.params.min_depth && d <= self.params.max_depth) {
            return None;
        }
        if f.confidence
            .as_ref()
            .is_some_and(|c| c[i] < self.params.min_confidence)
        {
            return None;
        }
        Some(d)
    }

    /// Fuse one frame. Returns the number of samples used.
    pub fn integrate(&mut self, f: &Frame) -> Result<u64, String> {
        f.validate()?;
        let p = self.params;
        let (w, h) = (f.width as i64, f.height as i64);
        let k = f.intrinsics;
        // 1. Per depth pixel: depth (if valid and not on an edge) and camera-frame normal.
        let n = (w * h) as usize;
        let mut good = vec![false; n];
        let mut normals = vec![[0.0f32; 3]; n];
        let mut depths_seen = Vec::with_capacity(n / 16 + 1);
        for v in 1..h - 1 {
            for u in 1..w - 1 {
                let Some(d) = self.valid_depth(f, u, v) else {
                    continue;
                };
                let nb = [(u - 1, v), (u + 1, v), (u, v - 1), (u, v + 1)]
                    .map(|(x, y)| self.valid_depth(f, x, y));
                if nb
                    .iter()
                    .any(|q| q.is_none_or(|dn| (dn - d).abs() > 0.03 * d + 0.01))
                {
                    continue;
                }
                let px = sub(
                    f.unproject((u + 1) as f32, v as f32, nb[1].unwrap_or(d)),
                    f.unproject((u - 1) as f32, v as f32, nb[0].unwrap_or(d)),
                );
                let py = sub(
                    f.unproject(u as f32, (v + 1) as f32, nb[3].unwrap_or(d)),
                    f.unproject(u as f32, (v - 1) as f32, nb[2].unwrap_or(d)),
                );
                let mut nrm = cross(px, py);
                if length(nrm) < 1e-12 {
                    continue;
                }
                nrm = normalize(nrm);
                let pc = f.unproject(u as f32, v as f32, d);
                if dot(nrm, pc) > 0.0 {
                    nrm = scale(nrm, -1.0);
                }
                let i = (v * w + u) as usize;
                good[i] = true;
                normals[i] = nrm;
                if (u + v) % 16 == 0 {
                    depths_seen.push(d);
                }
            }
        }
        let rot = |v: Vec3| {
            let m = &f.pose;
            [
                m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
                m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
                m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
            ]
        };
        // 2. Every colour pixel → sub-pixel depth by bilinear interpolation.
        let (cw, ch) = (f.color_width as i64, f.color_height as i64);
        let (sx, sy) = (cw as f32 / w as f32, ch as f32 / h as f32);
        let stride = if p.stride == 0 {
            (sx.min(sy).round() as i64).max(1)
        } else {
            p.stride as i64
        };
        let (mut used, mut rejected) = (0u64, 0u64);
        let mut cv = 0;
        while cv < ch {
            let mut cu = 0;
            while cu < cw {
                // Block centre in continuous depth-pixel coordinates.
                let bw = stride.min(cw - cu);
                let bh = stride.min(ch - cv);
                let x = (cu as f32 + 0.5 * bw as f32) / sx;
                let y = (cv as f32 + 0.5 * bh as f32) / sy;
                let block = (cu, cv, bw, bh);
                let (x0, y0) = ((x - 0.5).floor() as i64, (y - 0.5).floor() as i64);
                let (tx, ty) = (x - 0.5 - x0 as f32, y - 0.5 - y0 as f32);
                cu += stride;
                if x0 < 1 || y0 < 1 || x0 + 1 >= w - 1 || y0 + 1 >= h - 1 {
                    continue;
                }
                let idx = |u: i64, v: i64| (v * w + u) as usize;
                let corners = [
                    idx(x0, y0),
                    idx(x0 + 1, y0),
                    idx(x0, y0 + 1),
                    idx(x0 + 1, y0 + 1),
                ];
                if corners.iter().any(|&i| !good[i]) {
                    rejected += 1;
                    continue;
                }
                let ds = corners.map(|i| f.depth[i]);
                let (dmin, dmax) = ds
                    .iter()
                    .fold((f32::MAX, f32::MIN), |a, &d| (a.0.min(d), a.1.max(d)));
                if dmax - dmin > 0.02 * dmin + 0.005 {
                    rejected += 1;
                    continue;
                }
                let d = ds[0] * (1.0 - tx) * (1.0 - ty)
                    + ds[1] * tx * (1.0 - ty)
                    + ds[2] * (1.0 - tx) * ty
                    + ds[3] * tx * ty;
                let nearest = idx((x - 0.5).round() as i64, (y - 0.5).round() as i64);
                let nrm = normals[if good[nearest] { nearest } else { corners[0] }];
                let pc = [(x - k.cx) / k.fx * d, -(y - k.cy) / k.fy * d, -d];
                let cos = dot(nrm, normalize(scale(pc, -1.0)));
                if cos < 0.15 {
                    rejected += 1;
                    continue;
                }
                let pw = f.to_world(pc);
                let mut nw = rot(nrm);
                let rgb = {
                    let (bu, bv, bw, bh) = block;
                    let mut acc = [0u32; 3];
                    for yy in bv..bv + bh {
                        for xx in bu..bu + bw {
                            let ci = (yy * cw + xx) as usize * 3;
                            for j in 0..3 {
                                acc[j] += f.rgb[ci + j] as u32;
                            }
                        }
                    }
                    let n = (bw * bh) as f32 * 255.0;
                    acc.map(|c| c as f32 / n)
                };
                let weight = cos / (d * d).max(0.04);
                let level = p.level_for(d);
                let cell_size = p.cell_at(level);
                let footprint = d / (k.fx * sx);
                let key = self.snap_key(level, cell_size, pw, nw, d);
                let c = self.cells.entry(key).or_default();
                if dot(c.normal, nw) < 0.0 {
                    nw = scale(nw, -1.0);
                }
                let wc = weight.powf(p.color_sharpness);
                for j in 0..3 {
                    c.pos[j] += (pw[j] * weight) as f64;
                    c.normal[j] += nw[j] * weight;
                    c.color[j] += rgb[j] * wc;
                }
                c.color_w += wc;
                c.weight += weight;
                c.count += 1;
                if d < c.best_depth {
                    c.best_depth = d;
                    c.best_footprint = footprint;
                }
                c.best_cos = c.best_cos.max(cos);
                used += 1;
            }
            cv += stride;
        }
        self.stats.frames += 1;
        self.stats.pixels_used += used;
        self.stats.pixels_rejected += rejected;
        depths_seen.sort_by(f32::total_cmp);
        self.recent.push_back(FrameSummary {
            t: f.timestamp,
            eye: f.eye(),
            fwd: normalize(rot([0.0, 0.0, -1.0])),
            median_depth: depths_seen
                .get(depths_seen.len() / 2)
                .copied()
                .unwrap_or(0.0),
        });
        if self.recent.len() > 12 {
            self.recent.pop_front();
        }
        Ok(used)
    }

    /// Key for a new sample. Depth noise lies along the surface normal, so a
    /// noisy sample that lands a cell or two above/below an existing surfel
    /// with the same orientation joins it instead of starting a parallel
    /// layer — the surface stays one cell thick and averages its noise away.
    fn snap_key(&self, level: u8, cell: f32, pw: Vec3, nw: Vec3, d: f32) -> Key {
        let base = pw.map(|c| (c / cell).floor() as i32);
        if self.cells.contains_key(&(level, base)) {
            return (level, base);
        }
        // Expected noise along the normal: a few mm plus ~0.5 % of range.
        let tol = 0.004 + 0.006 * d;
        let reach = ((2.5 * tol) / cell).ceil().min(4.0) as i32;
        let axis = (0..3)
            .max_by(|&a, &b| nw[a].abs().total_cmp(&nw[b].abs()))
            .unwrap_or(1);
        let mut best: Option<(f32, [i32; 3])> = None;
        for step in 1..=reach {
            for sign in [-1, 1] {
                let mut k = base;
                k[axis] += sign * step;
                let Some(c) = self.cells.get(&(level, k)) else {
                    continue;
                };
                if c.weight <= 0.0 || dot(normalize(c.normal), nw).abs() < 0.8 {
                    continue;
                }
                let mean = c.pos.map(|v| (v / c.weight as f64) as f32);
                let off = dot(sub(pw, mean), normalize(c.normal)).abs();
                if off < 2.5 * tol && best.is_none_or(|(b, _)| off < b) {
                    best = Some((off, k));
                }
            }
        }
        (level, best.map_or(base, |(_, k)| k))
    }

    /// Cells that become surfels: seen enough, and not covered by a finer cell.
    fn visible(&self) -> Vec<(&Key, &Cell)> {
        let p = self.params;
        let ok = |c: &Cell| c.count >= p.min_observations;
        let mut out: Vec<(&Key, &Cell)> = self
            .cells
            .iter()
            .filter(|(_, c)| ok(c))
            .filter(|((level, _), c)| {
                if *level == 0 {
                    return true;
                }
                let pos = c.pos.map(|v| (v / c.weight as f64) as f32);
                // A finer surfel at (or right next to) this spot wins.
                !(0..*level).any(|fine| {
                    let s = p.cell_at(fine);
                    let k = pos.map(|v| (v / s).floor() as i32);
                    self.cells.get(&(fine, k)).is_some_and(ok)
                })
            })
            .collect();
        out.sort_unstable_by_key(|(k, _)| **k);
        out
    }

    fn to_splats_with(&self, color: impl Fn(&Cell) -> Vec3) -> SplatCloud {
        let p = self.params;
        let sigma_n = 0.001f32.ln();
        let mut cloud = SplatCloud::default();
        for ((level, _), c) in self.visible() {
            if length(c.normal) < 1e-9 {
                continue;
            }
            let wi = 1.0 / c.weight;
            let pos = c.pos.map(|v| (v * wi as f64) as f32);
            let n = normalize(c.normal);
            let helper = if n[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let t1 = normalize(cross(helper, n));
            let t2 = cross(n, t1);
            let q = quat_from_basis(t1, t2, n);
            let sigma_t = (0.7 * p.cell_at(*level)).ln();
            cloud.push(pos, [sigma_t, sigma_t, sigma_n], q, 0.95, color(c));
        }
        cloud
    }

    /// Current surfels as splats (deterministic order).
    pub fn to_splats(&self) -> SplatCloud {
        self.to_splats_with(|c| c.color.map(|v| (v / c.color_w.max(1e-12)).clamp(0.0, 1.0)))
    }

    /// The same surfels coloured by quality (red = needs another pass, green = done).
    pub fn to_quality_splats(&self) -> SplatCloud {
        let p = self.params;
        self.to_splats_with(|c| quality_color(quality_of(c, &p)))
    }

    /// Coverage tiles for an AR overlay: `[x, y, z, nx, ny, nz, quality]` per
    /// tile, at least `tile` metres wide, grown until at most `max_tiles`.
    pub fn coverage(&self, tile: f32, max_tiles: usize) -> (f32, Vec<f32>) {
        let p = self.params;
        let visible = self.visible();
        let mut size = tile.max(0.005);
        loop {
            let mut tiles: HashMap<[i32; 3], (Vec3, Vec3, f32, f32)> = HashMap::new();
            for ((level, _), c) in &visible {
                let pos = c.pos.map(|v| (v / c.weight as f64) as f32);
                let a = p.cell_at(*level).powi(2);
                let e = tiles
                    .entry(pos.map(|v| (v / size).floor() as i32))
                    .or_insert(([0.0; 3], [0.0; 3], 0.0, 0.0));
                e.0 = add(e.0, scale(pos, a));
                e.1 = add(e.1, scale(normalize(c.normal), a));
                e.2 += quality_of(c, &p) * a;
                e.3 += a;
            }
            if tiles.len() <= max_tiles || size > 0.5 {
                let mut keys: Vec<_> = tiles.keys().copied().collect();
                keys.sort_unstable();
                let mut out = Vec::with_capacity(keys.len() * 7);
                for k in keys {
                    let (ps, ns, qs, a) = tiles[&k];
                    let n = normalize(ns);
                    let c = scale(ps, 1.0 / a);
                    out.extend_from_slice(&[c[0], c[1], c[2], n[0], n[1], n[2], qs / a]);
                }
                return (size, out);
            }
            size *= 1.5;
        }
    }

    /// Scan summary and a hint for the person holding the phone.
    pub fn quality(&self) -> ScanQuality {
        let p = self.params;
        let visible = self.visible();
        let (mut area, mut good, mut qsum) = (0.0f32, 0.0f32, 0.0f32);
        let mut details: Vec<f32> = Vec::with_capacity(visible.len());
        for ((level, _), c) in &visible {
            let cs = p.cell_at(*level);
            let a = cs * cs;
            let q = quality_of(c, &p);
            area += a;
            qsum += q * a;
            if q >= 0.67 {
                good += a;
            }
            details.push(cs.max(c.best_footprint));
        }
        details.sort_by(f32::total_cmp);
        let good_pct = if area > 0.0 { 100.0 * good / area } else { 0.0 };
        let quality = if area > 0.0 { qsum / area } else { 0.0 };
        ScanQuality {
            frames: self.stats.frames,
            surfels: visible.len(),
            area_m2: area,
            good_pct,
            quality,
            detail_mm: details.get(details.len() / 2).copied().unwrap_or(0.0) * 1000.0,
            hint: self.hint(good_pct).to_string(),
        }
    }

    fn hint(&self, good_pct: f32) -> &'static str {
        let frames = self.stats.frames;
        if frames < 5 {
            return "Walk slowly around the room, phone at chest height";
        }
        let r: Vec<&FrameSummary> = self.recent.iter().collect();
        // Net motion over the recent window (~2 s at 5 Hz): hand jitter and
        // glancing between desk and floor cancel out, a hurried sweep doesn't.
        if let (Some(a), Some(b)) = (r.first(), r.last()) {
            let dt = (b.t - a.t) as f32;
            if dt > 0.05 && r.len() >= 4 {
                let speed = length(sub(b.eye, a.eye)) / dt;
                let turn = dot(a.fwd, b.fwd).clamp(-1.0, 1.0).acos().to_degrees() / dt;
                if speed > 0.6 || turn > 70.0 {
                    return "Slow down — smooth, steady sweeps";
                }
            }
        }
        let recent_depth = {
            let mut d: Vec<f32> = self
                .recent
                .iter()
                .rev()
                .take(5)
                .map(|s| s.median_depth)
                .filter(|&d| d > 0.0)
                .collect();
            d.sort_by(f32::total_cmp);
            d.get(d.len() / 2).copied().unwrap_or(0.0)
        };
        if recent_depth > 1.8 {
            return "Move closer for more detail";
        }
        if frames > 25 && good_pct < 50.0 {
            return "Sweep over the red areas again";
        }
        if good_pct > 85.0 && frames > 40 {
            return "Great coverage — tap Finish when you're ready";
        }
        "Looking good — keep going"
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::{Capture, Intrinsics};
    use crate::fixture::{self, layout};
    use crate::registration::{Thresholds, check_geometry};
    use crate::{Scene, VoxelizeParams};

    fn truth() -> Scene {
        let f = fixture::desk(fixture::DeskOptions::full());
        let mut truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        truth.bake_voxels(VoxelizeParams::default()).unwrap();
        truth
    }

    fn fuse(cap: &Capture) -> SurfelMap {
        let mut map = SurfelMap::new(FuseParams::default());
        for f in &cap.frames {
            map.integrate(f).unwrap();
        }
        map
    }

    fn check_twin(truth: &Scene, fused: SplatCloud, cap: &Capture) {
        // Every fused surfel lies on the true surface (within one 2 cm voxel).
        let r = check_geometry(
            &fused,
            &truth.voxels.as_ref().unwrap().grid,
            &Thresholds {
                min_coverage_strict: 0.0,
                ..Default::default()
            },
        );
        assert!(r.passed && r.coverage_near > 0.97, "{r:?}");
        let mut twin = Scene::from_source(fused, cap.gravity).unwrap();
        twin.bake_voxels(VoxelizeParams::default()).unwrap();
        let g = &twin.voxels.as_ref().unwrap().grid;
        let height = |g: &crate::VoxelGrid, x: f32, z: f32| {
            g.raycast([x, 1.5, z], [0.0, -1.0, 0.0], 3.0)
                .map(|h| 1.5 - h.t)
        };
        let gt = &truth.voxels.as_ref().unwrap().grid;
        for (x, z, true_y) in [
            (0.0, -0.2, layout::DESK_TOP_Y),
            (0.5, -0.15, layout::DESK_TOP_Y),
            (0.3, 0.3, 0.0),
        ] {
            let twin_y = height(g, x, z).expect("surface seen by the scan");
            let gt_y = height(gt, x, z).expect("ground truth");
            assert!(
                (twin_y - gt_y).abs() < 0.012,
                "({x}, {z}): twin {twin_y} vs ground-truth bake {gt_y}"
            );
            assert!(
                (twin_y - true_y).abs() <= g.voxel_size,
                "({x}, {z}): twin {twin_y} vs true {true_y}"
            );
        }
    }

    #[test]
    fn fused_scan_registers_with_ground_truth() {
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 28, 0.0);
        let map = fuse(&cap);
        let fused = map.to_splats();
        assert!(fused.len() > 40_000, "only {} surfels", fused.len());
        check_twin(&truth, fused, &cap);
    }

    #[test]
    fn noisy_lidar_still_registers() {
        // LiDAR-like depth noise (σ ≈ 4 mm + 0.4 % of range) must not break the twin.
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 28, 1.0);
        let fused = fuse(&cap).to_splats();
        check_twin(&truth, fused, &cap);
    }

    #[test]
    fn quality_and_coverage_describe_the_scan() {
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 28, 0.0);
        let map = fuse(&cap);
        let q = map.quality();
        assert!(q.area_m2 > 2.0, "{q:?}");
        assert!(q.detail_mm > 5.0 && q.detail_mm < 20.0, "{q:?}");
        assert!(q.quality > 0.3 && q.quality <= 1.0, "{q:?}");
        assert!(!q.hint.is_empty());
        let (tile, tiles) = map.coverage(0.03, 40_000);
        assert!(
            tile >= 0.03 && tiles.len() % 7 == 0 && tiles.len() / 7 > 1000,
            "{tile} {}",
            tiles.len() / 7
        );
        assert!(tiles.chunks(7).all(|t| (0.0..=1.0).contains(&t[6])));
        // A tight budget grows the tiles instead of dropping coverage.
        let (big, few) = map.coverage(0.03, 500);
        assert!(big > tile && few.len() / 7 <= 500);
        // The quality-coloured cloud has the same geometry.
        assert_eq!(map.to_quality_splats().positions, map.to_splats().positions);
    }

    #[test]
    fn upsampled_colour_is_not_worse() {
        // Colour sampled at 2× depth resolution (what Bonk Scan sends) must
        // reproduce the true surface colours better than 1×.
        let truth = truth();
        let cell = 0.005;
        let mut index: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
        for i in 0..truth.splats.len() {
            index
                .entry(truth.splats.positions[i].map(|v| (v / cell).floor() as i32))
                .or_default()
                .push(i);
        }
        // Colour error against the truly nearest ground-truth splat (≤ 1 cm away).
        let err = |cloud: SplatCloud| {
            let (mut sum, mut n) = (0.0f32, 0u32);
            for i in 0..cloud.len() {
                let p = cloud.positions[i];
                let k = p.map(|v| (v / cell).floor() as i32);
                let mut best: Option<(f32, usize)> = None;
                for dz in -2..=2 {
                    for dy in -2..=2 {
                        for dx in -2..=2 {
                            for &t in index
                                .get(&[k[0] + dx, k[1] + dy, k[2] + dz])
                                .map(Vec::as_slice)
                                .unwrap_or(&[])
                            {
                                let d = length(sub(truth.splats.positions[t], p));
                                if d < 0.01 && best.is_none_or(|(b, _)| d < b) {
                                    best = Some((d, t));
                                }
                            }
                        }
                    }
                }
                if let Some((_, t)) = best {
                    let (a, b) = (cloud.rgb(i), truth.splats.rgb(t));
                    sum += (0..3).map(|c| (a[c] - b[c]).abs()).sum::<f32>();
                    n += 1;
                }
            }
            sum / n.max(1) as f32
        };
        let lo = err(fuse(&fixture::scan_with(&truth.splats, 12, 0.0, 1)).to_splats());
        let hi = err(fuse(&fixture::scan_with(&truth.splats, 12, 0.0, 2)).to_splats());
        // Measured: no gain on this synthetic scene (its textures are no finer
        // than the depth resolution); real camera images are. Guard against
        // the 2× path making colour worse.
        assert!(hi < lo * 1.05, "colour error 2× {hi:.4} vs 1× {lo:.4}");
    }

    #[test]
    fn noise_does_not_thicken_surfaces() {
        // A noisy floor must fuse into a thin layer: surfel heights over a
        // patch of open floor stay within a few mm of the floor.
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 28, 1.0);
        let fused = fuse(&cap).to_splats();
        let floor: Vec<f32> = fused
            .positions
            .iter()
            .filter(|p| p[1] < 0.1 && (0.1..0.5).contains(&p[0]) && (0.2..0.5).contains(&p[2]))
            .map(|p| p[1])
            .collect();
        assert!(floor.len() > 200, "floor patch not scanned");
        let mean = floor.iter().sum::<f32>() / floor.len() as f32;
        let sd =
            (floor.iter().map(|y| (y - mean).powi(2)).sum::<f32>() / floor.len() as f32).sqrt();
        assert!(
            mean.abs() < 0.006 && sd < 0.006,
            "floor surfels: mean {mean:.4} m, sd {sd:.4} m"
        );
    }

    #[test]
    fn hints_react_to_how_you_scan() {
        let truth = truth();
        // Fast motion: the same frames 20 ms apart.
        let mut fast = fixture::scan(&truth.splats, 10, 0.0);
        for (i, f) in fast.frames.iter_mut().enumerate() {
            f.timestamp = i as f64 * 0.02;
        }
        assert!(
            fuse(&fast).quality().hint.contains("Slow down"),
            "{}",
            fuse(&fast).quality().hint
        );
        let few = fixture::scan(&truth.splats, 3, 0.0);
        assert!(fuse(&few).quality().hint.contains("Walk slowly"));
    }

    #[test]
    fn capture_roundtrip() {
        let truth = truth();
        let small = fixture::scan(&truth.splats, 3, 0.0);
        let back = Capture::read(&small.write().unwrap()).unwrap();
        assert_eq!(back.frames.len(), 3);
        assert_eq!(back.gravity, small.gravity);
        for (a, b) in back.frames.iter().zip(&small.frames) {
            assert_eq!(a.rgb, b.rgb);
            assert_eq!(
                (a.color_width, a.color_height),
                (b.color_width, b.color_height)
            );
            assert_eq!(a.pose, b.pose);
            for (x, y) in a.depth.iter().zip(&b.depth) {
                assert!((x - y).abs() <= 0.0005 + 1e-6 || (*y == 0.0 && *x == 0.0));
            }
        }
    }

    #[test]
    fn rejects_noise_and_bad_frames() {
        let mut map = SurfelMap::new(FuseParams::default());
        let k = Intrinsics {
            fx: 100.0,
            fy: 100.0,
            cx: 8.0,
            cy: 8.0,
        };
        let mut pose = [0.0f32; 16];
        pose[0] = 1.0;
        pose[5] = 1.0;
        pose[10] = 1.0;
        pose[15] = 1.0;
        // Salt-and-pepper depth: every pixel is a depth edge, nothing is fused.
        let depth: Vec<f32> = (0..256)
            .map(|i| if i % 2 == 0 { 1.0 } else { 3.0 })
            .collect();
        let f = Frame {
            width: 16,
            height: 16,
            intrinsics: k,
            pose,
            depth,
            confidence: None,
            rgb: vec![128; 768],
            color_width: 16,
            color_height: 16,
            timestamp: 0.0,
        };
        assert_eq!(map.integrate(&f).unwrap(), 0);
        let bad = Frame {
            rgb: vec![0; 10],
            ..f
        };
        assert!(map.integrate(&bad).is_err());
    }
}
