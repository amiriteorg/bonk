//! Dense occupancy grid used for collision, raycasts and registration checks.
//!
//! The grid is axis-aligned in the scene's *world* frame, which is the gravity
//! frame (+Y up, metres). Voxel `(x, y, z)` covers
//! `origin + [x, y, z] * voxel_size .. origin + [x+1, y+1, z+1] * voxel_size`.

use std::io::{Read, Write};

use crate::math::{Quat, Vec3, quat_conj, quat_rotate, sub};
use crate::splat::{Aabb, SplatCloud};

#[derive(Debug, Clone, PartialEq)]
pub struct VoxelGrid {
    pub origin: Vec3,
    pub voxel_size: f32,
    pub dims: [u32; 3],
    bits: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Distance along the (normalised) ray direction, in metres.
    pub t: f32,
    pub key: [i32; 3],
    /// Outward normal of the voxel face that was entered (zero if the ray starts inside).
    pub normal: Vec3,
}

/// Parameters for [`voxelize`]. Stored in the bundle so a bake is reproducible.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VoxelizeParams {
    /// Voxel edge length in metres (2–5 cm per the brief).
    pub voxel_size: f32,
    /// A voxel is solid when the opacity deposited into it reaches this.
    pub density_threshold: f32,
    /// Splats below this opacity are ignored entirely.
    pub min_opacity: f32,
    /// Splats with a standard deviation above this (metres) are treated as background/floaters.
    pub max_sigma: f32,
}

impl Default for VoxelizeParams {
    fn default() -> Self {
        Self {
            voxel_size: 0.02,
            density_threshold: 0.15,
            min_opacity: 0.1,
            max_sigma: 0.25,
        }
    }
}

impl VoxelGrid {
    pub fn new(origin: Vec3, voxel_size: f32, dims: [u32; 3]) -> Self {
        let n = dims[0] as usize * dims[1] as usize * dims[2] as usize;
        Self {
            origin,
            voxel_size,
            dims,
            bits: vec![0; n.div_ceil(64)],
        }
    }

    pub fn len(&self) -> usize {
        self.dims[0] as usize * self.dims[1] as usize * self.dims[2] as usize
    }

    pub fn is_empty(&self) -> bool {
        self.count() == 0
    }

    fn index(&self, k: [i32; 3]) -> Option<usize> {
        if (0..3).any(|i| k[i] < 0 || k[i] as u32 >= self.dims[i]) {
            return None;
        }
        let [x, y, z] = k.map(|v| v as usize);
        Some(x + self.dims[0] as usize * (y + self.dims[1] as usize * z))
    }

    pub fn get(&self, k: [i32; 3]) -> bool {
        self.index(k)
            .is_some_and(|i| self.bits[i / 64] >> (i % 64) & 1 == 1)
    }

    pub fn set(&mut self, k: [i32; 3], v: bool) {
        if let Some(i) = self.index(k) {
            if v {
                self.bits[i / 64] |= 1 << (i % 64);
            } else {
                self.bits[i / 64] &= !(1 << (i % 64));
            }
        }
    }

    pub fn count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn key_of(&self, p: Vec3) -> [i32; 3] {
        [0, 1, 2].map(|i| ((p[i] - self.origin[i]) / self.voxel_size).floor() as i32)
    }

    pub fn center_of(&self, k: [i32; 3]) -> Vec3 {
        [0, 1, 2].map(|i| self.origin[i] + (k[i] as f32 + 0.5) * self.voxel_size)
    }

    pub fn occupied_at(&self, p: Vec3) -> bool {
        self.get(self.key_of(p))
    }

    /// True if any voxel within `r` voxels (Chebyshev distance) of `k` is set.
    pub fn any_within(&self, k: [i32; 3], r: i32) -> bool {
        for z in -r..=r {
            for y in -r..=r {
                for x in -r..=r {
                    if self.get([k[0] + x, k[1] + y, k[2] + z]) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn bounds(&self) -> Aabb {
        Aabb {
            min: self.origin,
            max: [0, 1, 2].map(|i| self.origin[i] + self.dims[i] as f32 * self.voxel_size),
        }
    }

    /// Iterate over all occupied voxel keys.
    pub fn occupied(&self) -> impl Iterator<Item = [i32; 3]> + '_ {
        let (dx, dy) = (self.dims[0] as usize, self.dims[1] as usize);
        self.bits.iter().enumerate().flat_map(move |(wi, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros() as usize;
                w &= w - 1;
                let i = wi * 64 + b;
                Some([
                    (i % dx) as i32,
                    ((i / dx) % dy) as i32,
                    (i / (dx * dy)) as i32,
                ])
            })
        })
    }

    /// Tight bounds (in voxel keys, inclusive) of the occupied set.
    pub fn occupied_key_bounds(&self) -> Option<([i32; 3], [i32; 3])> {
        let mut lo = [i32::MAX; 3];
        let mut hi = [i32::MIN; 3];
        let mut any = false;
        for k in self.occupied() {
            any = true;
            for i in 0..3 {
                lo[i] = lo[i].min(k[i]);
                hi[i] = hi[i].max(k[i]);
            }
        }
        any.then_some((lo, hi))
    }

    /// Amanatides–Woo traversal. `dir` need not be normalised.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<RayHit> {
        let len = crate::math::length(dir);
        if len == 0.0 {
            return None;
        }
        let d = crate::math::scale(dir, 1.0 / len);
        // Clip the ray to the grid box.
        let b = self.bounds();
        let (mut t0, mut t1) = (0.0f32, max_t);
        for i in 0..3 {
            if d[i].abs() < 1e-12 {
                if origin[i] < b.min[i] || origin[i] >= b.max[i] {
                    return None;
                }
            } else {
                let inv = 1.0 / d[i];
                let (mut a, mut c) = ((b.min[i] - origin[i]) * inv, (b.max[i] - origin[i]) * inv);
                if a > c {
                    std::mem::swap(&mut a, &mut c);
                }
                t0 = t0.max(a);
                t1 = t1.min(c);
            }
        }
        if t0 > t1 {
            return None;
        }
        let start = [0, 1, 2].map(|i| origin[i] + d[i] * (t0 + 1e-6));
        let mut k = self.key_of(start);
        for i in 0..3 {
            k[i] = k[i].clamp(0, self.dims[i] as i32 - 1);
        }
        let step = d.map(|v| if v > 0.0 { 1 } else { -1 });
        let mut t_max = [0.0f32; 3];
        let mut t_delta = [f32::INFINITY; 3];
        for i in 0..3 {
            if d[i].abs() > 1e-12 {
                let edge =
                    self.origin[i] + (k[i] + i32::from(step[i] > 0)) as f32 * self.voxel_size;
                t_max[i] = (edge - origin[i]) / d[i];
                t_delta[i] = self.voxel_size / d[i].abs();
            } else {
                t_max[i] = f32::INFINITY;
            }
        }
        let mut normal = [0.0f32; 3];
        let mut t = t0;
        loop {
            if self.get(k) {
                return Some(RayHit { t, key: k, normal });
            }
            let axis = if t_max[0] < t_max[1] {
                if t_max[0] < t_max[2] { 0 } else { 2 }
            } else if t_max[1] < t_max[2] {
                1
            } else {
                2
            };
            t = t_max[axis];
            if t > t1 {
                return None;
            }
            k[axis] += step[axis];
            if k[axis] < 0 || k[axis] >= self.dims[axis] as i32 {
                return None;
            }
            t_max[axis] += t_delta[axis];
            normal = [0.0; 3];
            normal[axis] = -step[axis] as f32;
        }
    }

    /// Decompose the occupied set into disjoint axis-aligned boxes (greedy
    /// merge along x, then z, then y). Returns `(min_key, size_in_voxels)`.
    /// The union of the boxes is exactly the occupied set.
    pub fn greedy_boxes(&self) -> Vec<([i32; 3], [i32; 3])> {
        let [dx, dy, dz] = self.dims.map(|d| d as i32);
        let mut used = VoxelGrid::new(self.origin, self.voxel_size, self.dims);
        let free = |used: &VoxelGrid, k: [i32; 3]| self.get(k) && !used.get(k);
        let mut out = Vec::new();
        for y in 0..dy {
            for z in 0..dz {
                for x in 0..dx {
                    if !free(&used, [x, y, z]) {
                        continue;
                    }
                    let mut sx = 1;
                    while x + sx < dx && free(&used, [x + sx, y, z]) {
                        sx += 1;
                    }
                    let mut sz = 1;
                    while z + sz < dz && (0..sx).all(|i| free(&used, [x + i, y, z + sz])) {
                        sz += 1;
                    }
                    let mut sy = 1;
                    while y + sy < dy
                        && (0..sz).all(|k| (0..sx).all(|i| free(&used, [x + i, y + sy, z + k])))
                    {
                        sy += 1;
                    }
                    for j in 0..sy {
                        for k in 0..sz {
                            for i in 0..sx {
                                used.set([x + i, y + j, z + k], true);
                            }
                        }
                    }
                    out.push(([x, y, z], [sx, sy, sz]));
                }
            }
        }
        out
    }

    /// Raw little-endian bitset, deflate-compressed.
    pub fn to_compressed(&self) -> Vec<u8> {
        let mut enc =
            flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        for w in &self.bits {
            enc.write_all(&w.to_le_bytes()).expect("in-memory write");
        }
        enc.finish().expect("in-memory write")
    }

    pub fn from_compressed(
        origin: Vec3,
        voxel_size: f32,
        dims: [u32; 3],
        data: &[u8],
    ) -> Result<Self, String> {
        let mut g = Self::new(origin, voxel_size, dims);
        let mut raw = Vec::with_capacity(g.bits.len() * 8);
        flate2::read::DeflateDecoder::new(data)
            .read_to_end(&mut raw)
            .map_err(|e| format!("voxels: {e}"))?;
        if raw.len() != g.bits.len() * 8 {
            return Err(format!(
                "voxels: {} bytes, expected {}",
                raw.len(),
                g.bits.len() * 8
            ));
        }
        for (w, c) in g.bits.iter_mut().zip(raw.as_chunks::<8>().0) {
            *w = u64::from_le_bytes(*c);
        }
        Ok(g)
    }

    /// Resample into a new world frame: `p_dst = R p_src + t`.
    /// Conservative: a destination voxel is solid if any of 8 sub-samples lands in a solid source voxel.
    pub fn transformed(&self, rotation: Quat, translation: Vec3, voxel_size: f32) -> VoxelGrid {
        let mut b = Aabb::EMPTY;
        for k in self.occupied() {
            for c in 0..8 {
                let corner = [0, 1, 2]
                    .map(|i| self.origin[i] + (k[i] + ((c >> i) & 1)) as f32 * self.voxel_size);
                b.grow(crate::math::add(quat_rotate(rotation, corner), translation));
            }
        }
        if b.is_empty() {
            return VoxelGrid::new([0.0; 3], voxel_size, [1, 1, 1]);
        }
        let origin = b.min.map(|v| (v / voxel_size).floor() * voxel_size);
        let dims = [0, 1, 2].map(|i| (((b.max[i] - origin[i]) / voxel_size).ceil() as u32).max(1));
        let mut out = VoxelGrid::new(origin, voxel_size, dims);
        let inv = quat_conj(rotation);
        for z in 0..dims[2] as i32 {
            for y in 0..dims[1] as i32 {
                for x in 0..dims[0] as i32 {
                    let c = out.center_of([x, y, z]);
                    let hit = (0..8).any(|s| {
                        let o = [0, 1, 2].map(|i| (((s >> i) & 1) as f32 - 0.5) * 0.5 * voxel_size);
                        let p = quat_rotate(inv, sub(crate::math::add(c, o), translation));
                        self.occupied_at(p)
                    });
                    if hit {
                        out.set([x, y, z], true);
                    }
                }
            }
        }
        out
    }
}

/// Bake a collision field from splats by splatting each Gaussian's opacity
/// into the voxels its footprint covers.
///
/// Each splat deposits its opacity, spread over sample points within ±1.5σ
/// along every axis wider than a quarter voxel (weights ∝ the Gaussian,
/// normalised to sum to α). A voxel is solid once its deposited opacity
/// reaches `density_threshold`. A thin surface therefore yields a shell one
/// voxel thick sitting exactly where the splats are — summing *evaluated*
/// densities instead thickens dense flat surfaces by 1–2 voxels (we measured
/// a desk 3 cm too high that way).
pub fn voxelize(splats: &SplatCloud, p: &VoxelizeParams) -> VoxelGrid {
    let vs = p.voxel_size;
    let keep: Vec<usize> = (0..splats.len())
        .filter(|&i| splats.opacities[i] >= p.min_opacity && splats.max_sigma(i) <= p.max_sigma)
        .collect();
    let mut b = Aabb::EMPTY;
    for &i in &keep {
        let e = 1.5 * splats.max_sigma(i);
        b.grow(sub(splats.positions[i], [e; 3]));
        b.grow(crate::math::add(splats.positions[i], [e; 3]));
    }
    if b.is_empty() {
        return VoxelGrid::new([0.0; 3], vs, [1, 1, 1]);
    }
    let pad = vs;
    let phase = [
        lateral_phase(splats, &keep, vs, 0),
        vertical_phase(splats, &keep, vs),
        lateral_phase(splats, &keep, vs, 2),
    ];
    let origin = [0, 1, 2].map(|i| phase[i] + ((b.min[i] - pad - phase[i]) / vs).floor() * vs);
    let dims = [0, 1, 2].map(|i| ((b.max[i] + pad - origin[i]) / vs).ceil() as u32 + 1);
    let mut grid = VoxelGrid::new(origin, vs, dims);
    let mut mass = vec![0.0f32; grid.len()];
    let mut samples: Vec<(Vec3, f32)> = Vec::with_capacity(729);
    for &i in &keep {
        let ls = splats.log_scales[i];
        let sigma = [ls[0].exp(), ls[1].exp(), ls[2].exp()];
        let rot = crate::math::quat_to_mat3(crate::math::quat_normalize(splats.rotations[i]));
        let n = sigma.map(|s| {
            if s < 0.25 * vs {
                1
            } else {
                ((3.0 * s / (0.5 * vs)).ceil() as usize).clamp(3, 9) | 1
            }
        });
        let at = |k: usize, j: usize| {
            if n[k] == 1 {
                0.0
            } else {
                -1.5 + 3.0 * j as f32 / (n[k] - 1) as f32
            }
        };
        samples.clear();
        let mut wsum = 0.0;
        for jz in 0..n[2] {
            for jy in 0..n[1] {
                for jx in 0..n[0] {
                    let u = [at(0, jx), at(1, jy), at(2, jz)];
                    let w = (-0.5 * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2])).exp();
                    let local = [u[0] * sigma[0], u[1] * sigma[1], u[2] * sigma[2]];
                    let world = [0, 1, 2].map(|r| {
                        splats.positions[i][r]
                            + rot[r][0] * local[0]
                            + rot[r][1] * local[1]
                            + rot[r][2] * local[2]
                    });
                    samples.push((world, w));
                    wsum += w;
                }
            }
        }
        let scale = splats.opacities[i] / wsum;
        for &(q, w) in &samples {
            if let Some(idx) = grid.index(grid.key_of(q)) {
                mass[idx] += w * scale;
            }
        }
    }
    // Adaptive solidity: a voxel needs at least 20 % of the evidence of a
    // typical surface voxel (75th percentile, capped at 1.5). Dense noisy
    // scans otherwise grow a second layer from the tail of the depth noise;
    // sparse or pristine data keeps the configured floor.
    let mut seen: Vec<f32> = mass
        .iter()
        .copied()
        .filter(|&m| m >= p.density_threshold)
        .collect();
    let threshold = if seen.is_empty() {
        p.density_threshold
    } else {
        let k = seen.len() * 3 / 4;
        let (_, p75, _) = seen.select_nth_unstable_by(k, f32::total_cmp);
        p.density_threshold.max((0.2 * *p75).min(1.5))
    };
    for (idx, &m) in mass.iter().enumerate() {
        if m >= threshold {
            grid.bits[idx / 64] |= 1 << (idx % 64);
        }
    }
    grid
}

/// Splats whose thin axis is (nearly) parallel to world `axis`, as their
/// coordinate along that axis.
fn plane_coords(splats: &SplatCloud, keep: &[usize], axis: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for &i in keep {
        let ls = splats.log_scales[i];
        let thin = if ls[0] <= ls[1] && ls[0] <= ls[2] {
            0
        } else if ls[1] <= ls[2] {
            1
        } else {
            2
        };
        let m = crate::math::quat_to_mat3(crate::math::quat_normalize(splats.rotations[i]));
        if m[axis][thin].abs() > 0.95 {
            out.push(splats.positions[i][axis]);
        }
    }
    out
}

/// Choose the grid's phase along a horizontal axis so vertical surfaces
/// (walls, desk sides) sit mid-voxel. A wall lying on a voxel boundary
/// straddles it and doubles in thickness — we measured +29% voxels on the
/// fixture from 0.2 mm of SPZ quantisation alone.
fn lateral_phase(splats: &SplatCloud, keep: &[usize], vs: f32, axis: usize) -> f32 {
    let coords = plane_coords(splats, keep, axis);
    if coords.is_empty() {
        return 0.0;
    }
    (0..16)
        .map(|k| k as f32 * vs / 16.0)
        .map(|phase| {
            let err: f32 = coords
                .iter()
                .map(|&c| (((c - phase) / vs).rem_euclid(1.0) - 0.5).abs())
                .sum();
            (phase, err)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0.0, |(phase, _)| phase)
}

/// Choose the grid's vertical phase so horizontal surfaces (floor, desk,
/// keyboard) sit just under a voxel boundary. A surface at height `h` ends up
/// with a collision top at the first boundary above `h + 4 mm`; we pick the
/// phase (in 1/16-voxel steps) minimising the mean `top − h` over splats
/// whose thin axis is vertical. Without this, a surface can float up to one
/// full voxel above where it is drawn.
fn vertical_phase(splats: &SplatCloud, keep: &[usize], vs: f32) -> f32 {
    // Splat footprints extend ±1.5σ along the normal (≈ 2 mm for scanned
    // surfaces) and import quantisation moves centres by ~0.2 mm, so keep the
    // boundary ≥ 4 mm above a surface or a floor can straddle it and double.
    // Noisy scans (LiDAR) spread a flat surface over several mm: add 2.5×
    // the measured vertical noise of horizontal surfaces.
    let heights = plane_coords(splats, keep, 1);
    if heights.is_empty() {
        return 0.0;
    }
    // A surface must clear the boundary above by 4 mm + 1.5σ and the one
    // below by 2 mm + 1.5σ, or its noise spills into a second layer. Among
    // phases that keep surfaces clear, prefer the lowest collision top.
    let sigma = vertical_noise(&heights);
    let (up, down) = (0.004 + 1.5 * sigma, 0.002 + 1.5 * sigma);
    (0..32)
        .map(|k| k as f32 * vs / 32.0)
        .map(|phase| {
            let err: f32 = heights
                .iter()
                .map(|&h| {
                    let above = phase + ((h - phase) / vs).ceil() * vs;
                    let below = above - vs;
                    let straddles = above - h < up || h - below < down;
                    let top = if above - h < up { above + vs } else { above };
                    (top - h) + if straddles { 2.0 * vs } else { 0.0 }
                })
                .sum();
            (phase, err)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0.0, |(phase, _)| phase)
}

/// Robust spread (σ, metres) of horizontal-surface heights around their own
/// surfaces: cluster sorted heights at 15 mm gaps, take each big cluster's
/// deviations from its median, and return 1.4826 × the pooled MAD.
fn vertical_noise(heights: &[f32]) -> f32 {
    let mut h = heights.to_vec();
    h.sort_by(f32::total_cmp);
    let mut devs = Vec::new();
    let mut start = 0;
    for i in 1..=h.len() {
        if i == h.len() || h[i] - h[i - 1] > 0.015 {
            let c = &h[start..i];
            if c.len() >= 50 {
                let med = c[c.len() / 2];
                devs.extend(c.iter().map(|x| (x - med).abs()));
            }
            start = i;
        }
    }
    if devs.is_empty() {
        return 0.0;
    }
    let k = devs.len() / 2;
    let (_, mad, _) = devs.select_nth_unstable_by(k, f32::total_cmp);
    1.4826 * *mad
}

/// PlayCanvas `splat-transform` `.voxel.json` metadata (the fields we use).
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlayCanvasVoxelMeta {
    pub version: String,
    pub grid_bounds: PcBounds,
    pub voxel_resolution: f32,
    pub leaf_size: u32,
    pub tree_depth: u32,
    pub node_count: usize,
    pub leaf_data_count: usize,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct PcBounds {
    pub min: Vec<f32>,
    pub max: Vec<f32>,
}

const PC_SOLID_LEAF: u32 = 0xff00_0000;

/// Decode a PlayCanvas sparse voxel octree (`.voxel.json` + `.voxel.bin`).
///
/// Nodes use the Laine–Karras layout: interior `childMask << 24 | firstChild`,
/// solid leaf `0xFF000000`, mixed leaf (4×4×4 block) `leafDataIndex` with a
/// 64-bit mask in `leafData[2i..2i+2]`, bit `x + 4y + 16z`. Octant `x | y<<1 | z<<2`.
pub fn read_playcanvas(json: &str, bin: &[u8]) -> Result<VoxelGrid, String> {
    let meta: PlayCanvasVoxelMeta =
        serde_json::from_str(json).map_err(|e| format!("voxel.json: {e}"))?;
    if meta.leaf_size != 4 {
        return Err(format!(
            "voxel.json: leafSize {} unsupported",
            meta.leaf_size
        ));
    }
    if meta.grid_bounds.min.len() != 3 || meta.grid_bounds.max.len() != 3 {
        return Err("voxel.json: gridBounds must be 3D".into());
    }
    let words = meta.node_count + meta.leaf_data_count;
    if bin.len() < words * 4 {
        return Err(format!(
            "voxel.bin: {} bytes, expected {}",
            bin.len(),
            words * 4
        ));
    }
    let word =
        |i: usize| u32::from_le_bytes([bin[i * 4], bin[i * 4 + 1], bin[i * 4 + 2], bin[i * 4 + 3]]);
    let vs = meta.voxel_resolution;
    let origin = [
        meta.grid_bounds.min[0],
        meta.grid_bounds.min[1],
        meta.grid_bounds.min[2],
    ];
    let dims = [0, 1, 2].map(|i| {
        ((meta.grid_bounds.max[i] - origin[i]) / vs)
            .round()
            .max(1.0) as u32
    });
    let mut grid = VoxelGrid::new(origin, vs, dims);
    if meta.node_count == 0 {
        return Ok(grid);
    }
    // (node index, level, block coordinate of the node's min corner)
    let mut stack = vec![(0usize, meta.tree_depth, [0i32; 3])];
    while let Some((ni, level, b)) = stack.pop() {
        if ni >= meta.node_count {
            return Err(format!("voxel.bin: node {ni} out of range"));
        }
        let w = word(ni);
        let blocks = 1i32 << level;
        if w == PC_SOLID_LEAF {
            let v0 = b.map(|c| c * 4);
            for z in 0..blocks * 4 {
                for y in 0..blocks * 4 {
                    for x in 0..blocks * 4 {
                        grid.set([v0[0] + x, v0[1] + y, v0[2] + z], true);
                    }
                }
            }
        } else if w >> 24 == 0 {
            if level != 0 {
                return Err(format!("voxel.bin: mixed leaf at level {level}"));
            }
            let li = (w & 0x00ff_ffff) as usize;
            if li * 2 + 1 >= meta.leaf_data_count {
                return Err(format!("voxel.bin: leaf {li} out of range"));
            }
            let lo = word(meta.node_count + li * 2) as u64;
            let hi = word(meta.node_count + li * 2 + 1) as u64;
            let mask = lo | (hi << 32);
            for bit in 0..64 {
                if mask >> bit & 1 == 1 {
                    let (x, y, z) = (bit & 3, (bit >> 2) & 3, bit >> 4);
                    grid.set([b[0] * 4 + x, b[1] * 4 + y, b[2] * 4 + z], true);
                }
            }
        } else {
            if level == 0 {
                return Err("voxel.bin: interior node at block level".into());
            }
            let mask = w >> 24;
            let first = (w & 0x00ff_ffff) as usize;
            let half = blocks / 2;
            let mut child = first;
            for oct in 0..8 {
                if mask >> oct & 1 == 1 {
                    let o = [oct & 1, (oct >> 1) & 1, (oct >> 2) & 1].map(|v| v * half);
                    stack.push((child, level - 1, [b[0] + o[0], b[1] + o[1], b[2] + o[2]]));
                    child += 1;
                }
            }
        }
    }
    Ok(grid)
}

/// PlayCanvas writes voxels in its engine frame, which is the PLY/SPZ data
/// frame rotated 180° about Z (`x → −x`, `y → −y`). Convert back so the grid
/// lines up with the splats it was baked from (verified against
/// splat-transform v3.13.1 by the registration test in `tests/interop.rs`).
pub fn playcanvas_to_data_frame(g: &VoxelGrid) -> VoxelGrid {
    let vs = g.voxel_size;
    let b = g.bounds();
    let origin = [-b.max[0], -b.max[1], b.min[2]];
    let mut out = VoxelGrid::new(origin, vs, g.dims);
    let [dx, dy, _] = g.dims.map(|d| d as i32);
    for k in g.occupied() {
        out.set([dx - 1 - k[0], dy - 1 - k[1], k[2]], true);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raycast_hits_floor() {
        let mut g = VoxelGrid::new([-1.0, 0.0, -1.0], 0.1, [20, 10, 20]);
        for z in 0..20 {
            for x in 0..20 {
                g.set([x, 0, z], true);
            }
        }
        let hit = g
            .raycast([0.05, 0.85, 0.05], [0.0, -1.0, 0.0], 10.0)
            .unwrap();
        assert!((hit.t - 0.75).abs() < 1e-4, "{hit:?}");
        assert_eq!(hit.normal, [0.0, 1.0, 0.0]);
        let diag = g
            .raycast([-0.95, 0.5, -0.95], [1.0, -0.5, 1.0], 10.0)
            .unwrap();
        assert_eq!(diag.key[1], 0);
        assert!(g.raycast([0.0, 0.5, 0.0], [0.0, 1.0, 0.0], 10.0).is_none());
        // Starting outside the grid still finds it.
        let outside = g
            .raycast([0.05, 5.0, 0.05], [0.0, -1.0, 0.0], 10.0)
            .unwrap();
        assert!((outside.t - 4.9).abs() < 1e-3);
    }

    #[test]
    fn compressed_roundtrip() {
        let mut g = VoxelGrid::new([0.5, -1.0, 2.0], 0.02, [33, 17, 9]);
        for i in 0..200 {
            g.set([i % 33, (i * 7) % 17, (i * 3) % 9], true);
        }
        let back =
            VoxelGrid::from_compressed(g.origin, g.voxel_size, g.dims, &g.to_compressed()).unwrap();
        assert_eq!(back, g);
        assert_eq!(back.occupied().count(), g.count());
    }

    #[test]
    fn voxelize_flat_surface_has_no_holes() {
        // 1 m x 1 m plane of thin splats at y = 0.013 (deliberately off voxel centres).
        let mut s = SplatCloud::default();
        let step = 0.01;
        for iz in 0..100 {
            for ix in 0..100 {
                let p = [ix as f32 * step, 0.013, iz as f32 * step];
                s.push(
                    p,
                    [(0.006f32).ln(), (0.001f32).ln(), (0.006f32).ln()],
                    [0.0, 0.0, 0.0, 1.0],
                    0.9,
                    [0.5; 3],
                );
            }
        }
        let g = voxelize(&s, &VoxelizeParams::default());
        // Every column under the plane must be blocked.
        for iz in 5..95 {
            for ix in 5..95 {
                let p = [ix as f32 * step, 0.3, iz as f32 * step];
                let hit = g.raycast(p, [0.0, -1.0, 0.0], 1.0);
                assert!(hit.is_some(), "hole at {p:?}");
                let y = 0.3 - hit.unwrap().t;
                assert!((y - 0.013).abs() < 0.03, "surface at wrong height {y}");
            }
        }
    }

    #[test]
    fn greedy_boxes_cover_exactly() {
        let mut g = VoxelGrid::new([0.0; 3], 0.1, [12, 7, 9]);
        let mut seed = 3u32;
        for _ in 0..300 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let k = [
                (seed >> 8) as i32 % 12,
                (seed >> 13) as i32 % 7,
                (seed >> 18) as i32 % 9,
            ];
            g.set(k, true);
        }
        for x in 0..12 {
            for z in 0..9 {
                g.set([x, 0, z], true);
            }
        }
        let boxes = g.greedy_boxes();
        let mut rebuilt = VoxelGrid::new(g.origin, g.voxel_size, g.dims);
        let mut volume = 0;
        for (k, s) in &boxes {
            volume += s[0] * s[1] * s[2];
            for z in 0..s[2] {
                for y in 0..s[1] {
                    for x in 0..s[0] {
                        let key = [k[0] + x, k[1] + y, k[2] + z];
                        assert!(!rebuilt.get(key), "boxes overlap");
                        rebuilt.set(key, true);
                    }
                }
            }
        }
        assert_eq!(rebuilt, g);
        assert_eq!(volume as usize, g.count());
        assert!(
            boxes.len() < g.count() / 2,
            "merging should reduce box count"
        );
    }

    #[test]
    fn transformed_identity_preserves_set() {
        let mut g = VoxelGrid::new([0.0; 3], 0.05, [10, 10, 10]);
        g.set([2, 3, 4], true);
        g.set([7, 1, 0], true);
        let t = g.transformed([0.0, 0.0, 0.0, 1.0], [0.0; 3], 0.05);
        assert_eq!(t.count(), 2);
        assert!(t.occupied_at(g.center_of([2, 3, 4])));
        assert!(t.occupied_at(g.center_of([7, 1, 0])));
    }
}
