//! RGB-D fusion: depth frames from a LiDAR phone (or WebXR depth sensing)
//! → a surfel splat cloud in the device's gravity-aligned world frame.
//!
//! Each valid depth pixel is back-projected, given a normal from its
//! neighbours, and averaged into a hashed surfel cell (default 1 cm). A cell
//! seen in at least `min_observations` pixels becomes one flat Gaussian
//! splat lying in the surface: two tangent σ that overlap the neighbours,
//! and a 1 mm normal σ.
//!
//! These are **surfel splats**, not optimised 3DGS. They look coarser than
//! a trained scan but they are metric, available seconds after capture, and
//! they are exactly where the LiDAR measured the surface, which is what
//! physics needs. On-device 3DGS training (Afterfield path) can replace the
//! render layer later without changing the collision field.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::capture::Frame;
use crate::math::{Vec3, cross, dot, length, normalize, quat_from_basis, scale, sub};
use crate::splat::SplatCloud;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FuseParams {
    /// Surfel cell edge, metres.
    pub cell: f32,
    pub min_depth: f32,
    pub max_depth: f32,
    /// Minimum ARKit confidence (0–2) for a pixel to count.
    pub min_confidence: u8,
    /// Pixels seen per cell before it becomes a splat (rejects sensor noise).
    pub min_observations: u32,
    /// Process every `stride`-th pixel in each direction.
    pub stride: u32,
}

impl Default for FuseParams {
    fn default() -> Self {
        Self {
            cell: 0.01,
            min_depth: 0.15,
            max_depth: 5.0,
            min_confidence: 1,
            min_observations: 2,
            stride: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Cell {
    pos: [f64; 3],
    normal: [f32; 3],
    color: [f32; 3],
    weight: f32,
    count: u32,
}

/// Running statistics for UI and benches.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct FuseStats {
    pub frames: u32,
    pub pixels_used: u64,
    pub pixels_rejected: u64,
    pub cells: usize,
}

#[derive(Debug, Clone)]
pub struct SurfelMap {
    pub params: FuseParams,
    cells: HashMap<[i32; 3], Cell>,
    stats: FuseStats,
}

impl SurfelMap {
    pub fn new(params: FuseParams) -> Self {
        Self {
            params,
            cells: HashMap::new(),
            stats: FuseStats::default(),
        }
    }

    pub fn stats(&self) -> FuseStats {
        FuseStats {
            cells: self.cells.len(),
            ..self.stats
        }
    }

    fn depth_at(&self, f: &Frame, u: i64, v: i64) -> Option<f32> {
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

    /// Fuse one frame. Returns the number of pixels used.
    pub fn integrate(&mut self, f: &Frame) -> Result<u64, String> {
        f.validate()?;
        let p = self.params;
        let (w, h) = (f.width as i64, f.height as i64);
        let rot = |v: Vec3| {
            let m = &f.pose;
            [
                m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
                m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
                m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
            ]
        };
        let stride = p.stride.max(1) as i64;
        let mut used = 0u64;
        let mut rejected = 0u64;
        let mut v = 1;
        while v < h - 1 {
            let mut u = 1;
            while u < w - 1 {
                let Some(d) = self.depth_at(f, u, v) else {
                    u += stride;
                    continue;
                };
                // Neighbours for the normal; reject flying pixels at depth edges.
                let nb = [(u - 1, v), (u + 1, v), (u, v - 1), (u, v + 1)]
                    .map(|(x, y)| self.depth_at(f, x, y));
                let edge = nb
                    .iter()
                    .any(|n| n.is_none_or(|dn| (dn - d).abs() > 0.03 * d + 0.01));
                if edge {
                    rejected += 1;
                    u += stride;
                    continue;
                }
                let pc = f.unproject(u as f32, v as f32, d);
                let px = sub(
                    f.unproject((u + 1) as f32, v as f32, nb[1].unwrap_or(d)),
                    f.unproject((u - 1) as f32, v as f32, nb[0].unwrap_or(d)),
                );
                let py = sub(
                    f.unproject(u as f32, (v + 1) as f32, nb[3].unwrap_or(d)),
                    f.unproject(u as f32, (v - 1) as f32, nb[2].unwrap_or(d)),
                );
                let mut n = cross(px, py);
                if length(n) < 1e-12 {
                    rejected += 1;
                    u += stride;
                    continue;
                }
                n = normalize(n);
                let to_cam = normalize(scale(pc, -1.0));
                if dot(n, to_cam) < 0.0 {
                    n = scale(n, -1.0);
                }
                let cos = dot(n, to_cam);
                if cos < 0.15 {
                    rejected += 1;
                    u += stride;
                    continue;
                }
                let pw = f.to_world(pc);
                let mut nw = rot(n);
                let i = v as usize * f.width as usize + u as usize;
                let rgb =
                    [f.rgb[i * 3], f.rgb[i * 3 + 1], f.rgb[i * 3 + 2]].map(|c| c as f32 / 255.0);
                let weight = cos / (d * d).max(0.04);
                let key = pw.map(|c| (c / p.cell).floor() as i32);
                let cell = self.cells.entry(key).or_default();
                if dot(cell.normal, nw) < 0.0 {
                    nw = scale(nw, -1.0);
                }
                for k in 0..3 {
                    cell.pos[k] += (pw[k] * weight) as f64;
                    cell.normal[k] += nw[k] * weight;
                    cell.color[k] += rgb[k] * weight;
                }
                cell.weight += weight;
                cell.count += 1;
                used += 1;
                u += stride;
            }
            v += stride;
        }
        self.stats.frames += 1;
        self.stats.pixels_used += used;
        self.stats.pixels_rejected += rejected;
        Ok(used)
    }

    /// Current surfels as splats (deterministic order).
    pub fn to_splats(&self) -> SplatCloud {
        let p = self.params;
        let mut keys: Vec<&[i32; 3]> = self
            .cells
            .iter()
            .filter(|(_, c)| c.count >= p.min_observations)
            .map(|(k, _)| k)
            .collect();
        keys.sort_unstable();
        let mut cloud = SplatCloud::default();
        let sigma_t = (0.7 * p.cell).ln();
        let sigma_n = 0.001f32.ln();
        for k in keys {
            let c = &self.cells[k];
            let wi = 1.0 / c.weight;
            let pos = c.pos.map(|v| (v * wi as f64) as f32);
            let n = normalize(c.normal);
            if length(c.normal) < 1e-9 {
                continue;
            }
            let helper = if n[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let t1 = normalize(cross(helper, n));
            let t2 = cross(n, t1);
            let q = quat_from_basis(t1, t2, n);
            let rgb = c.color.map(|v| (v * wi).clamp(0.0, 1.0));
            let opacity = (0.55 + 0.1 * c.count as f32).min(0.95);
            cloud.push(pos, [sigma_t, sigma_t, sigma_n], q, opacity, rgb);
        }
        cloud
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

    /// Ground-truth desk in the world frame, plus a LiDAR-like orbit around it.
    fn scan_fixture() -> (Scene, Capture) {
        let f = fixture::desk(fixture::DeskOptions::full());
        let mut truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        truth.bake_voxels(VoxelizeParams::default()).unwrap();
        let k = Intrinsics {
            fx: 212.0,
            fy: 212.0,
            cx: 128.0,
            cy: 96.0,
        };
        let mut cap = Capture::gravity_aligned("synthetic LiDAR", 600);
        for i in 0..28 {
            let a = -1.25 + 2.5 * i as f32 / 27.0;
            let r = 1.25 + 0.2 * (i % 3) as f32;
            let eye = [
                r * a.sin(),
                1.05 + 0.25 * (i % 2) as f32,
                -0.45 + r * a.cos(),
            ];
            let target = [0.25 * a.sin(), 0.6, -0.5];
            cap.frames.push(fixture::render_rgbd(
                &truth.splats,
                eye,
                target,
                256,
                192,
                k,
            ));
        }
        (truth, cap)
    }

    #[test]
    fn fused_scan_registers_with_ground_truth() {
        let (truth, cap) = scan_fixture();
        let mut map = SurfelMap::new(FuseParams::default());
        for f in &cap.frames {
            map.integrate(f).unwrap();
        }
        let fused = map.to_splats();
        assert!(fused.len() > 20_000, "only {} surfels", fused.len());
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
        // The twin built from the scan puts the desk and floor where they are.
        let mut twin = Scene::from_source(fused, cap.gravity).unwrap();
        twin.bake_voxels(VoxelizeParams::default()).unwrap();
        let g = &twin.voxels.as_ref().unwrap().grid;
        let height = |g: &crate::VoxelGrid, x: f32, z: f32| {
            g.raycast([x, 1.5, z], [0.0, -1.0, 0.0], 3.0)
                .map(|h| 1.5 - h.t)
        };
        let gt = &truth.voxels.as_ref().unwrap().grid;
        // Probes the orbit actually saw: desk top (twice) and the floor in front of the desk.
        for (x, z, true_y) in [
            (0.0, -0.2, layout::DESK_TOP_Y),
            (0.5, -0.15, layout::DESK_TOP_Y),
            (0.3, 0.3, 0.0),
        ] {
            let twin_y = height(g, x, z).expect("surface seen by the scan");
            let gt_y = height(gt, x, z).expect("ground truth");
            assert!(
                (twin_y - gt_y).abs() < 0.01,
                "({x}, {z}): twin {twin_y} vs ground-truth bake {gt_y}"
            );
            assert!(
                (twin_y - true_y).abs() <= g.voxel_size,
                "({x}, {z}): twin {twin_y} vs true {true_y}"
            );
        }
    }

    #[test]
    fn capture_roundtrip() {
        let (_, cap) = scan_fixture();
        let mut small = cap.clone();
        small.frames.truncate(3);
        let back = Capture::read(&small.write().unwrap()).unwrap();
        assert_eq!(back.frames.len(), 3);
        assert_eq!(back.gravity, small.gravity);
        for (a, b) in back.frames.iter().zip(&small.frames) {
            assert_eq!(a.rgb, b.rgb);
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
