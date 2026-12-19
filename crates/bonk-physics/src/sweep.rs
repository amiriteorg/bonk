//! Swept-sphere queries against the voxel field.
//!
//! The approach follows ShramkoGSFPV / supersplat-viewer (MIT): never move a
//! fast body by a full frame without asking the voxel field what lies in
//! between. Instead of their fixed 1 ms sub-steps we advance conservatively
//! by at most half the sphere radius (or half a voxel), test exact
//! sphere–box overlap, and bisect the first contact. Because consecutive
//! samples overlap by ≥ 1.5 r, a sphere cannot skip a wall of any thickness.

use bonk_scene::VoxelGrid;
use bonk_scene::math::{Vec3, add, length, normalize, scale, sub};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepHit {
    /// Fraction of the segment travelled before contact, in `[0, 1]`.
    pub fraction: f32,
    /// Sphere centre at contact.
    pub center: Vec3,
    /// Contact normal pointing from the voxel towards the sphere.
    pub normal: Vec3,
}

fn sphere_hits(grid: &VoxelGrid, c: Vec3, r: f32) -> Option<Vec3> {
    let lo = grid.key_of(sub(c, [r; 3]));
    let hi = grid.key_of(add(c, [r; 3]));
    let mut best: Option<(f32, Vec3)> = None;
    for z in lo[2]..=hi[2] {
        for y in lo[1]..=hi[1] {
            for x in lo[0]..=hi[0] {
                if !grid.get([x, y, z]) {
                    continue;
                }
                let vmin =
                    [0, 1, 2].map(|i| grid.origin[i] + [x, y, z][i] as f32 * grid.voxel_size);
                let closest = [0, 1, 2].map(|i| c[i].clamp(vmin[i], vmin[i] + grid.voxel_size));
                let d = sub(c, closest);
                let dist = length(d);
                if dist <= r && best.is_none_or(|(b, _)| dist < b) {
                    best = Some((dist, d));
                }
            }
        }
    }
    best.map(|(dist, d)| {
        if dist > 1e-6 {
            normalize(d)
        } else {
            [0.0, 1.0, 0.0]
        }
    })
}

/// Sweep a sphere of radius `r` from `from` to `to`. Returns the first contact.
pub fn sweep_sphere(grid: &VoxelGrid, from: Vec3, to: Vec3, r: f32) -> Option<SweepHit> {
    let delta = sub(to, from);
    let dist = length(delta);
    if let Some(n) = sphere_hits(grid, from, r) {
        return Some(SweepHit {
            fraction: 0.0,
            center: from,
            normal: n,
        });
    }
    if dist == 0.0 {
        return None;
    }
    let step = (0.5 * r).min(0.5 * grid.voxel_size).max(1e-4);
    let n_steps = (dist / step).ceil() as u32;
    let mut prev = 0.0f32;
    for i in 1..=n_steps {
        let f = (i as f32 / n_steps as f32).min(1.0);
        if sphere_hits(grid, add(from, scale(delta, f)), r).is_some() {
            // Bisect between the last free sample and this one.
            let (mut lo, mut hi) = (prev, f);
            for _ in 0..12 {
                let mid = 0.5 * (lo + hi);
                if sphere_hits(grid, add(from, scale(delta, mid)), r).is_some() {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let center = add(from, scale(delta, lo));
            let normal =
                sphere_hits(grid, add(from, scale(delta, hi)), r).unwrap_or([0.0, 1.0, 0.0]);
            return Some(SweepHit {
                fraction: lo,
                center,
                normal,
            });
        }
        prev = f;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slab() -> VoxelGrid {
        // A single-voxel-thick (2 cm) horizontal slab at y in [0.74, 0.76).
        let mut g = VoxelGrid::new([-1.0, 0.0, -1.0], 0.02, [100, 50, 100]);
        for z in 0..100 {
            for x in 0..100 {
                g.set([x, 37, z], true);
            }
        }
        g
    }

    #[test]
    fn stops_on_top_of_slab() {
        let g = slab();
        let hit = sweep_sphere(&g, [0.0, 1.0, 0.0], [0.0, 0.5, 0.0], 0.03).unwrap();
        assert!((hit.center[1] - (0.76 + 0.03)).abs() < 1e-3, "{hit:?}");
        assert!((hit.normal[1] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn no_tunnelling_at_30_mps() {
        // 30 m/s for one 60 Hz frame = 0.5 m, many times the slab thickness.
        let g = slab();
        let mut seed = 7u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        for _ in 0..2_000 {
            let r = 0.005 + 0.04 * rnd();
            let from = [
                rnd() * 1.6 - 0.8,
                0.76 + r + 0.001 + 0.2 * rnd(),
                rnd() * 1.6 - 0.8,
            ];
            let dir = normalize([rnd() - 0.5, -1.0, rnd() - 0.5]);
            let to = add(from, scale(dir, 30.0 / 60.0));
            let hit = sweep_sphere(&g, from, to, r).expect("must hit the slab");
            assert!(hit.center[1] >= 0.76 + r - 1e-3, "penetrated: {hit:?}");
        }
    }
}
