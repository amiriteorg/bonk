//! Lamps in a scan: how much light each splat gets from each lamp, with
//! shadows cast by the voxels. A scan carries the light it was taken in;
//! a viewer turns that down and adds these on top.

use crate::facing::{Facing, around, side};
use crate::fuse::CellMap;
use crate::math::{Vec3, add, dot, length, scale, sub};
use crate::segment::thin_axis;
use crate::{SplatCloud, VoxelGrid};

/// As many as fit in the splat's spare word.
pub const MAX_LAMPS: usize = 4;
/// A byte of 255 means this much light (1 = as bright as scanned).
pub const LIGHT_RANGE: f32 = 4.0;

/// Light on a surface facing `n` from a lamp at `to` (relative to it),
/// unshadowed. Never quite zero for what faces away: light bounces. The
/// viewer's shader has the same formula, for balls and robots.
fn received(n: Vec3, to: Vec3) -> f32 {
    let d = length(to).max(1e-3);
    (0.25 + 0.75 * dot(n, to) / d).max(0.0) * 1.6 / (0.3 + d * d)
}

/// Per splat, a byte per lamp (first lamp lowest).
pub fn light(splats: &SplatCloud, grid: &VoxelGrid, lamps: &[Vec3]) -> Vec<u32> {
    let lamps = &lamps[..lamps.len().min(MAX_LAMPS)];
    if lamps.is_empty() {
        return Vec::new();
    }
    // Trained splats point either way: take those to face the lamp.
    let facing = Facing::new(splats);
    let signed = facing.is_some();
    let normals: Vec<Vec3> = (0..splats.len())
        .map(|i| match &facing {
            Some(f) => f.of(splats, i),
            None => thin_axis(splats, i),
        })
        .collect();
    // Shadows per voxel and side, softened by a lamp 12 cm across.
    let vs = grid.voxel_size;
    let mut seen: CellMap<([i32; 3], usize), [f32; MAX_LAMPS]> = CellMap::default();
    for (p, n) in splats.positions.iter().zip(&normals) {
        let key = (grid.key_of(*p), if signed { side(*n) } else { 0 });
        seen.entry(key).or_insert_with(|| {
            let mut out = [0.0; MAX_LAMPS];
            for (o, lamp) in out.iter_mut().zip(lamps) {
                let to = sub(*lamp, *p);
                let facing = if signed {
                    *n
                } else {
                    scale(to, 1.0 / length(to).max(1e-3))
                };
                // Clear of the surface's own bumps, which reach 4 cm.
                let from = add(*p, scale(facing, 3.0 * vs));
                for j in [
                    [0.0; 3],
                    [0.06, 0.03, 0.0],
                    [-0.03, 0.0, 0.05],
                    [-0.03, -0.03, -0.05],
                ] {
                    let ray = sub(add(*lamp, j), from);
                    let clear = grid.raycast(from, ray, length(ray) - 0.5 * vs).is_none();
                    *o += if clear { 0.25 } else { 0.0 };
                }
            }
            out
        });
    }
    // Mean over the voxels around, or shadows have 2 cm stairs.
    let soft: CellMap<([i32; 3], usize), [f32; MAX_LAMPS]> = seen
        .keys()
        .map(|&(k, s)| {
            let (mut sum, mut count) = ([0.0; MAX_LAMPS], 0.0);
            for v in around(k).filter_map(|near| seen.get(&(near, s))) {
                for (a, b) in sum.iter_mut().zip(v) {
                    *a += b;
                }
                count += 1.0;
            }
            ((k, s), sum.map(|v| v / count))
        })
        .collect();
    (0..splats.len())
        .map(|i| {
            let (p, n) = (splats.positions[i], normals[i]);
            let (k, s) = (grid.key_of(p), if signed { side(n) } else { 0 });
            let clear = &soft[&(k, s)];
            lamps.iter().enumerate().fold(0, |word, (l, lamp)| {
                let to = sub(*lamp, p);
                let facing = if signed { n } else { to };
                let facing = scale(facing, 1.0 / length(facing).max(1e-3));
                let v = received(facing, to) * clear[l];
                let byte = (v / LIGHT_RANGE * 255.0).round().clamp(0.0, 255.0) as u32;
                word | byte << (8 * l)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Scene, VoxelizeParams, fixture};

    #[test]
    fn a_table_casts_a_shadow() {
        let f = fixture::lounge();
        let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        // Straight above the table.
        let [lo, hi] = fixture::LOUNGE_TABLE;
        let lamp = [0.5 * (lo[0] + hi[0]), 1.5, 0.5 * (lo[2] + hi[2])];
        let l = light(&s.splats, &s.voxels.as_ref().unwrap().grid, &[lamp]);
        assert_eq!(l.len(), s.splats.len());
        // The brightest nearby: a table top's underside is rightly dark.
        let most = |at: Vec3| {
            (0..l.len())
                .filter(|&i| length(sub(s.splats.positions[i], at)) < 0.06)
                .map(|i| l[i] & 255)
                .max()
        };
        let under = most([lamp[0], 0.0, lamp[2]]);
        let top = most([lamp[0], hi[1], lamp[2]]);
        let beside = most([lamp[0] + 1.0, 0.0, lamp[2]]);
        assert!(under < Some(3), "under the table: {under:?}");
        assert!(beside > Some(10), "beside it: {beside:?}");
        assert!(top > beside.map(|b| 2 * b), "on it: {top:?}");
        assert!(light(&s.splats, &s.voxels.as_ref().unwrap().grid, &[]).is_empty());
    }

    #[test]
    fn a_scanned_wall_is_lit_without_speckle() {
        let f = fixture::lounge();
        let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        let cap = fixture::scan_lounge(&truth.splats, 40, 1.0);
        let mut map = crate::fuse::SurfelMap::new(Default::default());
        for fr in &cap.frames {
            map.integrate(fr).unwrap();
        }
        map.flush();
        let mut s = Scene::from_source(map.to_splats(), cap.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        let l = light(
            &s.splats,
            &s.voxels.as_ref().unwrap().grid,
            &[[0.0, 1.4, 0.0]],
        );
        let mut wall: Vec<u32> = (0..l.len())
            .filter(|&i| {
                let p = s.splats.positions[i];
                p[2] < -1.55 && p[0].abs() < 0.5 && (1.1..2.2).contains(&p[1])
            })
            .map(|i| l[i] & 255)
            .collect();
        wall.sort_unstable();
        let middle = wall[wall.len() / 2];
        let odd = wall.iter().filter(|&&v| 3 * v < middle).count();
        assert!(
            200 * odd < wall.len(),
            "{odd} of {} much darker than {middle}",
            wall.len()
        );
    }
}
