//! Which way the surfaces of a scan face. A fused surfel points at the side
//! it was seen from, so walls and ceiling can be told from behind: a lamp
//! does not shine through them, and a viewer outside can look past them.

use crate::fuse::CellMap;
use crate::math::{
    Vec3, add, cross, dot, length, normalize, quat_from_basis, quat_normalize, quat_to_mat3, scale,
    sub,
};
use crate::{SplatCloud, VoxelGrid};

/// Normals are smoothed over cells of this size (m): high on a wall a scan
/// has a splat or two per voxel, too few to outvote a wrong one.
const CELL: f32 = 0.05;
/// A surface is seen from behind if the cosine between its normal and the
/// way to the eye is below this. The viewer's shader has the same number.
const BEHIND: f32 = -0.15;

/// Share of neighbours that must point the same way: by chance half do, and
/// with one surfel in ten backwards four in five.
const AGREE: f32 = 0.7;

/// A cell and the six it touches.
pub(crate) fn around([x, y, z]: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    [
        [x, y, z],
        [x - 1, y, z],
        [x + 1, y, z],
        [x, y - 1, z],
        [x, y + 1, z],
        [x, y, z - 1],
        [x, y, z + 1],
    ]
    .into_iter()
}

/// The axis `n` is nearest to and its sign, 0..6.
pub(crate) fn side(n: Vec3) -> usize {
    let a = (0..3)
        .max_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs()))
        .unwrap_or(0);
    2 * a + usize::from(n[a] < 0.0)
}

fn cell(p: Vec3) -> [i32; 3] {
    p.map(|v| (v / CELL).floor() as i32)
}

/// Where splat `i` says it faces: along its third axis, which in a fused
/// surfel is the thin one, and which [`face_like`] turns in a trained splat.
pub(crate) fn normal(s: &SplatCloud, i: usize) -> Vec3 {
    quat_to_mat3(quat_normalize(s.rotations[i])).map(|row| row[2])
}

/// Tell the splats of a trained look which side of its surface the nearest
/// surfel of the `scan` was seen from.
///
/// Training turns splats any way that fits the photos, so their shape does not
/// tell. But a splat stays the same when its axes swap places: the one nearest
/// to the surfel's normal becomes the third.
pub(crate) fn face_like(look: &mut SplatCloud, scan: &SplatCloud) {
    let Some(facing) = Facing::new(scan) else {
        return;
    };
    let mut near: CellMap<[i32; 3], Vec<u32>> = CellMap::default();
    for (i, p) in scan.positions.iter().enumerate() {
        near.entry(cell(*p)).or_default().push(i as u32);
    }
    for i in 0..look.len() {
        let p = look.positions[i];
        let away = |s: &&u32| length(sub(scan.positions[**s as usize], p));
        let Some(&s) = around(cell(p))
            .filter_map(|k| near.get(&k))
            .flatten()
            .min_by(|a, b| away(a).total_cmp(&away(b)))
        else {
            continue;
        };
        let n = facing.of(scan, s as usize);
        let m = quat_to_mat3(quat_normalize(look.rotations[i]));
        let axis = |k: usize| m.map(|row| row[k % 3]);
        let k = (0..3)
            .max_by(|&a, &b| dot(axis(a), n).abs().total_cmp(&dot(axis(b), n).abs()))
            .unwrap_or(2);
        let z = scale(axis(k), if dot(axis(k), n) < 0.0 { -1.0 } else { 1.0 });
        let x = axis(k + 1);
        look.rotations[i] = quat_from_basis(x, cross(z, x), z);
        let s = look.log_scales[i];
        look.log_scales[i] = [s[(k + 1) % 3], s[(k + 2) % 3], s[k]];
    }
}

fn unit(v: Vec3) -> Vec3 {
    scale(v, 1.0 / length(v).max(1e-6))
}

/// Smoothed normals of a scan.
///
/// Single surfels of a short scan point up to 90° off, one in ten backwards.
/// So per cell and [`side`] there is a mean with the cells around. What faces
/// the other way (the underside of a board) stays out of it, unless it is so
/// much more that this side must be the noise.
#[derive(Debug, Clone)]
pub struct Facing(CellMap<[i32; 3], [Vec3; 6]>);

impl Facing {
    /// `None` for splats trained without a scan: they point either way.
    pub fn new(splats: &SplatCloud) -> Option<Facing> {
        let mut normals: Vec<Vec3> = (0..splats.len()).map(|i| normal(splats, i)).collect();
        // Do neighbours on one surface agree? (Not: does most point up. Floor
        // and ceiling cancel out.)
        let mut last: CellMap<[i32; 3], Vec3> = CellMap::default();
        let (mut agree, mut pairs) = (0usize, 0usize);
        for (p, n) in splats.positions.iter().zip(&normals) {
            if let Some(m) = last.insert(cell(*p), *n)
                && dot(m, *n).abs() > 0.8
            {
                pairs += 1;
                agree += usize::from(dot(m, *n) > 0.0);
            }
        }
        if (agree as f32) < AGREE * pairs as f32 || pairs == 0 {
            return None;
        }
        let mut out = means(splats, &normals);
        // The first pass leaves a few in a hundred wrong, the third none.
        for _ in 0..2 {
            for (p, n) in splats.positions.iter().zip(&mut normals) {
                *n = out[&cell(*p)][side(*n)];
            }
            let next = means(splats, &normals);
            for (k, sides) in &mut out {
                *sides = sides.map(|n| if n == [0.0; 3] { n } else { next[k][side(n)] });
            }
        }
        Some(Facing(out))
    }

    /// The smoothed normal of splat `i`: its own, where the cloud has
    /// changed since.
    pub fn of(&self, splats: &SplatCloud, i: usize) -> Vec3 {
        let n = normal(splats, i);
        match self.0.get(&cell(splats.positions[i])).map(|s| s[side(n)]) {
            Some(m) if m != [0.0; 3] => m,
            _ => n,
        }
    }

    /// Per splat its normal in 12 bits, never 0, for the shader: x and y of
    /// the octahedron it is folded onto, six bits each.
    pub fn packed(&self, splats: &SplatCloud) -> Vec<u32> {
        (0..splats.len())
            .map(|i| {
                let n = self.of(splats, i);
                let n = scale(n, 1.0 / (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-6));
                let fold = |a: f32, b: f32| (1.0 - b.abs()) * if a < 0.0 { -1.0 } else { 1.0 };
                let xy = if n[2] < 0.0 {
                    [fold(n[0], n[1]), fold(n[1], n[0])]
                } else {
                    [n[0], n[1]]
                };
                let [x, y] = xy.map(|v| (32.0 + 31.0 * v).round() as u32);
                x | y << 6
            })
            .collect()
    }

    /// Where a ray starts for an eye that looks past what it sees from
    /// behind: just after the last of it, or at `origin`.
    pub fn look_past(&self, grid: &VoxelGrid, origin: Vec3, dir: Vec3) -> Vec3 {
        let d = normalize(dir);
        let mut from = origin;
        while let Some(hit) = grid.raycast(from, d, 100.0) {
            // Just inside the voxel that was hit.
            let p = add(from, scale(d, hit.t + 0.1 * grid.voxel_size));
            if !self.behind(p, d) {
                break;
            }
            from = add(p, scale(d, grid.voxel_size));
        }
        from
    }

    /// Whether what is at `p` is seen from behind by an eye looking along
    /// the unit vector `d`.
    fn behind(&self, p: Vec3, d: Vec3) -> bool {
        let away = |k: [i32; 3]| {
            let mut sides = self.0.get(&k)?.iter().filter(|n| **n != [0.0; 3]);
            Some(sides.all(|n| -dot(*n, d) < BEHIND))
        };
        around(cell(p)).find_map(away).unwrap_or(true)
    }
}

/// Per cell, for what faces each of the six ways: the mean direction around.
fn means(splats: &SplatCloud, normals: &[Vec3]) -> CellMap<[i32; 3], [Vec3; 6]> {
    let mut sums: CellMap<[i32; 3], [Vec3; 6]> = CellMap::default();
    for (p, n) in splats.positions.iter().zip(normals) {
        let sum = &mut sums.entry(cell(*p)).or_default()[side(*n)];
        *sum = add(*sum, *n);
    }
    sums.iter()
        .map(|(&k, sides)| {
            let near: Vec<(Vec3, Vec3)> = around(k)
                .filter_map(|k| sums.get(&k))
                .flatten()
                .filter(|v| **v != [0.0; 3])
                .map(|v| (*v, unit(*v)))
                .collect();
            let mean = sides.map(|own| {
                if own == [0.0; 3] {
                    return own;
                }
                let own = unit(own);
                let (mut sum, mut behind) = ([0.0; 3], [0.0; 3]);
                for (v, way) in &near {
                    let w = dot(*way, own) + 0.5;
                    if w > 0.0 {
                        sum = add(sum, scale(*v, w));
                    } else {
                        behind = add(behind, *v);
                    }
                }
                let noise = length(behind) > 2.0 * length(sum);
                unit(if noise { behind } else { sum })
            });
            (k, mean)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_from_to;

    fn noise(i: usize) -> f32 {
        ((i as f32 * 12.9898).sin() * 43758.547).fract().abs()
    }

    /// A floor and a ceiling seen from between them, one surfel in ten the
    /// wrong way round; `trained`: every other one, at random.
    fn room(trained: bool) -> SplatCloud {
        let mut s = SplatCloud::default();
        for (y, up) in [(0.0, 1.0), (2.4, -1.0)] {
            for i in 0..10_000 {
                let flip = noise(i) < if trained { 0.5 } else { 0.1 };
                let n = [0.0, if flip { -up } else { up }, 0.0];
                s.push(
                    [(i % 100) as f32 * 0.02, y, (i / 100) as f32 * 0.02],
                    [-4.5, -4.5, -7.0],
                    quat_from_to([0.0, 0.0, 1.0], n),
                    0.9,
                    [0.5; 3],
                );
            }
        }
        s
    }

    #[test]
    fn floor_and_ceiling_face_the_room() {
        let s = room(false);
        let f = Facing::new(&s).expect("oriented");
        let wrong = (0..s.positions.len())
            .filter(|&i| (f.of(&s, i)[1] > 0.0) != (s.positions[i][1] < 1.0))
            .count();
        assert_eq!(wrong, 0);
        assert!(f.behind([1.0, 2.4, 1.0], [0.0, -1.0, 0.0]), "from above");
        assert!(!f.behind([1.0, 2.4, 1.0], [0.0, 1.0, 0.0]), "from the room");
        assert!(!f.behind([1.0, 0.0, 1.0], [0.0, -1.0, 0.0]), "the floor");
    }

    #[test]
    fn a_look_faces_the_way_its_scan_was_seen() {
        let up = crate::GravityFrame::from_up_axis("+y").unwrap();
        let mut scene = crate::Scene::from_source(room(false), up).unwrap();
        scene.bake_voxels(crate::VoxelizeParams::default()).unwrap();
        // Training leaves the thin axis pointing either way, and in one splat
        // of three along the surface.
        let mut look = room(true);
        for i in (0..look.len()).step_by(3) {
            look.log_scales[i] = [-7.0, -4.5, -4.6];
        }
        scene.replace_look(look, "look.ply", 0.0).unwrap();
        let s = &scene.splats;
        let f = Facing::new(s).expect("known from the scan");
        let wrong = (0..s.len())
            .filter(|&i| f.of(s, i)[1] * (1.0 - s.positions[i][1]) < 0.7)
            .count();
        assert_eq!(wrong, 0, "of {}", s.len());
    }

    #[test]
    fn trained_splats_face_nowhere() {
        assert!(Facing::new(&room(true)).is_none());
    }
}
