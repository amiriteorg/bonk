//! The twin as a simulation scene for other engines: MJCF (MuJoCo), OpenUSD
//! (Isaac Sim, anything with UsdPhysics) and URDF.
//!
//! All three are written from the same [`ScenePlan`] the live world is built
//! from, so what is loose, held or hinged here is so there. Shared choices:
//!
//! - **Frame:** z up, metres, kilograms. Bonk's (x, y, z) is (x, -z, y) there.
//! - **Shapes are boxes** (merged voxels; measured boards for doors and
//!   drawers), which every engine collides exactly. A mesh would be replaced
//!   by its convex hull in MuJoCo, filling a room with one solid lump.
//! - **Uncertainty goes along.** Masses and frictions are priors, not
//!   measurements: each body carries its σ, to randomise over.
//! - Doors and drawers never collide with the room they are set in.

mod mjcf;
mod urdf;
mod usd;

use std::collections::HashMap;

use bonk_scene::math::{Vec3, add, dot, scale, sub};
use bonk_scene::{JointKind, Scene, VoxelGrid};

use crate::SimMaterial;
use crate::fronts::{
    Front, FrontPart, HINGE_DAMPING, HINGE_FRICTION, SLIDE_DAMPING, SLIDE_FRICTION, world_point,
};
use crate::objects::{BodyKind, CLOTH_SPACING, ScenePlan};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Mjcf,
    Usd,
    Urdf,
}

impl Format {
    /// `mjcf`/`xml`, `usd`/`usda`, `urdf`.
    pub fn from_name(name: &str) -> Option<Format> {
        match name.to_ascii_lowercase().as_str() {
            "mjcf" | "xml" => Some(Format::Mjcf),
            "usd" | "usda" => Some(Format::Usd),
            "urdf" => Some(Format::Urdf),
            _ => None,
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Format::Mjcf => "xml",
            Format::Usd => "usda",
            Format::Urdf => "urdf",
        }
    }
}

/// Write `scene` as a self-contained text file in `format`.
pub fn export(scene: &Scene, name: &str, format: Format) -> Result<String, String> {
    let world = World::new(scene, name, format)?;
    Ok(match format {
        Format::Mjcf => mjcf::write(&world),
        Format::Usd => usd::write(&world),
        Format::Urdf => urdf::write(&world),
    })
}

/// Bonk world (y up) → export world (z up).
fn z_up(p: Vec3) -> Vec3 {
    [p[0], -p[2], p[1]]
}

/// A box, turned by `yaw` about the vertical.
#[derive(Debug, Clone, Copy)]
struct Block {
    center: Vec3,
    half: Vec3,
    yaw: f32,
    rgb: Vec3,
    /// Suffix saying what it is, where that matters ("handle", "box").
    part: &'static str,
    /// Sides (-x, +x, -y, +y, -z, +z) wholly covered by other blocks.
    hidden: [bool; 6],
}

impl Block {
    fn volume(&self) -> f32 {
        8.0 * self.half[0] * self.half[1] * self.half[2]
    }
}

#[derive(Debug, Clone, Copy)]
struct Hang {
    slide: bool,
    axis: Vec3,
    limit: f32,
    friction: f32,
    damping: f32,
}

/// Fabric as a sheet of triangles (relative to the body's origin).
#[derive(Debug, Clone)]
struct Sheet {
    points: Vec<Vec3>,
    triangles: Vec<[usize; 3]>,
}

#[derive(Debug, Clone)]
struct BodyOut {
    /// Unique and safe in all formats: `mug_3`.
    name: String,
    label: String,
    origin: Vec3,
    /// Relative to `origin`.
    blocks: Vec<Block>,
    /// A ball of this radius instead of the blocks.
    ball: Option<f32>,
    mass: f32,
    mass_std: f32,
    material: String,
    friction: f32,
    friction_std: f32,
    restitution: f32,
    soft: bool,
    sheet: Option<Sheet>,
    /// `None`: moves freely.
    hang: Option<Hang>,
}

impl BodyOut {
    /// Centre of mass (relative to the origin) and inertia about it
    /// `[xx, yy, zz, xy, xz, yz]`, the mass spread evenly over the shape.
    fn inertia(&self) -> (Vec3, [f32; 6]) {
        if let Some(r) = self.ball {
            let i = 0.4 * self.mass * r * r;
            return ([0.0; 3], [i, i, i, 0.0, 0.0, 0.0]);
        }
        let total: f32 = self.blocks.iter().map(Block::volume).sum();
        let share = |b: &Block| self.mass * b.volume() / total;
        let com = self.blocks.iter().fold([0.0; 3], |a, b| {
            add(a, scale(b.center, share(b) / self.mass))
        });
        let mut i = [0.0f32; 6];
        for b in &self.blocks {
            let m = share(b);
            let [hx, hy, hz] = b.half.map(|h| h * h);
            let (ax, ay, az) = (
                m / 3.0 * (hy + hz),
                m / 3.0 * (hx + hz),
                m / 3.0 * (hx + hy),
            );
            let (s, c) = b.yaw.sin_cos();
            let d = sub(b.center, com);
            i[0] += c * c * ax + s * s * ay + m * (d[1] * d[1] + d[2] * d[2]);
            i[1] += s * s * ax + c * c * ay + m * (d[0] * d[0] + d[2] * d[2]);
            i[2] += az + m * (d[0] * d[0] + d[1] * d[1]);
            i[3] += c * s * (ax - ay) - m * d[0] * d[1];
            i[4] -= m * d[0] * d[2];
            i[5] -= m * d[1] * d[2];
        }
        (com, i)
    }
}

struct World {
    name: String,
    gravity: f32,
    room: Vec<Block>,
    room_material: SimMaterial,
    bodies: Vec<BodyOut>,
}

/// Mean colour of the splats in each voxel.
struct Colours(HashMap<[i32; 3], ([f32; 3], u32)>);

impl Colours {
    fn mean(&self, keys: impl Iterator<Item = [i32; 3]>) -> Vec3 {
        let (mut sum, mut n) = ([0.0; 3], 0);
        for k in keys {
            if let Some((c, m)) = self.0.get(&k) {
                sum = add(sum, *c);
                n += m;
            }
        }
        if n == 0 {
            return [0.6; 3];
        }
        scale(sum, 1.0 / n as f32).map(|c| c.clamp(0.0, 1.0))
    }
}

fn cells(k: [i32; 3], n: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    (0..n[1]).flat_map(move |y| {
        (0..n[2]).flat_map(move |z| (0..n[0]).map(move |x| [k[0] + x, k[1] + y, k[2] + z]))
    })
}

/// A grid's voxels merged into boxes in the export frame, `shrink` smaller
/// on every side.
fn blocks(grid: &VoxelGrid, colours: &Colours, offset: [i32; 3], shrink: f32) -> Vec<Block> {
    let vs = grid.voxel_size;
    grid.greedy_boxes()
        .iter()
        .map(|&(k, n)| {
            let half = [0, 1, 2].map(|j| 0.5 * n[j] as f32 * vs);
            let center = [0, 1, 2].map(|j| grid.origin[j] + k[j] as f32 * vs + half[j]);
            // Is the layer of voxels just past this side all solid?
            let covered = |axis: usize, up: bool| {
                let (mut k, mut n) = (k, n);
                k[axis] += if up { n[axis] } else { -1 };
                n[axis] = 1;
                cells(k, n).all(|c| grid.get(c))
            };
            Block {
                center: z_up(center),
                half: [half[0], half[2], half[1]].map(|h| h - shrink),
                yaw: 0.0,
                rgb: colours.mean(cells([0, 1, 2].map(|j| k[j] + offset[j]), n)),
                part: "",
                // y up here, z up there: +y there is -z here.
                hidden: [
                    (0, false),
                    (0, true),
                    (2, true),
                    (2, false),
                    (1, false),
                    (1, true),
                ]
                .map(|(axis, up)| covered(axis, up)),
            }
        })
        .collect()
}

impl World {
    fn new(scene: &Scene, name: &str, format: Format) -> Result<World, String> {
        let mut plan = ScenePlan::new(scene)?;
        // The other two say that fronts pass through the room. URDF cannot,
        // and MuJoCo then jams them: make room for them instead.
        if format == Format::Urdf {
            for f in &plan.fronts {
                clear_front(&mut plan.statics, f);
            }
        }
        let grid = &plan.statics;
        let vs = grid.voxel_size;
        let mut colours = Colours(HashMap::new());
        for (i, p) in scene.splats.positions.iter().enumerate() {
            let e = colours.0.entry(grid.key_of(*p)).or_insert(([0.0; 3], 0));
            e.0 = add(e.0, scene.splats.rgb(i));
            e.1 += 1;
        }
        let mut bodies = Vec::new();
        let sigma = |id: u16, mass: f32| {
            scene
                .objects
                .iter()
                .find(|o| o.id == id)
                .and_then(|o| o.effective_mass())
                .map_or(0.5 * mass, |m| m.std)
        };
        for o in &plan.loose {
            let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
            for k in &o.voxels {
                lo = [0, 1, 2].map(|j| lo[j].min(k[j]));
                hi = [0, 1, 2].map(|j| hi[j].max(k[j]));
            }
            let dims = [0, 1, 2].map(|j| (hi[j] - lo[j] + 1) as u32);
            let mut own = VoxelGrid::new(
                [0, 1, 2].map(|j| grid.origin[j] + lo[j] as f32 * vs),
                vs,
                dims,
            );
            for k in &o.voxels {
                own.set(sub_key(*k, lo), true);
            }
            let centre = scale(
                o.voxels
                    .iter()
                    .fold([0.0; 3], |a, &k| add(a, grid.center_of(k))),
                1.0 / o.voxels.len() as f32,
            );
            let (centre, ball) = match o.kind {
                BodyKind::Ball { centre, radius } => (centre, Some(radius)),
                _ => (centre, None),
            };
            let origin = z_up(centre);
            // A hair smaller than its voxels, as in the live world, so
            // nothing starts touching.
            let mut blocks = blocks(&own, &colours, lo, 0.05 * vs);
            for b in &mut blocks {
                b.center = sub(b.center, origin);
            }
            let soft = o.kind == BodyKind::Cloth;
            bodies.push(BodyOut {
                name: format!("{}_{}", safe(&o.label), o.id),
                label: o.label.clone(),
                origin,
                blocks,
                ball,
                mass: o.mass,
                mass_std: sigma(o.id, o.mass),
                material: o.material.name.clone(),
                friction: o.material.friction.mean,
                friction_std: o.material.friction.std,
                restitution: o.material.restitution.mean,
                soft,
                sheet: soft.then(|| sheet(&o.voxels, grid, origin)).flatten(),
                hang: None,
            });
        }
        for f in &plan.fronts {
            let j = &f.joint;
            let origin = z_up(j.origin());
            let along = z_up(j.along());
            let face = scene
                .objects
                .iter()
                .find(|o| o.id == f.id)
                .map_or([0.6; 3], |o| colours.mean(o.voxels.iter().copied()));
            let slide = j.kind == JointKind::Slide;
            bodies.push(BodyOut {
                name: format!("{}_{}", safe(&f.label), f.id),
                label: f.label.clone(),
                origin,
                blocks: f
                    .boxes()
                    .iter()
                    .map(|b| Block {
                        center: sub(z_up(world_point(j, b.center)), origin),
                        // Along, out, up: x, y, z after turning by `yaw`.
                        half: [b.half[0], b.half[2], b.half[1]],
                        yaw: along[1].atan2(along[0]),
                        rgb: match b.part {
                            FrontPart::Face => face,
                            FrontPart::Handle => [0.35, 0.35, 0.37],
                            FrontPart::DrawerBox => [0.8, 0.7, 0.55],
                        },
                        part: match b.part {
                            FrontPart::Face => "",
                            FrontPart::Handle => "handle",
                            FrontPart::DrawerBox => "box",
                        },
                        hidden: [false; 6],
                    })
                    .collect(),
                ball: None,
                mass: f.mass,
                mass_std: sigma(f.id, f.mass),
                material: f.material.name.clone(),
                friction: f.material.friction.mean,
                friction_std: f.material.friction.std,
                restitution: f.material.restitution.mean,
                soft: false,
                sheet: None,
                hang: Some(Hang {
                    slide,
                    axis: z_up(j.axis()),
                    limit: j.limit,
                    friction: if slide {
                        SLIDE_FRICTION
                    } else {
                        HINGE_FRICTION
                    },
                    damping: if slide { SLIDE_DAMPING } else { HINGE_DAMPING },
                }),
            });
        }
        let mut room = blocks(grid, &colours, [0; 3], 0.0);
        room.extend(slab_under(&room));
        Ok(World {
            name: safe(name),
            gravity: scene.gravity.magnitude,
            room,
            room_material: SimMaterial::named("wood"),
            bodies,
        })
    }
}

/// A slab under the whole room and 2 m around it. A scan's floor has holes;
/// the live world puts back what falls through (`rescue_fallen`), here it
/// lands on this.
fn slab_under(room: &[Block]) -> Option<Block> {
    const THICK: f32 = 0.1;
    let edge = |a: usize, side: f32| {
        room.iter()
            .map(|b| side * b.center[a] + b.half[a])
            .reduce(f32::max)
            .map(|v| side * v)
    };
    let (mut lo, mut hi) = ([0.0; 3], [0.0; 3]);
    for a in 0..3 {
        (lo[a], hi[a]) = (edge(a, -1.0)? - 2.0, edge(a, 1.0)? + 2.0);
    }
    hi[2] = lo[2] + 2.0;
    lo[2] = hi[2] - THICK;
    Some(Block {
        center: scale(add(lo, hi), 0.5),
        half: scale(sub(hi, lo), 0.5),
        yaw: 0.0,
        rgb: [0.3; 3],
        part: "under",
        hidden: [false; 6],
    })
}

/// Empty the voxels a closed front (with a voxel to spare) stands in, and
/// what juts out just past it: a worktop's edge scrapes along the top.
fn clear_front(grid: &mut VoxelGrid, f: &Front) {
    let j = &f.joint;
    let spare = 1.5 * grid.voxel_size;
    let overhang = 0.08;
    let boxes = f.boxes();
    let keys: Vec<[i32; 3]> = grid.occupied().collect();
    for k in keys {
        let d = sub(grid.center_of(k), j.center);
        let p = [dot(d, j.along()), d[1], dot(d, j.out)];
        if boxes.iter().any(|b| {
            (0..3).all(|a| {
                let d = p[a] - b.center[a];
                let ahead = if a == 2 { overhang } else { 0.0 };
                d > -b.half[a] - spare && d < b.half[a] + spare + ahead
            })
        }) {
            grid.set(k, false);
        }
    }
}

fn sub_key(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Letters, digits and underscores, not starting with a digit.
fn safe(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if !s.starts_with(|c: char| c.is_ascii_alphabetic()) {
        s.insert_str(0, "scene_");
    }
    s
}

/// Most points a cloth gets: MuJoCo solves every one of its edges.
const SHEET_POINTS: usize = 150;

/// A piece of fabric as the sheet of its upper side. `None` if too small.
fn sheet(voxels: &[[i32; 3]], grid: &VoxelGrid, origin: Vec3) -> Option<Sheet> {
    let mut cell = CLOTH_SPACING;
    loop {
        // Mean height of the top voxels in each cell.
        let mut tops: HashMap<(i32, i32), f32> = HashMap::new();
        for &k in voxels {
            let p = z_up(grid.center_of(k));
            let c = ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32);
            let h = tops.entry(c).or_insert(f32::MIN);
            *h = h.max(p[2]);
        }
        if tops.len() > SHEET_POINTS {
            cell *= 1.2;
            continue;
        }
        let mut keys: Vec<_> = tops.keys().copied().collect();
        keys.sort_unstable();
        // Triangles over neighbouring cells; a square missing one corner
        // still gives one.
        let mut faces: Vec<[(i32, i32); 3]> = Vec::new();
        for &(x, y) in &keys {
            for (x, y) in [(x, y), (x - 1, y)] {
                let q = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)];
                let have: Vec<_> = q.into_iter().filter(|c| tops.contains_key(c)).collect();
                let new: Vec<[(i32, i32); 3]> = match have.len() {
                    4 => vec![[q[0], q[1], q[2]], [q[0], q[2], q[3]]],
                    3 => vec![[have[0], have[1], have[2]]],
                    _ => vec![],
                };
                for t in new {
                    if !faces.contains(&t) {
                        faces.push(t);
                    }
                }
            }
        }
        // The largest piece hanging together by its edges.
        let mut left = faces;
        let mut best: Vec<[(i32, i32); 3]> = Vec::new();
        while let Some(t) = left.pop() {
            let mut piece = vec![t];
            let mut i = 0;
            while i < piece.len() {
                let a = piece[i];
                let (near, far): (Vec<_>, Vec<_>) = left
                    .into_iter()
                    .partition(|b| b.iter().filter(|c| a.contains(c)).count() == 2);
                piece.extend(near);
                left = far;
                i += 1;
            }
            if piece.len() > best.len() {
                best = piece;
            }
        }
        if best.len() < 4 {
            return None;
        }
        let mut index: HashMap<(i32, i32), usize> = HashMap::new();
        let mut points = Vec::new();
        let triangles = best
            .iter()
            .map(|t| {
                t.map(|c| {
                    *index.entry(c).or_insert_with(|| {
                        let p = [
                            (c.0 as f32 + 0.5) * cell,
                            (c.1 as f32 + 0.5) * cell,
                            tops[&c],
                        ];
                        points.push(sub(p, origin));
                        points.len() - 1
                    })
                })
            })
            .collect();
        return Some(Sheet { points, triangles });
    }
}

/// Numbers as short as they can be: 0.1 mm, 0.1 g.
fn n(v: f32) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

fn v3(v: Vec3) -> String {
    format!("{} {} {}", n(v[0]), n(v[1]), n(v[2]))
}

/// What the reader of the file should know, for its header.
fn notes(w: &World) -> Vec<String> {
    let fronts = w.bodies.iter().filter(|b| b.hang.is_some()).count();
    vec![
        format!(
            "{}: scanned with Bonk (https://bonk.science). z up, metres, kilograms.",
            w.name
        ),
        format!(
            "{} loose objects, {} doors and drawers, room of {} boxes.",
            w.bodies.len() - fronts,
            fronts,
            w.room.len()
        ),
        "The last room box is not scanned: it catches what falls through holes.".into(),
        "Shapes and positions are measured. Mass and friction are priors by object".into(),
        "kind and material, not measurements: randomise over the given std.".into(),
        "Assumed, never seen: drawer boxes, board thickness, handle stand-off,".into(),
        "joint limits, joint friction and damping.".into(),
    ]
}

#[cfg(test)]
mod tests;
