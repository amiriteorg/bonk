//! Scanned objects as physics bodies.
//!
//! Every movable object in the scene's table (from `bonk-scene::segment` or
//! a hand-made table) leaves the static voxel field and gets its own body:
//!
//! - **Rigid** (mugs, shoes, balls, books): one dynamic body whose collider is
//!   the object's own voxels, merged into boxes, or a fitted sphere for a
//!   round ball. Mass comes from `bonk-material` (user override > estimate).
//! - **Soft** (fabric: socks, towels, shirts): a cloth of small particles
//!   sampled from the scanned surface every ~2.5 cm, tied to their neighbours
//!   with springs (stretch + shear) and weaker 2-ring springs (bending).
//!
//! Splats follow their body through *bones*: each splat stores the bone it
//! rides on, and the renderer moves it by that bone's rigid transform.

use std::collections::HashMap;

use bonk_scene::math::{Quat, Vec3, add, length, scale, sub};
use bonk_scene::object::LabelSource;
use bonk_scene::{Scene, SplatCloud};
use rapier3d::math::{Pose, Rotation, Vector};
use rapier3d::prelude::*;

use crate::{Body, PhysicsScene, Shape, SimMaterial, v};

/// A body that carries splats. Rest pose = where the splats were scanned.
#[derive(Debug, Clone, Copy)]
pub struct Bone {
    pub handle: RigidBodyHandle,
    pub rest: Vec3,
    /// Scene object id the bone belongs to.
    pub object: u16,
}

/// Floats per bone in [`PhysicsScene::write_bones`]: `[rest xyz, 0, pos xyz, 0, q xyzw]`.
pub const BONE_FLOATS: usize = 12;

/// Cloth particle spacing, metres.
pub const CLOTH_SPACING: f32 = 0.025;

const CLOTH_GROUP: Group = Group::GROUP_2;

/// Summary of what `from_scene` built, for UIs and tests.
#[derive(Debug, Clone, Default)]
pub struct ObjectReport {
    pub rigid: Vec<(u16, String, f32)>,
    pub cloth: Vec<(u16, String, usize, f32)>,
    /// Objects nothing holds up (a piece of floor or wall taken for a thing):
    /// they stay part of the static room.
    pub held: Vec<u16>,
    /// Doors and drawers, on their joints.
    pub fronts: Vec<(u16, String, f32)>,
}

/// An object's material: its own, else its label's prior.
fn material_of(scene: &Scene, o: &bonk_scene::object::SceneObject) -> bonk_scene::PhysicalMaterial {
    o.material
        .and_then(|m| scene.materials.get(m))
        .cloned()
        .or_else(|| {
            bonk_material::priors::material(bonk_material::priors::category(&o.label).material)
        })
        .unwrap_or_else(bonk_material::priors::unknown)
}

const NEIGHBOURS_26: [[i32; 3]; 26] = {
    let mut out = [[0; 3]; 26];
    let mut n = 0;
    let mut i = 0;
    while i < 27 {
        let d = [i / 9 - 1, (i / 3) % 3 - 1, i % 3 - 1];
        if !(d[0] == 0 && d[1] == 0 && d[2] == 0) {
            out[n] = d;
            n += 1;
        }
        i += 1;
    }
    out
};

/// Share of an object's footprint that must rest on something (the room or
/// another free object) for it to be a loose thing.
const MIN_SUPPORT: f32 = 0.2;

/// Does something in `solid` hold up the object made of `voxels`? Each
/// footprint column counts if there is solid within two voxels under the
/// object's lowest voxel in it. A ball or a screen touches down with little of
/// its footprint: it is held up if most of what reaches its lowest two layers
/// rests, and its middle is over that.
fn supported(voxels: &[[i32; 3]], solid: &bonk_scene::VoxelGrid) -> bool {
    let mut bottom: HashMap<(i32, i32), i32> = HashMap::new();
    for k in voxels {
        let y = bottom.entry((k[0], k[2])).or_insert(k[1]);
        *y = (*y).min(k[1]);
    }
    let Some(&lowest) = bottom.values().min() else {
        return false;
    };
    let rests =
        |&(&(x, z), &y): &(&(i32, i32), &i32)| solid.get([x, y - 1, z]) || solid.get([x, y - 2, z]);
    let held = bottom.iter().filter(rests).count();
    if held as f32 >= MIN_SUPPORT * bottom.len() as f32 {
        return true;
    }
    let feet = || bottom.iter().filter(|(_, y)| **y <= lowest + 1);
    let resting: Vec<(i32, i32)> = feet().filter(rests).map(|(c, _)| *c).collect();
    let middle = |j: usize| voxels.iter().map(|k| k[j] as f32).sum::<f32>() / voxels.len() as f32;
    let over = |c: f32, along: &dyn Fn(&(i32, i32)) -> i32| {
        let (a, b) = resting
            .iter()
            .map(along)
            .fold((i32::MAX, i32::MIN), |(a, b), v| (a.min(v), b.max(v)));
        c >= a as f32 - 0.5 && c <= b as f32 + 0.5
    };
    2 * resting.len() > feet().count() && over(middle(0), &|c| c.0) && over(middle(2), &|c| c.1)
}

/// The height (voxel layer) of the surface a thing of `voxels` stands on, by
/// what is seen of it around the thing.
///
/// Under the thing itself nothing is: no camera sees the desk under a laptop,
/// so `solid` has a hole there. And in a real scan things are often sunk a
/// layer or two into what they stand on. So take the lowest height at which
/// the surface runs up to 40 % of the outline, on three sides or more.
fn stands_at(voxels: &[[i32; 3]], solid: &bonk_scene::VoxelGrid) -> Option<i32> {
    let lowest = voxels.iter().map(|k| k[1]).min()?;
    (lowest - 1..lowest + 4).find(|&level| {
        let feet = feet(voxels, level + 1);
        let (mut outline, mut met, mut sides) = (0, 0, [false; 4]);
        for &(x, z) in &feet {
            for (s, (dx, dz)) in [(1, 0), (-1, 0), (0, 1), (0, -1)].into_iter().enumerate() {
                let (x, z) = (x + dx, z + dz);
                if feet.contains(&(x, z)) {
                    continue;
                }
                outline += 1;
                // Its top, not the side of something next to the thing.
                let top = |y: i32| solid.get([x, y, z]) && !solid.get([x, y + 1, z]);
                if top(level) || top(level - 1) {
                    met += 1;
                    sides[s] = true;
                }
            }
        }
        5 * met >= 2 * outline && sides.iter().filter(|s| **s).count() >= 3
    })
}

/// The columns in which a thing reaches down to layer `y`.
fn feet(voxels: &[[i32; 3]], y: i32) -> std::collections::BTreeSet<(i32, i32)> {
    let low = voxels.iter().filter(|k| k[1] <= y);
    low.map(|k| (k[0], k[2])).collect()
}

/// Stand a thing on the surface around it ([`stands_at`]): what of it is
/// lower belongs to that surface, which also goes on underneath. Nothing
/// changes if next to nothing would be left of the thing. Never into `taken`.
fn stand(
    voxels: &mut Vec<[i32; 3]>,
    solid: &mut bonk_scene::VoxelGrid,
    taken: &std::collections::HashSet<[i32; 3]>,
) {
    let Some(level) = stands_at(voxels, solid) else {
        return;
    };
    let above: Vec<[i32; 3]> = voxels.iter().copied().filter(|k| k[1] > level).collect();
    let layers: std::collections::BTreeSet<i32> = above.iter().map(|k| k[1]).collect();
    if layers.len() < 2 || 4 * above.len() < voxels.len() {
        return;
    }
    for k in voxels.iter().filter(|k| k[1] <= level) {
        solid.set(*k, true);
    }
    for (x, z) in feet(voxels, level + 1) {
        if !taken.contains(&[x, level, z]) {
            solid.set([x, level, z], true);
        }
    }
    *voxels = above;
}

fn downsample(points: &[Vec3], cell: f32) -> Vec<Vec3> {
    let mut cells: HashMap<[i32; 3], (Vec3, u32)> = HashMap::new();
    for p in points {
        let k = p.map(|c| (c / cell).floor() as i32);
        let e = cells.entry(k).or_insert(([0.0; 3], 0));
        e.0 = add(e.0, *p);
        e.1 += 1;
    }
    let mut keys: Vec<_> = cells.keys().copied().collect();
    keys.sort_unstable();
    keys.iter()
        .map(|k| scale(cells[k].0, 1.0 / cells[k].1 as f32))
        .collect()
}

/// No camera sees the floor under a thing: lift it off, and there is a hole
/// the size of its footprint, which a ball sits in instead of rolling. Go on
/// with what holds the object made of `voxels` up, wherever that is on all
/// four sides (so not past the edge of a table). Never into `taken`.
fn close_floor(
    voxels: &[[i32; 3]],
    solid: &mut bonk_scene::VoxelGrid,
    taken: &std::collections::HashSet<[i32; 3]>,
) {
    let mut bottom: HashMap<(i32, i32), i32> = HashMap::new();
    for k in voxels {
        let y = bottom.entry((k[0], k[2])).or_insert(k[1]);
        *y = (*y).min(k[1]);
    }
    // The height that holds up most of it.
    let mut levels = std::collections::BTreeMap::new();
    for (&(x, z), &y) in &bottom {
        if let Some(l) = [y - 1, y - 2].into_iter().find(|&l| solid.get([x, l, z])) {
            *levels.entry(l).or_insert(0) += 1;
        }
    }
    let Some((&level, _)) = levels.iter().max_by_key(|(_, n)| **n) else {
        return;
    };
    let range = |f: &dyn Fn(&(i32, i32)) -> i32| {
        bottom
            .keys()
            .map(f)
            .fold((i32::MAX, i32::MIN), |(a, b), v| (a.min(v), b.max(v)))
    };
    let ((x0, x1), (z0, z1)) = (range(&|c| c.0), range(&|c| c.1));
    let there = |x: i32, z: i32| (level - 1..=level + 1).any(|y| solid.get([x, y, z]));
    let mut holes = Vec::new();
    for x in x0 - 1..=x1 + 1 {
        for z in z0 - 1..=z1 + 1 {
            if !there(x, z)
                && !taken.contains(&[x, level, z])
                && (x0 - 2..x).any(|x| there(x, z))
                && (x + 1..=x1 + 2).any(|x| there(x, z))
                && (z0 - 2..z).any(|z| there(x, z))
                && (z + 1..=z1 + 2).any(|z| there(x, z))
            {
                holes.push([x, level, z]);
            }
        }
    }
    for k in holes {
        solid.set(k, true);
    }
}

/// The sphere through the middles of a ball's `voxels`, standing on `solid`.
/// None if they are not round: a real scan's 10×7×8 cm "ball" (a shape guess,
/// 5×4×4 voxels) rolled off the table as a sphere.
fn sphere(voxels: &[[i32; 3]], solid: &bonk_scene::VoxelGrid) -> Option<(Vec3, f32)> {
    let [ex, ey, ez] = [0, 1, 2].map(|j| {
        let (a, b) = voxels
            .iter()
            .fold((i32::MAX, i32::MIN), |(a, b), k| (a.min(k[j]), b.max(k[j])));
        (b - a + 1) as f32
    });
    if ex.max(ey).max(ez) > 1.15 * ex.min(ey).min(ez) {
        return None;
    }
    // Voxels run half a voxel past the surface on each side: half the box
    // around them made a 16 cm ball 22 cm wide. Least squares instead:
    // |p|² = 2 c·p + d for the points p of a sphere.
    let points: Vec<Vec3> = voxels.iter().map(|&k| solid.center_of(k)).collect();
    let n = points.len() as f32;
    let mean = scale(points.iter().fold([0.0; 3], |a, p| add(a, *p)), 1.0 / n);
    let (mut a, mut b) = ([[0.0f64; 3]; 3], [0.0f64; 3]);
    let mut square = 0.0f64;
    for p in &points {
        let q = sub(*p, mean).map(f64::from);
        let w: f64 = q.iter().map(|c| c * c).sum();
        square += w / f64::from(n);
        for i in 0..3 {
            b[i] += 0.5 * w * q[i];
            for j in 0..3 {
                a[i][j] += q[i] * q[j];
            }
        }
    }
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let whole = det(&a);
    let c = [0, 1, 2].map(|i| {
        let mut m = a;
        for (row, b) in m.iter_mut().zip(b) {
            row[i] = b;
        }
        det(&m) / whole
    });
    let radius = (square + c.iter().map(|x| x * x).sum::<f64>()).sqrt() as f32;
    let box_radius = (ex + ey + ez) / 6.0 * solid.voxel_size;
    // (Also false for NaN.)
    if !(radius > 0.6 * box_radius && radius <= box_radius) {
        return None;
    }
    let mut centre = add(mean, c.map(|x| x as f32));
    // The room's floor is voxels too, up to one higher than the real one.
    let mut k = solid.key_of(centre);
    let deepest = k[1] - (radius / solid.voxel_size).ceil() as i32 - 1;
    while k[1] > deepest && !solid.get(k) {
        k[1] -= 1;
    }
    if solid.get(k) {
        let top = solid.center_of(k)[1] + 0.5 * solid.voxel_size;
        centre[1] = centre[1].max(top + radius);
    }
    Some((centre, radius))
}

/// How a loose object moves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BodyKind {
    /// Its voxels, merged into boxes.
    Rigid,
    /// The sphere that fits its voxels.
    Ball { centre: Vec3, radius: f32 },
    /// Fabric.
    Cloth,
}

/// One scanned thing that leaves the room and moves on its own.
#[derive(Debug, Clone)]
pub struct LooseBody {
    pub id: u16,
    pub label: String,
    pub kind: BodyKind,
    /// Its measured voxels, plus the ones segmentation left in the room.
    pub voxels: Vec<[i32; 3]>,
    pub mass: f32,
    pub material: bonk_scene::PhysicalMaterial,
}

/// What stands still and what moves. The simulator and the exporters
/// ([`crate::export`]) both build from this, so a scene behaves the same here
/// and in MuJoCo.
#[derive(Debug, Clone)]
pub struct ScenePlan {
    /// The room without its loose things.
    pub statics: bonk_scene::VoxelGrid,
    pub loose: Vec<LooseBody>,
    /// Doors and drawers.
    pub fronts: Vec<crate::fronts::Front>,
    /// Movable objects that stay part of the room (see [`ObjectReport::held`]).
    pub held: Vec<u16>,
    /// Room voxels an object grew into, and the object's id.
    claimed: HashMap<[i32; 3], u16>,
}

impl ScenePlan {
    /// Does the room stand against `o` on all four sides? In a rough scan a
    /// thing can be sunk into a lump of what stood around it; it then stays
    /// put however hard it is pushed.
    pub fn is_hemmed_in(&self, o: &LooseBody) -> bool {
        let own: std::collections::HashSet<_> = o.voxels.iter().copied().collect();
        [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().all(|(dx, dz)| {
            let beside = |k: &&[i32; 3]| !own.contains(&[k[0] + dx, k[1], k[2] + dz]);
            let sides = o.voxels.iter().filter(beside).count();
            let blocked = o
                .voxels
                .iter()
                .filter(beside)
                .filter(|k| self.statics.get([k[0] + dx, k[1], k[2] + dz]))
                .count();
            blocked >= 3 && 20 * blocked >= sides
        })
    }

    pub fn new(scene: &Scene) -> Result<ScenePlan, String> {
        let field = scene.voxels.as_ref().ok_or("scene has no voxel field")?;
        let mut statics = field.grid.clone();
        let mut fronts = Vec::new();
        for o in &scene.objects {
            let Some(joint) = o.joint else { continue };
            for &k in &o.voxels {
                statics.set(k, false);
            }
            fronts.push(crate::fronts::Front {
                id: o.id,
                label: o.label.clone(),
                joint,
                mass: o
                    .effective_mass()
                    .unwrap_or_else(|| bonk_material::mass::front_mass(&joint))
                    .mean
                    .max(0.05),
                material: material_of(scene, o),
            });
        }
        let has_splats: std::collections::HashSet<u16> =
            scene.object_ids.iter().flatten().copied().collect();
        // Only objects that own voxels can leave the static field cleanly,
        // and only those with splats to show it (a look pruned to the
        // measured geometry can leave a sliver with none).
        // A rigid thing one voxel thick is not a stable body on a voxel floor
        // (a real scan's 1.5 cm floor sheet kept sinking into the floor and
        // popping back): it stays part of the room. Cloth is fine thin.
        let flat = |o: &bonk_scene::object::SceneObject| {
            let (a, b) = o
                .voxels
                .iter()
                .fold((i32::MAX, i32::MIN), |(a, b), k| (a.min(k[1]), b.max(k[1])));
            b == a && !bonk_material::priors::is_soft(&material_of(scene, o).name)
        };
        let candidates: Vec<&bonk_scene::object::SceneObject> = scene
            .objects
            .iter()
            .filter(|o| o.movable && !o.voxels.is_empty() && has_splats.contains(&o.id) && !flat(o))
            .collect();
        for o in &candidates {
            for &k in &o.voxels {
                statics.set(k, false);
            }
        }
        // Parts of a thing segmentation left in the room (a real scan's
        // kitchen roll kept its stand and top static: the roll stood, but a
        // thrown ball hit the stand and the roll could not be knocked over).
        // Grow each object through the room voxels it touches, within its own
        // footprint and never below its lowest layer (so not into what it
        // stands on); if that would take more than half its own size, it is
        // reaching into a wall or a table, and takes nothing.
        let mut claimed: HashMap<[i32; 3], usize> = HashMap::new();
        let mut voxels_of: Vec<Vec<[i32; 3]>> = Vec::with_capacity(candidates.len());
        for (i, o) in candidates.iter().enumerate() {
            let mut all = o.voxels.clone();
            let lo = o
                .voxels
                .iter()
                .fold([i32::MAX; 3], |a, k| [0, 1, 2].map(|j| a[j].min(k[j])));
            let hi = o
                .voxels
                .iter()
                .fold([i32::MIN; 3], |a, k| [0, 1, 2].map(|j| a[j].max(k[j])));
            let inside = |k: [i32; 3]| {
                k[0] >= lo[0] - 1
                    && k[0] <= hi[0] + 1
                    && k[2] >= lo[2] - 1
                    && k[2] <= hi[2] + 1
                    && k[1] >= lo[1]
                    && k[1] <= hi[1] + 2
            };
            let mut seen: std::collections::HashSet<[i32; 3]> = o.voxels.iter().copied().collect();
            let mut queue: Vec<[i32; 3]> = o.voxels.clone();
            let mut grown = Vec::new();
            let cap = o.voxels.len() / 2;
            while let Some(k) = queue.pop() {
                for d in NEIGHBOURS_26 {
                    let n = [k[0] + d[0], k[1] + d[1], k[2] + d[2]];
                    if inside(n) && statics.get(n) && !claimed.contains_key(&n) && seen.insert(n) {
                        grown.push(n);
                        queue.push(n);
                    }
                }
                if grown.len() > cap {
                    break;
                }
            }
            if grown.len() <= cap {
                for &k in &grown {
                    statics.set(k, false);
                    claimed.insert(k, i);
                }
                all.extend(grown);
            }
            voxels_of.push(all);
        }
        // Guessing at what is hidden is for things that are known to be things,
        // not for every lump.
        let taken: std::collections::HashSet<[i32; 3]> =
            voxels_of.iter().flatten().copied().collect();
        for (o, v) in candidates.iter().zip(&mut voxels_of) {
            let soft = bonk_material::priors::is_soft(&material_of(scene, o).name);
            if o.label_source != LabelSource::Geometry && !soft {
                stand(v, &mut statics, &taken);
            }
        }
        // A loose thing rests on something: the room, or another loose thing
        // that does (a book on a book on the desk). On the real scans, pieces
        // of floor taken for objects left a hole the size of themselves and
        // fell through it into the void; whatever nothing holds up stays
        // part of the room.
        let mut free = vec![false; candidates.len()];
        let mut solid = statics.clone();
        loop {
            let mut changed = false;
            for (i, _) in candidates.iter().enumerate() {
                if !free[i] && supported(&voxels_of[i], &solid) {
                    free[i] = true;
                    changed = true;
                    for &k in &voxels_of[i] {
                        solid.set(k, true);
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut held: Vec<u16> = scene
            .objects
            .iter()
            .filter(|o| o.movable && !o.voxels.is_empty() && flat(o))
            .map(|o| o.id)
            .collect();
        for (i, o) in candidates.iter().enumerate().filter(|(i, _)| !free[*i]) {
            for &k in &voxels_of[i] {
                statics.set(k, true);
            }
            held.push(o.id);
        }
        let free_voxels: std::collections::HashSet<[i32; 3]> = voxels_of
            .iter()
            .zip(&free)
            .filter(|(_, f)| **f)
            .flat_map(|(v, _)| v.iter().copied())
            .collect();
        for (v, _) in voxels_of.iter().zip(&free).filter(|(_, f)| **f) {
            close_floor(v, &mut statics, &free_voxels);
        }
        // (What is not free has become part of `statics`.)
        for (v, _) in voxels_of.iter_mut().zip(&free).filter(|(_, f)| !**f) {
            v.clear();
        }
        crate::level::flatten(&mut statics, &mut voxels_of);
        let mut loose = Vec::new();
        for (i, o) in candidates.iter().enumerate().filter(|(i, _)| free[*i]) {
            let material = material_of(scene, o);
            let mass = o
                .effective_mass()
                .map(|m| m.mean)
                .unwrap_or(bonk_material::priors::category(&o.label).mass.mean)
                .max(0.005);
            let voxels = std::mem::take(&mut voxels_of[i]);
            let kind = if bonk_material::priors::is_soft(&material.name) {
                BodyKind::Cloth
            } else {
                // A ball's voxels make a lumpy shape that will not roll.
                (o.label == "ball")
                    .then(|| sphere(&voxels, &statics))
                    .flatten()
                    .map_or(BodyKind::Rigid, |(centre, radius)| BodyKind::Ball {
                        centre,
                        radius,
                    })
            };
            loose.push(LooseBody {
                id: o.id,
                label: o.label.clone(),
                kind,
                voxels,
                mass,
                material,
            });
        }
        let claimed = claimed
            .into_iter()
            .map(|(k, i)| (k, candidates[i].id))
            .collect();
        Ok(ScenePlan {
            statics,
            loose,
            fronts,
            held,
            claimed,
        })
    }
}

impl PhysicsScene {
    /// Build the world for a scene: static field minus movable objects, plus a
    /// body (or a cloth) per movable object. Returns the world and a report.
    pub fn from_scene(scene: &Scene) -> Result<(PhysicsScene, ObjectReport), String> {
        Self::from_plan(scene, ScenePlan::new(scene)?, SimMaterial::named("wood"))
    }

    /// [`PhysicsScene::from_scene`] with a plan of `scene` whose masses and
    /// materials may have been changed, and the room's own `surface`.
    pub fn from_plan(
        scene: &Scene,
        plan: ScenePlan,
        surface: SimMaterial,
    ) -> Result<(PhysicsScene, ObjectReport), String> {
        let field = scene.voxels.as_ref().ok_or("scene has no voxel field")?;
        let mut world = PhysicsScene::new(&plan.statics, scene.gravity.magnitude, surface);
        let mut report = ObjectReport {
            held: plan.held,
            ..Default::default()
        };
        world.splat_bones = vec![0; scene.splats.len()];
        // Each object's splats, in one pass over the splats: its own, and the
        // room's in the voxels it grew into. (Walking all splats once per
        // object took a real scan's load from 2 s to 6.7 s.)
        let index: HashMap<u16, usize> = plan
            .loose
            .iter()
            .map(|o| o.id)
            .chain(plan.fronts.iter().map(|f| f.id))
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect();
        let mut members_of: Vec<Vec<usize>> = vec![Vec::new(); index.len()];
        for s in 0..scene.splats.len() {
            let id = match scene.object_ids.as_ref().map_or(0, |ids| ids[s]) {
                0 if !plan.claimed.is_empty() => plan
                    .claimed
                    .get(&field.grid.key_of(scene.splats.positions[s]))
                    .copied()
                    .unwrap_or(0),
                id => id,
            };
            if let Some(&i) = index.get(&id) {
                members_of[i].push(s);
            }
        }
        for (o, members) in plan.loose.iter().zip(&members_of) {
            if members.is_empty() {
                continue;
            }
            let sim = SimMaterial::from_material(&o.material);
            match o.kind {
                BodyKind::Cloth => {
                    let pts: Vec<Vec3> =
                        members.iter().map(|&i| scene.splats.positions[i]).collect();
                    // Bodies are shaped by the measured geometry (the object's
                    // voxels), not by its splats: a look trained on photos, or
                    // filled in from the scan, has other splats, and must not
                    // change how things fall (on a real scan one fill setting
                    // tipped a thing off the table).
                    let centres: Vec<Vec3> =
                        o.voxels.iter().map(|&k| field.grid.center_of(k)).collect();
                    let n = world.add_cloth(o.id, &centres, &pts, members, o.mass, sim)?;
                    report.cloth.push((o.id, o.label.clone(), n, o.mass));
                }
                kind => {
                    world.add_rigid(o.id, &o.voxels, kind, members, o.mass, sim)?;
                    report.rigid.push((o.id, o.label.clone(), o.mass));
                }
            }
        }
        for (f, members) in plan.fronts.iter().zip(&members_of[plan.loose.len()..]) {
            world.add_front(f, members);
            report.fronts.push((f.id, f.label.clone(), f.mass));
        }
        Ok((world, report))
    }

    /// Lowest point of `pts` must clear the static surface under it by 1 mm.
    fn lift_for(&self, pts: &[Vec3]) -> f32 {
        let mut lift = 0.0f32;
        for p in downsample(pts, 0.02) {
            if let Some(top) = self.surface_below([p[0], p[1] + 0.05, p[2]], 0.3) {
                lift = lift.max(top + 0.001 - p[1]);
            }
        }
        lift.min(0.05)
    }

    /// A rigid body shaped exactly like its `voxels` (merged into boxes), or
    /// the sphere that fits them. `members` are its splats.
    ///
    /// Not a convex hull: a thing is rarely convex (a roll on its stand, a
    /// chair), and a hull swallows whatever lies in its hollows. On a real
    /// scan a kitchen roll's hull held part of the table and its stand, and
    /// the overlap pushed the roll down through the table top. Voxel boxes
    /// never overlap the room: its voxels and the object's are disjoint.
    fn add_rigid(
        &mut self,
        id: u16,
        voxels: &[[i32; 3]],
        kind: BodyKind,
        members: &[usize],
        mass: f32,
        sim: SimMaterial,
    ) -> Result<(), String> {
        let vs = self.grid.voxel_size;
        let centres: Vec<Vec3> = voxels.iter().map(|&k| self.grid.center_of(k)).collect();
        let middle = scale(
            centres.iter().fold([0.0; 3], |a, p| add(a, *p)),
            1.0 / centres.len().max(1) as f32,
        );
        let (centroid, round) = match kind {
            BodyKind::Ball { centre, radius } => (centre, Some(radius)),
            _ => (middle, None),
        };
        let lo = voxels
            .iter()
            .fold([i32::MAX; 3], |a, k| [0, 1, 2].map(|j| a[j].min(k[j])));
        let hi = voxels
            .iter()
            .fold([i32::MIN; 3], |a, k| [0, 1, 2].map(|j| a[j].max(k[j])));
        let half = [0, 1, 2].map(|j| 0.5 * (hi[j] - lo[j] + 1) as f32 * vs);
        let builder = if let Some(radius) = round {
            ColliderBuilder::ball(radius)
        } else {
            // The object's voxels in a grid of their own, merged into boxes,
            // each a hair smaller than its voxels so nothing starts touching.
            let dims = [0, 1, 2].map(|j| (hi[j] - lo[j] + 1) as u32);
            let origin = [0, 1, 2].map(|j| self.grid.origin[j] + lo[j] as f32 * vs);
            let mut own = bonk_scene::VoxelGrid::new(origin, vs, dims);
            for k in voxels {
                own.set([k[0] - lo[0], k[1] - lo[1], k[2] - lo[2]], true);
            }
            let margin = 0.05 * vs;
            let parts: Vec<(Pose, SharedShape)> = own
                .greedy_boxes()
                .iter()
                .map(|(k, n)| {
                    let h = [0, 1, 2].map(|j| 0.5 * n[j] as f32 * vs - margin);
                    let c =
                        [0, 1, 2].map(|j| origin[j] + k[j] as f32 * vs + 0.5 * n[j] as f32 * vs);
                    (
                        Pose::from_translation(v(sub(c, centroid))),
                        SharedShape::cuboid(h[0], h[1], h[2]),
                    )
                })
                .collect();
            if parts.is_empty() {
                return Err("object without voxels".into());
            }
            ColliderBuilder::compound(parts)
        };
        let collider = builder
            .friction(sim.friction)
            .restitution(sim.restitution)
            .mass(mass)
            .build();
        let rb = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(v(centroid), Rotation::IDENTITY))
            .ccd_enabled(true)
            .linear_damping(0.05)
            .angular_damping(0.1)
            .sleeping(true)
            .build();
        let handle = self.world.insert_body(rb);
        self.world.insert_collider(collider, Some(handle));
        let inner = half[0].min(half[1]).min(half[2]);
        self.bodies.push(Body {
            handle,
            shape: match round {
                Some(radius) => Shape::Ball { radius },
                None => Shape::Hull { inner },
            },
            color: [1.0; 4],
            scene: true,
        });
        self.bones.push(Bone {
            handle,
            rest: centroid,
            object: id,
        });
        let bone = self.bones.len() as u32;
        for &i in members {
            self.splat_bones[i] = bone;
        }
        Ok(())
    }

    /// A cloth sheet of particles spread over `shape` (its measured
    /// geometry); each of its splats (`members`, at `pts`) rides the nearest.
    fn add_cloth(
        &mut self,
        id: u16,
        shape: &[Vec3],
        pts: &[Vec3],
        members: &[usize],
        mass: f32,
        sim: SimMaterial,
    ) -> Result<usize, String> {
        let particles = downsample(shape, CLOTH_SPACING);
        if particles.is_empty() {
            return Err("empty cloth".into());
        }
        let lift = self.lift_for(shape);
        let radius = 0.4 * CLOTH_SPACING;
        let pm = mass / particles.len() as f32;
        let first_bone = self.bones.len();
        let mut handles = Vec::with_capacity(particles.len());
        for p in &particles {
            let rb = RigidBodyBuilder::dynamic()
                .translation(v(add(*p, [0.0, lift.max(radius * 0.5), 0.0])))
                .linear_damping(0.8)
                .angular_damping(5.0)
                .sleeping(true)
                .build();
            let h = self.world.insert_body(rb);
            let c = ColliderBuilder::ball(radius)
                .mass(pm)
                .friction(sim.friction)
                .restitution(0.0)
                .collision_groups(InteractionGroups::new(
                    CLOTH_GROUP,
                    Group::ALL ^ CLOTH_GROUP,
                    InteractionTestMode::And,
                ))
                .build();
            self.world.insert_collider(c, Some(h));
            self.bodies.push(Body {
                handle: h,
                shape: Shape::Ball { radius },
                color: [1.0; 4],
                scene: true,
            });
            self.bones.push(Bone {
                handle: h,
                rest: *p,
                object: id,
            });
            handles.push(h);
        }
        // Springs: stretch/shear to neighbours, weaker bending to the 2-ring.
        let k = 60.0 * pm / 0.001; // ~60 N/m for a 1 g particle
        for i in 0..particles.len() {
            for j in i + 1..particles.len() {
                let d = length(sub(particles[i], particles[j]));
                let (stiff, damp) = if d < 1.5 * CLOTH_SPACING {
                    (k, 0.02 * k.sqrt())
                } else if d < 2.6 * CLOTH_SPACING {
                    (0.25 * k, 0.01 * k.sqrt())
                } else {
                    continue;
                };
                let joint = SpringJointBuilder::new(d, stiff, damp).build();
                self.world
                    .insert_impulse_joint(handles[i], handles[j], joint);
            }
        }
        // Skin each splat to its nearest particle.
        for (&s, p) in members.iter().zip(pts) {
            let (best, _) = particles
                .iter()
                .enumerate()
                .map(|(i, q)| (i, length(sub(*p, *q))))
                .fold((0, f32::MAX), |a, b| if b.1 < a.1 { b } else { a });
            self.splat_bones[s] = (first_bone + best + 1) as u32;
        }
        Ok(particles.len())
    }

    pub fn bone_count(&self) -> usize {
        self.bones.len()
    }

    /// Per-splat bone index + 1 (0 = static scenery).
    pub fn splat_bones(&self) -> &[u32] {
        &self.splat_bones
    }

    /// `[rest xyz, 0, pos xyz, 0, q xyzw]` per bone.
    pub fn write_bones(&self, out: &mut Vec<f32>) {
        out.clear();
        for b in &self.bones {
            let rb = &self.world.bodies[b.handle];
            let t = rb.translation();
            let r = rb.rotation();
            // Cloth particles carry translation only; their spin is meaningless.
            let q: Quat = if matches!(
                self.body_shape_by_handle(b.handle),
                Some(Shape::Hull { .. })
            ) {
                [r.x, r.y, r.z, r.w]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };
            out.extend_from_slice(&[b.rest[0], b.rest[1], b.rest[2], 0.0, t.x, t.y, t.z, 0.0]);
            out.extend_from_slice(&q);
        }
    }

    fn body_shape_by_handle(&self, h: RigidBodyHandle) -> Option<Shape> {
        self.bodies.iter().find(|b| b.handle == h).map(|b| b.shape)
    }

    /// Current position of a bone's body.
    pub fn bone_position(&self, bone: usize) -> Vec3 {
        let t = self.world.bodies[self.bones[bone].handle].translation();
        [t.x, t.y, t.z]
    }

    /// Where a bone's body was scanned.
    pub fn bone_rest(&self, bone: usize) -> Vec3 {
        self.bones[bone].rest
    }

    /// Turn since the scan, and velocity, of a bone's body.
    pub fn bone_motion(&self, bone: usize) -> (Quat, Vec3) {
        let rb = &self.world.bodies[self.bones[bone].handle];
        let (r, l) = (rb.rotation(), rb.linvel());
        ([r.x, r.y, r.z, r.w], [l.x, l.y, l.z])
    }

    /// Bones belonging to scene object `id`.
    pub fn object_bones(&self, id: u16) -> Vec<usize> {
        (0..self.bones.len())
            .filter(|&i| self.bones[i].object == id)
            .collect()
    }

    /// Wake every scanned object (they start asleep so nothing twitches on load).
    pub fn wake_objects(&mut self) {
        for b in &self.bones {
            if let Some(rb) = self.world.bodies.get_mut(b.handle) {
                rb.wake_up(true);
            }
        }
    }

    /// Push an object (all its bones) with a velocity change, e.g. a robot or a kick.
    pub fn kick_object(&mut self, id: u16, dv: Vec3) {
        for b in self.bones.iter().filter(|b| b.object == id) {
            if let Some(rb) = self.world.bodies.get_mut(b.handle) {
                let l = rb.linvel();
                rb.set_linvel(Vector::new(l.x + dv[0], l.y + dv[1], l.z + dv[2]), true);
            }
        }
    }
}

/// Splats that are static scenery (bone 0) — handy for tests and previews.
pub fn static_splat_count(bones: &[u32]) -> usize {
    bones.iter().filter(|&&b| b == 0).count()
}

/// Rest-pose splat positions transformed by the current bones (CPU skinning,
/// used by the depth-sort worker contract and by tests).
pub fn skinned_position(splats: &SplatCloud, i: usize, bones: &[f32], bone: u32) -> Vec3 {
    let p = splats.positions[i];
    if bone == 0 {
        return p;
    }
    let b = &bones[(bone as usize - 1) * BONE_FLOATS..bone as usize * BONE_FLOATS];
    let rel = sub(p, [b[0], b[1], b[2]]);
    let r = bonk_scene::math::quat_rotate([b[8], b[9], b[10], b[11]], rel);
    add(r, [b[4], b[5], b[6]])
}

#[cfg(test)]
#[test]
fn floor_is_closed_under_a_thing_but_not_past_an_edge() {
    let mut table = bonk_scene::VoxelGrid::new([0.0; 3], 0.02, [20, 20, 20]);
    for x in 0..10 {
        for z in 0..20 {
            // Unseen under the thing, but for the rim of it.
            table.set([x, 5, z], !((3..6).contains(&x) && (3..6).contains(&z)));
        }
    }
    let slab = |x0: i32| -> Vec<[i32; 3]> {
        (x0..x0 + 5)
            .flat_map(|x| (2..7).map(move |z| [x, 6, z]))
            .collect()
    };
    let none = std::collections::HashSet::new();
    let mut under = table.clone();
    close_floor(&slab(2), &mut under, &none);
    assert!((0..10).all(|x| (0..20).all(|z| under.get([x, 5, z]))));
    assert_eq!(under.count(), 200);
    // Half over the edge: the table does not grow.
    let mut edge = table.clone();
    close_floor(&slab(7), &mut edge, &none);
    assert_eq!(edge.count(), table.count());
}

#[cfg(test)]
#[test]
fn a_desk_goes_on_under_a_laptop_that_hid_it() {
    let mut desk = bonk_scene::VoxelGrid::new([0.0; 3], 0.02, [40, 20, 40]);
    for x in 0..30 {
        for z in 0..40 {
            desk.set([x, 5, z], !((10..26).contains(&x) && (10..20).contains(&z)));
        }
    }
    let slab = |x0: i32, y: i32| -> Vec<[i32; 3]> {
        (x0..x0 + 16)
            .flat_map(|x| (10..20).flat_map(move |z| [[x, y, z], [x, y + 1, z]]))
            .collect()
    };
    let on = |thing: &[[i32; 3]]| {
        let (mut thing, mut desk) = (thing.to_vec(), desk.clone());
        stand(&mut thing, &mut desk, &Default::default());
        (thing, desk)
    };
    let laptop = slab(10, 6);
    assert!(!supported(&laptop, &desk), "nothing was seen under it");
    let (stood, under) = on(&laptop);
    assert_eq!(stood, laptop);
    assert!(supported(&stood, &under));
    assert_eq!(under.count(), 30 * 40, "the desk is whole");
    // Sunk one layer into the desk: that layer is desk.
    let sunk: Vec<_> = (5..8).flat_map(|y| slab(10, y)).collect();
    let (stood, under) = on(&sunk);
    assert!(stood.iter().all(|k| k[1] > 5) && supported(&stood, &under));
    assert_eq!(under.count(), 30 * 40);
    // A piece of the desk itself taken for a thing, one that hangs above the
    // desk, and one mostly past its edge stay as they are.
    for (x, y) in [(10, 5), (10, 12), (26, 6)] {
        let (stood, under) = on(&slab(x, y));
        assert_eq!((stood, under.count()), (slab(x, y), desk.count()));
    }
}
