//! Scanned objects as physics bodies.
//!
//! Every movable object in the scene's table (from `bonk-scene::segment` or
//! a hand-made table) leaves the static voxel field and gets its own body:
//!
//! - **Rigid** (mugs, shoes, balls, books): one dynamic body whose collider is
//!   the convex hull of the object's own surfels, so a sock-sized slab is a
//!   sock-sized slab and a ball rolls. Mass comes from `bonk-material`
//!   (user override > estimate).
//! - **Soft** (fabric: socks, towels, shirts): a cloth of small particles
//!   sampled from the scanned surface every ~2.5 cm, tied to their neighbours
//!   with springs (stretch + shear) and weaker 2-ring springs (bending).
//!
//! Splats follow their body through *bones*: each splat stores the bone it
//! rides on, and the renderer moves it by that bone's rigid transform.

use std::collections::HashMap;

use bonk_scene::math::{Quat, Vec3, add, length, scale, sub};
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
/// object's lowest voxel in it.
fn supported(voxels: &[[i32; 3]], solid: &bonk_scene::VoxelGrid) -> bool {
    let mut bottom: HashMap<(i32, i32), i32> = HashMap::new();
    for k in voxels {
        let y = bottom.entry((k[0], k[2])).or_insert(k[1]);
        *y = (*y).min(k[1]);
    }
    let held = bottom
        .iter()
        .filter(|&(&(x, z), &y)| solid.get([x, y - 1, z]) || solid.get([x, y - 2, z]))
        .count();
    held as f32 >= MIN_SUPPORT * bottom.len() as f32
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

impl PhysicsScene {
    /// Build the world for a scene: static field minus movable objects, plus a
    /// body (or a cloth) per movable object. Returns the world and a report.
    pub fn from_scene(scene: &Scene) -> Result<(PhysicsScene, ObjectReport), String> {
        let field = scene.voxels.as_ref().ok_or("scene has no voxel field")?;
        let mut statics = field.grid.clone();
        let ids = match &scene.object_ids {
            Some(ids) => ids.clone(),
            None => vec![0; scene.splats.len()],
        };
        let mut has_splats = std::collections::HashSet::new();
        has_splats.extend(ids.iter().copied());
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
        let mut world = PhysicsScene::new(
            &statics,
            scene.gravity.magnitude,
            SimMaterial::named("wood"),
        );
        world.grid = statics;
        let mut report = ObjectReport {
            held,
            ..Default::default()
        };
        world.splat_bones = vec![0; scene.splats.len()];
        // Each object's splats, in one pass over the splats: its own, and the
        // room's in the voxels it grew into. (Walking all splats once per
        // object took a real scan's load from 2 s to 6.7 s.)
        let index: HashMap<u16, usize> = candidates
            .iter()
            .enumerate()
            .map(|(i, o)| (o.id, i))
            .collect();
        let mut members_of: Vec<Vec<usize>> = vec![Vec::new(); candidates.len()];
        for (s, &id) in ids.iter().enumerate() {
            let owner = if id != 0 {
                index.get(&id).copied()
            } else if claimed.is_empty() {
                None
            } else {
                claimed
                    .get(&field.grid.key_of(scene.splats.positions[s]))
                    .copied()
            };
            if let Some(i) = owner {
                members_of[i].push(s);
            }
        }
        for (i, o) in candidates.iter().enumerate().filter(|(i, _)| free[*i]) {
            let members = std::mem::take(&mut members_of[i]);
            if members.is_empty() {
                continue;
            }
            let pts: Vec<Vec3> = members.iter().map(|&i| scene.splats.positions[i]).collect();
            // Bodies are shaped by the measured geometry (the object's voxels),
            // not by its splats: a look trained on photos, or filled in from
            // the scan, has other splats, and must not change how things fall
            // (on a real scan one fill setting tipped a thing off the table).
            let centres: Vec<Vec3> = voxels_of[i]
                .iter()
                .map(|&k| field.grid.center_of(k))
                .collect();
            let material = material_of(scene, o);
            let sim = SimMaterial::from_material(&material);
            let mass = o
                .effective_mass()
                .map(|m| m.mean)
                .unwrap_or(bonk_material::priors::category(&o.label).mass.mean)
                .max(0.005);
            if bonk_material::priors::is_soft(&material.name) {
                let n = world.add_cloth(o.id, &centres, &pts, &members, mass, sim)?;
                report.cloth.push((o.id, o.label.clone(), n, mass));
            } else {
                // A ball's voxels make a lumpy shape that will not roll. Only
                // a roundish one, though: a real scan's 10×7×8 cm "ball" (a
                // shape guess, 5×4×4 voxels) rolled off the table as a sphere.
                let ext = |j: usize| {
                    let (a, b) = voxels_of[i]
                        .iter()
                        .fold((i32::MAX, i32::MIN), |(a, b), k| (a.min(k[j]), b.max(k[j])));
                    (b - a + 1) as f32
                };
                let (ex, ey, ez) = (ext(0), ext(1), ext(2));
                let round = o.label == "ball" && ex.max(ey).max(ez) <= 1.15 * ex.min(ey).min(ez);
                world.add_rigid(o.id, &voxels_of[i], round, &members, mass, sim)?;
                report.rigid.push((o.id, o.label.clone(), mass));
            }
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
    /// the sphere that fits them when `round`. `members` are its splats.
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
        round: bool,
        members: &[usize],
        mass: f32,
        sim: SimMaterial,
    ) -> Result<(), String> {
        let vs = self.grid.voxel_size;
        let centres: Vec<Vec3> = voxels.iter().map(|&k| self.grid.center_of(k)).collect();
        let centroid = scale(
            centres.iter().fold([0.0; 3], |a, p| add(a, *p)),
            1.0 / centres.len().max(1) as f32,
        );
        let lo = voxels
            .iter()
            .fold([i32::MAX; 3], |a, k| [0, 1, 2].map(|j| a[j].min(k[j])));
        let hi = voxels
            .iter()
            .fold([i32::MIN; 3], |a, k| [0, 1, 2].map(|j| a[j].max(k[j])));
        let half = [0, 1, 2].map(|j| 0.5 * (hi[j] - lo[j] + 1) as f32 * vs);
        let builder = if round {
            ColliderBuilder::ball((half[0] + half[1] + half[2]) / 3.0)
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
        let radius = (half[0] + half[1] + half[2]) / 3.0;
        self.bodies.push(Body {
            handle,
            shape: if round {
                Shape::Ball { radius }
            } else {
                Shape::Hull { inner }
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
