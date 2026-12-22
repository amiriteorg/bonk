//! # bonk-physics
//!
//! Rigid bodies (Rapier 0.36) colliding with the scene's voxel field, in the
//! gravity frame. The whole voxel field becomes one static Rapier `Voxels`
//! collider; dynamic bodies use CCD so a 30 m/s throw cannot tunnel through
//! a one-voxel-thick desk. [`sweep`] provides the same guarantee for
//! kinematic movers (drone, projectiles) without a rigid body.

mod bounce;
pub mod controllers;
pub mod export;
pub mod fronts;
mod level;
pub mod objects;
pub mod robot;
pub mod sweep;

use bonk_scene::math::{Quat, Vec3};
use bonk_scene::{PhysicalMaterial, VoxelGrid};
use rapier3d::math::{Pose, Rotation, Vector};
use rapier3d::prelude::*;

/// Fixed simulation step. 120 Hz keeps centimetre-scale dominoes stable.
pub const STEP_DT: f32 = 1.0 / 120.0;
/// Never simulate more than this many steps per rendered frame (spiral-of-death guard).
pub const MAX_STEPS_PER_FRAME: u32 = 4;

/// Contact parameters used by the solver for one body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimMaterial {
    pub density: f32,
    pub friction: f32,
    pub restitution: f32,
}

impl SimMaterial {
    pub fn from_material(m: &PhysicalMaterial) -> Self {
        Self {
            density: m.density.mean,
            friction: m.friction.mean,
            restitution: m.restitution.mean,
        }
    }

    /// Named prior from `bonk-material`; panics only on a typo in a constant name.
    pub fn named(name: &str) -> Self {
        Self::from_material(
            &bonk_material::priors::material(name).unwrap_or_else(bonk_material::priors::unknown),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    Ball {
        radius: f32,
    },
    Cuboid {
        half_extents: Vec3,
    },
    /// A scanned object's convex hull; `inner` is a conservative inscribed radius.
    Hull {
        inner: f32,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct BodySpec {
    pub shape: Shape,
    pub position: Vec3,
    pub rotation: Quat,
    pub linvel: Vec3,
    pub angvel: Vec3,
    pub material: SimMaterial,
    /// Overrides density-derived mass (kg) when set — used for user overrides.
    pub mass_kg: Option<f32>,
    pub color: [f32; 4],
}

impl BodySpec {
    pub fn ball(position: Vec3, radius: f32, material: SimMaterial) -> Self {
        Self {
            shape: Shape::Ball { radius },
            position,
            rotation: [0.0, 0.0, 0.0, 1.0],
            linvel: [0.0; 3],
            angvel: [0.0; 3],
            material,
            mass_kg: None,
            color: [0.9, 0.9, 0.9, 1.0],
        }
    }

    pub fn cuboid(position: Vec3, half_extents: Vec3, material: SimMaterial) -> Self {
        Self {
            shape: Shape::Cuboid { half_extents },
            ..Self::ball(position, 0.0, material)
        }
    }
}

struct Body {
    handle: RigidBodyHandle,
    shape: Shape,
    color: [f32; 4],
    /// Scene objects (scanned socks, mugs, cloth particles) are drawn by their
    /// splats, not as meshes, and survive `clear`.
    scene: bool,
}

/// Floats per body in [`PhysicsScene::write_instances`].
pub const INSTANCE_FLOATS: usize = 16;

pub struct PhysicsScene {
    world: PhysicsWorld,
    grid: VoxelGrid,
    /// The collider of `grid`.
    room: Option<ColliderHandle>,
    bodies: Vec<Body>,
    prev: Vec<Vec3>,
    guard_hits: u64,
    swept_guard: bool,
    /// Bodies that carry splats (see `objects.rs`).
    bones: Vec<objects::Bone>,
    /// Per-splat bone index + 1 (0 = static scene).
    splat_bones: Vec<u32>,
    robots: Vec<robot::Robot>,
    /// Doors and drawers (see `fronts.rs`).
    fronts: Vec<fronts::LiveFront>,
    /// Below this height a scanned object is lost (see `rescue_fallen`).
    void_y: f32,
    no_tricks: bool,
    dt: f32,
}

/// Takes out contacts with the faces inside the room, where its boxes meet.
/// Whatever slides sinks in a fraction of a millimetre, and stopped dead at
/// the side of the next box of the same flat floor.
struct Seams<'a> {
    grid: &'a VoxelGrid,
    room: Option<ColliderHandle>,
    meetings: bounce::Meetings,
}

impl PhysicsHooks for Seams<'_> {
    fn modify_solver_contacts(&self, context: &mut ContactModificationContext) {
        let ours = bounce::ours(context.colliders, context.collider1, context.collider2);
        if ours {
            self.meetings.note(context);
        }
        let ModifiableContacts::Rigid(m) = &mut context.contacts else {
            return;
        };
        if ours {
            *m.restitution = 0.0;
        }
        let first = Some(context.collider1) == self.room;
        if !first && Some(context.collider2) != self.room {
            return;
        }
        let out = if first { *m.normal } else { -*m.normal };
        // (Closer to upright, Rapier takes it for the floor's own.)
        if out.y > 0.996 {
            return;
        }
        // A real face has room in front of it. A tenth of a voxel down: the
        // edge of a flat floor counts as floor.
        let vs = self.grid.voxel_size;
        let filled = |p: Vector| self.grid.occupied_at([p.x, p.y - 0.1 * vs, p.z]);
        // And a real edge has room beside it. Where two boxes meet in a flat
        // top the push leans up and away, into the air above the next box: a
        // mug sliding over a desk tripped there, and jumped 10 cm.
        let beside = Vector::new(out.x, 0.0, out.z).normalize_or_zero();
        m.solver_contacts.retain(|c| {
            let p = if first { c.anchor1 } else { c.anchor2 };
            let inside = out.y <= 0.7 && filled(p + out * (0.5 * vs))
                || out.y > 0.0 && filled(p + beside * (0.5 * vs));
            !inside
        });
    }
}

/// The static room's collision group (robots use bits 2–25, cloth bit 1).
const ROOM_GROUP: Group = Group::GROUP_31;

fn v(a: Vec3) -> Vector {
    Vector::new(a[0], a[1], a[2])
}

impl PhysicsScene {
    /// Build a world from a voxel field (world frame) and gravity magnitude.
    pub fn new(grid: &VoxelGrid, gravity: f32, surface: SimMaterial) -> Self {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::new(0.0, -gravity, 0.0);
        world.integration_parameters.dt = STEP_DT;
        world.integration_parameters.length_unit = 0.1;
        world.integration_parameters.max_ccd_substeps = 2;
        // Contacts are springs. At Rapier's 30 Hz (60 against the room) the
        // blocks of a stack of ten sank up to 8 mm into each other; sinking
        // goes with 1/frequency², and 240 Hz explodes at this step.
        let contact = SpringCoefficients::new(120.0, 10.0);
        world.integration_parameters.contact_softness = contact;
        world.integration_parameters.static_contact_softness = contact;
        // The scene is one static compound of greedy-merged boxes rather than
        // Rapier's native `Voxels` shape: Rapier 0.35–0.36 panics ("stale
        // ContactRef manifold ordinal") as soon as two balls touch a `Voxels`
        // collider. Repro: docs/repro/rapier-voxels-ball-panic.rs; ADR-0003.
        let boxes = grid.greedy_boxes();
        let mut room = None;
        if !boxes.is_empty() {
            let vs = grid.voxel_size;
            let parts: Vec<(Pose, SharedShape)> = boxes
                .iter()
                .map(|(k, s)| {
                    let half = [0, 1, 2].map(|i| 0.5 * s[i] as f32 * vs);
                    let center = [0, 1, 2].map(|i| grid.origin[i] + k[i] as f32 * vs + half[i]);
                    (
                        Pose::from_translation(v(center)),
                        SharedShape::cuboid(half[0], half[1], half[2]),
                    )
                })
                .collect();
            let collider = ColliderBuilder::compound(parts)
                .friction(surface.friction)
                .restitution(surface.restitution)
                .collision_groups(InteractionGroups::new(
                    ROOM_GROUP,
                    Group::ALL,
                    InteractionTestMode::And,
                ))
                .active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS)
                .build();
            room = Some(world.insert_collider(collider, None));
        }
        // 30 cm under the lowest solid voxel: nothing scanned belongs there.
        let void_y = grid
            .occupied_key_bounds()
            .map_or(f32::NEG_INFINITY, |(lo, _)| {
                grid.origin[1] + lo[1] as f32 * grid.voxel_size - 0.3
            });
        Self {
            void_y,
            no_tricks: false,
            dt: STEP_DT,
            world,
            grid: grid.clone(),
            room,
            bodies: Vec::new(),
            prev: Vec::new(),
            guard_hits: 0,
            swept_guard: true,
            bones: Vec::new(),
            splat_bones: Vec::new(),
            robots: Vec::new(),
            fronts: Vec::new(),
        }
    }

    pub fn grid(&self) -> &VoxelGrid {
        &self.grid
    }

    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    pub fn spawn(&mut self, spec: &BodySpec) -> usize {
        let [x, y, z, w] = spec.rotation;
        let rb = RigidBodyBuilder::dynamic()
            .pose(Pose::from_parts(
                v(spec.position),
                Rotation::from_xyzw(x, y, z, w).normalize(),
            ))
            .linvel(v(spec.linvel))
            .angvel(v(spec.angvel))
            .ccd_enabled(true)
            .linear_damping(if self.no_tricks { 0.0 } else { 0.02 })
            .angular_damping(0.05)
            .build();
        let handle = self.world.insert_body(rb);
        let builder = match spec.shape {
            Shape::Ball { radius } => ColliderBuilder::ball(radius),
            Shape::Cuboid { half_extents: h } => ColliderBuilder::cuboid(h[0], h[1], h[2]),
            Shape::Hull { inner } => ColliderBuilder::ball(inner),
        };
        let mut builder = builder
            .friction(spec.material.friction)
            .restitution(spec.material.restitution);
        builder = match spec.mass_kg {
            Some(m) => builder.mass(m),
            None => builder.density(spec.material.density),
        };
        if self.no_tricks {
            builder = builder.active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS);
        }
        self.world.insert_collider(builder.build(), Some(handle));
        self.bodies.push(Body {
            scene: false,
            handle,
            shape: spec.shape,
            color: spec.color,
        });
        self.bodies.len() - 1
    }

    /// Use another time step than [`STEP_DT`], to see whether an answer
    /// depends on it.
    pub fn set_step(&mut self, dt: f32) {
        self.dt = dt;
        self.world.integration_parameters.dt = dt;
    }

    /// Remove every body the user spawned (scanned objects stay).
    pub fn clear(&mut self) {
        let (keep, gone): (Vec<Body>, Vec<Body>) = self.bodies.drain(..).partition(|b| b.scene);
        for b in gone {
            self.world.remove_body_with_colliders(b.handle, true);
        }
        self.bodies = keep;
    }

    /// Advance by one fixed step, then run the swept-voxel guard.
    pub fn step(&mut self) {
        self.prev.clear();
        self.prev.extend(self.bodies.iter().map(|b| {
            let t = self.world.bodies[b.handle].translation();
            [t.x, t.y, t.z]
        }));
        self.robots_pre_step();
        let seams = Seams {
            grid: &self.grid,
            room: self.room,
            meetings: Default::default(),
        };
        self.world.step_with_events(&seams, &());
        if self.no_tricks {
            bounce::part(&mut self.world, seams.meetings);
        }
        self.robots_post_step(self.dt);
        if self.swept_guard {
            self.guard_tunnelling();
        }
        self.rescue_fallen();
    }

    /// For experiments: without what the game adds to play well. Nothing is
    /// slowed down by a made-up drag (but spin is damped a little: all the
    /// rolling resistance there is), and what falls out of the scan stops
    /// there for good, instead of going back to its place. Bounces get their
    /// friction (`bounce.rs`).
    pub fn play_no_tricks(&mut self) {
        self.no_tricks = true;
        for b in &self.bodies {
            let colliders = (self.world.bodies.get(b.handle)).map_or(&[][..], |b| b.colliders());
            for c in colliders {
                if let Some(c) = self.world.colliders.get_mut(*c) {
                    c.set_active_hooks(ActiveHooks::MODIFY_SOLVER_CONTACTS);
                }
            }
            // (Cloth particles need theirs to hold together.)
            if let Some(rb) = self.world.bodies.get_mut(b.handle)
                && rb.linear_damping() < 0.1
            {
                rb.set_linear_damping(0.0);
            }
        }
    }

    /// For experiments: a scan shows its things at rest, so they start asleep
    /// and stay so until something touches them.
    ///
    /// Asleep is how they are made, but Rapier wakes a body when it first
    /// finds what it touches. So let it find that in a step too short for
    /// anything to move, and send them back to sleep.
    pub fn start_at_rest(&mut self) {
        let resting: Vec<_> = (self.world.bodies.iter())
            .filter(|(_, b)| b.is_dynamic() && b.is_sleeping())
            .map(|(h, _)| h)
            .collect();
        self.world.integration_parameters.dt = 1e-7;
        // Rapier takes note of the sleepers in the step after.
        for _ in 0..2 {
            self.world.step_with_events(&(), &());
            for h in &resting {
                self.world.bodies[*h].sleep();
            }
        }
        self.world.integration_parameters.dt = self.dt;
    }

    /// Has something at height `y` fallen out of the scan?
    pub fn is_lost(&self, y: f32) -> bool {
        y < self.void_y
    }

    /// A scanned object that has fallen 30 cm below the room's lowest solid
    /// voxel (through a gap in the scan) goes back where it was scanned and
    /// sleeps, instead of falling forever. (Measured from the grid's box, a
    /// metre down, two thin floor pieces on a real scan sank 1.4 m unseen.)
    fn rescue_fallen(&mut self) {
        let void = self.void_y;
        if self.no_tricks {
            for b in &self.bodies {
                if let Some(rb) = self.world.bodies.get_mut(b.handle)
                    && rb.is_dynamic()
                    && rb.translation().y < void
                {
                    rb.set_linvel(Vector::ZERO, false);
                    rb.set_angvel(Vector::ZERO, false);
                    rb.set_body_type(RigidBodyType::Fixed, false);
                }
            }
            return;
        }
        for b in &self.bones {
            if let Some(rb) = self.world.bodies.get_mut(b.handle)
                && rb.translation().y < void
            {
                rb.set_translation(v(bonk_scene::math::add(b.rest, [0.0, 0.002, 0.0])), false);
                rb.set_rotation(Rotation::IDENTITY, false);
                rb.set_linvel(Vector::ZERO, false);
                rb.set_angvel(Vector::ZERO, false);
                rb.sleep();
            }
        }
    }

    /// Rapier's CCD against a compound collider still lets a few percent of
    /// 30 m/s bodies through a desk. After each step, sweep every fast body's
    /// inscribed sphere through the voxel field from its previous position;
    /// if that sphere would have entered a solid voxel, put the body back at
    /// the contact point and reflect its normal velocity (restitution 0.3).
    fn guard_tunnelling(&mut self) {
        for (i, b) in self.bodies.iter().enumerate() {
            if self.is_front(b.handle) {
                continue; // on its joint, it cannot go astray
            }
            let r = match b.shape {
                Shape::Ball { radius } => radius,
                Shape::Cuboid { half_extents: h } => h[0].min(h[1]).min(h[2]),
                Shape::Hull { inner } => inner,
            } * 0.8;
            let rb = &self.world.bodies[b.handle];
            let t = rb.translation();
            let now = [t.x, t.y, t.z];
            let from = self.prev[i];
            let d = bonk_scene::math::sub(now, from);
            if bonk_scene::math::length(d) <= 0.5 * r {
                continue;
            }
            let Some(hit) = sweep::sweep_sphere(&self.grid, from, now, r) else {
                continue;
            };
            if hit.fraction == 0.0 {
                continue; // already overlapping at the start: leave it to the solver
            }
            let n = hit.normal;
            let vel = rb.linvel();
            let vn = vel.x * n[0] + vel.y * n[1] + vel.z * n[2];
            let rb = &mut self.world.bodies[b.handle];
            rb.set_translation(v(hit.center), true);
            if vn < 0.0 {
                let k = -(1.0 + 0.3) * vn;
                rb.set_linvel(
                    Vector::new(vel.x + k * n[0], vel.y + k * n[1], vel.z + k * n[2]),
                    true,
                );
            }
            self.guard_hits += 1;
        }
    }

    /// Enable/disable the swept-voxel guard (on by default; off only for benchmarks).
    pub fn set_swept_guard(&mut self, on: bool) {
        self.swept_guard = on;
    }

    /// How many times the swept guard has had to correct a body (diagnostics/bench).
    pub fn guard_hits(&self) -> u64 {
        self.guard_hits
    }

    /// Advance by `frame_dt` using fixed steps; returns the steps taken.
    /// `accumulator` carries the remainder between frames.
    pub fn advance(&mut self, frame_dt: f32, accumulator: &mut f32) -> u32 {
        *accumulator = (*accumulator + frame_dt).min(STEP_DT * MAX_STEPS_PER_FRAME as f32);
        let mut n = 0;
        while *accumulator >= STEP_DT {
            self.step();
            *accumulator -= STEP_DT;
            n += 1;
        }
        n
    }

    pub fn body_pose(&self, i: usize) -> (Vec3, Quat) {
        let rb = &self.world.bodies[self.bodies[i].handle];
        let t = rb.translation();
        let r = rb.rotation();
        ([t.x, t.y, t.z], [r.x, r.y, r.z, r.w])
    }

    pub fn body_linvel(&self, i: usize) -> Vec3 {
        let l = self.world.bodies[self.bodies[i].handle].linvel();
        [l.x, l.y, l.z]
    }

    /// Change a body's velocity at once.
    pub fn push_body(&mut self, i: usize, dv: Vec3) {
        let rb = &mut self.world.bodies[self.bodies[i].handle];
        rb.set_linvel(rb.linvel() + v(dv), true);
    }

    pub fn body_angvel(&self, i: usize) -> Vec3 {
        let a = self.world.bodies[self.bodies[i].handle].angvel();
        [a.x, a.y, a.z]
    }

    pub fn body_mass(&self, i: usize) -> f32 {
        self.world.bodies[self.bodies[i].handle].mass()
    }

    pub fn body_shape(&self, i: usize) -> Shape {
        self.bodies[i].shape
    }

    /// Half height of an upright body (radius for balls).
    pub fn body_shape_half_height(&self, i: usize) -> f32 {
        match self.bodies[i].shape {
            Shape::Ball { radius } => radius,
            Shape::Cuboid { half_extents } => half_extents[1],
            Shape::Hull { inner } => inner,
        }
    }

    /// Number of bodies currently awake.
    pub fn awake_count(&self) -> usize {
        self.bodies
            .iter()
            .filter(|b| !self.world.bodies[b.handle].is_sleeping())
            .count()
    }

    /// Ray against the static scene only (exact voxel DDA). Returns (point, normal, distance).
    pub fn raycast_scene(&self, origin: Vec3, dir: Vec3, max_t: f32) -> Option<(Vec3, Vec3, f32)> {
        let d = bonk_scene::math::normalize(dir);
        let hit = self.grid.raycast(origin, d, max_t)?;
        Some((
            bonk_scene::math::add(origin, bonk_scene::math::scale(d, hit.t)),
            hit.normal,
            hit.t,
        ))
    }

    /// Height of the first static surface below `p` (gravity is −Y).
    pub fn surface_below(&self, p: Vec3, max_drop: f32) -> Option<f32> {
        self.raycast_scene(p, [0.0, -1.0, 0.0], max_drop)
            .map(|(q, _, _)| q[1])
    }

    /// Pack render instances: `[px,py,pz,kind, hx,hy,hz,shadow_y, qx,qy,qz,qw, r,g,b,a]`.
    /// `kind` 0 = ball (hx = radius), 1 = cuboid. `shadow_y` is the surface
    /// height under the body, or −1e9 if none.
    pub fn write_instances(&self, out: &mut Vec<f32>) {
        out.clear();
        out.reserve(self.bodies.len() * INSTANCE_FLOATS);
        for (i, b) in self.bodies.iter().enumerate() {
            if b.scene {
                continue;
            }
            let (p, q) = self.body_pose(i);
            let (kind, h) = match b.shape {
                Shape::Ball { radius } => (0.0, [radius; 3]),
                Shape::Cuboid { half_extents } => (1.0, half_extents),
                Shape::Hull { inner } => (0.0, [inner; 3]),
            };
            let shadow = self.surface_below(p, 5.0).unwrap_or(-1e9);
            out.extend_from_slice(&[p[0], p[1], p[2], kind, h[0], h[1], h[2], shadow]);
            out.extend_from_slice(&q);
            out.extend_from_slice(&b.color);
        }
        self.write_drawer_boxes(out);
        self.write_robot_instances(out);
    }

    /// Stand `count` dominoes on the scene surface along `start → end`
    /// (only x/z are used; heights come from raycasts), tilt the first one so
    /// the chain starts. Returns the body indices, or an error if the path
    /// leaves the scanned surface.
    pub fn spawn_domino_line(
        &mut self,
        start: Vec3,
        end: Vec3,
        count: usize,
        material: SimMaterial,
    ) -> Result<Vec<usize>, String> {
        if count < 2 {
            return Err("need at least two dominoes".into());
        }
        let dx = end[0] - start[0];
        let dz = end[2] - start[2];
        let len = (dx * dx + dz * dz).sqrt();
        if len < 0.05 {
            return Err("domino path too short".into());
        }
        let spacing = len / (count - 1) as f32;
        // Real dominoes: height ≈ 2 × width ≈ 6.5 × thickness; a chain runs well at spacing ≈ 0.55 h.
        let height = (spacing / 0.55).clamp(0.012, 0.12);
        let half = [0.5 * height / 2.0, 0.5 * height, 0.5 * height / 6.5];
        let yaw = dx.atan2(dz); // local +Z (thin axis) along the path
        let probe_y = start[1].max(end[1]) + 1.0;
        let mut ids = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f32 / (count - 1) as f32;
            let x = start[0] + dx * t;
            let z = start[2] + dz * t;
            let floor = self
                .surface_below([x, probe_y, z], 3.0)
                .ok_or_else(|| format!("no surface under domino {i} at ({x:.2}, {z:.2})"))?;
            let yaw_q = bonk_scene::math::quat_from_axis_angle([0.0, 1.0, 0.0], yaw);
            let tilt = if i == 0 { 0.35 } else { 0.0 };
            let tilt_q = bonk_scene::math::quat_from_axis_angle([1.0, 0.0, 0.0], tilt);
            let rot = bonk_scene::math::quat_mul(yaw_q, tilt_q);
            // Lowest corner of a box tilted by `tilt` about its thin axis sits
            // h/2·cos + t/2·sin below the centre.
            let center_y = floor + half[1] * tilt.cos() + half[2] * tilt.sin() + 0.001;
            let mut spec = BodySpec::cuboid([x, center_y, z], half, material);
            spec.rotation = rot;
            let hue = i as f32 / count as f32;
            spec.color = [0.95 - 0.5 * hue, 0.35 + 0.4 * hue, 0.25 + 0.6 * hue, 1.0];
            ids.push(self.spawn(&spec));
        }
        Ok(ids)
    }

    /// Tilt of body `i` from upright, in radians (for domino tests).
    pub fn tilt(&self, i: usize) -> f32 {
        let (_, q) = self.body_pose(i);
        let up = bonk_scene::math::quat_rotate(q, [0.0, 1.0, 0.0]);
        up[1].clamp(-1.0, 1.0).acos()
    }
}

#[cfg(test)]
mod tests;
