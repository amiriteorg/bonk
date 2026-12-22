//! Doors and drawers as bodies: each front from [`bonk_scene::articulate`]
//! hangs on a hinge or a slide fixed to the room.
//!
//! A front is a board of its measured size, not its voxels: robots need a
//! flat face and a bar to hold, and a 2 cm voxel sheet has neither. What the
//! scan never saw is assumed and named so: the board's thickness, the handle's
//! stand-off, a drawer's box, and the friction in its runners.

use bonk_scene::math::{Quat, Vec3, add, dot, quat_from_basis, quat_rotate, scale, sub};
use bonk_scene::{Joint, JointKind, PhysicalMaterial};
use rapier3d::math::{Pose, Rotation, Vector};
use rapier3d::prelude::*;

use crate::objects::Bone;
use crate::{Body, PhysicsScene, Shape, SimMaterial, v};

/// Fronts pass through the room (their own cupboard, the worktop over them)
/// and each other, and meet everything loose, thrown or driven.
const FRONT_GROUP: Group = Group::GROUP_32;

/// Friction in a drawer's runners (N) and a door's hinges (N·m), and their
/// viscous damping (N·s/m, N·m·s/rad): typical of furniture, not measured.
pub const SLIDE_FRICTION: f32 = 3.0;
pub const HINGE_FRICTION: f32 = 0.3;
pub const SLIDE_DAMPING: f32 = 8.0;
pub const HINGE_DAMPING: f32 = 0.5;

/// Handle bars are this thick, metres.
const BAR: f32 = 0.012;

/// What a box of a front stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontPart {
    Face,
    /// Bar and its two posts: seen in colour, stand-off assumed.
    Handle,
    /// A drawer's box: never seen.
    DrawerBox,
}

/// A box in the front's frame, metres: (along, up, out) from the centre of
/// its visible face.
#[derive(Debug, Clone, Copy)]
pub struct FrontBox {
    pub part: FrontPart,
    pub center: Vec3,
    pub half: Vec3,
}

/// A door or drawer, ready to simulate or export.
#[derive(Debug, Clone)]
pub struct Front {
    pub id: u16,
    pub label: String,
    pub joint: Joint,
    pub mass: f32,
    pub material: PhysicalMaterial,
}

impl Front {
    pub fn boxes(&self) -> Vec<FrontBox> {
        let j = &self.joint;
        let t = j.thickness;
        let mut out = vec![FrontBox {
            part: FrontPart::Face,
            center: [0.0, 0.0, -0.5 * t],
            half: [0.5 * j.width, 0.5 * j.height, 0.5 * t],
        }];
        if let Some(h) = &j.handle {
            let long = (h.size[1] > h.size[0]) as usize;
            let mut bar = [0.5 * BAR; 3];
            bar[long] = 0.5 * h.size[long];
            let center = |shift: f32, out: f32| {
                let mut c = [h.center[0], h.center[1], out];
                c[long] += shift;
                c
            };
            out.push(FrontBox {
                part: FrontPart::Handle,
                center: center(0.0, h.reach - 0.5 * BAR),
                half: bar,
            });
            let gap = (h.reach - BAR).max(0.0);
            for side in [-1.0, 1.0] {
                out.push(FrontBox {
                    part: FrontPart::Handle,
                    center: center(side * (bar[long] - 0.5 * BAR), 0.5 * gap),
                    half: [0.5 * BAR, 0.5 * BAR, 0.5 * gap],
                });
            }
        }
        if j.kind == JointKind::Slide {
            let b = 0.5 * bonk_material::mass::BOX_BOARD;
            // Room for runners at the sides, and for the cupboard's back.
            let (w, h, d) = (
                0.5 * j.width - 0.015,
                0.35 * j.height,
                0.5 * (j.depth - 0.04).max(0.1),
            );
            let mid = [0.0, -0.5 * j.height + 0.01 + h, -t - d];
            let mut board = |c: Vec3, half: Vec3| {
                out.push(FrontBox {
                    part: FrontPart::DrawerBox,
                    center: add(mid, c),
                    half,
                })
            };
            board([0.0, b - h, 0.0], [w, b, d]);
            board([b - w, 0.0, 0.0], [b, h, d]);
            board([w - b, 0.0, 0.0], [b, h, d]);
            board([0.0, 0.0, b - d], [w, h, b]);
        }
        out
    }

    /// Rotation from (along, up, out) to the world.
    pub fn rotation(&self) -> Quat {
        quat_from_basis(self.joint.along(), [0.0, 1.0, 0.0], self.joint.out)
    }
}

/// What a ray met: see [`PhysicsScene::pick_front`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontHit {
    pub id: u16,
    pub part: FrontPart,
    pub distance: f32,
}

/// A front in the live world.
pub(crate) struct LiveFront {
    pub front: Front,
    body: RigidBodyHandle,
    joint: ImpulseJointHandle,
}

impl PhysicsScene {
    /// Hang a front in the room, closed. `members` are its splats.
    pub(crate) fn add_front(&mut self, front: &Front, members: &[usize]) {
        let j = &front.joint;
        let sim = SimMaterial::from_material(&front.material);
        // The body's frame: the world's axes at the joint, so that its splats'
        // bone starts unrotated like every other bone.
        let q = front.rotation();
        let [x, y, z, w] = q;
        let rot = Rotation::from_xyzw(x, y, z, w).normalize();
        let parts: Vec<(Pose, SharedShape)> = front
            .boxes()
            .iter()
            .map(|b| {
                let c = add(sub(j.center, j.origin()), quat_rotate(q, b.center));
                (
                    Pose::from_parts(v(c), rot),
                    SharedShape::cuboid(b.half[0], b.half[1], b.half[2]),
                )
            })
            .collect();
        let body = self.world.insert_body(
            RigidBodyBuilder::dynamic()
                .translation(v(j.origin()))
                .ccd_enabled(true)
                .sleeping(true)
                .build(),
        );
        self.world.insert_collider(
            ColliderBuilder::compound(parts)
                .friction(sim.friction)
                .restitution(sim.restitution)
                .mass(front.mass)
                .collision_groups(InteractionGroups::new(
                    FRONT_GROUP,
                    Group::ALL ^ (FRONT_GROUP | crate::ROOM_GROUP),
                    InteractionTestMode::And,
                ))
                .build(),
            Some(body),
        );
        let frame = self
            .world
            .insert_body(RigidBodyBuilder::fixed().translation(v(j.origin())).build());
        let axis = bonk_scene::math::quat_from_to([1.0, 0.0, 0.0], j.axis());
        let at = Pose::from_parts(
            Vector::ZERO,
            Rotation::from_xyzw(axis[0], axis[1], axis[2], axis[3]).normalize(),
        );
        let (locked, free) = match j.kind {
            JointKind::Slide => (JointAxesMask::LOCKED_PRISMATIC_AXES, JointAxis::LinX),
            _ => (JointAxesMask::LOCKED_REVOLUTE_AXES, JointAxis::AngX),
        };
        let mut g = GenericJointBuilder::new(locked)
            .local_frame1(at)
            .local_frame2(at)
            .limits(free, [0.0, j.limit])
            .build();
        // Friction and damping in one: a motor that wants to stand still.
        g.set_motor_model(free, MotorModel::ForceBased);
        g.set_motor_velocity(
            free,
            0.0,
            match j.kind {
                JointKind::Slide => SLIDE_DAMPING + SLIDE_FRICTION / 0.05,
                _ => HINGE_DAMPING + HINGE_FRICTION / 0.2,
            },
        );
        let joint = self.world.insert_impulse_joint(frame, body, g);
        self.bodies.push(Body {
            handle: body,
            shape: Shape::Hull {
                inner: 0.5 * j.thickness,
            },
            color: [1.0; 4],
            scene: true,
        });
        self.bones.push(Bone {
            handle: body,
            rest: j.origin(),
            object: front.id,
        });
        let bone = self.bones.len() as u32;
        for &i in members {
            self.splat_bones[i] = bone;
        }
        self.fronts.push(LiveFront {
            front: front.clone(),
            body,
            joint,
        });
    }

    pub(crate) fn is_front(&self, h: RigidBodyHandle) -> bool {
        self.fronts.iter().any(|f| f.body == h)
    }

    /// Drive a door or drawer towards `amount` of its travel (0 closed, 1
    /// open) and hold it there, as a hand would.
    pub fn set_open(&mut self, id: u16, amount: f32) -> Result<(), String> {
        let f = self
            .fronts
            .iter()
            .find(|f| f.front.id == id)
            .ok_or_else(|| format!("object {id} is not a door or drawer"))?;
        let axis = match f.front.joint.kind {
            JointKind::Slide => JointAxis::LinX,
            _ => JointAxis::AngX,
        };
        let target = amount.clamp(0.0, 1.0) * f.front.joint.limit;
        if let Some(j) = self.world.impulse_joints.get_mut(f.joint, true) {
            // Critically damped, settling in about half a second.
            j.data.set_motor_model(axis, MotorModel::AccelerationBased);
            j.data.set_motor_position(axis, target, 60.0, 15.0);
        }
        if let Some(rb) = self.world.bodies.get_mut(f.body) {
            rb.wake_up(true);
        }
        Ok(())
    }

    /// How far a door or drawer stands open, as a share of its travel.
    pub fn openness(&self, id: u16) -> Option<f32> {
        let f = self.fronts.iter().find(|f| f.front.id == id)?;
        let rb = &self.world.bodies[f.body];
        let j = &f.front.joint;
        let at = match j.kind {
            JointKind::Slide => {
                let t = rb.translation();
                dot(sub([t.x, t.y, t.z], j.origin()), j.out)
            }
            _ => {
                let r = rb.rotation();
                let s = dot([r.x, r.y, r.z], j.axis());
                2.0 * libm::atan2f(s, r.w)
            }
        };
        Some(at / j.limit)
    }

    /// The boxes of open drawers, for `write_instances`: a scan only ever saw
    /// their fronts.
    pub(crate) fn write_drawer_boxes(&self, out: &mut Vec<f32>) {
        for f in self.fronts.iter().filter(|f| {
            f.front.joint.kind == JointKind::Slide
                && self.openness(f.front.id).is_some_and(|x| x > 0.02)
        }) {
            let rb = &self.world.bodies[f.body];
            let t = rb.translation();
            // A slide never turns: only its place differs from closed.
            let moved = sub([t.x, t.y, t.z], f.front.joint.origin());
            let q = f.front.rotation();
            for b in f.front.boxes() {
                if b.part != FrontPart::DrawerBox {
                    continue;
                }
                let p = add(world_point(&f.front.joint, b.center), moved);
                out.extend_from_slice(&[p[0], p[1], p[2], 1.0]);
                out.extend_from_slice(&[b.half[0], b.half[1], b.half[2], -1e9]);
                out.extend_from_slice(&q);
                out.extend_from_slice(&[0.8, 0.7, 0.55, 1.0]);
            }
        }
    }

    /// The door or drawer a ray meets before anything of the room.
    pub fn pick_front(&self, origin: Vec3, dir: Vec3) -> Option<FrontHit> {
        let d = bonk_scene::math::normalize(dir);
        let wall = self
            .raycast_scene(origin, d, 100.0)
            .map_or(f32::MAX, |h| h.2);
        let mut best: Option<FrontHit> = None;
        for f in &self.fronts {
            let rb = &self.world.bodies[f.body];
            let (t, r) = (rb.translation(), rb.rotation());
            let j = &f.front.joint;
            // Into the closed pose, then into the front's own frame.
            let back = [-r.x, -r.y, -r.z, r.w];
            let o = quat_rotate(back, sub(origin, [t.x, t.y, t.z]));
            let o = bonk_scene::articulate::local(j, add(o, j.origin()));
            let e = quat_rotate(back, d);
            let e = [dot(e, j.along()), e[1], dot(e, j.out)];
            for b in f.front.boxes() {
                if let Some(at) = ray_box(sub(o, b.center), e, b.half)
                    && at < wall
                    && best.as_ref().is_none_or(|x| at < x.distance)
                {
                    best = Some(FrontHit {
                        id: f.front.id,
                        part: b.part,
                        distance: at,
                    });
                }
            }
        }
        best
    }
}

/// Where a ray enters a box centred at the origin.
fn ray_box(o: Vec3, d: Vec3, half: Vec3) -> Option<f32> {
    let (mut near, mut far) = (0.0f32, f32::MAX);
    for i in 0..3 {
        if d[i].abs() < 1e-9 {
            if o[i].abs() > half[i] {
                return None;
            }
            continue;
        }
        let (a, b) = ((-half[i] - o[i]) / d[i], (half[i] - o[i]) / d[i]);
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    (near <= far).then_some(near)
}

/// World position of a point of a front (along, up, out) when closed.
pub fn world_point(j: &Joint, p: Vec3) -> Vec3 {
    add(
        j.center,
        add(
            add(scale(j.along(), p[0]), [0.0, p[1], 0.0]),
            scale(j.out, p[2]),
        ),
    )
}
