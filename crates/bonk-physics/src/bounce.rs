//! Bouncing with friction, for experiments.
//!
//! Rapier pushes a bouncing contact apart once a step is solved, and that
//! push gets no friction: a ball that skids as it bounces kept 1 − 1/(1 + e)
//! of the sideways speed friction should have taken. The finer the step, the
//! more of a landing is left to that push, so a tumbling box went further the
//! finer the step. Here Rapier's own bounce is off for bodies that carry
//! [`ActiveHooks::MODIFY_SOLVER_CONTACTS`] on both sides, and the same rule is
//! applied after the step, with friction.

use std::collections::HashMap;
use std::sync::Mutex;

use rapier3d::math::Vector;
use rapier3d::prelude::*;

/// Times round all contacts: a box lands on four corners at once.
const ROUNDS: usize = 10;

/// The two colliders, and what of each touches.
type Key = (ColliderHandle, ColliderHandle, u32, u32);

#[derive(Default, Clone, Copy)]
struct Met {
    /// How fast they came together, m/s. A contact that already carried
    /// something rests, and doesn't bounce.
    speed: f32,
    felt: bool,
}

/// Who met whom in a step. Rapier may solve a step in two passes, the second
/// from where something fast hit; it looks for contacts before each.
#[derive(Default)]
pub(crate) struct Meetings(Mutex<HashMap<Key, Met>>);

struct Side {
    body: Option<RigidBodyHandle>,
    /// From its centre of mass to the contact.
    arm: Vector,
}

struct Contact {
    sides: [Side; 2],
    /// From the first to the second.
    normal: Vector,
    friction: f32,
    /// How fast they should part.
    target: f32,
    pushed: f32,
    rubbed: Vector,
}

/// Is the bounce of this pair ours to do?
pub(crate) fn ours(colliders: &ColliderSet, a: ColliderHandle, b: ColliderHandle) -> bool {
    [a, b].iter().all(|h| {
        colliders.get(*h).is_some_and(|c| {
            c.active_hooks()
                .contains(ActiveHooks::MODIFY_SOLVER_CONTACTS)
        })
    })
}

/// Rapier's own way to combine two.
fn bounciness(a: &Collider, b: &Collider) -> f32 {
    0.5 * (a.restitution() + b.restitution())
}

impl Meetings {
    /// From the hook: these contacts are about to be solved.
    pub(crate) fn note(&self, context: &ContactModificationContext) {
        let ModifiableContacts::Rigid(m) = &context.contacts else {
            return;
        };
        let (h1, h2) = (context.collider1, context.collider2);
        let always = bounciness(&context.colliders[h1], &context.colliders[h2]) >= 1.0;
        let speed = |h: Option<RigidBodyHandle>, at: Vector| {
            let b = h.and_then(|h| context.bodies.get(h));
            b.map_or(Vector::ZERO, |b| b.velocity_at_point(at))
        };
        let mut met = self.0.lock().expect("no panic while noting");
        for s in m.solver_contacts.iter() {
            let p = &m.manifold.points[(s.contact_id[0] & !NEW_CONTACT_BIT) as usize];
            let met = met.entry((h1, h2, p.fid1.0, p.fid2.0)).or_default();
            met.felt |= p.data.impulse > 0.0;
            if p.data.impulse == 0.0 || always {
                let apart =
                    speed(context.rigid_body2, s.anchor2) - speed(context.rigid_body1, s.anchor1);
                met.speed = met.speed.max(-apart.dot(*m.normal));
            }
        }
    }
}

impl Contact {
    /// How fast the second moves away from the first here.
    fn apart(&self, bodies: &RigidBodySet) -> Vector {
        let at = |s: &Side| {
            s.body.map_or(Vector::ZERO, |h| {
                bodies[h].linvel() + bodies[h].angvel().cross(s.arm)
            })
        };
        at(&self.sides[1]) - at(&self.sides[0])
    }

    /// The impulse that changes the speed here by one, along `dir`.
    fn mass_along(&self, dir: Vector, bodies: &RigidBodySet) -> f32 {
        let of = |s: &Side| {
            s.body.map_or(0.0, |h| {
                let m = bodies[h].mass_properties();
                let turn = s.arm.cross(dir);
                dir.dot(dir * m.effective_inv_mass) + turn.dot(m.effective_world_inv_inertia * turn)
            })
        };
        let k = of(&self.sides[0]) + of(&self.sides[1]);
        if k > 0.0 { 1.0 / k } else { 0.0 }
    }

    fn push(&self, impulse: Vector, bodies: &mut RigidBodySet) {
        for (s, impulse) in self.sides.iter().zip([-impulse, impulse]) {
            if let Some(h) = s.body {
                let b = &mut bodies[h];
                let m = b.mass_properties();
                let lin = b.linvel() + impulse * m.effective_inv_mass;
                let ang = b.angvel() + m.effective_world_inv_inertia * s.arm.cross(impulse);
                b.set_linvel(lin, false);
                b.set_angvel(ang, false);
            }
        }
    }

    fn solve(&mut self, bodies: &mut RigidBodySet) {
        let lacking = self.target - self.apart(bodies).dot(self.normal);
        let pushed = (self.pushed + lacking * self.mass_along(self.normal, bodies)).max(0.0);
        self.push(self.normal * (pushed - self.pushed), bodies);
        self.pushed = pushed;

        let v = self.apart(bodies);
        let slip = v - self.normal * v.dot(self.normal);
        let speed = slip.length();
        let mut rubbed = self.rubbed;
        if speed > 1e-6 {
            rubbed -= slip * self.mass_along(slip / speed, bodies);
        }
        let (most, is) = (self.friction * self.pushed, rubbed.length());
        if is > most {
            rubbed *= most / is;
        }
        self.push(rubbed - self.rubbed, bodies);
        self.rubbed = rubbed;
    }
}

/// Part what has just met.
pub(crate) fn part(w: &mut PhysicsWorld, meetings: Meetings) {
    let met = meetings.0.into_inner().expect("no panic while noting");
    let mut contacts = Vec::new();
    for pair in w.contact_pairs() {
        if !ours(&w.colliders, pair.collider1, pair.collider2) {
            continue;
        }
        let of = |h: ColliderHandle| &w.colliders[h];
        let (a, b) = (of(pair.collider1), of(pair.collider2));
        let bounce = bounciness(a, b);
        if bounce <= 0.0 {
            continue;
        }
        let body = |c: &Collider| {
            c.parent()
                .filter(|h| w.bodies.get(*h).is_some_and(|b| b.is_dynamic()))
        };
        for m in pair.solver_manifolds() {
            for s in &m.data.solver_contacts {
                let p = &m.points[(s.contact_id[0] & !NEW_CONTACT_BIT) as usize];
                let key = (pair.collider1, pair.collider2, p.fid1.0, p.fid2.0);
                let met = met.get(&key).copied().unwrap_or_default();
                if met.speed <= 0.0 || !(met.felt || p.data.impulse > 0.0) {
                    continue;
                }
                contacts.push(Contact {
                    sides: [(a, p.data.solver_dp1), (b, p.data.solver_dp2)]
                        .map(|(c, arm)| Side { body: body(c), arm }),
                    normal: m.data.normal,
                    friction: m.data.friction,
                    target: bounce * met.speed,
                    pushed: 0.0,
                    rubbed: Vector::ZERO,
                });
            }
        }
    }
    for _ in 0..ROUNDS {
        for c in &mut contacts {
            c.solve(&mut w.bodies);
        }
    }
}
