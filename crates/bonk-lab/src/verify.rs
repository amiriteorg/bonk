//! The physics against answers that can be worked out by hand.
//!
//! Each check sets up something a textbook solves and compares. The limits
//! are what the engine does today, rounded up: a change that makes it worse
//! fails the test. They are part of the answer to "can I trust this?".

use bonk_physics::{BodySpec, PhysicsScene, STEP_DT, SimMaterial};
use bonk_scene::VoxelGrid;
use bonk_scene::math::{Vec3, add, length, scale, sub};
use serde::Serialize;

const G: f32 = 9.80665;

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub steps_per_second: u32,
    pub name: &'static str,
    /// The law it is held against.
    pub law: &'static str,
    pub unit: &'static str,
    pub expected: f64,
    pub got: f64,
    /// Largest difference that passes, same unit.
    pub limit: f64,
}

impl Check {
    pub fn error(&self) -> f64 {
        self.got - self.expected
    }

    pub fn passed(&self) -> bool {
        self.error().abs() <= self.limit
    }
}

/// A level floor of 2 cm voxels, top at y = 0.
fn floor(m: SimMaterial, dt: f32) -> PhysicsScene {
    let mut g = VoxelGrid::new([-4.0, -0.04, -4.0], 0.02, [400, 2, 400]);
    for x in 0..400 {
        for z in 0..400 {
            g.set([x, 0, z], true);
            g.set([x, 1, z], true);
        }
    }
    let mut w = PhysicsScene::new(&g, G, m);
    w.set_step(dt);
    w.play_no_tricks();
    w
}

fn stuff(friction: f32, restitution: f32) -> SimMaterial {
    SimMaterial {
        density: 1000.0,
        friction,
        restitution,
    }
}

fn run(w: &mut PhysicsScene, dt: f32, seconds: f32) {
    for _ in 0..(seconds / dt).round() as usize {
        w.step();
    }
}

/// All checks at the game's time step, then at the Lab's own.
pub fn all() -> Vec<Check> {
    let mut all = all_at(STEP_DT);
    all.extend(all_at(1.0 / crate::spec::steps() as f32));
    all
}

pub fn all_at(dt: f32) -> Vec<Check> {
    let mut out = Vec::new();
    let mut check = |name, law, unit, expected: f32, got: f32, limit: f64| {
        out.push(Check {
            steps_per_second: (1.0 / dt).round() as u32,
            name,
            law,
            unit,
            expected: f64::from(expected),
            got: f64::from(got),
            limit,
        });
    };

    let mut w = floor(stuff(0.5, 0.0), dt);
    let b = w.spawn(&BodySpec::ball([0.0, 5.0, 0.0], 0.02, stuff(0.5, 0.0)));
    run(&mut w, dt, 0.9);
    let fell = 5.0 - w.body_pose(b).0[1];
    check(
        "Falling for 0.9 s",
        "½ g t²",
        "m",
        0.5 * G * 0.81,
        fell,
        0.02,
    );

    let mut w = floor(stuff(0.5, 0.0), dt);
    let mut ball = BodySpec::ball([-3.0, 0.5, 0.0], 0.02, stuff(0.5, 0.0));
    ball.linvel = [4.0, 3.0, 0.0];
    let b = w.spawn(&ball);
    // Back at the height it was thrown from.
    let t = 2.0 * 3.0 / G;
    run(&mut w, dt, t);
    let went = w.body_pose(b).0[0] + 3.0;
    let flown = (t / dt).round() * dt;
    check(
        "Range of a throw",
        "2 vₓ v_y / g",
        "m",
        4.0 * flown,
        went,
        0.02,
    );

    // Landing at 4.4 m/s it sinks a few millimetres before it turns, so the
    // rise counts from where it turned, and the sinking is a check of its own.
    let mut sunk = 0.0f32;
    for (e, limit) in [(0.3, 0.003), (0.6, 0.003), (0.9, 0.006)] {
        let mut w = floor(stuff(0.0, e), dt);
        let b = w.spawn(&BodySpec::ball([0.003, 1.02, 0.004], 0.02, stuff(0.0, e)));
        let (mut top, mut low, mut hit) = (0.0f32, 0.0f32, false);
        for _ in 0..(1.4 / dt) as usize {
            w.step();
            let v = w.body_linvel(b)[1];
            let above = w.body_pose(b).0[1] - 0.02;
            low = low.min(above);
            hit |= v > 0.0;
            if hit {
                top = top.max(above);
            }
            if hit && v < -0.1 {
                break;
            }
        }
        let name = match (e * 10.0) as i32 {
            3 => "Bounce, restitution 0.3",
            6 => "Bounce, restitution 0.6",
            _ => "Bounce, restitution 0.9",
        };
        check(name, "e² h", "m", e * e, top - low, limit);
        sunk = sunk.max(-low);
    }
    check(
        "Sinks in, landing at 4.4 m/s",
        "solid is solid",
        "m",
        0.0,
        sunk,
        0.005,
    );

    // Too fast to stop skidding: the floor pushes it up by (1 + e) v, and
    // takes μ times that off its way.
    let (mu, e) = (0.2, 0.5);
    let mut w = floor(stuff(mu, e), dt);
    let mut ball = BodySpec::ball([-3.0, 0.3, 0.0], 0.05, stuff(mu, e));
    ball.linvel = [5.0, -1.0, 0.0];
    let b = w.spawn(&ball);
    let mut down = 0.0f32;
    while w.body_linvel(b)[1] < 0.0 {
        down = w.body_linvel(b)[1];
        w.step();
    }
    let v = w.body_linvel(b);
    check(
        "Lost to a skid while bouncing",
        "μ (1 + e) v",
        "m/s",
        mu * (v[1] - down),
        5.0 - v[0],
        0.02,
    );

    for (mu, name) in [
        (0.2, "Sliding to a stop, friction 0.2"),
        (0.5, "Sliding to a stop, friction 0.5"),
    ] {
        let mut w = floor(stuff(mu, 0.0), dt);
        // Flat and wide, so it does not tip.
        let mut bx = BodySpec::cuboid([-2.0, 0.02, 0.0], [0.1, 0.02, 0.1], stuff(mu, 0.0));
        let b = w.spawn(&bx);
        run(&mut w, dt, 0.5);
        let from = w.body_pose(b).0;
        w.clear();
        bx.position = from;
        bx.linvel = [2.0, 0.0, 0.0];
        let b = w.spawn(&bx);
        run(&mut w, dt, 2.0);
        let went = length(sub(w.body_pose(b).0, from));
        check(name, "v² / 2 μ g", "m", 4.0 / (2.0 * mu * G), went, 0.01);
    }

    // A ball set sliding starts to roll at 5/7 of its speed, whatever the
    // friction.
    let mut w = floor(stuff(0.4, 0.0), dt);
    let mut ball = BodySpec::ball([-3.0, 0.05, 0.0], 0.05, stuff(0.4, 0.0));
    ball.linvel = [2.0, 0.0, 0.0];
    let b = w.spawn(&ball);
    run(&mut w, dt, 0.6);
    let v = w.body_linvel(b)[0];
    check(
        "Sliding turns into rolling",
        "5/7 v",
        "m/s",
        2.0 * 5.0 / 7.0,
        v,
        0.02,
    );
    let spin = -w.body_angvel(b)[2] * 0.05;
    check("Rolling without slipping", "ω r = v", "m/s", v, spin, 0.01);

    // Two balls head on, in the air: momentum and bounce of unequal masses.
    let mut w = floor(stuff(0.0, 1.0), dt);
    let mut a = BodySpec::ball([-0.3, 2.0, 0.0], 0.05, stuff(0.0, 1.0));
    a.linvel = [3.0, 0.0, 0.0];
    a.mass_kg = Some(0.2);
    let mut c = BodySpec::ball([0.0, 2.0, 0.0], 0.05, stuff(0.0, 1.0));
    c.mass_kg = Some(0.1);
    let (a, c) = (w.spawn(&a), w.spawn(&c));
    run(&mut w, dt, 0.2);
    let (va, vc) = (w.body_linvel(a)[0], w.body_linvel(c)[0]);
    check(
        "Momentum in a collision",
        "Σ m v stays",
        "kg m/s",
        0.6,
        0.2 * va + 0.1 * vc,
        0.001,
    );
    check(
        "The struck ball's speed",
        "2 m₁ v / (m₁ + m₂)",
        "m/s",
        4.0,
        vc,
        0.01,
    );

    // A block pulled sideways with less than μ m g stays; with more, it
    // speeds up by the rest.
    for (part, name, want) in [
        (0.9, "Pushed with 0.9 of its grip", 0.0),
        (1.5, "Pushed with 1.5 of its grip", 0.25 * G),
    ] {
        let mut w = floor(stuff(0.5, 0.0), dt);
        let b = w.spawn(&BodySpec::cuboid(
            [-2.0, 0.02, 0.0],
            [0.1, 0.02, 0.1],
            stuff(0.5, 0.0),
        ));
        run(&mut w, dt, 0.3);
        let before = w.body_linvel(b)[0];
        for _ in 0..(0.5 / dt).round() as usize {
            w.push_body(b, [part * 0.5 * G * dt, 0.0, 0.0]);
            w.step();
        }
        let a = (w.body_linvel(b)[0] - before) / 0.5;
        check(name, "(F − μ m g) / m, or none", "m/s²", want, a, 0.01);
    }

    // Ten blocks stacked stay stacked.
    let mut w = floor(stuff(0.5, 0.0), dt);
    let ids: Vec<usize> = (0..10)
        .map(|i| {
            let at = [0.0, 0.02 + 0.04 * i as f32, 0.0];
            w.spawn(&BodySpec::cuboid(at, [0.05, 0.02, 0.05], stuff(0.5, 0.0)))
        })
        .collect();
    let at = |w: &PhysicsScene| -> Vec<Vec3> { ids.iter().map(|&i| w.body_pose(i).0).collect() };
    let before = at(&w);
    run(&mut w, dt, 5.0);
    let slip = at(&w)
        .iter()
        .zip(&before)
        .map(|(a, b)| length(sub(*a, *b)))
        .fold(0.0, f32::max);
    check(
        "Ten stacked blocks after 5 s",
        "at rest stays at rest",
        "m",
        0.0,
        slip,
        0.004,
    );

    // The same again, bit for bit.
    let twice: Vec<Vec3> = (0..2)
        .map(|_| {
            let mut w = floor(stuff(0.5, 0.4), dt);
            for i in 0..40 {
                let p = [
                    0.03 * (i % 5) as f32,
                    0.2 + 0.05 * i as f32,
                    0.02 * (i % 3) as f32,
                ];
                w.spawn(&BodySpec::ball(p, 0.03, stuff(0.5, 0.4)));
            }
            run(&mut w, dt, 3.0);
            (0..40).fold([0.0; 3], |a, i| {
                add(a, scale(w.body_pose(i).0, 1.0 + i as f32))
            })
        })
        .collect();
    let off = length(sub(twice[0], twice[1]));
    check(
        "A pile-up of 40 balls, run twice",
        "the same bits",
        "m",
        0.0,
        off,
        0.0,
    );
    out
}
