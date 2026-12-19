use super::*;
use bonk_scene::fixture::{self, layout};
use bonk_scene::{Scene, VoxelizeParams};

fn desk_world() -> PhysicsScene {
    let f = fixture::desk(fixture::DeskOptions::full());
    let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
    s.bake_voxels(VoxelizeParams::default()).unwrap();
    PhysicsScene::new(
        &s.voxels.unwrap().grid,
        s.gravity.magnitude,
        SimMaterial::named("wood"),
    )
}

fn run(w: &mut PhysicsScene, seconds: f32) {
    for _ in 0..(seconds / STEP_DT) as usize {
        w.step();
    }
}

#[test]
fn ball_lands_on_desk() {
    let mut w = desk_world();
    let r = 0.03;
    let id = w.spawn(&BodySpec::ball(
        [0.0, 1.2, -0.2],
        r,
        SimMaterial::named("rubber"),
    ));
    run(&mut w, 3.0);
    let (p, _) = w.body_pose(id);
    let top = w.surface_below([0.0, 1.5, -0.2], 2.0).unwrap();
    assert!(
        (top - layout::DESK_TOP_Y).abs() < 0.03,
        "desk surface at {top}"
    );
    assert!(
        p[1] > top && p[1] < top + r + 0.01,
        "ball at {p:?}, desk top {top}"
    );
}

#[test]
fn ball_rolls_off_desk_onto_floor() {
    let mut w = desk_world();
    let r = 0.03;
    let mut spec = BodySpec::ball([0.5, 0.80, -0.15], r, SimMaterial::named("steel"));
    spec.linvel = [0.0, 0.0, 1.0]; // towards the front edge (z = -0.10)
    let id = w.spawn(&spec);
    run(&mut w, 4.0);
    let (p, _) = w.body_pose(id);
    assert!(p[1] < r + 0.03, "ball should be on the floor, at {p:?}");
    assert!(
        p[2] > -0.1,
        "ball should have left the desk towards the front, at {p:?}"
    );
}

#[test]
fn no_tunnelling_through_desk_at_30_mps() {
    // Isolated throws (bodies 8 cm apart so they cannot pile onto each other):
    // every ball and every domino-sized box must stop on the desk.
    let mut w = desk_world();
    let mut seed = 99u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut ids = Vec::new();
    for ix in 0..15 {
        for iz in 0..2 {
            let x = -0.60 + 0.08 * ix as f32;
            let z = -0.22 + 0.08 * iz as f32;
            let mut spec = if (ix + iz) % 2 == 0 {
                BodySpec::ball(
                    [x, 1.0 + 0.3 * rnd(), z],
                    0.008 + 0.02 * rnd(),
                    SimMaterial::named("steel"),
                )
            } else {
                BodySpec::cuboid(
                    [x, 1.0 + 0.3 * rnd(), z],
                    [0.006, 0.012, 0.002],
                    SimMaterial::named("wood"),
                )
            };
            spec.linvel = [3.0 * (rnd() - 0.5), -30.0, 3.0 * (rnd() - 0.5)];
            ids.push(w.spawn(&spec));
        }
    }
    run(&mut w, 0.5);
    let below: Vec<_> = ids
        .iter()
        .map(|&i| w.body_pose(i).0)
        .filter(|p| p[1] < layout::DESK_MIN[1] - 0.005)
        .collect();
    assert!(
        below.is_empty(),
        "{} of {} bodies passed through the desk: {below:?}",
        below.len(),
        ids.len()
    );
}

#[test]
fn fifty_dominoes_fall_across_the_keyboard() {
    let mut w = desk_world();
    let y = layout::KEYBOARD_MAX[1];
    let z = 0.5 * (layout::KEYBOARD_MIN[2] + layout::KEYBOARD_MAX[2]);
    let ids = w
        .spawn_domino_line(
            [layout::KEYBOARD_MIN[0] + 0.02, y, z],
            [layout::KEYBOARD_MAX[0] - 0.02, y, z],
            50,
            SimMaterial::named("wood"),
        )
        .unwrap();
    // The far half must stand still while the chain is still near the start.
    run(&mut w, 0.1);
    let standing = ids[25..].iter().filter(|&&i| w.tilt(i) < 0.05).count();
    assert_eq!(
        standing, 25,
        "dominoes must stand before the chain reaches them"
    );
    let base = w.body_pose(ids[30]).0[1] - w.body_shape_half_height(ids[30]);
    assert!(
        (base - layout::KEYBOARD_MAX[1]).abs() < 0.012,
        "dominoes stand at {base:.3}, keyboard top is {}",
        layout::KEYBOARD_MAX[1]
    );
    run(&mut w, 6.0);
    let fallen = ids
        .iter()
        .filter(|&&i| w.tilt(i) > 45f32.to_radians())
        .count();
    assert_eq!(fallen, 50, "only {fallen}/50 dominoes fell");
}
