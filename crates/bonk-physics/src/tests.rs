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

mod scanned_objects {
    use super::*;
    use crate::objects::BONE_FLOATS;
    use bonk_scene::segment::SegmentParams;

    fn messy_room() -> (Scene, PhysicsScene, crate::objects::ObjectReport) {
        let f = fixture::desk(fixture::DeskOptions::cluttered());
        let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        s.segment_objects(&SegmentParams::default()).unwrap();
        bonk_material::estimate_all(&mut s);
        let (w, r) = PhysicsScene::from_scene(&s).unwrap();
        (s, w, r)
    }

    fn object_at(s: &Scene, p: [f32; 3]) -> u16 {
        s.objects
            .iter()
            .find(|o| o.bounds.contains(p))
            .unwrap_or_else(|| panic!("no object at {p:?}"))
            .id
    }

    fn bones_moved(w: &PhysicsScene, id: u16) -> f32 {
        let mut b = Vec::new();
        w.write_bones(&mut b);
        w.object_bones(id)
            .iter()
            .map(|&i| {
                let x = &b[i * BONE_FLOATS..(i + 1) * BONE_FLOATS];
                ((x[4] - x[0]).powi(2) + (x[5] - x[1]).powi(2) + (x[6] - x[2]).powi(2)).sqrt()
            })
            .fold(0.0, f32::max)
    }

    #[test]
    fn socks_become_cloth_and_the_rest_rigid() {
        let (s, w, r) = messy_room();
        assert_eq!(r.cloth.len(), 2, "cloth: {:?}", r.cloth);
        assert!(
            r.cloth.iter().all(|c| c.2 >= 8),
            "socks need a real particle sheet: {:?}",
            r.cloth
        );
        assert!(r.rigid.len() >= 6, "rigid: {:?}", r.rigid);
        // Every sock splat rides on a cloth particle; no sock splat is left on the floor.
        let sock = object_at(&s, [0.32, 0.015, 0.31]);
        let ids = s.object_ids.as_ref().unwrap();
        let sock_splats = (0..ids.len()).filter(|&i| ids[i] == sock).count();
        let skinned = (0..ids.len())
            .filter(|&i| ids[i] == sock && w.splat_bones()[i] > 0)
            .count();
        assert!(sock_splats > 500 && skinned == sock_splats);
    }

    #[test]
    fn untouched_objects_stay_put() {
        let (s, mut w, _) = messy_room();
        w.wake_objects();
        run(&mut w, 2.0);
        for o in &s.objects {
            let moved = bones_moved(&w, o.id);
            assert!(
                moved < 0.02,
                "{} (#{}) drifted {moved} m on its own",
                o.label,
                o.id
            );
        }
    }

    /// The messy room as a phone captures it: undersides and backs unseen.
    fn scanned_room() -> (Scene, PhysicsScene, crate::objects::ObjectReport) {
        let f = fixture::desk(fixture::DeskOptions::cluttered());
        let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        let cap = fixture::scan(&truth.splats, 48, 1.0);
        let mut map = bonk_scene::fuse::SurfelMap::new(Default::default());
        for fr in &cap.frames {
            map.integrate(fr).unwrap();
        }
        map.flush();
        let mut s = Scene::from_source(map.to_splats(), cap.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        s.segment_objects(&SegmentParams::default()).unwrap();
        bonk_material::estimate_all(&mut s);
        let (w, r) = PhysicsScene::from_scene(&s).unwrap();
        (s, w, r)
    }

    #[test]
    fn a_scanned_ball_is_loose() {
        // Little of a ball's footprint is near the floor, and it was taken
        // for a part of the room: it stood still when hit.
        let (s, mut w, r) = scanned_room();
        let ball = object_at(&s, [-0.2, 0.08, 0.78]);
        assert!(r.rigid.iter().any(|b| b.0 == ball), "{r:?}");
        let radius = w
            .bodies
            .iter()
            .filter_map(|b| match b.shape {
                Shape::Ball { radius } => Some(radius),
                _ => None,
            })
            .fold(0.0, f32::max);
        assert!((radius - 0.08).abs() < 0.008, "radius {radius}");
        // Nothing falls over on its own, the screen on its foot included.
        w.wake_objects();
        run(&mut w, 2.0);
        for o in &s.objects {
            let moved = bones_moved(&w, o.id);
            assert!(moved < 0.03, "{} (#{}) drifted {moved} m", o.label, o.id);
        }
        w.kick_object(ball, [0.0, 0.0, -0.5]);
        run(&mut w, 0.5);
        let moved = bones_moved(&w, ball);
        assert!(moved > 0.1, "moved {moved}");
    }

    #[test]
    fn things_lie_still_until_something_touches_them() {
        // Rapier woke all of them in the first step: a real room's 22 things
        // were worked out for the first half second of every trial.
        let (_, mut w, _) = scanned_room();
        let wood = SimMaterial::named("wood");
        let at = |y: f32| BodySpec::cuboid([0.0, y, 0.9], [0.05, 0.03, 0.05], wood);
        let (under, over) = (w.spawn(&at(0.05)), w.spawn(&at(0.111)));
        run(&mut w, 4.0);
        assert_eq!(w.awake_count(), 0, "has not settled");
        let rest = w.body_pose(over).0;

        let (_, mut w, _) = scanned_room();
        for y in [under, over].map(|b| 0.05 + 0.061 * (b - under) as f32) {
            let b = w.spawn(&at(y));
            w.world.bodies[w.bodies[b].handle].sleep();
        }
        w.play_no_tricks();
        w.start_at_rest();
        for _ in 0..10 {
            w.step();
            assert_eq!(w.awake_count(), 0);
        }
        // Knock the lower one away: the upper one comes down.
        let h = w.bodies[under].handle;
        w.world.bodies[h].set_linvel(Vector::new(-4.0, 0.0, 0.0), true);
        run(&mut w, 1.0);
        let fell = rest[1] - w.body_pose(over).0[1];
        assert!((0.05..0.07).contains(&fell), "fell {fell}");
    }

    #[test]
    fn a_mug_does_not_trip_on_a_flat_desk() {
        // Where two of the room's boxes meet in a flat top, there is no edge.
        // The mug hit one and jumped 6 to 12 cm.
        let (s, _, _) = scanned_room();
        let mug = object_at(&s, [0.4, 0.81, -0.35]);
        let plan = objects::ScenePlan::new(&s).unwrap();
        let mut tripped = Vec::new();
        for t in 0..40 {
            let mut surface = SimMaterial::named("wood");
            surface.friction = 0.2 + 0.01 * ((t * 7) % 40) as f32;
            let (mut w, _) = PhysicsScene::from_plan(&s, plan.clone(), surface).unwrap();
            w.set_step(1.0 / 480.0);
            w.play_no_tricks();
            w.start_at_rest();
            let h = w.bones[w.object_bones(mug)[0]].handle;
            let start = w.world.bodies[h].translation().y;
            w.kick_object(mug, [0.02 * (t - 20) as f32, 0.0, 3.0]);
            // Up to the front of the desk, whose edge is ragged in the scan:
            // that can catch it.
            let highest = (0..36).fold(start, |top, _| {
                w.step();
                top.max(w.world.bodies[h].translation().y)
            });
            if highest > start + 0.01 {
                tripped.push((t, highest - start));
            }
        }
        assert!(tripped.is_empty(), "{tripped:?}");
    }

    #[test]
    fn a_block_slides_over_a_scanned_floor() {
        // v² / 2 μ g = 0.23 m; on the steps between two voxel layers it went 2 cm.
        let (_, mut w, _) = scanned_room();
        let wood = SimMaterial {
            density: 650.0,
            friction: 0.5,
            restitution: 0.0,
        };
        let mut block = BodySpec::cuboid([0.0, 0.036, 0.9], [0.04, 0.015, 0.04], wood);
        block.linvel = [-1.5, 0.0, 0.0];
        let b = w.spawn(&block);
        run(&mut w, 1.5);
        let went = -w.body_pose(b).0[0];
        assert!((0.18..0.35).contains(&went), "went {went}");
    }

    #[test]
    fn a_piece_of_floor_taken_for_an_object_stays_floor() {
        // The real scans: floor slivers segmented as "objects" left a hole
        // the size of themselves in the floor and fell through it into the
        // void (39 of 233 objects within 10 s). Nothing holds such a piece
        // up, so it is not a loose thing: it stays part of the room.
        let (mut s, _, _) = messy_room();
        let grid = &s.voxels.as_ref().unwrap().grid;
        let (lo, hi) = ([-0.95, -0.2, -0.3], [-0.65, 0.025, 0.0]);
        let inside = |p: [f32; 3]| (0..3).all(|i| p[i] >= lo[i] && p[i] <= hi[i]);
        let voxels: Vec<[i32; 3]> = grid
            .occupied()
            .filter(|&k| inside(grid.center_of(k)))
            .collect();
        assert!(voxels.len() > 50, "floor patch voxels: {}", voxels.len());
        let id = s.objects.len() as u16 + 1;
        let ids = s.object_ids.as_mut().unwrap();
        for (i, p) in s.splats.positions.iter().enumerate() {
            if inside(*p) && ids[i] == 0 {
                ids[i] = id;
            }
        }
        s.objects.push(bonk_scene::object::SceneObject {
            id,
            label: "object".into(),
            bounds: bonk_scene::object::AabbDto { min: lo, max: hi },
            material: None,
            mass_kg: None,
            mass_override_kg: None,
            movable: true,
            label_source: Default::default(),
            voxels,
            joint: None,
        });
        let (mut w, r) = PhysicsScene::from_scene(&s).unwrap();
        assert!(r.held.contains(&id), "held: {:?}", r.held);
        w.wake_objects();
        run(&mut w, 3.0);
        let floor = w
            .surface_below([-0.8, 0.5, -0.15], 1.0)
            .expect("floor stays");
        assert!(floor.abs() < 0.03, "floor at {floor}");
        // The real loose things are still free.
        assert!(r.rigid.len() >= 6 && !r.cloth.is_empty(), "{r:?}");
    }

    #[test]
    fn an_object_lost_below_the_room_comes_back() {
        let (s, mut w, _) = messy_room();
        let ball = object_at(&s, [-0.2, 0.08, 0.78]);
        let bone = w.object_bones(ball)[0];
        let h = w.bones[bone].handle;
        w.world.bodies[h].set_translation(rapier3d::math::Vector::new(-0.2, -5.0, 0.78), true);
        run(&mut w, 0.1);
        assert!(
            bones_moved(&w, ball) < 0.05,
            "ball still lost: {}",
            bones_moved(&w, ball)
        );
    }

    #[test]
    fn a_new_look_does_not_change_the_physics() {
        // The same room with a different look (as a look trained on photos
        // is: other splats, a little off the scan's) must fall the same.
        let (s, _, r1) = messy_room();
        let mut look = s.splats.clone();
        for (i, p) in look.positions.iter_mut().enumerate() {
            p[1] += 0.004 * ((i % 5) as f32 - 2.0);
            p[0] += 0.003 * ((i % 3) as f32 - 1.0);
        }
        let mut s2 = s.clone();
        s2.replace_look(look, "jittered.ply", 0.0).unwrap();
        let (mut w2, r2) = PhysicsScene::from_scene(&s2).unwrap();
        assert_eq!(r1.held, r2.held);
        assert_eq!(r1.rigid.len(), r2.rigid.len());
        let sheets =
            |r: &crate::objects::ObjectReport| r.cloth.iter().map(|c| c.2).collect::<Vec<_>>();
        assert_eq!(sheets(&r1), sheets(&r2), "cloth particles");
        w2.wake_objects();
        run(&mut w2, 2.0);
        for o in &s2.objects {
            let moved = bones_moved(&w2, o.id);
            assert!(
                moved < 0.02,
                "{} (#{}) moved {moved} m with the new look",
                o.label,
                o.id
            );
        }
    }

    #[test]
    fn part_of_a_thing_left_in_the_room_does_not_push_it_away() {
        // A real scan's kitchen roll on its stand: segmentation left the
        // stand and part of the roll in the static room, inside the roll's
        // convex hull, and the overlap pushed the roll down through the
        // table. Here half the middle layer of a stack of books on the desk, and
        // then a column through it, stay in the room: the books must stay
        // put, take those voxels with them, and still be knocked away.
        for inner_column in [false, true] {
            let (mut s, _, _) = messy_room();
            // The books on the desk: a thin desk top under them, as under the roll.
            let id = object_at(&s, [-0.45, 0.78, -0.52]);
            let o = s.objects.iter_mut().find(|o| o.id == id).unwrap();
            let lo = o
                .voxels
                .iter()
                .fold([i32::MAX; 3], |a, k| [0, 1, 2].map(|j| a[j].min(k[j])));
            let hi = o
                .voxels
                .iter()
                .fold([i32::MIN; 3], |a, k| [0, 1, 2].map(|j| a[j].max(k[j])));
            assert!(
                hi[1] - lo[1] >= 2 && hi[0] - lo[0] >= 4,
                "box {lo:?}..{hi:?}"
            );
            let mid = [0, 1, 2].map(|j| (lo[j] + hi[j]) / 2);
            let left_in_room = |k: &[i32; 3]| {
                if inner_column {
                    (k[0] - mid[0]).abs() <= 1 && (k[2] - mid[2]).abs() <= 1
                } else {
                    k[1] == mid[1] && k[0] < mid[0]
                }
            };
            let left: Vec<[i32; 3]> = o
                .voxels
                .iter()
                .copied()
                .filter(|k| left_in_room(k))
                .collect();
            o.voxels.retain(|k| !left_in_room(k));
            assert!(!left.is_empty());
            let (mut w, r) = PhysicsScene::from_scene(&s).unwrap();
            assert!(!r.held.contains(&id));
            w.wake_objects();
            run(&mut w, 2.0);
            let moved = bones_moved(&w, id);
            assert!(
                moved < 0.02,
                "inner column {inner_column}: the books moved {moved} m on their own"
            );
            // What was left behind goes with them (on the real scan a thrown
            // ball hit the roll's static stand and the roll would not move).
            for k in &left {
                assert!(
                    !w.grid().get(*k),
                    "inner column {inner_column}: {k:?} stayed in the room"
                );
            }
            w.kick_object(id, [1.0, 0.0, 0.0]);
            run(&mut w, 1.0);
            let moved = bones_moved(&w, id);
            assert!(
                moved > 0.1,
                "inner column {inner_column}: knocked, the books moved only {moved} m"
            );
        }
    }

    #[test]
    fn kicked_ball_rolls_away_and_floor_remains() {
        let (s, mut w, _) = messy_room();
        let ball = object_at(&s, [-0.2, 0.08, 0.78]);
        w.kick_object(ball, [1.2, 0.0, -0.4]);
        run(&mut w, 1.5);
        assert!(bones_moved(&w, ball) > 0.3, "ball barely moved");
        let floor = w
            .surface_below([-0.2, 0.5, 0.78], 1.0)
            .expect("floor where the ball was");
        assert!(floor.abs() < 0.02, "floor under the ball at {floor}");
    }

    #[test]
    fn a_steel_ball_lands_on_a_sock() {
        let (s, mut w, _) = messy_room();
        let sock = object_at(&s, [0.32, 0.015, 0.31]);
        w.wake_objects();
        let mut spec = BodySpec::ball([0.33, 0.5, 0.31], 0.03, SimMaterial::named("steel"));
        spec.linvel = [0.0, -2.0, 0.0];
        let ball = w.spawn(&spec);
        run(&mut w, 3.0);
        let bones = w.object_bones(sock);
        let pos: Vec<_> = bones.iter().map(|&b| w.bone_position(b)).collect();
        assert!(
            pos.iter().all(|p| p[1] > -0.01),
            "a sock particle fell through the floor"
        );
        // Neighbouring particles stay neighbours (no tearing, no explosion).
        let mut b = Vec::new();
        w.write_bones(&mut b);
        for (i, &bi) in bones.iter().enumerate() {
            for &bj in &bones[i + 1..] {
                let rest = ((b[bi * BONE_FLOATS] - b[bj * BONE_FLOATS]).powi(2)
                    + (b[bi * BONE_FLOATS + 1] - b[bj * BONE_FLOATS + 1]).powi(2)
                    + (b[bi * BONE_FLOATS + 2] - b[bj * BONE_FLOATS + 2]).powi(2))
                .sqrt();
                if rest < 1.5 * crate::objects::CLOTH_SPACING {
                    let now = bonk_scene::math::length(bonk_scene::math::sub(
                        pos[i],
                        w.bone_position(bj),
                    ));
                    assert!(now < 2.0 * rest + 0.01, "sock tore: {rest} → {now}");
                }
            }
        }
        // The ball ends up resting on the sock or the floor, not inside the floor.
        assert!(w.body_pose(ball).0[1] > 0.02);
    }
}

mod fronts {
    use super::*;
    use crate::fronts::FrontPart;
    use bonk_scene::JointKind;

    fn kitchen() -> (Scene, PhysicsScene) {
        let f = fixture::kitchen();
        let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        let cap = fixture::scan(&truth.splats, 48, 1.0);
        let mut map = bonk_scene::fuse::SurfelMap::new(Default::default());
        for fr in &cap.frames {
            map.integrate(fr).unwrap();
        }
        map.flush();
        let mut s = Scene::from_source(map.to_splats(), cap.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        s.segment_objects(&Default::default()).unwrap();
        s.find_joints().unwrap();
        bonk_material::estimate_all(&mut s);
        let (w, r) = PhysicsScene::from_scene(&s).unwrap();
        assert_eq!(r.fronts.len(), 5);
        (s, w)
    }

    #[test]
    fn doors_swing_drawers_slide_and_stay() {
        let (s, mut w) = kitchen();
        let fronts: Vec<_> = s
            .objects
            .iter()
            .filter_map(|o| o.joint.map(|j| (o.id, j)))
            .collect();
        w.wake_objects();
        run(&mut w, 2.0);
        for (id, _) in &fronts {
            let open = w.openness(*id).unwrap();
            assert!(open.abs() < 0.02, "#{id} opened by itself: {open}");
        }
        for (id, _) in &fronts {
            w.set_open(*id, 1.0).unwrap();
        }
        run(&mut w, 3.0);
        for (id, j) in &fronts {
            let open = w.openness(*id).unwrap();
            assert!((open - 1.0).abs() < 0.05, "#{id} {:?}: {open}", j.kind);
            let bone = w.object_bones(*id)[0];
            let moved = bonk_scene::math::sub(w.bone_position(bone), j.origin());
            let out = bonk_scene::math::dot(moved, j.out);
            if j.kind == JointKind::Slide {
                assert!((out - j.limit).abs() < 0.03, "#{id} is {out} out");
            } else {
                assert!(out.abs() < 0.01, "#{id}'s hinge moved {out}");
            }
        }
        // Open, a ray at a drawer's face meets it further out than closed.
        let (id, j) = fronts
            .iter()
            .find(|(_, j)| j.kind == JointKind::Slide)
            .unwrap();
        let eye = bonk_scene::math::add(j.center, [0.0, 0.0, 1.5]);
        let hit = w.pick_front(eye, [0.0, 0.0, -1.0]).unwrap();
        assert_eq!((hit.id, hit.part), (*id, FrontPart::Face));
        let at = hit.distance;
        assert!((1.5 - at - j.limit).abs() < 0.05, "hit at {at}");
        // From above, behind the face, it meets the inside.
        let above = bonk_scene::math::add(j.center, [0.0, 0.5, j.limit - 0.15]);
        let hit = w.pick_front(above, [0.0, -1.0, 0.0]).unwrap();
        assert_eq!((hit.id, hit.part), (*id, FrontPart::DrawerBox));
        // Every open drawer shows its four boards.
        let mut drawn = Vec::new();
        w.write_instances(&mut drawn);
        let slides = fronts.iter().filter(|(_, j)| j.kind == JointKind::Slide);
        assert_eq!(drawn.len(), slides.count() * 4 * crate::INSTANCE_FLOATS);
        for (id, _) in &fronts {
            w.set_open(*id, 0.0).unwrap();
        }
        run(&mut w, 3.0);
        for (id, _) in &fronts {
            assert!(w.openness(*id).unwrap().abs() < 0.05, "#{id} did not close");
        }
        assert!(w.set_open(9999, 1.0).is_err());
    }

    #[test]
    fn an_open_drawer_catches_a_ball() {
        let (s, mut w) = kitchen();
        let (id, j) = s
            .objects
            .iter()
            .filter_map(|o| Some((o.id, o.joint?)))
            .filter(|(_, j)| j.kind == JointKind::Slide)
            .max_by(|a, b| a.1.center[1].total_cmp(&b.1.center[1]))
            .unwrap();
        w.set_open(id, 1.0).unwrap();
        run(&mut w, 3.0);
        let over = crate::fronts::world_point(&j, [0.0, 0.5, j.limit - 0.15]);
        let ball = w.spawn(&BodySpec::ball(over, 0.03, SimMaterial::named("rubber")));
        run(&mut w, 3.0);
        let p = w.body_pose(ball).0;
        let bottom = j.center[1] - 0.5 * j.height;
        assert!(
            p[1] > bottom && p[1] < j.center[1] + 0.5 * j.height,
            "ball at {p:?}, drawer from {bottom}"
        );
    }
}

mod robots {
    use super::*;
    use crate::controllers::{DroneHover, arm_routine, rover_wander};
    use crate::robot::{self, JointCommand, RobotAction};
    use bonk_scene::segment::SegmentParams;

    fn messy_world() -> PhysicsScene {
        let f = fixture::desk(fixture::DeskOptions::cluttered());
        let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        s.segment_objects(&SegmentParams::default()).unwrap();
        bonk_material::estimate_all(&mut s);
        PhysicsScene::from_scene(&s).unwrap().0
    }

    fn upright(w: &PhysicsScene, id: usize) -> f32 {
        let o = w.robot_obs(id).unwrap();
        let up = bonk_scene::math::quat_rotate(o.base.orientation, [0.0, 0.0, 1.0]);
        up[1]
    }

    #[test]
    fn builtin_urdfs_parse() {
        for name in ["rover", "arm", "drone"] {
            let spec = robot::parse_urdf(robot::builtin(name).unwrap()).unwrap();
            assert!(!spec.links.is_empty(), "{name}");
        }
        let drone = robot::parse_urdf(robot::DRONE_URDF).unwrap();
        assert_eq!(drone.rotors.len(), 4);
        assert!(robot::parse_urdf("<robot name='x'><link name='a'><collision><geometry><mesh filename='a.stl'/></geometry></collision></link></robot>").is_err());
    }

    #[test]
    fn rover_lidar_sees_the_wall() {
        let mut w = desk_world();
        // Facing the back wall (world −z) from the open floor right of the desk.
        let id = w
            .add_robot(
                robot::ROVER_URDF,
                "rover",
                [1.0, 0.0, 0.3],
                std::f32::consts::FRAC_PI_2,
            )
            .unwrap();
        run(&mut w, 0.5);
        let o = w.robot_obs(id).unwrap();
        let scan = &o.lidar["lidar"];
        let ahead = scan[scan.len() / 2]; // ray 0 is −π, the middle ray is straight ahead
        let lidar_z = o.base.position[2] - 0.03; // lidar sits 3 cm forward of the base
        let expected = lidar_z - layout::WALL_Z;
        assert!(
            (ahead - expected).abs() < 0.04,
            "lidar {ahead} vs wall at {expected}"
        );
        assert!(upright(&w, id) > 0.99);
    }

    #[test]
    fn rover_drives_and_wanders_the_messy_room() {
        let mut w = messy_world();
        let id = w
            .add_robot(robot::ROVER_URDF, "rover", [0.2, 0.0, 0.75], 0.3)
            .unwrap();
        run(&mut w, 0.3);
        let start = w.robot_obs(id).unwrap().base.position;
        let mut path = 0.0;
        let mut last = start;
        for step in 0..(15.0 / STEP_DT) as usize {
            if step % 6 == 0 {
                let a = rover_wander(&w.robot_obs(id).unwrap(), 0.3);
                w.robot_act(id, &a).unwrap();
            }
            w.step();
            if step % 60 == 0 {
                let p = w.robot_obs(id).unwrap().base.position;
                path += bonk_scene::math::length(bonk_scene::math::sub(p, last));
                last = p;
                assert!(
                    upright(&w, id) > 0.8,
                    "rover tipped over at step {step} at {p:?}"
                );
                assert!(p[1] < 0.2 && p[1] > -0.02, "rover left the floor: {p:?}");
            }
        }
        // It spends much of the time negotiating clutter; what matters is that it
        // keeps moving, never tips and never drives off the edge of the scan.
        assert!(path > 1.0, "rover only drove {path} m in 15 s");
    }

    #[test]
    fn arm_reaches_commanded_poses() {
        let mut w = desk_world();
        let id = w
            .add_robot(robot::ARM_URDF, "arm", [0.45, 0.75, -0.2], 0.0)
            .unwrap();
        let target = [
            ("base_yaw", 0.8f32),
            ("shoulder", 0.6),
            ("elbow", 1.0),
            ("wrist_pitch", -0.5),
        ];
        let a = RobotAction {
            joints: target
                .iter()
                .map(|(n, v)| (n.to_string(), JointCommand::Position(*v)))
                .collect(),
            rotors: vec![],
            setpoint: None,
        };
        w.robot_act(id, &a).unwrap();
        run(&mut w, 2.5);
        let o = w.robot_obs(id).unwrap();
        for (n, v) in target {
            let got = o.joints[n].position;
            assert!((got - v).abs() < 0.05, "{n}: {got} vs {v}");
        }
        // Base is bolted to the desk top.
        assert!(
            (o.base.position[1] - layout::DESK_TOP_Y).abs() < 0.03,
            "arm base at {:?}",
            o.base.position
        );
        // The routine runs without errors for a while.
        for i in 0..240 {
            w.robot_act(id, &arm_routine(i as f32 * STEP_DT * 10.0))
                .unwrap();
            w.step();
        }
    }

    #[test]
    fn drone_holds_a_hover() {
        let mut w = desk_world();
        let id = w
            .add_robot(robot::DRONE_URDF, "drone", [1.0, 0.0, 0.5], 0.0)
            .unwrap();
        let mass = w.robot_total_mass(id);
        let mut ctl = DroneHover::new([1.0, 0.6, 0.5]);
        let mut worst = 0.0f32;
        for step in 0..(8.0 / STEP_DT) as usize {
            let a = ctl.step(&w.robot_obs(id).unwrap(), mass, STEP_DT);
            w.robot_act(id, &a).unwrap();
            w.step();
            if step as f32 * STEP_DT > 4.0 {
                let p = w.robot_obs(id).unwrap().base.position;
                worst = worst
                    .max((p[1] - 0.6).abs())
                    .max(((p[0] - 1.0).powi(2) + (p[2] - 0.5).powi(2)).sqrt());
            }
        }
        assert!(worst < 0.08, "hover error {worst} m");
        let alt = w.robot_obs(id).unwrap().lidar["altimeter"][0];
        assert!((alt - 0.6).abs() < 0.08, "altimeter reads {alt}");
    }

    #[test]
    fn raw_thrust_control_tolerates_browser_latency() {
        // Regression guard: Rapier keeps torques until `reset_torques`; when
        // only forces were reset, rotor torques accumulated and every
        // attitude loop diverged. Raw thrusts from a 60 Hz controller with one
        // frame of latency must still fly a square.
        let mut w = desk_world();
        let id = w
            .add_robot(robot::DRONE_URDF, "drone", [1.0, 0.0, 0.5], 0.0)
            .unwrap();
        let mass = w.robot_total_mass(id);
        let mut c = DroneHover::new([1.0, 0.6, 0.5]);
        c.inertia = w.robot_base_inertia(id);
        let mut pending = None;
        let mut worst = 0.0f32;
        for f in 0..(12 * 60) {
            let t = f as f32 / 60.0;
            let corner = [[1.0, 0.5], [1.3, 0.5], [1.3, 0.2], [1.0, 0.2]][((t / 3.0) as usize) % 4];
            c.target = [corner[0], 0.6, corner[1]];
            let o = w.robot_obs(id).unwrap();
            let a = c.step(&o, mass, 1.0 / 60.0);
            if let Some(p) = pending.replace(a) {
                w.robot_act(id, &p).unwrap();
            }
            w.step();
            w.step();
            if t > 3.0 && (t % 3.0) > 2.5 {
                worst = worst.max(bonk_scene::math::length(bonk_scene::math::sub(
                    o.base.position,
                    c.target,
                )));
            }
        }
        assert!(worst < 0.05, "raw-thrust tracking error {worst} m");
    }

    #[test]
    fn drone_setpoints_work_at_browser_rates_with_latency() {
        // User code at 60 Hz with a frame of latency drives the onboard flight
        // controller with position setpoints.
        let mut w = desk_world();
        let id = w
            .add_robot(robot::DRONE_URDF, "drone", [1.0, 0.0, 0.5], 0.0)
            .unwrap();
        let mut pending: Option<RobotAction> = None;
        let mut worst = 0.0f32;
        for f in 0..(12 * 60) {
            let t = f as f32 / 60.0;
            let o = w.robot_obs(id).unwrap();
            // Fly a 0.3 m square at 0.6 m altitude, 3 s per corner.
            let corner = [[1.0, 0.5], [1.3, 0.5], [1.3, 0.2], [1.0, 0.2]][((t / 3.0) as usize) % 4];
            let goal = [corner[0], 0.6, corner[1]];
            let a = RobotAction {
                setpoint: Some(robot::Setpoint {
                    position: Some(goal),
                    velocity: None,
                }),
                ..Default::default()
            };
            if let Some(p) = pending.replace(a) {
                w.robot_act(id, &p).unwrap();
            }
            w.step();
            w.step();
            if t > 3.0 && (t % 3.0) > 2.5 {
                worst = worst.max(bonk_scene::math::length(bonk_scene::math::sub(
                    o.base.position,
                    goal,
                )));
            }
        }
        assert!(worst < 0.05, "setpoint tracking error {worst} m");
    }
}
