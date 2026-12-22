use super::*;
use crate::{VoxelizeParams, bundle, fixture, registration};

fn lounge() -> (Scene, Layout) {
    let f = fixture::lounge();
    let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
    let cap = fixture::scan_lounge(&truth.splats, 40, 1.0);
    let mut map = crate::fuse::SurfelMap::new(Default::default());
    for fr in &cap.frames {
        map.integrate(fr).unwrap();
    }
    map.flush();
    let mut s = Scene::from_source(map.to_splats(), cap.gravity).unwrap();
    s.bake_voxels(VoxelizeParams::default()).unwrap();
    s.segment_objects(&Default::default()).unwrap();
    let l = Layout::new(&s).unwrap();
    (s, l)
}

/// Tap on `at` from the middle of the room.
fn tap(s: &Scene, l: &Layout, at: Vec3) -> Option<Selection> {
    tap_from(s, l, [0.6, 1.6, 1.0], at)
}

fn tap_from(s: &Scene, l: &Layout, eye: Vec3, at: Vec3) -> Option<Selection> {
    s.pick_piece(l, eye, sub(at, eye))
}

#[test]
fn from_outside_you_look_and_tap_through_the_wall() {
    let (s, l) = lounge();
    let at = [0.0, 0.42, -1.0];
    let behind = [0.0, 2.2, -3.5];
    let sofa = tap(&s, &l, at).expect("the sofa");
    assert_eq!(tap_from(&s, &l, behind, at), None, "the wall");
    let facing = crate::facing::Facing::new(&s.splats).unwrap();
    let grid = &s.voxels.as_ref().unwrap().grid;
    let past = facing.look_past(grid, behind, sub(at, behind));
    assert_eq!(tap_from(&s, &l, past, at), Some(sofa));
    // From inside, that wall is there.
    let inside = [0.0, 1.0, 0.0];
    assert_eq!(facing.look_past(grid, inside, [0.0, 0.3, -1.0]), inside);
}

/// The parts whose middle lies in `[min, max]` on the floor plan.
fn parts_in(l: &Layout, [min, max]: [Vec3; 2]) -> Selection {
    let mid = |p: &Part, a: usize| 0.5 * (p.min[a] + p.max[a]);
    Selection {
        parts: l
            .parts
            .iter()
            .filter(|p| {
                [0, 2]
                    .iter()
                    .all(|&a| mid(p, a) > min[a] - 0.05 && mid(p, a) < max[a] + 0.05)
            })
            .map(|p| p.id)
            .collect(),
        objects: vec![],
    }
}

fn inside(p: Vec3, [min, max]: [Vec3; 2], slack: f32) -> bool {
    (0..3).all(|a| p[a] > min[a] - slack && p[a] < max[a] + slack)
}

#[test]
fn taps_find_furniture_but_not_the_room() {
    let (s, l) = lounge();
    assert!(l.floor.abs() < 0.02, "floor at {}", l.floor);
    let sofa = tap(&s, &l, [0.0, 0.42, -1.0]).expect("the sofa");
    let back = tap(&s, &l, [0.0, 0.7, -1.38]).expect("its back");
    assert_eq!(sofa, back, "one tap takes the whole sofa");
    let shelf = tap(&s, &l, [-1.68, 1.0, 0.0]).expect("the bookshelf");
    let table = tap(&s, &l, [0.4, 0.42, 0.2]).expect("the table");
    assert!(sofa != shelf && sofa != table && shelf != table);
    assert_eq!(tap(&s, &l, [1.2, 0.0, 0.0]), None, "the floor");
    assert_eq!(tap(&s, &l, [1.5, 1.2, -1.6]), None, "the back wall");
    assert_eq!(tap(&s, &l, [-2.0, 1.2, 1.2]), None, "the left wall");
    // The ball on the table is its own thing.
    let ball = tap(&s, &l, [0.25, 0.47, 0.45]).expect("the ball");
    assert_eq!((ball.parts.len(), ball.objects.len()), (0, 1));
}

#[test]
fn a_lifted_piece_leaves_floor_and_wall_behind() {
    let (mut s, l) = lounge();
    let whole = s.splats.len();
    let sofa = parts_in(&l, fixture::LOUNGE_SOFA);
    let piece = s.lift(&l, &sofa).unwrap();
    assert!(s.splats.len() <= whole - piece.splats.len() + piece.filled);
    // All of the sofa went and nothing but the sofa.
    let [mut lo, hi] = fixture::LOUNGE_SOFA;
    lo[1] = 0.05;
    let left = s
        .splats
        .positions
        .iter()
        .filter(|p| inside(**p, [lo, hi], -0.03))
        .count();
    assert!(
        left < piece.splats.len() / 200,
        "{left} splats of the sofa stayed"
    );
    let stray = piece
        .splats
        .positions
        .iter()
        .filter(|p| !inside(**p, fixture::LOUNGE_SOFA, 0.04))
        .count();
    assert!(
        stray < piece.splats.len() / 200,
        "{stray} splats of the room went"
    );
    // Where it stood there is floor, and wall behind it, in their colours.
    let grid = &s.voxels.as_ref().unwrap().grid;
    let look = |from: Vec3, dir: Vec3| {
        let h = grid.raycast(from, dir, 5.0).expect("a hole in the room");
        let p = add(from, crate::math::scale(dir, h.t));
        let near: Vec<Vec3> = (0..s.splats.len())
            .filter(|&i| crate::math::length(sub(s.splats.positions[i], p)) < 0.05)
            .map(|i| s.splats.rgb(i))
            .collect();
        (
            p,
            [0, 1, 2].map(|a| near.iter().map(|c| c[a]).sum::<f32>() / near.len() as f32),
        )
    };
    for x in [-0.8, -0.3, 0.2, 0.7] {
        for z in [-1.4, -1.0] {
            let (p, c) = look([x, 0.7, z], [0.0, -1.0, 0.0]);
            assert!(p[1].abs() < 0.05, "floor at {p:?}");
            assert!(
                (c[0] - 0.56).abs() < 0.12 && c[0] - c[2] > 0.15,
                "floor colour {c:?}"
            );
        }
        for y in [0.2, 0.5] {
            let (p, c) = look([x, y, -0.9], [0.0, 0.0, -1.0]);
            assert!((p[2] + 1.6).abs() < 0.05, "wall at {p:?}");
            assert!(
                (c[1] - 0.77).abs() < 0.12 && (c[0] - c[2]).abs() < 0.1,
                "wall colour {c:?}"
            );
        }
    }
}

#[test]
fn wall_is_made_up_only_where_there_was_wall() {
    let (mut s, l) = lounge();
    // The back wall gets a window, 12 cm deep, and ends at 1.7 m.
    let window = |p: Vec3| p[0].abs() < 0.5 && p[1] > 1.0 && p[1] < 1.5;
    let on_wall = |p: Vec3| (p[2] + 1.6).abs() < 0.03;
    s.splats = s
        .splats
        .retain(|i| !(on_wall(s.splats.positions[i]) && s.splats.positions[i][1] > 1.7));
    for p in &mut s.splats.positions {
        if on_wall(*p) && window(*p) {
            p[2] -= 0.12;
        }
    }
    // What is taken away reaches higher than either.
    let sel = parts_in(&l, fixture::LOUNGE_SOFA);
    let mut piece = SplatCloud::default();
    for i in 0..100 {
        let at = [-0.6 + 0.012 * i as f32, 2.2, -1.5];
        piece.push(at, [-4.0; 3], [0.0, 0.0, 0.0, 1.0], 0.9, [0.5; 3]);
    }
    let sofa = |p: Vec3| inside(p, fixture::LOUNGE_SOFA, 0.01) && p[1] > 0.03 && !on_wall(p);
    let rest = s.splats.retain(|i| !sofa(s.splats.positions[i]));
    let fill = fill_behind(&rest, &l, &sel, &piece);
    let made: Vec<Vec3> = fill.positions.into_iter().filter(|p| on_wall(*p)).collect();
    assert!(made.len() > 1000, "behind the sofa: {}", made.len());
    let above = made.iter().filter(|p| p[1] > 1.8).count();
    assert_eq!(above, 0, "above the wall");
    let in_window = made
        .iter()
        .filter(|p| p[0].abs() < 0.45 && p[1] > 1.05 && p[1] < 1.45)
        .count();
    assert_eq!(in_window, 0, "in the window");
}

#[test]
fn a_table_takes_along_what_stands_on_it() {
    let (mut s, l) = lounge();
    let on_top = |o: &SceneObject| {
        o.bounds.min[1] > 0.38 && inside(o.bounds.min, fixture::LOUNGE_TABLE, 0.2)
    };
    let before: Vec<_> = s.objects.iter().filter(|o| on_top(o)).cloned().collect();
    assert_eq!(before.len(), 2, "mug and ball");
    let table = parts_in(&l, fixture::LOUNGE_TABLE);
    let piece = s.lift(&l, &table).unwrap();
    assert!(!s.objects.iter().any(on_top), "mug and ball left hanging");
    let pivot = piece.pivot;
    s.place(piece, [0.9, 0.4], std::f32::consts::FRAC_PI_2)
        .unwrap();
    for a in &before {
        let b = s.objects.iter().find(|o| o.id == a.id).unwrap();
        let mid = |o: &SceneObject| crate::math::scale(add(o.bounds.min, o.bounds.max), 0.5);
        let r = sub(mid(a), pivot);
        // A quarter turn anticlockwise from above: x → -z, z → x.
        let want = add(pivot, [r[2] + 0.9, r[1], -r[0] + 0.4]);
        let off = crate::math::length(sub(mid(b), want));
        assert!(off < 0.03, "{} is {off} m off", b.label);
        assert!(!b.voxels.is_empty());
    }
    // Once stamped it is a whole scene again: it saves, loads, is registered.
    assert!(!registration::check(&s, &Default::default()).is_ok_and(|r| r.passed));
    s.restamp().unwrap();
    let again = bundle::read(&bundle::write(&s).unwrap()).unwrap();
    assert!(
        registration::check(&again, &Default::default())
            .unwrap()
            .passed
    );
}

#[test]
fn put_back_unmoved_nothing_changes() {
    let (mut s, l) = lounge();
    let grid = s.voxels.as_ref().unwrap().grid.clone();
    let shelf = parts_in(&l, fixture::LOUNGE_SHELF);
    let piece = s.lift(&l, &shelf).unwrap();
    s.place(piece, [0.0, 0.0], 0.0).unwrap();
    let now = &s.voxels.as_ref().unwrap().grid;
    let lost = grid.occupied().filter(|k| !now.get(*k)).count();
    assert!(lost < grid.count() / 100, "{lost} voxels lost");
    assert!(s.lift(&l, &Selection::default()).is_err());
}

#[test]
fn selecting_twice_deselects() {
    let mut a = Selection::default();
    let b = Selection {
        parts: vec![3],
        objects: vec![7],
    };
    a.toggle(&b);
    assert_eq!(a, b);
    a.toggle(&b);
    assert!(a.is_empty());
}

/// The lounge with its furniture named, as photos would. The right third of
/// the sofa is called a chair: they touch, and are equally high.
fn named_lounge() -> (Scene, Layout, f32) {
    let f = fixture::lounge();
    let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
    // A second ball, under the table.
    let ball = s.splats.retain(|i| {
        let p = s.splats.positions[i];
        crate::math::length(sub(p, [0.25, 0.47, 0.45])) < 0.06
    });
    let mut under = ball.clone();
    under.transform([0.0, 0.0, 0.0, 1.0], [-0.2, -0.42, -0.05]);
    s.splats.append_lower_degree(&under);
    s.splats = spz::quantize(&s.splats, BUNDLE_SPZ).unwrap();
    s.bake_voxels(VoxelizeParams::default()).unwrap();
    s.segment_objects(&Default::default()).unwrap();
    let mut things = fixture::lounge_things(&s);
    let split = 0.3;
    things.names.push(("chair".into(), 0.9));
    things.names.push(("ball".into(), 0.9));
    for (p, t) in &mut things.points {
        if *t == 0 && p[0] > split {
            *t = 5;
        }
        if crate::math::length(sub(*p, [0.05, 0.05, 0.40])) < 0.06 && p[1] > 0.02 {
            *t = 6;
        }
    }
    s.name_objects(&things).unwrap();
    let l = Layout::new(&s).unwrap();
    (s, l, split)
}

#[test]
fn named_furniture_comes_apart_where_it_touches() {
    let (mut s, l, split) = named_lounge();
    let sofa = tap(&s, &l, [-0.4, 0.42, -1.0]).expect("the sofa");
    let chair = tap(&s, &l, [0.6, 0.42, -1.0]).expect("the chair");
    assert_ne!(sofa, chair);
    assert_eq!(
        tap(&s, &l, [-0.4, 0.7, -1.38]),
        Some(sofa.clone()),
        "its back"
    );
    let piece = s.lift(&l, &sofa).unwrap();
    let b = piece.splats.bounds();
    assert!((b.max[0] - split).abs() < 0.05, "reaches {}", b.max[0]);
    assert!((b.min[0] - fixture::LOUNGE_SOFA[0][0]).abs() < 0.05);
    let chair_id = l
        .parts
        .iter()
        .find(|p| p.id == chair.parts[0])
        .unwrap()
        .object;
    assert!(
        s.objects.iter().any(|o| o.id == chair_id),
        "the chair stays"
    );
}

#[test]
fn what_stands_under_a_table_stays() {
    let (mut s, l, _) = named_lounge();
    let ball = |s: &Scene, high: bool| {
        s.objects
            .iter()
            .filter(|o| o.movable && (o.bounds.min[1] > 0.3) == high)
            .count()
    };
    assert_eq!(
        (ball(&s, true), ball(&s, false)),
        (2, 1),
        "mug, ball; ball below"
    );
    let table = tap(&s, &l, [0.45, 0.42, 0.15]).expect("the table");
    s.lift(&l, &table).unwrap();
    assert_eq!((ball(&s, true), ball(&s, false)), (0, 1));
}
