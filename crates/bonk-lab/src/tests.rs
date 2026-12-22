use bonk_scene::math::quat_rotate;
use bonk_scene::{Scene, VoxelizeParams, fixture};

use crate::report::Answer;
use crate::{Experiment, Lab, Trial, verify};

fn desk() -> Scene {
    let f = fixture::desk(fixture::DeskOptions::small());
    let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
    s.bake_voxels(VoxelizeParams::default()).unwrap();
    s.segment_objects(&Default::default()).unwrap();
    for (o, name) in s.objects.iter_mut().zip(["thing", "other"]) {
        o.label = name.into();
    }
    bonk_material::estimate_all(&mut s);
    s
}

fn lab(json: &str) -> Result<Lab, String> {
    let spec: Experiment = serde_json::from_str(json).map_err(|e| e.to_string())?;
    Lab::new(spec, &desk(), &|p| Err(format!("no file {p}")))
}

fn all(l: &Lab) -> Vec<Trial> {
    (0..l.count()).map(|k| l.run(k).unwrap()).collect()
}

#[test]
fn physics_agrees_with_the_textbook() {
    let checks = verify::all();
    let wrong: Vec<_> = checks.iter().filter(|c| !c.passed()).collect();
    assert!(checks.len() >= 15 && wrong.is_empty(), "{wrong:#?}");
}

/// Slide a box over an empty bit of floor.
const SLIDE: &str = r#"{
    "title": "How far does it slide?", "scene": "desk", "seconds": 1.5, "trials": 60, "seed": 3,
    "values": {"speed": [1.0, 1.5]},
    "do": [{"throw": {"shape": "box", "size": [0.08, 0.02, 0.08], "material": "wood",
            "from": [-0.6, "height_at(-0.6, 0.75) + 0.012", 0.75], "velocity": ["speed", 0, 0]}}],
    "measure": {"went": "moved(box)", "far": "moved(box) > 0.25", "stopped": "first(speed(box) < 0.01 and time > 0.05)"}
}"#;

#[test]
fn a_trial_is_the_same_whenever_it_is_run() {
    let l = lab(SLIDE).unwrap();
    assert_eq!(l.count(), 120);
    let a = l.run(77).unwrap();
    l.run(3).unwrap();
    assert_eq!(l.run(77).unwrap(), a);
    // The other condition meets the same luck.
    assert_eq!(l.run(17).unwrap().drawn, a.drawn);
    assert_ne!(l.run(18).unwrap().drawn, a.drawn);
    // Following it does not change it.
    let (same, trace) = l.trace(77, 30).unwrap();
    assert_eq!(same, a);
    assert!(trace.rows.iter().any(|r| r.thing == "box"));
}

#[test]
fn it_finds_what_the_answer_hangs_on() {
    let l = lab(SLIDE).unwrap();
    let r = l.report(&all(&l), &[]);
    let went = |c: usize| match r.conditions[c].measured["went"] {
        Answer::Amount {
            mean, low, high, ..
        } => (mean, low, high),
        ref a => panic!("{a:?}"),
    };
    let ((slow, _, slow_most), (fast, fast_least, _)) = (went(0), went(1));
    assert!(slow_most < fast_least, "{slow} {fast}");
    // Distance goes with the square of the speed.
    assert!((fast / slow - 2.25).abs() < 0.35, "{}", fast / slow);
    assert!(matches!(
        r.conditions[0].measured["far"],
        Answer::Chance { .. }
    ));
    // Friction decides how far, and more of it is less far. Mass does not.
    let top: Vec<&str> = r.hangs_on["went"]
        .iter()
        .map(|l| l.unknown.as_str())
        .collect();
    assert!(
        top[..2].iter().all(|n| n.starts_with("friction of")),
        "{top:?}"
    );
    assert!(r.hangs_on["went"][..2].iter().all(|l| l.correlation < -0.4));
    assert!(!top.iter().any(|n| n.starts_with("density")), "{top:?}");
    // One row per trial.
    let csv = l.csv(&all(&l));
    assert_eq!(csv.lines().count(), 121);
    assert!(csv.starts_with("condition,trial,speed,friction of the room"));
}

#[test]
fn a_tape_measure_teaches_it_the_friction() {
    let spec = r#"{
        "scene": "desk", "seconds": 1.5, "trials": 400, "unknowns": "best_guess",
        "values": {"grip": {"from": 0.1, "to": 0.9}},
        "do": [{"throw": {"shape": "box", "size": [0.08, 0.02, 0.08], "material": "wood", "friction": "grip",
                "from": [-0.6, "height_at(-0.6, 0.75) + 0.012", 0.75], "velocity": [1.5, 0, 0]}}],
        "measure": {"went": "moved(box)"},
        "seen": {"went": {"value": SEEN, "sd": 0.01}}
    }"#;
    // The room's own friction is wood's 0.45 and the engine takes the mean.
    let truth = 0.35;
    let mean = 0.5 * (truth + 0.45);
    let went = 1.5f64.powi(2) / (2.0 * mean * 9.80665);
    let l = lab(&spec.replace("SEEN", &went.to_string())).unwrap();
    let r = l.report(&all(&l), &[]).learned.unwrap();
    let grip = &r.unknowns["grip"];
    assert!(r.fitting > 10.0, "{}", r.fitting);
    assert!((grip.before[0] - 0.5).abs() < 0.05);
    assert!(grip.after[1] < 0.25 * grip.before[1], "{grip:?}");
    assert!((grip.after[0] - truth).abs() < 0.06, "{grip:?}");
}

#[test]
fn a_throw_can_be_turned_and_spinning() {
    // Half a second in the air, a quarter turn a second about x.
    let l = lab(r#"{"scene": "desk", "seconds": 0.5, "trials": 1, "values": {"rate": 1.5707963},
        "do": [{"throw": {"shape": "box", "size": [0.1, 0.1, 0.1], "material": "wood", "from": [0, 3, 0.75],
                "turn": [0, 90, 0], "spin": ["rate", 0, 0]}}],
        "measure": {"tilt": "tilt(box)"}}"#)
    .unwrap();
    let (t, trace) = l.trace(0, 480).unwrap();
    assert!((t.measured[0] - 45.0).abs() < 1.0, "{t:?}");
    // A row a step, and the start.
    let rows: Vec<_> = trace.rows.iter().filter(|r| r.thing == "box").collect();
    assert_eq!(rows.len(), 241);
    // Anticlockwise from above, as robots turn: its x points to where -z was.
    let x = quat_rotate(rows[0].turned, [1.0, 0.0, 0.0]);
    assert!((x[2] + 1.0).abs() < 1e-3, "{x:?}");
    // The spin is about the room's axis, not the box's own: x swings up.
    let x = quat_rotate(rows[240].turned, [1.0, 0.0, 0.0]);
    assert!((x[1] - 0.707).abs() < 0.02, "{x:?}");
}

#[test]
fn a_floor_can_be_as_slippery_as_it_was_measured() {
    let l = lab(&SLIDE
        .replacen(
            "\"material\": \"wood\"",
            "\"material\": \"wood\", \"friction\": \"grip\", \"bounce\": 0",
            1,
        )
        .replacen("\"speed\": [1.0, 1.5]", "\"speed\": 1.0, \"grip\": 0.18", 1)
        .replacen(
            "\"seed\": 3,",
            "\"seed\": 3, \"room\": {\"friction\": \"grip\", \"bounce\": 0},",
            1,
        ))
    .unwrap();
    // Known, so no longer drawn.
    assert!(
        !l.drawn().iter().any(|n| n.ends_with("of the room")),
        "{:?}",
        l.drawn()
    );
    let went = l.run(5).unwrap().measured[2];
    let law = 1.0 / (2.0 * 0.18 * 9.80665);
    assert!((went - law).abs() < 0.01, "{went} {law}");
}

#[test]
fn half_the_step_says_whether_the_step_matters() {
    let l = lab(SLIDE).unwrap();
    let some = |dt: f32| -> Vec<Trial> { (0..20).map(|k| l.run_step(k, dt).unwrap()).collect() };
    let r = l.report(&all(&l), &some(l.step() / 2.0));
    let c = &r.half_step["went"];
    assert_eq!(c.trials, 20);
    assert!(c.change.abs() < 0.02, "{c:?}");
}

#[test]
fn a_rover_and_things_in_the_room() {
    let l = lab(r#"{"scene": "desk", "seconds": 1.0, "trials": 2,
        "robots": {"r": {"kind": "rover", "at": [0.0, 0.75]}},
        "do": [{"drive": {"robot": "r", "speed": {"left_wheel_joint": 6, "right_wheel_joint": 6}}},
               {"at": 0.2, "push": {"thing": "thing", "velocity": [0, 1.5, 0]}}],
        "measure": {"went": "moved(r)", "hop": "most(-drop(thing))", "tipped": "tilt(r) > 45",
                    "room": "least(nearest(r))", "apart": "distance(r, thing)"}}"#)
    .unwrap();
    let t = l.run(0).unwrap();
    let by: Vec<_> = l
        .measures()
        .iter()
        .map(|m| m.0.as_str())
        .zip(&t.measured)
        .collect();
    let get = |n: &str| *by.iter().find(|b| b.0 == n).unwrap().1;
    assert!(get("went") > 0.05, "{by:?}");
    // Straight up at 1.5 m/s: v²/2g = 11.5 cm.
    assert!((get("hop") - 0.115).abs() < 0.02, "{by:?}");
    assert_eq!(get("tipped"), 0.0);
    assert!(get("room") > 0.0 && get("apart") > 0.0);
}

#[test]
fn mistakes_are_explained_before_anything_runs() {
    for (from, to, says) in [
        ("moved(box)\"", "moved(vase)\"", "vase"),
        ("moved(box)\"", "moved(box\"", "never closed"),
        ("moved(box)\"", "mooved(box)\"", "mooved"),
        ("\"wood\"", "\"unobtainium\"", "unobtainium"),
        ("\"trials\"", "\"trails\"", "trails"),
        ("[1.0, 1.5]", "[]", "speed"),
        ("\"seconds\": 1.5", "\"seconds\": 0", "seconds"),
        ("\"speed\", 0, 0", "\"sped\", 0, 0", "sped"),
    ] {
        let bad = SLIDE.replacen(from, to, 1);
        assert_ne!(bad, SLIDE, "{from}");
        let Err(e) = lab(&bad) else {
            panic!("{to} was accepted");
        };
        assert!(e.contains(says), "{to}: {e}");
    }
}

#[test]
fn units_follow_the_expression() {
    for (text, unit) in [
        ("moved(a)", "m"),
        ("most(tilt(a))", "°"),
        ("first(drop(a) > 0.3)", "s"),
        ("x(a) - 0.4", "m"),
        ("abs(speed(a) - 1)", "m/s"),
        ("open(a)", ""),
        ("moved(a) * 2", ""),
    ] {
        assert_eq!(crate::expr::parse(text).unwrap().unit(), unit, "{text}");
    }
}

#[test]
fn what_leaves_the_scan_does_not_come_back() {
    // Off the edge of the desk's floor, where the game would put it back.
    let l = lab(
        r#"{"scene": "desk", "seconds": 3, "trials": 1, "unknowns": "best_guess",
        "do": [{"push": {"thing": "thing", "velocity": [-6, 2, 0]}}],
        "measure": {"moved": "moved(thing)"}}"#,
    )
    .unwrap();
    let t = l.run(0).unwrap();
    assert_eq!(t.left.len(), 1, "{t:?}");
    assert!(t.measured[0] > 0.5, "{t:?}");
    assert_eq!(l.report(&[t], &[]).left_the_scan.len(), 1);
}

#[test]
fn a_push_that_moves_nothing_is_not_an_answer() {
    let spec: Experiment = serde_json::from_str(
        r#"{"scene": "desk", "seconds": 1, "trials": 2,
        "do": [{"push": {"thing": "thing", "velocity": [1.5, 0, 0]}}],
        "measure": {"moved": "moved(thing)"}}"#,
    )
    .unwrap();
    let stuck = |s: &Scene| {
        let l = Lab::new(spec.clone(), s, &|p| Err(format!("no file {p}"))).unwrap();
        l.report(&all(&l), &[]).hemmed_in
    };
    let mut s = desk();
    assert!(stuck(&s).is_empty());
    // Between two walls: open on the other sides, but it goes nowhere.
    let thing = s.objects.iter().find(|o| o.label == "thing").unwrap();
    let range = |a: usize| {
        let of = thing.voxels.iter().map(|k| k[a]);
        (of.clone().min().unwrap(), of.max().unwrap())
    };
    let [(x0, x1), (y0, y1), (z0, z1)] = [0, 1, 2].map(range);
    let grid = &mut s.voxels.as_mut().unwrap().grid;
    // (A thing takes back a voxel beside it, so three thick.)
    for x in (x0 - 3..x0).chain(x1 + 1..x1 + 4) {
        for y in y0..=y1 {
            for z in z0..=z1 {
                grid.set([x, y, z], true);
            }
        }
    }
    assert_eq!(stuck(&s), ["thing"]);
}
