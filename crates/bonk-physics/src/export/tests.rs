use super::*;
use bonk_scene::{VoxelizeParams, fixture};

fn scanned(f: fixture::DeskFixture) -> Scene {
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
    s
}

/// What MuJoCo and OpenUSD make of these files is checked by
/// `scripts/check-exports.py`; here, that nothing is lost on the way.
#[test]
fn every_body_reaches_every_format() {
    for (f, fronts) in [
        (fixture::kitchen(), 5),
        (fixture::desk(fixture::DeskOptions::cluttered()), 0),
    ] {
        let s = scanned(f);
        let (_, report) = crate::PhysicsScene::from_scene(&s).unwrap();
        let w = World::new(&s, "my room (1)", Format::Mjcf).unwrap();
        assert_eq!(w.name, "my_room__1_");
        assert_eq!(
            w.bodies.len(),
            report.rigid.len() + report.cloth.len() + fronts
        );
        for format in [Format::Mjcf, Format::Usd, Format::Urdf] {
            let text = export(&s, "my room (1)", format).unwrap();
            assert!(
                !text.contains("NaN") && !text.contains("inf "),
                "{format:?}"
            );
            for b in &w.bodies {
                assert!(text.contains(&format!("\"{}\"", b.name)), "{}", b.name);
            }
            if format != Format::Usd {
                roxmltree::Document::parse(&text).unwrap();
            }
        }
        // Fabric is a sheet that hangs together and stays about its size.
        for b in w.bodies.iter().filter(|b| b.soft) {
            let sheet = b.sheet.as_ref().expect("cloth has a sheet");
            assert!(sheet.points.len() <= SHEET_POINTS);
            let used: std::collections::HashSet<usize> =
                sheet.triangles.iter().flatten().copied().collect();
            assert_eq!(used.len(), sheet.points.len());
        }
    }
}

#[test]
fn inertia_of_a_turned_box() {
    let block = |center: Vec3, half: Vec3, yaw: f32| Block {
        center,
        half,
        yaw,
        rgb: [0.0; 3],
        part: "",
        hidden: [false; 6],
    };
    let body = |blocks: Vec<Block>| BodyOut {
        name: String::new(),
        label: String::new(),
        origin: [0.0; 3],
        blocks,
        ball: None,
        mass: 3.0,
        mass_std: 0.0,
        material: String::new(),
        friction: 0.0,
        friction_std: 0.0,
        restitution: 0.0,
        soft: false,
        sheet: None,
        hang: None,
    };
    // Two halves of a box weigh and turn like the whole.
    let whole = body(vec![block([0.0; 3], [0.2, 0.1, 0.05], 0.0)]);
    let halves = body(vec![
        block([0.1, 0.0, 0.0], [0.1, 0.1, 0.05], 0.0),
        block([-0.1, 0.0, 0.0], [0.1, 0.1, 0.05], 0.0),
    ]);
    for (a, b) in whole.inertia().1.iter().zip(halves.inertia().1) {
        assert!((a - b).abs() < 1e-6);
    }
    // Turned a quarter, x and y trade places; an eighth, they couple.
    let q = body(vec![block(
        [0.0; 3],
        [0.2, 0.1, 0.05],
        std::f32::consts::FRAC_PI_2,
    )]);
    let (w, q) = (whole.inertia().1, q.inertia().1);
    assert!((w[0] - q[1]).abs() < 1e-6 && (w[1] - q[0]).abs() < 1e-6 && q[3].abs() < 1e-6);
    let e = body(vec![block(
        [0.0; 3],
        [0.2, 0.1, 0.05],
        std::f32::consts::FRAC_PI_4,
    )]);
    assert!((e.inertia().1[3] - 0.5 * (w[0] - w[1])).abs() < 1e-6);
}
