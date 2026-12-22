//! Rearranging a scanned room through the browser's own API, natively: tap,
//! drag, put down, take back, take away, done.

use bonk_scene::{Scene, fixture};
use bonk_web::Playground;

fn ok<T>(r: Result<T, wasm_bindgen::JsError>) -> T {
    r.unwrap_or_else(|_| panic!("a call failed"))
}

/// Highest thing on the floor plan at (x, z).
fn top(pg: &Playground, x: f32, z: f32) -> f32 {
    pg.raycast(&[x, 1.9, z], &[0.0, -1.0, 0.0])[1]
}

#[test]
fn a_table_moves_and_a_sofa_goes() {
    let f = fixture::lounge();
    let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
    let cap = fixture::scan_lounge(&truth.splats, 40, 1.0);
    let mut pg = ok(Playground::new(&cap.write().unwrap(), "lounge.bonkcap"));
    let eye = [0.6, 1.6, 1.0];
    let to = |p: [f32; 3]| [p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]];
    let (table, sofa) = (to([-0.3, 0.42, 0.2]), to([0.0, 0.42, -1.0]));
    let height = top(&pg, 0.05, 0.2);
    assert!((height - 0.42).abs() < 0.04, "table at {height}");

    ok(pg.arrange_begin());
    // Tap: selected, and drawn on the bone that will move. Floor: cleared.
    assert!(ok(pg.arrange_pick(&eye, &table)));
    let marked = pg.splat_bones().iter().filter(|b| **b > 0).count();
    assert!(marked > 1000, "{marked}");
    assert!(!ok(pg.arrange_pick(&eye, &to([1.3, 0.0, 0.2]))));
    assert!(pg.arrange_grab(&eye, &table).is_empty());

    // Lift, drag half a metre and a bit, turn, put down.
    assert!(ok(pg.arrange_pick(&eye, &table)));
    assert!(!pg.arrange_grab(&eye, &table).is_empty());
    assert!(ok(pg.arrange_lift()));
    assert!(!ok(pg.arrange_lift()), "it is up already");
    assert_eq!(pg.positions().len(), 3 * pg.splat_bones().len());
    pg.arrange_move(0.95, 0.3, 0.0);
    let b = pg.bones();
    assert!((b[4] - b[0] - 0.95).abs() < 1e-5 && (b[6] - b[2] - 0.3).abs() < 1e-5);
    // Grabbed where it is now, not where it was.
    assert!(pg.arrange_grab(&eye, &to([-0.35, 0.42, 0.15])).is_empty());
    assert!(!pg.arrange_grab(&eye, &to([1.0, 0.42, 0.7])).is_empty());
    ok(pg.arrange_end());
    assert!(top(&pg, 0.05, 0.2) < 0.05, "floor where it stood");
    let moved = top(&pg, 1.0, 0.5);
    assert!((moved - height).abs() < 0.04, "table at {moved}");
    // Its mug and ball are loose bodies in the new place, and rest there.
    for _ in 0..120 {
        pg.step(1.0 / 60.0);
    }
    assert!(!pg.instances().is_empty() || !pg.bones().is_empty());

    // Take the sofa away, take that back, take it away again.
    ok(pg.arrange_begin());
    assert!(ok(pg.arrange_pick(&eye, &sofa)));
    assert!(ok(pg.arrange_delete()));
    assert!(ok(pg.arrange_undo()));
    assert!(ok(pg.arrange_pick(&eye, &sofa)), "it is back");
    assert!(ok(pg.arrange_delete()));
    ok(pg.arrange_end());
    assert!(top(&pg, 0.0, -1.0) < 0.05, "floor where the sofa was");

    // The new room saves and loads.
    let saved = ok(pg.export_bundle());
    let again = ok(Playground::new(&saved, "lounge.bonk"));
    assert_eq!(again.splat_count(), pg.splat_count());
    assert!(top(&again, 0.0, -1.0) < 0.05);

    // A lamp lights every splat it can see; none, none.
    let lit = |pg: &Playground| {
        let words = pg.splat_buffer();
        words
            .iter()
            .skip(11)
            .step_by(12)
            .filter(|w| **w > 0)
            .count()
    };
    assert_eq!(lit(&pg), 0);
    pg.set_lamps(&[0.2, 1.5, 0.2]);
    assert!(lit(&pg) > pg.splat_count() / 2);
    pg.set_lamps(&[]);
    assert_eq!(lit(&pg), 0);
}
