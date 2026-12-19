//! The browser/phone scan path (bonk-web), natively: a recorded capture of
//! the messy room must come out as a playable twin with segmented objects,
//! and the classifier hook must relabel them.

use bonk_scene::{Scene, fixture};

fn room_capture() -> Vec<u8> {
    let f = fixture::desk(fixture::DeskOptions::cluttered());
    let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
    fixture::scan(&truth.splats, 48, 1.0).write().unwrap()
}

#[test]
fn bonkcap_becomes_a_playable_twin_with_objects() {
    let mut pg = bonk_web::Playground::new(&room_capture(), "room.bonkcap")
        .unwrap_or_else(|_| panic!("load"));
    let st: serde_json::Value = serde_json::from_str(&pg.stats_json()).unwrap();
    let objects = st["objects"].as_array().unwrap();
    assert!(objects.len() >= 6, "{objects:?}");
    let fabric = objects
        .iter()
        .filter(|o| o["label"] == "fabric" && o["soft"] == true)
        .count();
    assert_eq!(fabric, 2, "two socks as cloth");
    // Splats of scanned objects ride on bones.
    assert!(pg.splat_bones().iter().any(|&b| b > 0));
    // A phone classifier says object 1 is a "sock": label, source and body follow.
    let first = objects[0]["id"].as_u64().unwrap();
    let n = pg
        .apply_classifier_labels(&format!(
            r#"[{{"objectId":{first},"identifier":"indoor","confidence":0.9,"model":"apple-vision"}},
                {{"objectId":{first},"identifier":"sock","confidence":0.6,"model":"apple-vision"}}]"#
        ))
        .unwrap_or_else(|_| panic!("labels"));
    assert_eq!(n, 1);
    let st: serde_json::Value = serde_json::from_str(&pg.stats_json()).unwrap();
    let o = st["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["id"].as_u64() == Some(first))
        .unwrap()
        .clone();
    assert_eq!(o["label"], "sock");
    assert_eq!(o["label_source"]["kind"], "model");
    // Robots work in the scanned twin.
    let rover = pg
        .add_robot("rover", "", 0.2, 0.75, 0.3)
        .unwrap_or_else(|_| panic!("rover"));
    for _ in 0..60 {
        pg.step(1.0 / 60.0);
    }
    let obs: serde_json::Value =
        serde_json::from_str(&pg.robot_obs(rover).unwrap_or_else(|_| panic!("obs"))).unwrap();
    assert_eq!(obs["lidar"]["lidar"].as_array().unwrap().len(), 180);
}
