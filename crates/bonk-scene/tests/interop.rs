//! Interop with files produced by PlayCanvas splat-transform v3.13.1 (the
//! SuperSplat toolchain), committed under `fixtures/`:
//! - `desk.spz`: SPZ **v4** written by the official Niantic encoder (WASM),
//! - `desk.voxel.json` + `.bin`: splat-transform's collision octree at 2 cm.
//!
//! Both were made from `bonk fixture -o desk.ply` (see fixtures/README.md).

use bonk_scene::registration::{Thresholds, check_geometry};
use bonk_scene::{
    GravityFrame, Scene, VoxelProvenance, VoxelizeParams, bundle, fixture, spz, voxel,
};

fn fixture_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(fixture_path(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn pc_voxels() -> bonk_scene::VoxelGrid {
    let json = String::from_utf8(read("desk.voxel.json")).unwrap();
    voxel::playcanvas_to_data_frame(
        &voxel::read_playcanvas(&json, &read("desk.voxel.bin")).unwrap(),
    )
}

#[test]
fn official_spz_v4_matches_our_generator() {
    let bytes = read("desk.spz");
    let header = spz::read_header(&bytes).unwrap();
    assert_eq!(header.version, 4, "fixture must stay an upstream v4 file");
    let theirs = spz::read(&bytes).unwrap();
    let ours = fixture::desk(fixture::DeskOptions::full()).splats_source;
    assert_eq!(theirs.len(), ours.len());
    for i in 0..ours.len() {
        for k in 0..3 {
            let dp = (theirs.positions[i][k] - ours.positions[i][k]).abs();
            assert!(dp <= 1.0 / 4096.0, "splat {i} position off by {dp}");
            let ds = (theirs.log_scales[i][k] - ours.log_scales[i][k]).abs();
            assert!(ds <= 1.0 / 32.0 + 1e-4, "splat {i} scale off by {ds}");
        }
        let q = theirs.rotations[i];
        let r = ours.rotations[i];
        let dot = (q[0] * r[0] + q[1] * r[1] + q[2] * r[2] + q[3] * r[3]).abs();
        assert!(dot > 0.999, "splat {i} rotation differs (|dot| = {dot})");
        assert!((theirs.opacities[i] - ours.opacities[i]).abs() < 1.0 / 255.0 + 1e-3);
    }
}

#[test]
fn our_v3_and_v4_writers_roundtrip_the_upstream_file() {
    let theirs = spz::read(&read("desk.spz")).unwrap();
    for version in [3, 4] {
        let opts = spz::WriteOptions {
            version,
            ..Default::default()
        };
        let q = spz::quantize(&theirs, opts).unwrap();
        let back = spz::read(&spz::write(&q, opts).unwrap()).unwrap();
        assert_eq!(back, q, "v{version}");
    }
}

#[test]
fn playcanvas_voxels_register_with_splats() {
    let splats = spz::read(&read("desk.spz")).unwrap();
    let grid = pc_voxels();
    let t = Thresholds {
        min_coverage_strict: 0.0,
        ..Default::default()
    };
    let r = check_geometry(&splats, &grid, &t);
    assert!(r.passed, "{r:?}");
    assert!(r.coverage_near > 0.99, "{r:?}");
}

#[test]
fn drift_between_fields_is_detected() {
    let splats = spz::read(&read("desk.spz")).unwrap();
    let t = Thresholds {
        min_coverage_strict: 0.0,
        ..Default::default()
    };
    let grid = pc_voxels();
    // Shift the collision field by 2 and 3 voxels along each axis: must fail.
    for axis in 0..3 {
        for shift in [2.0f32, 3.0] {
            let mut g = grid.clone();
            g.origin[axis] += shift * g.voxel_size;
            let r = check_geometry(&splats, &g, &t);
            assert!(
                !r.passed,
                "axis {axis} shift {shift} voxels went undetected: {r:?}"
            );
        }
    }
    // The un-converted engine-frame grid (wrong frame) must fail too.
    let json = String::from_utf8(read("desk.voxel.json")).unwrap();
    let engine = voxel::read_playcanvas(&json, &read("desk.voxel.bin")).unwrap();
    assert!(!check_geometry(&splats, &engine, &t).passed);
}

#[test]
fn baked_field_detects_one_voxel_drift_strictly() {
    let f = fixture::desk(fixture::DeskOptions::small());
    let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
    s.bake_voxels(VoxelizeParams::default()).unwrap();
    let t = Thresholds::default();
    let g = &s.voxels.as_ref().unwrap().grid;
    assert!(check_geometry(&s.splats, g, &t).passed);
    let mut shifted = g.clone();
    shifted.origin[1] += g.voxel_size;
    let r = check_geometry(&s.splats, &shifted, &t);
    assert!(
        !r.passed,
        "1-voxel vertical drift must fail the strict bar: {r:?}"
    );
}

#[test]
fn full_import_pipeline_with_playcanvas_voxels() {
    let splats = spz::read(&read("desk.spz")).unwrap();
    let gravity: GravityFrame = serde_json::from_slice(&read("desk.gravity.json")).unwrap();
    let mut s = Scene::from_source(splats, gravity).unwrap();
    s.attach_source_voxels(
        &pc_voxels(),
        VoxelProvenance::Imported {
            tool: "splat-transform".into(),
            note: "test".into(),
        },
    )
    .unwrap();
    // World frame: floor at y = 0 within a voxel.
    let g = &s.voxels.as_ref().unwrap().grid;
    let floor = g.raycast([0.9, 0.5, 0.6], [0.0, -1.0, 0.0], 2.0).unwrap();
    assert!((0.5 - floor.t).abs() < 0.04, "floor at {}", 0.5 - floor.t);
    let t = Thresholds {
        min_coverage_strict: 0.0,
        ..Default::default()
    };
    assert!(bonk_scene::registration::check(&s, &t).unwrap().passed);
    let bytes = bundle::write(&s).unwrap();
    let back = bundle::read_unchecked(&bytes).unwrap();
    assert_eq!(back.voxels, s.voxels);
}

#[test]
fn voxel_bake_is_stable_under_spz_quantisation() {
    // 0.2 mm of SPZ quantisation once put the fixture's wall on a voxel
    // boundary and doubled it (+29% voxels). Grid phase alignment must keep
    // bakes of the same scene within a few percent regardless of encoder.
    let f = fixture::desk(fixture::DeskOptions::full());
    let gravity = f.gravity;
    let own = Scene::from_source(f.splats_source, gravity).unwrap();
    let up = Scene::from_source(spz::read(&read("desk.spz")).unwrap(), gravity).unwrap();
    let p = VoxelizeParams::default();
    let (a, b) = (
        voxel::voxelize(&own.splats, &p).count(),
        voxel::voxelize(&up.splats, &p).count(),
    );
    let rel = (a as f32 - b as f32).abs() / a as f32;
    assert!(
        rel < 0.05,
        "bakes differ by {:.1}% ({a} vs {b} voxels)",
        rel * 100.0
    );
}
