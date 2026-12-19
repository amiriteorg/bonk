//! Headless benchmarks. Numbers land in docs/BENCH.md; CI runs the gates.

use std::time::Instant;

use bonk_physics::{BodySpec, PhysicsScene, STEP_DT, SimMaterial};
use bonk_scene::fixture::{self, layout};
use bonk_scene::{Scene, VoxelizeParams};
use clap::Subcommand;

#[derive(Subcommand)]
pub enum Which {
    /// N active rigid bodies on the desk fixture; reports ms per 60 Hz frame.
    Physics {
        #[arg(long, default_value_t = 500)]
        bodies: usize,
        #[arg(long, default_value_t = 10.0)]
        seconds: f32,
        /// Fail (exit 1) if p95 frame cost exceeds this many ms.
        #[arg(long)]
        gate_ms: Option<f64>,
    },
    /// Fire spheres at 30 m/s through a one-voxel-thick slab; counts tunnelling.
    Tunnel {
        #[arg(long, default_value_t = 50_000)]
        passes: usize,
    },
    /// Rigid-body tunnelling on the desk fixture with and without the swept guard.
    TunnelRigid {
        #[arg(long, default_value_t = 2_000)]
        bodies: usize,
    },
    /// Mass estimates vs the fixture's ground truth.
    Mass,
    /// Time voxel baking of the full desk fixture.
    Voxelize,
    /// Scan → fuse → bake → segment → physics → 3 robots for 10 s.
    Pipeline,
}

fn desk_scene() -> Scene {
    let f = fixture::desk(fixture::DeskOptions::full());
    let mut s = Scene::from_source(f.splats_source, f.gravity).expect("fixture");
    s.objects = f.objects;
    s.bake_voxels(VoxelizeParams::default()).expect("bake");
    s
}

fn lcg(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed >> 8) as f32 / (1u32 << 24) as f32
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

pub fn run(which: Which) -> Result<(), String> {
    match which {
        Which::Physics {
            bodies,
            seconds,
            gate_ms,
        } => {
            let s = desk_scene();
            let grid = &s.voxels.as_ref().expect("voxels").grid;
            let mut w = PhysicsScene::new(grid, s.gravity.magnitude, SimMaterial::named("wood"));
            let mut seed = 1u32;
            // Rain bodies over the desk and the floor in front of it, in layers.
            for i in 0..bodies {
                let x = -0.9 + 1.8 * lcg(&mut seed);
                let z = -0.7 + 1.4 * lcg(&mut seed);
                let y = 1.0 + 0.06 * (i / 60) as f32;
                let spec = if i % 2 == 0 {
                    BodySpec::ball(
                        [x, y, z],
                        0.015 + 0.015 * lcg(&mut seed),
                        SimMaterial::named("rubber"),
                    )
                } else {
                    BodySpec::cuboid([x, y, z], [0.02, 0.012, 0.015], SimMaterial::named("wood"))
                };
                w.spawn(&spec);
            }
            let frames = (seconds * 60.0) as usize;
            let mut acc = 0.0;
            let mut times = Vec::with_capacity(frames);
            let mut awake_mid = 0;
            for f in 0..frames {
                let t = Instant::now();
                w.advance(1.0 / 60.0, &mut acc);
                times.push(t.elapsed().as_secs_f64() * 1e3);
                if f == frames / 4 {
                    awake_mid = w.awake_count();
                }
            }
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            let worst_second: f64 = times
                .chunks(60)
                .map(|c| c.iter().sum::<f64>() / c.len() as f64)
                .fold(0.0, f64::max);
            times.sort_by(f64::total_cmp);
            let p95 = percentile(&times, 0.95);
            println!(
                "{{\"bench\":\"physics\",\"bodies\":{bodies},\"seconds\":{seconds},\"step_hz\":{:.0},\"frame_ms_mean\":{mean:.3},\"frame_ms_p50\":{:.3},\"frame_ms_p95\":{p95:.3},\"frame_ms_max\":{:.3},\"worst_1s_mean_ms\":{worst_second:.3},\"awake_at_25pct\":{awake_mid},\"guard_hits\":{}}}",
                1.0 / STEP_DT,
                percentile(&times, 0.5),
                times[times.len() - 1],
                w.guard_hits()
            );
            if let Some(g) = gate_ms
                && p95 > g
            {
                return Err(format!("p95 frame {p95:.2} ms exceeds gate {g} ms"));
            }
        }
        Which::Tunnel { passes } => {
            let mut g = bonk_scene::VoxelGrid::new([-1.0, 0.0, -1.0], 0.02, [100, 50, 100]);
            for z in 0..100 {
                for x in 0..100 {
                    g.set([x, 37, z], true);
                }
            }
            let top = g.origin[1] + 38.0 * g.voxel_size;
            let mut seed = 42u32;
            let mut tunnelled = 0usize;
            let t = Instant::now();
            for _ in 0..passes {
                let r = 0.005 + 0.045 * lcg(&mut seed);
                let from = [
                    lcg(&mut seed) * 1.6 - 0.8,
                    top + r + 0.001 + 0.3 * lcg(&mut seed),
                    lcg(&mut seed) * 1.6 - 0.8,
                ];
                let dir =
                    bonk_scene::math::normalize([lcg(&mut seed) - 0.5, -1.0, lcg(&mut seed) - 0.5]);
                let to = bonk_scene::math::add(from, bonk_scene::math::scale(dir, 30.0 / 60.0));
                match bonk_physics::sweep::sweep_sphere(&g, from, to, r) {
                    Some(hit) if hit.center[1] >= top + r - 1e-3 => {}
                    _ => tunnelled += 1,
                }
            }
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!(
                "{{\"bench\":\"tunnel-sweep\",\"passes\":{passes},\"speed_mps\":30,\"slab_voxels\":1,\"tunnelled\":{tunnelled},\"total_ms\":{ms:.1},\"us_per_sweep\":{:.2}}}",
                ms * 1e3 / passes as f64
            );
            if tunnelled > 0 {
                return Err(format!("{tunnelled} of {passes} sweeps tunnelled"));
            }
        }
        Which::TunnelRigid { bodies } => {
            let s = desk_scene();
            let grid = &s.voxels.as_ref().expect("voxels").grid;
            for guard in [false, true] {
                let mut through = 0;
                let mut total = 0;
                let mut seed = 5u32;
                let batch = 30;
                for _ in 0..bodies.div_ceil(batch) {
                    let mut w =
                        PhysicsScene::new(grid, s.gravity.magnitude, SimMaterial::named("wood"));
                    w.set_swept_guard(guard);
                    let mut ids = Vec::new();
                    for k in 0..batch {
                        let x = -0.60 + 0.04 * k as f32;
                        let z = -0.22 + 0.10 * lcg(&mut seed);
                        let mut spec = if k % 2 == 0 {
                            BodySpec::ball(
                                [x, 1.0 + 0.3 * lcg(&mut seed), z],
                                0.008 + 0.012 * lcg(&mut seed),
                                SimMaterial::named("steel"),
                            )
                        } else {
                            BodySpec::cuboid(
                                [x, 1.0 + 0.3 * lcg(&mut seed), z],
                                [0.006, 0.012, 0.002],
                                SimMaterial::named("wood"),
                            )
                        };
                        spec.linvel = [
                            2.0 * (lcg(&mut seed) - 0.5),
                            -30.0,
                            2.0 * (lcg(&mut seed) - 0.5),
                        ];
                        ids.push(w.spawn(&spec));
                    }
                    for _ in 0..60 {
                        w.step();
                    }
                    total += ids.len();
                    through += ids
                        .iter()
                        .filter(|&&i| w.body_pose(i).0[1] < layout::DESK_MIN[1] - 0.005)
                        .count();
                }
                println!(
                    "{{\"bench\":\"tunnel-rigid\",\"swept_guard\":{guard},\"bodies\":{total},\"speed_mps\":30,\"tunnelled\":{through}}}"
                );
            }
        }
        Which::Mass => {
            let mut s = desk_scene();
            bonk_material::estimate_all(&mut s);
            println!("| object | estimate (kg) | ±1σ (kg) | truth (kg) | error | within 2σ |");
            println!("|---|---|---|---|---|---|");
            for (label, truth) in fixture::TRUE_MASS_KG {
                let o = s
                    .objects
                    .iter()
                    .find(|o| o.label == *label)
                    .ok_or("missing object")?;
                let e = o.mass_kg.ok_or("no estimate")?;
                let err = (e.mean - truth) / truth * 100.0;
                println!(
                    "| {label} | {:.3} | {:.3} | {truth:.3} | {err:+.0}% | {} |",
                    e.mean,
                    e.std,
                    if (e.mean - truth).abs() <= 2.0 * e.std {
                        "yes"
                    } else {
                        "no"
                    }
                );
            }
        }
        Which::Pipeline => pipeline()?,
        Which::Voxelize => {
            let f = fixture::desk(fixture::DeskOptions::full());
            let s = Scene::from_source(f.splats_source, f.gravity).map_err(|e| e.to_string())?;
            for vs in [0.02f32, 0.03, 0.05] {
                let t = Instant::now();
                let g = bonk_scene::voxel::voxelize(
                    &s.splats,
                    &VoxelizeParams {
                        voxel_size: vs,
                        ..Default::default()
                    },
                );
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let boxes = g.greedy_boxes().len();
                println!(
                    "{{\"bench\":\"voxelize\",\"splats\":{},\"voxel_size\":{vs},\"occupied\":{},\"collider_boxes\":{boxes},\"ms\":{ms:.1}}}",
                    s.splats.len(),
                    g.count()
                );
            }
        }
    }
    Ok(())
}

/// Timings for the scan → twin → robots pipeline (native).
pub fn pipeline() -> Result<(), String> {
    let f = fixture::desk(fixture::DeskOptions::cluttered());
    let truth = Scene::from_source(f.splats_source, f.gravity).map_err(|e| e.to_string())?;
    let cap = fixture::scan(&truth.splats, 48, 1.0);
    let t = Instant::now();
    let mut map = bonk_scene::fuse::SurfelMap::new(Default::default());
    for fr in &cap.frames {
        map.integrate(fr)?;
    }
    map.flush();
    let fuse_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let splats = map.to_splats();
    let mut s = Scene::from_source(splats, cap.gravity).map_err(|e| e.to_string())?;
    s.bake_voxels(VoxelizeParams::default())
        .map_err(|e| e.to_string())?;
    let bake_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let n = s
        .segment_objects(&bonk_scene::segment::SegmentParams::default())
        .map_err(|e| e.to_string())?;
    bonk_material::estimate_all(&mut s);
    let seg_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let (mut w, report) = PhysicsScene::from_scene(&s)?;
    let world_ms = t.elapsed().as_secs_f64() * 1e3;
    let rover = w.add_robot(
        bonk_physics::robot::ROVER_URDF,
        "rover",
        [0.2, 1.0, 0.75],
        0.3,
    )?;
    let arm = w.add_robot(
        bonk_physics::robot::ARM_URDF,
        "arm",
        [0.25, 1.5, -0.2],
        1.57,
    )?;
    let drone = w.add_robot(
        bonk_physics::robot::DRONE_URDF,
        "drone",
        [-0.6, 1.0, 0.3],
        0.0,
    )?;
    w.robot_act(
        drone,
        &bonk_physics::robot::RobotAction {
            setpoint: Some(bonk_physics::robot::Setpoint {
                position: Some([-0.6, 0.7, 0.3]),
                velocity: None,
            }),
            ..Default::default()
        },
    )?;
    let t = Instant::now();
    let steps = 120 * 10;
    let mut obs_ms = 0.0;
    for i in 0..steps {
        if i % 12 == 0 {
            let to = Instant::now();
            let o = w.robot_obs(rover)?;
            let _ = w.robot_obs(arm)?;
            let _ = w.robot_obs(drone)?;
            obs_ms += to.elapsed().as_secs_f64() * 1e3;
            w.robot_act(rover, &bonk_physics::controllers::rover_wander(&o, 0.3))?;
        }
        w.step();
    }
    let sim_s = t.elapsed().as_secs_f64();
    println!(
        "{{\"bench\":\"pipeline\",\"frames\":{},\"frame_px\":\"256x192\",\"fuse_ms\":{fuse_ms:.0},\"fuse_ms_per_frame\":{:.1},\"surfels\":{},\"bake_ms\":{bake_ms:.0},\"segment_ms\":{seg_ms:.0},\"objects\":{n},\"cloth\":{},\"world_ms\":{world_ms:.0},\"sim_seconds\":10,\"sim_wall_s\":{sim_s:.2},\"realtime_factor\":{:.1},\"obs_ms_per_call_3_robots\":{:.2}}}",
        cap.frames.len(),
        fuse_ms / cap.frames.len() as f64,
        s.splats.len(),
        report.cloth.len(),
        10.0 / sim_s,
        obs_ms / (steps / 12) as f64
    );
    Ok(())
}
