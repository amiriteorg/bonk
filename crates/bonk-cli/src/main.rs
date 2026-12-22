//! `bonk` — inspect, convert, check and bench Bonk scenes headlessly.

mod bench;
mod dataset;
mod lab;
mod serve;
mod sim;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bonk_scene::registration::{self, Thresholds};
use bonk_scene::{
    GravityFrame, Scene, SceneObject, VoxelProvenance, VoxelizeParams, bundle, fixture, ply, spz,
    voxel,
};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "bonk",
    version,
    about = "Bonk scene tool: your room, mirrored — then bonked."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print stats for a .bonk bundle, .spz, .ply or .voxel.json.
    Inspect {
        file: PathBuf,
        /// Emit JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Build a .bonk bundle from splats (+ gravity, + optional voxels/objects).
    Import {
        /// Input splats (.spz or .ply), in the capture/source frame.
        splats: PathBuf,
        /// Up axis of the source file, e.g. +y, -z. Gravity is never guessed.
        #[arg(long, conflicts_with = "gravity")]
        up: Option<String>,
        /// Gravity JSON (as written by the capture app or `fixture`).
        #[arg(long)]
        gravity: Option<PathBuf>,
        /// Voxel size in metres for baking the collision field.
        #[arg(long, default_value_t = 0.02)]
        voxel_size: f32,
        /// Use a PlayCanvas splat-transform .voxel.json (source frame) instead of baking.
        #[arg(long)]
        pc_voxels: Option<PathBuf>,
        /// Object table JSON (world frame).
        #[arg(long)]
        objects: Option<PathBuf>,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Write a twin for another program, by extension: .xml (MuJoCo MJCF),
    /// .usda (OpenUSD physics) or .urdf (the whole scene: room, loose objects,
    /// doors and drawers), .spz or .ply (just the world-frame splats).
    Export {
        bundle: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Verify splat↔voxel registration; exits non-zero on drift.
    Check { bundle: PathBuf },
    /// Set a user override on an object ("this mug is ceramic, 350 g").
    Override {
        bundle: PathBuf,
        /// Object label or numeric id.
        #[arg(long)]
        object: String,
        #[arg(long)]
        mass_kg: Option<f32>,
        #[arg(long)]
        material: Option<String>,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// List a twin's doors and drawers; find them again, or correct them.
    Joints {
        bundle: PathBuf,
        /// Look for doors and drawers (replaces the ones found before; joints
        /// you set yourself stay). Needs the scan's own splats, not a trained look.
        #[arg(long)]
        find: bool,
        /// Correct one: <object id>=slide|hinge_left|hinge_right|fixed (repeatable).
        #[arg(long, value_name = "ID=KIND")]
        set: Vec<String>,
        /// Where to write the changed twin.
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// List a twin's furniture, or rearrange it. Pieces are the numbers
    /// `bonk arrange <bundle>` prints; join parts of one with `+` (3+5).
    /// Everything standing on a piece goes with it, and the floor and wall
    /// it hid are filled in (made up from what surrounds them).
    Arrange {
        bundle: PathBuf,
        /// Move a piece: <parts>=<dx>,<dz>[,<degrees>] (metres, repeatable).
        #[arg(long = "move", value_name = "PARTS=DX,DZ[,DEG]")]
        moves: Vec<String>,
        /// Take a piece away (repeatable).
        #[arg(long, value_name = "PARTS")]
        remove: Vec<String>,
        /// Where to write the changed twin.
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Generate the synthetic desk fixture (source frame) + gravity + objects.
    Fixture {
        /// Output .spz or .ply.
        #[arg(short, long)]
        out: PathBuf,
        /// Fewer splats (for quick tests).
        #[arg(long)]
        small: bool,
    },
    /// Fuse a raw RGB-D capture (.bonkcap from Bonk Scan) into a playable .bonk twin.
    Fuse {
        capture: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// Finest surfel size in metres (near-range; 2× and 4× further away).
        #[arg(long, default_value_t = 0.006)]
        cell: f32,
        #[arg(long, default_value_t = 0.02)]
        voxel_size: f32,
        /// Keep loose things as part of the floor (skip object segmentation).
        #[arg(long)]
        no_segment: bool,
        /// Drop the first N frames (e.g. a start where tracking had not settled).
        #[arg(long, default_value_t = 0)]
        skip_frames: usize,
        /// Fuse at the tracker's poses as recorded (no drift correction).
        #[arg(long)]
        no_align: bool,
        /// Write the drift-correction details (pieces, pairs) as JSON here.
        #[arg(long)]
        refine_log: Option<PathBuf>,
        /// Fuse the drift-correction pieces at this cell (m) instead of
        /// `--cell` (the phone uses 0.012 to save memory).
        #[arg(long)]
        piece_cell: Option<f32>,
        /// Use these splats as the twin's look (e.g. Gaussian splats trained
        /// on `bonk dataset` output, .ply in the capture's frame); geometry,
        /// objects and physics stay the LiDAR's.
        #[arg(long)]
        look: Option<PathBuf>,
        /// With --look: where the look's summed opacity in the 3×3×3 voxels
        /// around a scan splat is below this, the scan splat fills in (0 = never).
        #[arg(long, default_value_t = bonk_scene::LOOK_FILL)]
        fill: f32,
    },
    /// Export a raw capture as a Gaussian-splat training set (Nerfstudio
    /// layout: transforms.json, images/, points.ply), e.g. for Brush:
    /// drift-corrected poses, the sharpest frames, LiDAR points to start from.
    Dataset {
        capture: PathBuf,
        /// Output folder.
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 0.006)]
        cell: f32,
        /// Images to keep (the sharpest of each stretch of the scan).
        #[arg(long, default_value_t = 400)]
        max_images: usize,
        /// Starting points to keep.
        #[arg(long, default_value_t = 300_000)]
        max_points: usize,
    },
    /// Record a synthetic LiDAR scan of the desk fixture as a .bonkcap (for demos and tests).
    ScanFixture {
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 36)]
        frames: usize,
        /// Scan the messy room (socks, a shoe and a ball on the floor).
        #[arg(long, conflicts_with = "kitchen")]
        clutter: bool,
        /// Scan a run of kitchen cupboards (two doors, three drawers).
        #[arg(long)]
        kitchen: bool,
        /// Scan a living room (sofa, bookshelf, coffee table).
        #[arg(long, conflicts_with_all = ["clutter", "kitchen"])]
        lounge: bool,
    },
    /// Headless simulation server: JSON lines on stdin/stdout (see python/bonk_sim.py).
    Sim {
        /// "room" (synthetic phone scan of the messy room), "desk", or a .bonk file.
        #[arg(default_value = "room")]
        scene: String,
    },
    /// Experiments: run many trials, get chances, ranges and what they hang on.
    Lab {
        #[command(subcommand)]
        what: lab::What,
    },
    /// Headless benchmarks.
    Bench {
        #[command(subcommand)]
        which: bench::Which,
    },
    /// Serve a directory (default: web/) on 127.0.0.1 only. Nothing leaves this machine.
    Serve {
        #[arg(default_value = "web")]
        dir: PathBuf,
        #[arg(long, default_value_t = 8787)]
        port: u16,
    },
}

type Result<T> = std::result::Result<T, String>;

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn ext(path: &Path) -> String {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".voxel.json") {
        return "voxel.json".into();
    }
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

pub fn load_splats(path: &Path) -> Result<bonk_scene::SplatCloud> {
    let bytes = read(path)?;
    match ext(path).as_str() {
        "spz" => spz::read(&bytes).map_err(|e| e.to_string()),
        "ply" => ply::read(&bytes),
        e => Err(format!("unsupported splat format .{e} (use .spz or .ply)")),
    }
}

fn load_pc_voxels(path: &Path) -> Result<bonk_scene::VoxelGrid> {
    let json = String::from_utf8(read(path)?).map_err(|_| "voxel.json is not utf-8".to_string())?;
    let bin_path = PathBuf::from(path.to_string_lossy().replace(".voxel.json", ".voxel.bin"));
    let engine = voxel::read_playcanvas(&json, &read(&bin_path)?)?;
    Ok(voxel::playcanvas_to_data_frame(&engine))
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode> {
    match cli.cmd {
        Cmd::Inspect { file, json } => inspect(&file, json)?,
        Cmd::Import {
            splats,
            up,
            gravity,
            voxel_size,
            pc_voxels,
            objects,
            out,
        } => {
            let gravity =
                match (up, gravity) {
                    (Some(axis), None) => GravityFrame::from_up_axis(&axis)?,
                    (None, Some(g)) => serde_json::from_slice(&read(&g)?)
                        .map_err(|e| format!("gravity json: {e}"))?,
                    _ => return Err(
                        "gravity is required: pass --up <axis> or --gravity <file> (never guessed)"
                            .into(),
                    ),
                };
            let source = load_splats(&splats)?;
            let mut scene = Scene::from_source(source, gravity).map_err(|e| e.to_string())?;
            if let Some(o) = objects {
                let list: Vec<SceneObject> =
                    serde_json::from_slice(&read(&o)?).map_err(|e| format!("objects json: {e}"))?;
                scene.objects = list;
                scene.assign_object_ids_by_bounds();
            }
            match pc_voxels {
                Some(p) => {
                    let grid = load_pc_voxels(&p)?;
                    let prov = VoxelProvenance::Imported {
                        tool: "playcanvas/splat-transform".into(),
                        note: p
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                    };
                    scene
                        .attach_source_voxels(&grid, prov)
                        .map_err(|e| e.to_string())?;
                }
                None => scene
                    .bake_voxels(VoxelizeParams {
                        voxel_size,
                        ..Default::default()
                    })
                    .map_err(|e| e.to_string())?,
            }
            let thresholds = imported_thresholds(&scene);
            let report = registration::check(&scene, &thresholds).map_err(|e| e.to_string())?;
            if !report.passed {
                return Err(format!(
                    "refusing to write {}: {}",
                    out.display(),
                    report.reason.unwrap_or_default()
                ));
            }
            // Materials and masses need the voxel field, so they come last.
            bonk_material::estimate_all(&mut scene);
            write(&out, &bundle::write(&scene).map_err(|e| e.to_string())?)?;
            eprintln!(
                "wrote {} ({} splats, {} solid voxels, registration {:.1}% / {:.1}%)",
                out.display(),
                scene.splats.len(),
                scene.voxels.as_ref().map_or(0, |v| v.grid.count()),
                report.coverage_strict * 100.0,
                report.coverage_near * 100.0
            );
        }
        Cmd::Export { bundle: b, out } => {
            let scene = bundle::read(&read(&b)?).map_err(|e| e.to_string())?;
            let bytes = match ext(&out).as_str() {
                "spz" => spz::write(&scene.splats, spz::WriteOptions::default())
                    .map_err(|e| e.to_string())?,
                "ply" => ply::write(&scene.splats)?,
                e => {
                    let format = bonk_physics::export::Format::from_name(e)
                        .ok_or_else(|| format!("unsupported output .{e}"))?;
                    let name = out.file_stem().unwrap_or_default().to_string_lossy();
                    bonk_physics::export::export(&scene, &name, format)?.into_bytes()
                }
            };
            write(&out, &bytes)?;
        }
        Cmd::Check { bundle: b } => {
            let scene = bundle::read_unchecked(&read(&b)?).map_err(|e| e.to_string())?;
            let report = registration::check(&scene, &imported_thresholds(&scene))
                .map_err(|e| e.to_string())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_default()
            );
            if !report.passed {
                return Ok(ExitCode::FAILURE);
            }
        }
        Cmd::Override {
            bundle: b,
            object,
            mass_kg,
            material,
            out,
        } => {
            let mut scene = bundle::read(&read(&b)?).map_err(|e| e.to_string())?;
            let id = scene
                .objects
                .iter()
                .find(|o| o.label == object || o.id.to_string() == object)
                .map(|o| o.id)
                .ok_or_else(|| format!("no object {object:?}"))?;
            bonk_material::apply_override(
                &mut scene,
                id,
                &bonk_material::Override { material, mass_kg },
            )?;
            write(&out, &bundle::write(&scene).map_err(|e| e.to_string())?)?;
        }
        Cmd::Joints {
            bundle: b,
            find,
            set,
            out,
        } => {
            let mut scene = bundle::read(&read(&b)?).map_err(|e| e.to_string())?;
            if find {
                if matches!(
                    scene.voxels.as_ref().map(|v| &v.provenance),
                    Some(VoxelProvenance::Scan { .. })
                ) {
                    return Err(
                        "this twin has a trained look; find joints on the scan itself (bonk fuse)"
                            .into(),
                    );
                }
                scene.find_joints().map_err(|e| e.to_string())?;
                bonk_material::estimate_all(&mut scene);
            }
            for s in &set {
                let (id, kind) = s
                    .split_once('=')
                    .ok_or_else(|| format!("--set {s}: expected ID=KIND"))?;
                let id = id.parse().map_err(|_| format!("--set {s}: bad id"))?;
                let kind = match kind {
                    "fixed" => None,
                    k => Some(serde_json::from_value(serde_json::Value::from(k)).map_err(
                        |_| format!("--set {s}: use slide, hinge_left, hinge_right or fixed"),
                    )?),
                };
                scene.set_joint(id, kind).map_err(|e| e.to_string())?;
            }
            for o in &scene.objects {
                let Some(j) = &o.joint else { continue };
                println!(
                    "#{:<3} {:<11} {:.0}×{:.0} cm at [{:.2}, {:.2}, {:.2}]{}{}",
                    o.id,
                    joint_name(j.kind),
                    j.width * 100.0,
                    j.height * 100.0,
                    j.center[0],
                    j.center[1],
                    j.center[2],
                    match &j.handle {
                        Some(h) if h.size[0] > h.size[1] => ", bar handle across",
                        Some(_) => ", bar handle upright",
                        None => ", no handle seen",
                    },
                    o.effective_mass().map_or(String::new(), |m| format!(
                        ", {:.1} kg ±{:.1}",
                        m.mean, m.std
                    )),
                );
            }
            match out {
                Some(out) => write(&out, &bundle::write(&scene).map_err(|e| e.to_string())?)?,
                None if find || !set.is_empty() => {
                    eprintln!("nothing written (pass -o to keep the changes)")
                }
                None => {}
            }
        }
        Cmd::Fixture { out, small } => {
            let f = fixture::desk(if small {
                fixture::DeskOptions::small()
            } else {
                fixture::DeskOptions::full()
            });
            let bytes = match ext(&out).as_str() {
                "spz" => spz::write(&f.splats_source, spz::WriteOptions::default())
                    .map_err(|e| e.to_string())?,
                "ply" => ply::write(&f.splats_source)?,
                e => return Err(format!("unsupported output .{e}")),
            };
            write(&out, &bytes)?;
            let stem = out.with_extension("");
            let gpath = PathBuf::from(format!("{}.gravity.json", stem.display()));
            let opath = PathBuf::from(format!("{}.objects.json", stem.display()));
            write(
                &gpath,
                serde_json::to_string_pretty(&f.gravity)
                    .unwrap_or_default()
                    .as_bytes(),
            )?;
            write(
                &opath,
                serde_json::to_string_pretty(&f.objects)
                    .unwrap_or_default()
                    .as_bytes(),
            )?;
            eprintln!(
                "wrote {} ({} splats), {}, {}",
                out.display(),
                f.splats_source.len(),
                gpath.display(),
                opath.display()
            );
        }
        Cmd::Fuse {
            capture,
            out,
            cell,
            voxel_size,
            no_segment,
            skip_frames,
            no_align,
            refine_log,
            piece_cell,
            look,
            fill,
        } => {
            let cap = bonk_scene::capture::Capture::read(&read(&capture)?)?;
            let params = bonk_scene::fuse::FuseParams {
                cell,
                ..Default::default()
            };
            let settled = cap.settled_start();
            if settled > skip_frames {
                eprintln!(
                    "tracking snapped at frame {settled}: dropping the {settled} frames before it"
                );
            }
            let first = skip_frames.max(settled);
            let map = if no_align {
                let mut map = bonk_scene::fuse::SurfelMap::new(params);
                for f in cap.frames.iter().skip(first) {
                    map.integrate(f)?;
                }
                map
            } else {
                let (map, r) = bonk_scene::refine::fuse_capture_with(
                    &cap,
                    params,
                    first,
                    piece_cell.unwrap_or(cell),
                );
                if let Some(path) = &refine_log {
                    write(
                        path,
                        &serde_json::to_vec_pretty(&r).map_err(|e| e.to_string())?,
                    )?;
                }
                eprintln!(
                    "drift correction: {} pieces, {} of {} overlapping pairs measured, {} kept",
                    r.pieces, r.pairs_measured, r.pairs_tried, r.pairs_kept
                );
                for (t0, t1, yaw, t) in r
                    .corrections
                    .iter()
                    .filter(|c| c.2.abs() > 0.05 || c.3 > 0.005)
                {
                    eprintln!("  {t0:7.1}–{t1:7.1} s: {yaw:+.2}° {:.3} m", t);
                }
                map
            };
            let st = map.stats();
            let map_frames = st.frames;
            let mut scene =
                Scene::from_source(map.to_splats(), cap.gravity).map_err(|e| e.to_string())?;
            scene
                .bake_voxels(VoxelizeParams {
                    voxel_size,
                    ..Default::default()
                })
                .map_err(|e| e.to_string())?;
            let report =
                registration::check(&scene, &Thresholds::default()).map_err(|e| e.to_string())?;
            if !report.passed {
                return Err(report.reason.unwrap_or_default());
            }
            if !no_segment {
                // Bonk Scan saves ARKit's scene labels next to the capture.
                let sidecar = capture.with_extension("semantic");
                let semantics = match std::fs::read(&sidecar) {
                    Ok(b) => {
                        let s = bonk_scene::semantic::SemanticPoints::read(&b)?;
                        let mut by = [0usize; 8];
                        for (_, c) in &s.points {
                            by[(*c as usize).min(7)] += 1;
                        }
                        let parts: Vec<String> = (0..8u8)
                            .filter(|&c| by[c as usize] > 0)
                            .map(|c| {
                                format!(
                                    "{} {}",
                                    by[c as usize],
                                    bonk_scene::semantic::class_name(c)
                                )
                            })
                            .collect();
                        eprintln!("scene labels ({}): {}", sidecar.display(), parts.join(", "));
                        Some(s)
                    }
                    Err(_) => None,
                };
                scene
                    .segment_objects_with(
                        &bonk_scene::segment::SegmentParams::default(),
                        semantics.as_ref(),
                    )
                    .map_err(|e| e.to_string())?;
                scene.find_joints().map_err(|e| e.to_string())?;
                // python/label_scan.py saves what the photos show next to it.
                let sidecar = capture.with_extension("things");
                if let Ok(b) = std::fs::read(&sidecar) {
                    let things = bonk_scene::things::Things::read(&b)?;
                    let (named, dropped) =
                        scene.name_objects(&things).map_err(|e| e.to_string())?;
                    eprintln!(
                        "photo labels ({}): {named} things named, {dropped} lumps dropped",
                        sidecar.display()
                    );
                }
                bonk_material::estimate_all(&mut scene);
            }
            if let Some(path) = &look {
                let mut splats = load_splats(path)?;
                splats.transform(scene.gravity.world_from_source(), [0.0; 3]);
                let n = splats.len();
                let name = path
                    .file_name()
                    .map_or(String::new(), |f| f.to_string_lossy().into_owned());
                let (kept, filled) = scene
                    .replace_look(splats, &name, fill)
                    .map_err(|e| e.to_string())?;
                let owned = scene
                    .object_ids
                    .as_ref()
                    .map_or(0, |ids| ids.iter().filter(|&&i| i != 0).count());
                eprintln!(
                    "look: {kept} of {n} splats from {} lie on the measured geometry, {filled} scan splats fill where it is thin ({owned} on objects)",
                    path.display()
                );
                // Never write a twin the player would refuse.
                let report = registration::check(&scene, &Thresholds::default())
                    .map_err(|e| e.to_string())?;
                if !report.passed {
                    return Err(format!(
                        "the look does not register with the scan: {}",
                        report.reason.unwrap_or_default()
                    ));
                }
            }
            write(&out, &bundle::write(&scene).map_err(|e| e.to_string())?)?;
            eprintln!(
                "fused {} of {} frames from {:?} → {} surfels, {} solid voxels, {} objects → {}",
                map_frames,
                cap.frames.len(),
                cap.device,
                scene.splats.len(),
                scene.voxels.as_ref().map_or(0, |v| v.grid.count()),
                scene.objects.len(),
                out.display()
            );
            for o in &scene.objects {
                let m = o.effective_mass().map_or(String::new(), |m| {
                    format!(" {:.0} g ±{:.0}", m.mean * 1000.0, m.std * 1000.0)
                });
                let (lo, hi) = (o.bounds.min, o.bounds.max);
                let c = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
                let size = [0, 1, 2].map(|k| ((hi[k] - lo[k]) * 100.0).round() as i32);
                eprintln!(
                    "  #{:<3} {:<8} centre [{:.2}, {:.2}, {:.2}] size {}×{}×{} cm, {} voxels{m}",
                    o.id,
                    o.label,
                    c[0],
                    c[1],
                    c[2],
                    size[0],
                    size[1],
                    size[2],
                    o.voxels.len()
                );
            }
        }
        Cmd::Dataset {
            capture,
            out,
            cell,
            max_images,
            max_points,
        } => {
            let cap = bonk_scene::capture::Capture::read(&read(&capture)?)?;
            // Bonk Scan keeps full-resolution photos next to the capture.
            let photo_bytes = std::fs::read(capture.with_extension("photos")).ok();
            let photos = photo_bytes
                .as_deref()
                .map(dataset::read_photos)
                .transpose()?;
            let r = dataset::export(&cap, photos.as_deref(), &out, cell, max_images, max_points)?;
            eprintln!(
                "wrote {}: {} {} images (of {} usable frames), {} starting points",
                out.display(),
                r.images,
                if r.full_res {
                    "full-resolution"
                } else {
                    "capture-resolution"
                },
                r.candidates,
                r.points
            );
        }
        Cmd::ScanFixture {
            out,
            frames,
            clutter,
            kitchen,
            lounge,
        } => {
            let f = if kitchen {
                fixture::kitchen()
            } else if lounge {
                fixture::lounge()
            } else {
                fixture::desk(if clutter {
                    fixture::DeskOptions::cluttered()
                } else {
                    fixture::DeskOptions::full()
                })
            };
            let truth =
                Scene::from_source(f.splats_source, f.gravity).map_err(|e| e.to_string())?;
            let cap = if lounge {
                fixture::scan_lounge(&truth.splats, frames, 1.0)
            } else {
                fixture::scan(&truth.splats, frames, 1.0)
            };
            write(&out, &cap.write()?)?;
            eprintln!(
                "wrote {} ({} synthetic LiDAR frames)",
                out.display(),
                cap.frames.len()
            );
        }
        Cmd::Arrange {
            bundle,
            moves,
            remove,
            out,
        } => {
            let mut scene = bundle::read(&read(&bundle)?).map_err(|e| e.to_string())?;
            let layout = bonk_scene::arrange::Layout::new(&scene).map_err(|e| e.to_string())?;
            if moves.is_empty() && remove.is_empty() {
                for p in &layout.parts {
                    let s = [0, 1, 2].map(|a| p.max[a] - p.min[a]);
                    let named = scene.objects.iter().find(|o| o.id == p.object);
                    println!(
                        "{:3}  {:.2} × {:.2} m, {:.2} m high, {:.2} m², around [{:.2}, {:.2}]{}",
                        p.id,
                        s[0],
                        s[2],
                        p.height,
                        p.area,
                        0.5 * (p.min[0] + p.max[0]),
                        0.5 * (p.min[2] + p.max[2]),
                        named.map_or(String::new(), |o| format!("  {}", o.label)),
                    );
                }
                return Ok(ExitCode::SUCCESS);
            }
            let out = out.ok_or("say where to write the result: -o <file>")?;
            let mut pieces = Vec::new();
            for m in &moves {
                let (which, to) = m
                    .split_once('=')
                    .ok_or_else(|| format!("{m:?}: expected <parts>=<dx>,<dz>[,<degrees>]"))?;
                let to = to
                    .split(',')
                    .map(|v| v.trim().parse::<f32>().map_err(|e| format!("{m:?}: {e}")))
                    .collect::<Result<Vec<_>>>()?;
                let (d, turn) = match to[..] {
                    [x, z] => ([x, z], 0.0),
                    [x, z, deg] => ([x, z], deg.to_radians()),
                    _ => return Err(format!("{m:?}: expected dx,dz or dx,dz,degrees")),
                };
                let piece = scene
                    .lift(&layout, &parts(which)?)
                    .map_err(|e| e.to_string())?;
                pieces.push((piece, d, turn));
            }
            for r in &remove {
                scene.lift(&layout, &parts(r)?).map_err(|e| e.to_string())?;
            }
            for (piece, d, turn) in pieces {
                scene.place(piece, d, turn).map_err(|e| e.to_string())?;
            }
            scene.restamp().map_err(|e| e.to_string())?;
            write(&out, &bundle::write(&scene).map_err(|e| e.to_string())?)?;
            eprintln!("wrote {}", out.display());
        }
        Cmd::Sim { scene } => sim::serve(&scene)?,
        Cmd::Lab { what } => {
            if !lab::command(what)? {
                return Ok(ExitCode::FAILURE);
            }
        }
        Cmd::Bench { which } => bench::run(which)?,
        Cmd::Serve { dir, port } => serve::serve(&dir, port)?,
    }
    Ok(ExitCode::SUCCESS)
}

/// `3+5` → parts 3 and 5.
fn parts(text: &str) -> Result<bonk_scene::arrange::Selection> {
    let number = |p: &str| {
        p.trim()
            .parse::<u16>()
            .map_err(|_| format!("{text:?}: expected part numbers like 3 or 3+5"))
    };
    let parts = text.split('+').map(number).collect::<Result<_>>()?;
    Ok(bonk_scene::arrange::Selection {
        parts,
        objects: vec![],
    })
}

fn joint_name(k: bonk_scene::JointKind) -> &'static str {
    match k {
        bonk_scene::JointKind::Slide => "slide",
        bonk_scene::JointKind::HingeLeft => "hinge_left",
        bonk_scene::JointKind::HingeRight => "hinge_right",
    }
}

/// Imported fields (e.g. PlayCanvas, with their own opacity threshold and
/// fill passes) are held to the near-coverage bar only.
fn imported_thresholds(scene: &Scene) -> Thresholds {
    match scene.voxels.as_ref().map(|v| &v.provenance) {
        Some(VoxelProvenance::Imported { .. }) => Thresholds {
            min_coverage_strict: 0.0,
            ..Default::default()
        },
        _ => Thresholds::default(),
    }
}

fn inspect(path: &Path, json: bool) -> Result<()> {
    let bytes = read(path)?;
    let value = match ext(path).as_str() {
        "bonk" => {
            let scene = bundle::read_unchecked(&bytes).map_err(|e| e.to_string())?;
            let report = registration::check(&scene, &imported_thresholds(&scene)).ok();
            let objects: Vec<_> = scene
                .objects
                .iter()
                .map(|o| {
                    let material = o.material.and_then(|i| scene.materials.get(i));
                    serde_json::json!({
                        "id": o.id,
                        "label": o.label,
                        "movable": o.movable,
                        "joint": o.joint,
                        "material": material.map(|m| &m.name),
                        "material_source": material.map(|m| &m.source),
                        "mass_kg": o.mass_kg,
                        "mass_override_kg": o.mass_override_kg,
                    })
                })
                .collect();
            serde_json::json!({
                "file": path.display().to_string(),
                "kind": "bonk bundle",
                "bytes": bytes.len(),
                "stats": scene.stats(),
                "objects": objects,
                "registration": report,
            })
        }
        "spz" => {
            let h = spz::read_header(&bytes).map_err(|e| e.to_string())?;
            let c = spz::read(&bytes).map_err(|e| e.to_string())?;
            let b = c.bounds();
            serde_json::json!({
                "file": path.display().to_string(), "kind": "spz", "version": h.version, "bytes": bytes.len(),
                "splats": h.num_points, "sh_degree": h.sh_degree, "fractional_bits": h.fractional_bits,
                "antialiased": c.antialiased, "bounds_min": b.min, "bounds_max": b.max,
            })
        }
        "ply" => {
            let c = ply::read(&bytes)?;
            let b = c.bounds();
            serde_json::json!({
                "file": path.display().to_string(), "kind": "ply", "bytes": bytes.len(),
                "splats": c.len(), "sh_degree": c.sh_degree, "bounds_min": b.min, "bounds_max": b.max,
            })
        }
        "voxel.json" => {
            let g = load_pc_voxels(path)?;
            serde_json::json!({
                "file": path.display().to_string(), "kind": "playcanvas voxel octree",
                "origin": g.origin, "voxel_size": g.voxel_size, "dims": g.dims, "occupied": g.count(),
            })
        }
        e => return Err(format!("don't know how to inspect .{e}")),
    };
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&value).unwrap_or_default()
        );
    } else {
        print_text(&value, 0);
    }
    Ok(())
}

fn print_text(v: &serde_json::Value, indent: usize) {
    let pad = "  ".repeat(indent);
    match v {
        serde_json::Value::Object(map) => {
            for (k, val) in map {
                match val {
                    serde_json::Value::Object(_) => {
                        println!("{pad}{k}:");
                        print_text(val, indent + 1);
                    }
                    serde_json::Value::Array(items) if items.iter().any(|i| i.is_object()) => {
                        println!("{pad}{k}:");
                        for item in items {
                            println!("{pad}  -");
                            print_text(item, indent + 2);
                        }
                    }
                    _ => println!("{pad}{k}: {val}"),
                }
            }
        }
        other => println!("{pad}{other}"),
    }
}
