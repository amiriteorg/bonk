//! `bonk sim`: a headless simulation server speaking JSON lines on
//! stdin/stdout, so any language (Python, Julia, a ROS node…) can run
//! robotics experiments in a scanned twin. One request per line, one reply
//! per line. Nothing is opened on the network.
//!
//! Requests (`op`):
//! - `reset` `{scene: "room"|"kitchen"|"desk"|"<path>.bonk", segment?: bool}`
//! - `add_robot` `{kind: "rover"|"arm"|"drone"|"urdf", urdf?: text, at: [x, z], yaw?: rad}` → `{robot}`
//! - `step` `{n?: steps (120 Hz), actions?: {"<robot>": RobotAction}}` → `{time, obs: [RobotObs…]}`
//! - `obs` `{robot}` → `{obs}`
//! - `spawn` `{shape: "ball"|"box", at: [x,y,z], size?: m, velocity?: [..], material?: name}` → `{body}`
//! - `open` `{object, amount?: 0..1}`: move a door or drawer (default 1, open)
//! - `objects` → scanned objects with their current positions, doors and
//!   drawers with how far they stand open
//! - `info` → robots, joints, scene stats
//! - `quit`

use std::io::{BufRead, Write};

use bonk_physics::robot::{RobotAction, builtin};
use bonk_physics::{BodySpec, PhysicsScene, STEP_DT, SimMaterial};
use bonk_scene::{Scene, VoxelizeParams, bundle, fixture};
use serde_json::{Value, json};

struct Sim {
    scene: Scene,
    world: PhysicsScene,
    time: f64,
}

pub(crate) fn load_scene(name: &str, segment: bool) -> Result<Scene, String> {
    let mut scene = match name {
        "desk" => {
            let f = fixture::desk(fixture::DeskOptions::full());
            let mut s =
                Scene::from_source(f.splats_source, f.gravity).map_err(|e| e.to_string())?;
            s.bake_voxels(VoxelizeParams::default())
                .map_err(|e| e.to_string())?;
            s
        }
        "room" | "kitchen" => {
            // The place as a phone would capture it: synthetic LiDAR → fusion.
            let f = if name == "room" {
                fixture::desk(fixture::DeskOptions::cluttered())
            } else {
                fixture::kitchen()
            };
            let truth =
                Scene::from_source(f.splats_source, f.gravity).map_err(|e| e.to_string())?;
            let cap = fixture::scan(&truth.splats, 48, 1.0);
            let mut map = bonk_scene::fuse::SurfelMap::new(Default::default());
            for fr in &cap.frames {
                map.integrate(fr)?;
            }
            map.flush();
            let mut s =
                Scene::from_source(map.to_splats(), cap.gravity).map_err(|e| e.to_string())?;
            s.bake_voxels(VoxelizeParams::default())
                .map_err(|e| e.to_string())?;
            s
        }
        path => bundle::read(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
            .map_err(|e| e.to_string())?,
    };
    let has_segments = scene.objects.iter().any(|o| !o.voxels.is_empty());
    if segment && !has_segments {
        scene
            .segment_objects(&bonk_scene::segment::SegmentParams::default())
            .map_err(|e| e.to_string())?;
        scene.find_joints().map_err(|e| e.to_string())?;
        bonk_material::estimate_all(&mut scene);
    }
    Ok(scene)
}

fn world_for(scene: &Scene) -> Result<PhysicsScene, String> {
    if scene.objects.iter().any(|o| o.has_body()) {
        Ok(PhysicsScene::from_scene(scene)?.0)
    } else {
        let v = scene.voxels.as_ref().ok_or("scene has no voxel field")?;
        Ok(PhysicsScene::new(
            &v.grid,
            scene.gravity.magnitude,
            SimMaterial::named("wood"),
        ))
    }
}

fn arr3(v: &Value, key: &str) -> Result<[f32; 3], String> {
    let a = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or(format!("{key} must be [x, y, z]"))?;
    if a.len() != 3 {
        return Err(format!("{key} must have 3 numbers"));
    }
    Ok([0, 1, 2].map(|i| a[i].as_f64().unwrap_or(0.0) as f32))
}

impl Sim {
    fn handle(&mut self, req: &Value) -> Result<Value, String> {
        let op = req.get("op").and_then(Value::as_str).ok_or("missing op")?;
        match op {
            "reset" => {
                let name = req.get("scene").and_then(Value::as_str).unwrap_or("room");
                let segment = req.get("segment").and_then(Value::as_bool).unwrap_or(true);
                self.scene = load_scene(name, segment)?;
                self.world = world_for(&self.scene)?;
                self.time = 0.0;
                Ok(
                    json!({"scene": name, "objects": self.scene.objects.len(), "splats": self.scene.splats.len()}),
                )
            }
            "add_robot" => {
                let kind = req.get("kind").and_then(Value::as_str).unwrap_or("rover");
                let urdf = if kind == "urdf" {
                    req.get("urdf")
                        .and_then(Value::as_str)
                        .ok_or("kind urdf needs urdf text")?
                        .to_string()
                } else {
                    builtin(kind)
                        .ok_or(format!("unknown robot {kind}"))?
                        .to_string()
                };
                let at = req
                    .get("at")
                    .and_then(Value::as_array)
                    .ok_or("at must be [x, z]")?;
                let (x, z) = (
                    at.first().and_then(Value::as_f64).unwrap_or(0.0),
                    at.get(1).and_then(Value::as_f64).unwrap_or(0.0),
                );
                let yaw = req.get("yaw").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                let top = self.scene.splats.bounds().max[1] + 0.5;
                let id = self
                    .world
                    .add_robot(&urdf, kind, [x as f32, top, z as f32], yaw)?;
                Ok(json!({"robot": id, "obs": self.world.robot_obs(id)?}))
            }
            "step" => {
                let n = req
                    .get("n")
                    .and_then(Value::as_u64)
                    .unwrap_or(1)
                    .clamp(1, 120 * 60) as usize;
                if let Some(actions) = req.get("actions").and_then(Value::as_object) {
                    for (k, a) in actions {
                        let id: usize = k
                            .parse()
                            .map_err(|_| format!("robot key {k:?} must be an index"))?;
                        let a: RobotAction = serde_json::from_value(a.clone())
                            .map_err(|e| format!("action for {k}: {e}"))?;
                        self.world.robot_act(id, &a)?;
                    }
                }
                for _ in 0..n {
                    self.world.step();
                }
                self.time += n as f64 * STEP_DT as f64;
                let obs = (0..self.world.robot_count())
                    .map(|i| self.world.robot_obs(i))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(json!({"time": self.time, "obs": obs}))
            }
            "obs" => {
                let id = req.get("robot").and_then(Value::as_u64).unwrap_or(0) as usize;
                Ok(json!({"obs": self.world.robot_obs(id)?}))
            }
            "spawn" => {
                let at = arr3(req, "at")?;
                let size = req.get("size").and_then(Value::as_f64).unwrap_or(0.03) as f32;
                let material = SimMaterial::named(
                    req.get("material")
                        .and_then(Value::as_str)
                        .unwrap_or("rubber"),
                );
                let mut spec = match req.get("shape").and_then(Value::as_str).unwrap_or("ball") {
                    "box" => BodySpec::cuboid(at, [size; 3], material),
                    _ => BodySpec::ball(at, size, material),
                };
                if req.get("velocity").is_some() {
                    spec.linvel = arr3(req, "velocity")?;
                }
                Ok(json!({"body": self.world.spawn(&spec)}))
            }
            "open" => {
                let id = req
                    .get("object")
                    .and_then(Value::as_u64)
                    .and_then(|id| u16::try_from(id).ok())
                    .ok_or("open needs an object id")?;
                let amount = req.get("amount").and_then(Value::as_f64).unwrap_or(1.0);
                self.world.set_open(id, amount as f32)?;
                Ok(json!({}))
            }
            "objects" => {
                let mut bones = Vec::new();
                self.world.write_bones(&mut bones);
                let objects: Vec<Value> = self
                    .scene
                    .objects
                    .iter()
                    .map(|o| {
                        let b = self.world.object_bones(o.id);
                        let pos = b.first().map(|&i| self.world.bone_position(i));
                        json!({"id": o.id, "label": o.label, "position": pos, "rest_bounds": o.bounds, "mass_kg": o.effective_mass(),
                               "joint": o.joint, "open": self.world.openness(o.id)})
                    })
                    .collect();
                Ok(json!({"objects": objects}))
            }
            "info" => {
                let robots: Vec<Value> = (0..self.world.robot_count())
                    .map(|i| {
                        let r = self.world.robot(i).map(|r| (r.name.clone(), r.kind.clone())).unwrap_or_default();
                        json!({"robot": i, "name": r.0, "kind": r.1, "links": self.world.robot_links(i),
                               "joints": self.world.robot_joints(i), "mass_kg": self.world.robot_total_mass(i)})
                    })
                    .collect();
                Ok(
                    json!({"time": self.time, "step_dt": STEP_DT, "robots": robots, "bounds": self.scene.splats.bounds().min.iter().chain(&self.scene.splats.bounds().max).collect::<Vec<_>>()}),
                )
            }
            other => Err(format!("unknown op {other:?}")),
        }
    }
}

pub fn serve(scene: &str) -> Result<(), String> {
    let s = load_scene(scene, true)?;
    let world = world_for(&s)?;
    let mut sim = Sim {
        scene: s,
        world,
        time: 0.0,
    };
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    let hello =
        json!({"ok": true, "bonk": env!("CARGO_PKG_VERSION"), "scene": scene, "step_dt": STEP_DT});
    writeln!(out, "{hello}").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Err(e) => json!({"ok": false, "error": format!("bad json: {e}")}),
            Ok(req) if req.get("op").and_then(Value::as_str) == Some("quit") => {
                writeln!(out, "{}", json!({"ok": true})).map_err(|e| e.to_string())?;
                break;
            }
            Ok(req) => match sim.handle(&req) {
                Ok(mut v) => {
                    v["ok"] = json!(true);
                    v
                }
                Err(e) => json!({"ok": false, "error": e}),
            },
        };
        writeln!(out, "{reply}").map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
