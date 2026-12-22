//! # bonk-web
//!
//! The WASM side of the playground. JavaScript owns the GPU and input; this
//! crate owns everything with physical meaning: parsing scenes, the gravity
//! frame, voxel baking, registration and the rigid-body world.
//!
//! Data never leaves the page: files arrive as bytes from a local file picker
//! or the local server, and `export_bundle` hands bytes back for a local save.

use bonk_physics::fronts::FrontPart;
use bonk_physics::{BodySpec, PhysicsScene, SimMaterial};
use bonk_scene::LabelSource;
use bonk_scene::arrange::{Layout, Piece, Selection};
use bonk_scene::capture::{Capture, Frame, Intrinsics};
use bonk_scene::facing::Facing;
use bonk_scene::fuse::{FuseParams, SurfelMap};
use bonk_scene::math::{add, quat_from_axis_angle, quat_rotate, scale, sub};
use bonk_scene::registration::{self, Thresholds};
use bonk_scene::{
    Aabb, GravityFrame, JointKind, Scene, SplatCloud, VoxelGrid, VoxelProvenance, VoxelizeParams,
    bundle, ply, spz,
};
use wasm_bindgen::prelude::*;

mod lab;

/// Floats per splat in [`Playground::splat_buffer`] (as u32 words).
pub const SPLAT_WORDS: usize = 12;

#[wasm_bindgen]
pub struct Playground {
    /// Splats as loaded, before gravity is known (source frame).
    source: Option<SplatCloud>,
    /// Coarse grid in the source frame, only for picking floor points.
    source_pick: Option<VoxelGrid>,
    scene: Option<Scene>,
    physics: Option<PhysicsScene>,
    accumulator: f32,
    instances: Vec<f32>,
    voxel_size: f32,
    /// Keyframe poses from a live scan (for classifier crops).
    views: Vec<View>,
    autopilots: Vec<Autopilot>,
    sim_time: f32,
    /// Lamps put into the scan, and the light they give each splat.
    lamps: Vec<[f32; 3]>,
    light: Vec<u32>,
    arranging: Option<Arranging>,
    /// Look past walls and ceiling seen from behind, as into a doll's house.
    inside: bool,
    facing: Option<Facing>,
}

/// The room while it is being rearranged. Physics is off meanwhile.
struct Arranging {
    layout: Layout,
    selection: Selection,
    /// Per splat shown: bone 1 for what is selected.
    bones: Vec<u32>,
    /// Bounds of the selection where it was scanned.
    bounds: Aabb,
    held: Option<Held>,
    /// The scene before each edit, latest last.
    undo: Vec<Scene>,
    changed: bool,
}

/// A piece out of the scene, not yet put down.
struct Held {
    piece: Piece,
    /// Room and piece together, for drawing.
    shown: SplatCloud,
    offset: [f32; 2],
    yaw: f32,
}

/// Edits that can be taken back (each keeps a copy of the scene).
const UNDO: usize = 3;

#[derive(Debug, Clone, Copy)]
struct View {
    id: u32,
    pose: [f32; 16],
    k: Intrinsics,
    width: u32,
    height: u32,
}

/// The view that sees `b` largest and most centred, and `b`'s projected box.
fn best_view(views: &[View], b: &bonk_scene::object::AabbDto) -> Option<(u32, [f32; 4])> {
    let mut best: Option<(f32, u32, [f32; 4])> = None;
    for v in views {
        let m = &v.pose;
        let eye = [m[12], m[13], m[14]];
        let (right, up, back) = ([m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]);
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        let mut ok = true;
        for c in 0..8 {
            let p = [0, 1, 2].map(|i| {
                if (c >> i) & 1 == 0 {
                    b.min[i]
                } else {
                    b.max[i]
                }
            });
            let d = bonk_scene::math::sub(p, eye);
            let (x, y, z) = (
                bonk_scene::math::dot(d, right),
                bonk_scene::math::dot(d, up),
                -bonk_scene::math::dot(d, back),
            );
            if z < 0.1 {
                ok = false;
                break;
            }
            let u = (x / z * v.k.fx + v.k.cx) / v.width as f32;
            let w = (-y / z * v.k.fy + v.k.cy) / v.height as f32;
            lo = [lo[0].min(u), lo[1].min(w)];
            hi = [hi[0].max(u), hi[1].max(w)];
        }
        if !ok || lo[0] < -0.05 || lo[1] < -0.05 || hi[0] > 1.05 || hi[1] > 1.05 {
            continue;
        }
        let area = (hi[0] - lo[0]) * (hi[1] - lo[1]);
        let centre = ((lo[0] + hi[0]) * 0.5 - 0.5).hypot((lo[1] + hi[1]) * 0.5 - 0.5);
        let score = area * (1.0 - centre);
        if best.is_none_or(|(s, _, _)| score > s) {
            let pad = 0.15;
            let (cw, ch) = ((hi[0] - lo[0]) * pad, (hi[1] - lo[1]) * pad);
            let bb = [
                (lo[0] - cw).max(0.0),
                (lo[1] - ch).max(0.0),
                (hi[0] + cw).min(1.0),
                (hi[1] + ch).min(1.0),
            ];
            best = Some((score, v.id, bb));
        }
    }
    best.map(|(_, id, bb)| (id, bb))
}

fn err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

fn pack_splats(s: &SplatCloud, bones: &[u32], normals: &[u32], light: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len() * SPLAT_WORDS);
    for i in 0..s.len() {
        let p = s.positions[i];
        let c = s.rgb(i);
        let a = s.opacities[i];
        let rgba = [c[0], c[1], c[2], a].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u32);
        let packed = rgba[0] | rgba[1] << 8 | rgba[2] << 16 | rgba[3] << 24;
        let cov = s.covariance(i);
        out.extend_from_slice(&[p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), packed]);
        let normal = normals.get(i).copied().unwrap_or(0);
        let bone = bones.get(i).copied().unwrap_or(0) | normal << 20;
        out.extend_from_slice(&[cov[0].to_bits(), cov[1].to_bits(), cov[2].to_bits(), bone]);
        let lit = light.get(i).copied().unwrap_or(0);
        out.extend_from_slice(&[cov[3].to_bits(), cov[4].to_bits(), cov[5].to_bits(), lit]);
    }
    out
}

#[wasm_bindgen]
impl Playground {
    /// Load `.bonk`, `.spz` or `.ply` bytes. Bundles are ready to play; raw
    /// splats wait for the user to state gravity (`set_up_axis` / `set_floor_plane`).
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8], filename: &str) -> Result<Playground, JsError> {
        let name = filename.to_ascii_lowercase();
        let mut pg = Playground::empty();
        if bytes.starts_with(bonk_scene::capture::MAGIC) {
            // A raw RGB-D capture: fuse it here, in the tab.
            let cap = bonk_scene::capture::Capture::read(bytes).map_err(err)?;
            // A whole recorded capture: drift-corrected globally, then fused.
            let (map, _) =
                bonk_scene::refine::fuse_capture(&cap, FuseParams::default(), cap.settled_start());
            let mut scene = scene_from_scan(map.to_splats(), cap.gravity, 0.02, None)?;
            find_fronts(&mut scene)?;
            pg.views = cap
                .frames
                .iter()
                .enumerate()
                .map(|(i, f)| View {
                    id: i as u32,
                    pose: f.pose,
                    k: f.intrinsics,
                    width: f.width,
                    height: f.height,
                })
                .collect();
            pg.scene = Some(scene);
            pg.rebuild_physics();
        } else if bundle::is_bundle(bytes) {
            let scene = bundle::read(bytes).map_err(err)?;
            pg.voxel_size = scene.voxels.as_ref().map_or(0.02, |v| v.grid.voxel_size);
            pg.scene = Some(scene);
            pg.rebuild_physics();
        } else {
            let splats = if name.ends_with(".ply") {
                ply::read(bytes).map_err(err)?
            } else if name.ends_with(".spz")
                || bytes.starts_with(&[0x1f, 0x8b])
                || bytes.starts_with(b"NGSP")
            {
                spz::read(bytes).map_err(err)?
            } else {
                return Err(JsError::new(
                    "unsupported file: expected .bonk, .spz or .ply",
                ));
            };
            let size = splats.bounds().size();
            let pick_vs = (size[0].max(size[1]).max(size[2]) / 200.0).max(0.01);
            pg.source_pick = Some(bonk_scene::voxel::voxelize(
                &splats,
                &VoxelizeParams {
                    voxel_size: pick_vs,
                    ..Default::default()
                },
            ));
            pg.source = Some(splats);
        }
        Ok(pg)
    }

    /// True until the user has said which way is up.
    pub fn needs_gravity(&self) -> bool {
        self.scene.is_none()
    }

    fn splats(&self) -> &SplatCloud {
        if let Some(h) = self.arranging.as_ref().and_then(|a| a.held.as_ref()) {
            return &h.shown;
        }
        match (&self.scene, &self.source) {
            (Some(s), _) => &s.splats,
            (None, Some(s)) => s,
            (None, None) => unreachable!("playground always holds splats"),
        }
    }

    pub fn splat_count(&self) -> usize {
        self.splats().len()
    }

    /// GPU-ready splats: per splat 12 words `[x y z rgba8] [cxx cxy cxz bone] [cyy cyz czz light]`.
    /// The top 12 bits of `bone` are the normal while looking inside, else 0.
    pub fn splat_buffer(&self) -> Vec<u32> {
        let bones = match (&self.arranging, &self.physics) {
            (Some(a), _) => &a.bones[..],
            (None, Some(p)) => p.splat_bones(),
            (None, None) => &[],
        };
        let normals = match &self.facing {
            Some(f) if self.inside => f.packed(self.splats()),
            _ => Vec::new(),
        };
        pack_splats(self.splats(), bones, &normals, &self.light)
    }

    /// The scan as toy blocks, for the stylised "Toy" look: one cube per
    /// `cell`-sized cell the surfaces pass through, 8 floats each
    /// `[cx cy cz half r g b bone]`. Colour is the mean of the cell's splats
    /// (sRGB 0–1); `bone` (index + 1, 0 = static, as `splat_bones`) is the one
    /// most of them ride on, so blocks of a sock or a mug move with it.
    pub fn toy_blocks(&self, cell: f32) -> Vec<f32> {
        let cell = cell.clamp(0.01, 0.2);
        let s = self.splats();
        let bones = self.physics.as_ref().map_or(&[][..], |p| p.splat_bones());
        struct Acc {
            rgb: [f32; 3],
            n: u32,
            votes: Vec<(u32, u32)>,
        }
        let mut cells: std::collections::HashMap<[i32; 3], Acc> = std::collections::HashMap::new();
        for i in 0..s.len() {
            if s.opacities[i] < 0.2 {
                continue;
            }
            let p = s.positions[i];
            let k = p.map(|v| (v / cell).floor() as i32);
            let a = cells.entry(k).or_insert(Acc {
                rgb: [0.0; 3],
                n: 0,
                votes: Vec::new(),
            });
            for (acc, c) in a.rgb.iter_mut().zip(s.rgb(i)) {
                *acc += c;
            }
            a.n += 1;
            let b = bones.get(i).copied().unwrap_or(0);
            match a.votes.iter_mut().find(|v| v.0 == b) {
                Some(v) => v.1 += 1,
                None => a.votes.push((b, 1)),
            }
        }
        // One colour and one owner per block; a lone stray splat makes none.
        let solid: std::collections::HashMap<[i32; 3], ([f32; 3], u32)> = cells
            .iter()
            .filter(|(_, a)| a.n >= 2)
            .map(|(k, a)| {
                let bone = a.votes.iter().max_by_key(|v| v.1).map_or(0, |v| v.0);
                (*k, (a.rgb.map(|c| c / a.n as f32), bone))
            })
            .collect();
        let mut keys: Vec<[i32; 3]> = solid.keys().copied().collect();
        keys.sort_unstable();
        let mut out = Vec::with_capacity(keys.len() * 8);
        for k in keys {
            let (own, bone) = solid[&k];
            // Clay, not camera noise: each block takes the mean colour of its
            // neighbours that belong to the same thing, so a wall reads as one
            // paint and a sock as one sock.
            let mut sum = [0.0f32; 3];
            let mut n = 0.0f32;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some((c, b)) = solid.get(&[k[0] + dx, k[1] + dy, k[2] + dz])
                            && *b == bone
                        {
                            for (s, v) in sum.iter_mut().zip(c) {
                                *s += v;
                            }
                            n += 1.0;
                        }
                    }
                }
            }
            let rgb = [0, 1, 2].map(|j| 0.35 * own[j] + 0.65 * sum[j] / n);
            let c = k.map(|v| (v as f32 + 0.5) * cell);
            out.extend_from_slice(&[
                c[0],
                c[1],
                c[2],
                0.5 * cell,
                rgb[0],
                rgb[1],
                rgb[2],
                bone as f32,
            ]);
        }
        out
    }

    /// Per-splat bone index + 1 (0 = static), for the depth-sort worker.
    pub fn splat_bones(&self) -> Vec<u32> {
        if let Some(a) = &self.arranging {
            return a.bones.clone();
        }
        self.physics
            .as_ref()
            .map_or_else(Vec::new, |p| p.splat_bones().to_vec())
    }

    /// Current bone transforms, 12 floats each: `[rest xyz, 0, pos xyz, 0, q xyzw]`.
    pub fn bones(&self) -> Vec<f32> {
        if let Some(a) = &self.arranging {
            let (r, d, yaw) = a.held.as_ref().map_or(([0.0; 3], [0.0; 2], 0.0), |h| {
                (h.piece.pivot, h.offset, h.yaw)
            });
            let (s, c) = (0.5 * yaw).sin_cos();
            return vec![
                r[0],
                r[1],
                r[2],
                0.0,
                r[0] + d[0],
                r[1],
                r[2] + d[1],
                0.0,
                0.0,
                s,
                0.0,
                c,
            ];
        }
        let mut out = Vec::new();
        if let Some(p) = &self.physics {
            p.write_bones(&mut out);
        }
        out
    }

    /// Change what an object is ("this is a sock"). User labels beat any guess;
    /// the object's material, mass and body (rigid vs cloth) follow the label.
    pub fn relabel(&mut self, id: u16, label: &str) -> Result<(), JsError> {
        self.set_label(id, label, LabelSource::User)?;
        self.rebuild_physics();
        Ok(())
    }

    /// Labels from an image classifier: JSON `[{objectId, identifier, confidence, model}]`.
    /// Identifiers are mapped to categories; unknown ones and objects the user
    /// already labelled are left alone. Returns how many objects changed.
    pub fn apply_classifier_labels(&mut self, json: &str) -> Result<u32, JsError> {
        #[derive(serde::Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct L {
            object_id: u16,
            identifier: String,
            confidence: f32,
            model: String,
        }
        let items: Vec<L> = serde_json::from_str(json).map_err(err)?;
        // Per object, the most confident label that means something physical.
        let mut best: std::collections::BTreeMap<u16, (&'static str, f32, String)> =
            Default::default();
        for it in &items {
            let Some(cat) = bonk_material::priors::category_for_label(&it.identifier) else {
                continue;
            };
            if it.confidence >= 0.2 && best.get(&it.object_id).is_none_or(|b| it.confidence > b.1) {
                best.insert(it.object_id, (cat, it.confidence, it.model.clone()));
            }
        }
        let mut changed = 0;
        for (id, (cat, confidence, model)) in best {
            let user = self
                .scene
                .as_ref()
                .and_then(|s| s.objects.iter().find(|o| o.id == id))
                .is_some_and(|o| o.label_source == LabelSource::User);
            if user {
                continue;
            }
            self.set_label(id, cat, LabelSource::Model { model, confidence })?;
            changed += 1;
        }
        if changed > 0 {
            self.rebuild_physics();
        }
        Ok(changed)
    }

    fn set_label(&mut self, id: u16, label: &str, source: LabelSource) -> Result<(), JsError> {
        let scene = self
            .scene
            .as_mut()
            .ok_or_else(|| JsError::new("no scene"))?;
        let o = scene
            .objects
            .iter_mut()
            .find(|o| o.id == id)
            .ok_or_else(|| JsError::new("no such object"))?;
        o.label = label.trim().to_ascii_lowercase();
        o.label_source = source;
        o.material = None;
        o.mass_kg = None;
        bonk_material::estimate_all(scene);
        Ok(())
    }

    /// For each object, the keyframe that sees it best and its box in that
    /// image (normalised 0–1, image rows downwards): JSON
    /// `[{objectId, frameId, bbox:[x0,y0,x1,y1]}]`. Only for live scans.
    pub fn classification_requests(&self) -> String {
        let Some(scene) = &self.scene else {
            return "[]".into();
        };
        let out: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| o.movable)
            .filter_map(|o| {
                best_view(&self.views, &o.bounds).map(
                    |(id, bb)| serde_json::json!({"objectId": o.id, "frameId": id, "bbox": bb}),
                )
            })
            .collect();
        serde_json::Value::Array(out).to_string()
    }

    /// Splat centres, xyz per splat (for the depth-sort worker).
    pub fn positions(&self) -> Vec<f32> {
        self.splats().positions.iter().flatten().copied().collect()
    }

    /// Robust scene bounds `[min xyz, max xyz]` (2nd–98th percentile per axis) for framing the camera.
    pub fn view_bounds(&self) -> Vec<f32> {
        let s = self.splats();
        let mut out = vec![0.0; 6];
        for axis in 0..3 {
            let mut v: Vec<f32> = s.positions.iter().map(|p| p[axis]).collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by(f32::total_cmp);
            out[axis] = v[v.len() * 2 / 100];
            out[axis + 3] = v[(v.len() * 98 / 100).min(v.len() - 1)];
        }
        out
    }

    fn set_gravity(&mut self, g: GravityFrame) -> Result<(), JsError> {
        let source = self
            .source
            .take()
            .ok_or_else(|| JsError::new("gravity already set"))?;
        let mut scene = Scene::from_source(source, g).map_err(err)?;
        scene
            .bake_voxels(VoxelizeParams {
                voxel_size: self.voxel_size,
                ..Default::default()
            })
            .map_err(err)?;
        let report = registration::check(&scene, &Thresholds::default()).map_err(err)?;
        if !report.passed {
            return Err(JsError::new(&report.reason.unwrap_or_default()));
        }
        self.scene = Some(scene);
        self.source_pick = None;
        self.rebuild_physics();
        Ok(())
    }

    /// The user names the source file's up axis: "+y", "-z", ...
    pub fn set_up_axis(&mut self, axis: &str) -> Result<(), JsError> {
        self.set_gravity(GravityFrame::from_up_axis(axis).map_err(err)?)
    }

    /// The user tapped three floor/table points (source frame) from `viewer`.
    pub fn set_floor_plane(&mut self, pts: &[f32], viewer: &[f32]) -> Result<(), JsError> {
        if pts.len() != 9 || viewer.len() != 3 {
            return Err(JsError::new("need 3 points and a viewer position"));
        }
        let p = |i: usize| [pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]];
        let g = GravityFrame::from_plane([p(0), p(1), p(2)], [viewer[0], viewer[1], viewer[2]])
            .map_err(err)?;
        self.set_gravity(g)
    }

    /// Voxel size used when baking raw splats (metres). Call before setting gravity.
    pub fn set_voxel_size(&mut self, m: f32) {
        self.voxel_size = m.clamp(0.005, 0.1);
    }

    fn empty() -> Playground {
        Playground {
            source: None,
            source_pick: None,
            scene: None,
            physics: None,
            accumulator: 0.0,
            instances: Vec::new(),
            voxel_size: 0.02,
            views: Vec::new(),
            autopilots: Vec::new(),
            sim_time: 0.0,
            lamps: Vec::new(),
            light: Vec::new(),
            arranging: None,
            inside: false,
            facing: None,
        }
    }

    fn rebuild_physics(&mut self) {
        self.physics = self.scene.as_ref().and_then(|s| {
            let has_objects = s.objects.iter().any(|o| o.has_body());
            if has_objects {
                PhysicsScene::from_scene(s).ok().map(|(p, _)| p)
            } else {
                s.voxels.as_ref().map(|v| {
                    PhysicsScene::new(&v.grid, s.gravity.magnitude, SimMaterial::named("wood"))
                })
            }
        });
        self.accumulator = 0.0;
        self.autopilots.clear();
    }

    /// Look past what is seen from behind (walls and ceiling, from outside).
    /// Draw with `splat_buffer` again, and start rays at `look_past`. Returns
    /// whether it is on: not every trained scan knows which side is which.
    pub fn see_inside(&mut self, on: bool) -> bool {
        if on && self.facing.is_none() {
            self.facing = self.scene.as_ref().and_then(|s| Facing::new(&s.splats));
        }
        self.inside = on && self.facing.is_some();
        self.inside
    }

    /// Where a ray from the eye starts: behind the walls that are not drawn.
    pub fn look_past(&self, o: &[f32], d: &[f32]) -> Vec<f32> {
        let grid = self.scene.as_ref().and_then(|s| s.voxels.as_ref());
        match (&self.facing, grid) {
            (Some(f), Some(v)) if self.inside => f
                .look_past(&v.grid, [o[0], o[1], o[2]], [d[0], d[1], d[2]])
                .to_vec(),
            _ => o.to_vec(),
        }
    }

    /// Ray against the scene: collision field once gravity is known, a coarse
    /// source-frame grid before. Returns `[px py pz nx ny nz t]` or empty.
    pub fn raycast(&self, o: &[f32], d: &[f32]) -> Vec<f32> {
        let (origin, dir) = ([o[0], o[1], o[2]], [d[0], d[1], d[2]]);
        if let Some(p) = &self.physics {
            if let Some(h) = p.pick_front(origin, dir) {
                let d = bonk_scene::math::normalize(dir);
                let q = bonk_scene::math::add(origin, bonk_scene::math::scale(d, h.distance));
                return vec![q[0], q[1], q[2], -d[0], -d[1], -d[2], h.distance];
            }
            if let Some((q, n, t)) = p.raycast_scene(origin, dir, 100.0) {
                return vec![q[0], q[1], q[2], n[0], n[1], n[2], t];
            }
        } else if let Some(g) = &self.source_pick {
            let dn = bonk_scene::math::normalize(dir);
            if let Some(h) = g.raycast(origin, dn, 100.0) {
                let q = bonk_scene::math::add(origin, bonk_scene::math::scale(dn, h.t));
                return vec![q[0], q[1], q[2], h.normal[0], h.normal[1], h.normal[2], h.t];
            }
        }
        Vec::new()
    }

    /// Open the closed door or drawer a ray meets, or shut the open one.
    /// Returns `{id, label, open}` as JSON, or "" if it met none (or the
    /// inside of a drawer, where things are put).
    pub fn toggle_front(&mut self, o: &[f32], d: &[f32]) -> Result<String, JsError> {
        let Some(p) = &mut self.physics else {
            return Ok(String::new());
        };
        let Some(hit) = p
            .pick_front([o[0], o[1], o[2]], [d[0], d[1], d[2]])
            .filter(|h| h.part != FrontPart::DrawerBox)
        else {
            return Ok(String::new());
        };
        let open = p.openness(hit.id).unwrap_or(0.0) < 0.5;
        p.set_open(hit.id, if open { 1.0 } else { 0.0 })
            .map_err(|e| JsError::new(&e))?;
        let label = self
            .scene
            .as_ref()
            .and_then(|s| s.objects.iter().find(|x| x.id == hit.id))
            .map(|x| x.label.as_str());
        Ok(serde_json::json!({"id": hit.id, "label": label, "open": open}).to_string())
    }

    /// Correct how a found front moves: `slide`, `hinge_left`, `hinge_right`,
    /// or `fixed` if it does not (it goes back into the room).
    pub fn set_joint(&mut self, id: u16, kind: &str) -> Result<(), JsError> {
        let kind = match kind {
            "slide" => Some(JointKind::Slide),
            "hinge_left" => Some(JointKind::HingeLeft),
            "hinge_right" => Some(JointKind::HingeRight),
            "fixed" => None,
            _ => return Err(JsError::new("unknown joint")),
        };
        let scene = self
            .scene
            .as_mut()
            .ok_or_else(|| JsError::new("no scene"))?;
        scene.set_joint(id, kind).map_err(err)?;
        bonk_material::estimate_all(scene);
        self.rebuild_physics();
        Ok(())
    }

    /// Advance physics by a rendered frame's `dt` (fixed 120 Hz steps inside).
    pub fn step(&mut self, frame_dt: f32) -> u32 {
        if self.physics.is_none() {
            return 0;
        }
        let dt = bonk_physics::STEP_DT;
        self.accumulator =
            (self.accumulator + frame_dt).min(dt * bonk_physics::MAX_STEPS_PER_FRAME as f32);
        let mut n = 0;
        while self.accumulator >= dt {
            // Robot autopilots run at the physics rate (their gains assume 120 Hz).
            let _ = self.run_autopilots(dt);
            if let Some(p) = &mut self.physics {
                p.step();
            }
            self.accumulator -= dt;
            n += 1;
        }
        n
    }

    fn world(&mut self) -> Result<&mut PhysicsScene, JsError> {
        self.physics.as_mut().ok_or_else(|| {
            JsError::new(
                "set gravity first: physics runs only in a measured or user-stated gravity frame",
            )
        })
    }

    fn material(name: &str) -> Result<SimMaterial, JsError> {
        bonk_material::priors::material(name)
            .map(|m| SimMaterial::from_material(&m))
            .ok_or_else(|| JsError::new(&format!("unknown material {name:?}")))
    }

    /// Spawn a ball. Returns its mass in kg.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_ball(
        &mut self,
        p: &[f32],
        v: &[f32],
        radius: f32,
        material: &str,
        color: &[f32],
    ) -> Result<f32, JsError> {
        let mat = Self::material(material)?;
        let mut spec = BodySpec::ball([p[0], p[1], p[2]], radius.clamp(0.003, 1.0), mat);
        spec.linvel = [v[0], v[1], v[2]];
        if color.len() == 4 {
            spec.color = [color[0], color[1], color[2], color[3]];
        }
        let w = self.world()?;
        let i = w.spawn(&spec);
        Ok(w.body_mass(i))
    }

    /// Spawn a box. Returns its mass in kg.
    pub fn spawn_box(
        &mut self,
        p: &[f32],
        v: &[f32],
        half: &[f32],
        material: &str,
        color: &[f32],
    ) -> Result<f32, JsError> {
        let mat = Self::material(material)?;
        let h = [half[0], half[1], half[2]].map(|x| x.clamp(0.002, 1.0));
        let mut spec = BodySpec::cuboid([p[0], p[1], p[2]], h, mat);
        spec.linvel = [v[0], v[1], v[2]];
        spec.angvel = [v[2] * 2.0, 0.0, -v[0] * 2.0];
        if color.len() == 4 {
            spec.color = [color[0], color[1], color[2], color[3]];
        }
        let w = self.world()?;
        let i = w.spawn(&spec);
        Ok(w.body_mass(i))
    }

    /// Stand `count` dominoes along a→b on the real surface; the first is tipped.
    pub fn spawn_dominoes(&mut self, a: &[f32], b: &[f32], count: usize) -> Result<usize, JsError> {
        let mat = Self::material("wood")?;
        let w = self.world()?;
        let ids = w
            .spawn_domino_line(
                [a[0], a[1], a[2]],
                [b[0], b[1], b[2]],
                count.clamp(2, 500),
                mat,
            )
            .map_err(|e| JsError::new(&e))?;
        Ok(ids.len())
    }

    /// The scene's object table bounds for `label` as `[min xyz, max xyz]`, or empty.
    pub fn object_bounds(&self, label: &str) -> Vec<f32> {
        self.scene
            .as_ref()
            .and_then(|s| s.objects.iter().find(|o| o.label == label))
            .map(|o| [o.bounds.min, o.bounds.max].concat())
            .unwrap_or_default()
    }

    pub fn clear_bodies(&mut self) {
        if let Some(p) = &mut self.physics {
            p.clear();
        }
    }

    pub fn body_count(&self) -> usize {
        self.physics.as_ref().map_or(0, |p| p.body_count())
    }

    pub fn awake_count(&self) -> usize {
        self.physics.as_ref().map_or(0, |p| p.awake_count())
    }

    /// Render instances, 16 floats each (see `bonk_physics::INSTANCE_FLOATS`).
    pub fn instances(&mut self) -> Vec<f32> {
        match &self.physics {
            Some(p) => {
                p.write_instances(&mut self.instances);
                self.instances.clone()
            }
            None => Vec::new(),
        }
    }

    /// Collision proxy as boxes `[cx cy cz hx hy hz]*` (depth prepass + debug view).
    pub fn collider_boxes(&self) -> Vec<f32> {
        let Some(v) = self.scene.as_ref().and_then(|s| s.voxels.as_ref()) else {
            return Vec::new();
        };
        let g = &v.grid;
        let vs = g.voxel_size;
        g.greedy_boxes()
            .iter()
            .flat_map(|(k, s)| {
                let h = [0, 1, 2].map(|i| 0.5 * s[i] as f32 * vs);
                let c = [0, 1, 2].map(|i| g.origin[i] + k[i] as f32 * vs + h[i]);
                [c[0], c[1], c[2], h[0], h[1], h[2]]
            })
            .collect()
    }

    pub fn voxel_size(&self) -> f32 {
        self.scene
            .as_ref()
            .and_then(|s| s.voxels.as_ref())
            .map_or(self.voxel_size, |v| v.grid.voxel_size)
    }

    /// Scene stats + registration report + object table, as JSON.
    pub fn stats_json(&self) -> String {
        match &self.scene {
            Some(s) => {
                let thresholds = match s.voxels.as_ref().map(|v| &v.provenance) {
                    Some(VoxelProvenance::Imported { .. }) => Thresholds {
                        min_coverage_strict: 0.0,
                        ..Default::default()
                    },
                    _ => Thresholds::default(),
                };
                let objects: Vec<_> = s
                    .objects
                    .iter()
                    .map(|o| {
                        let m = o.material.and_then(|i| s.materials.get(i));
                        serde_json::json!({
                            "id": o.id, "label": o.label, "movable": o.movable,
                            "material": m.map(|m| &m.name), "mass_kg": o.effective_mass(),
                            "label_source": o.label_source,
                            "segmented": !o.voxels.is_empty(),
                            "joint": o.joint.map(|j| j.kind),
                            "soft": m.is_some_and(|m| bonk_material::priors::is_soft(&m.name)),
                            "center": ([0, 1, 2].map(|i| 0.5 * (o.bounds.min[i] + o.bounds.max[i]))),
                        })
                    })
                    .collect();
                serde_json::json!({
                    "stats": s.stats(),
                    "registration": registration::check(s, &thresholds).ok(),
                    "objects": objects,
                })
                .to_string()
            }
            None => {
                serde_json::json!({ "pending_gravity": true, "splat_count": self.splat_count() })
                    .to_string()
            }
        }
    }

    /// The scene as a `.bonk` bundle (after gravity is set).
    pub fn export_bundle(&self) -> Result<Vec<u8>, JsError> {
        let s = self
            .scene
            .as_ref()
            .ok_or_else(|| JsError::new("set gravity first"))?;
        bundle::write(s).map_err(err)
    }

    /// What can be pushed in an experiment: `[{name, stuck, size, at}]` as
    /// JSON, tallest first.
    /// `stuck`: the scan has it sunk into the room, so it cannot move.
    pub fn lab_things(&self) -> Result<String, JsError> {
        let s = self
            .scene
            .as_ref()
            .ok_or_else(|| JsError::new("set gravity first"))?;
        let plan = bonk_physics::objects::ScenePlan::new(s).map_err(|e| JsError::new(&e))?;
        let mut things: Vec<_> = plan
            .loose
            .iter()
            .filter_map(|o| Some((s.objects.iter().find(|x| x.id == o.id)?.bounds, o)))
            .map(|(b, o)| (sub(b.max, b.min), scale(add(b.min, b.max), 0.5), o))
            .collect();
        things.sort_by(|a, b| b.0[1].total_cmp(&a.0[1]).then(a.2.id.cmp(&b.2.id)));
        let things: Vec<_> = things
            .iter()
            .map(|(size, at, o)| {
                serde_json::json!({
                    "name": format!("{}#{}", o.label, o.id),
                    "stuck": plan.is_hemmed_in(o),
                    "size": size,
                    "at": at,
                })
            })
            .collect();
        serde_json::to_string(&things).map_err(err)
    }

    /// The scene for another simulator, as text: `format` is `mjcf`, `usd` or
    /// `urdf`.
    pub fn export_sim(&self, name: &str, format: &str) -> Result<Vec<u8>, JsError> {
        let s = self
            .scene
            .as_ref()
            .ok_or_else(|| JsError::new("set gravity first"))?;
        let format = bonk_physics::export::Format::from_name(format)
            .ok_or_else(|| JsError::new("unknown format"))?;
        bonk_physics::export::export(s, name, format)
            .map(String::into_bytes)
            .map_err(|e| JsError::new(&e))
    }
}

impl Arranging {
    /// Mark what is selected, for drawing and grabbing.
    fn mark(&mut self, scene: &Scene) {
        let member = if self.selection.is_empty() {
            vec![false; scene.splats.len()]
        } else {
            self.layout.members(scene, &self.selection)
        };
        self.bones = member.iter().map(|m| u32::from(*m)).collect();
        self.bounds = Aabb::EMPTY;
        for (p, _) in scene.splats.positions.iter().zip(&member).filter(|x| *x.1) {
            self.bounds.grow(*p);
        }
    }
}

/// Rearranging: pick furniture, drag it about, put it down or take it away.
#[wasm_bindgen]
impl Playground {
    /// Start: physics stops, and loose things are back where they were scanned.
    pub fn arrange_begin(&mut self) -> Result<(), JsError> {
        let scene = self
            .scene
            .as_ref()
            .ok_or_else(|| JsError::new("set gravity first"))?;
        let layout = Layout::new(scene).map_err(err)?;
        self.arranging = Some(Arranging {
            selection: Selection::default(),
            bones: vec![0; scene.splats.len()],
            layout,
            bounds: Aabb::EMPTY,
            held: None,
            undo: Vec::new(),
            changed: false,
        });
        self.physics = None;
        Ok(())
    }

    /// Add what a ray meets to the selection (or take it out again); floor
    /// and walls clear it. A piece being held is put down first. Returns
    /// whether something is selected now.
    pub fn arrange_pick(&mut self, o: &[f32], d: &[f32]) -> Result<bool, JsError> {
        self.arrange_drop()?;
        let (Some(a), Some(scene)) = (&mut self.arranging, &self.scene) else {
            return Ok(false);
        };
        match scene.pick_piece(&a.layout, [o[0], o[1], o[2]], [d[0], d[1], d[2]]) {
            Some(hit) => a.selection.toggle(&hit),
            None => a.selection = Selection::default(),
        }
        a.mark(scene);
        Ok(!a.selection.is_empty())
    }

    /// Where a ray meets the selected piece's box, `[x y z]`, or empty.
    pub fn arrange_grab(&self, o: &[f32], d: &[f32]) -> Vec<f32> {
        let Some(a) = self.arranging.as_ref().filter(|a| !a.selection.is_empty()) else {
            return Vec::new();
        };
        let (o, d) = ([o[0], o[1], o[2]], [d[0], d[1], d[2]]);
        // Into the frame it was scanned in.
        let (mut p, mut v) = (o, d);
        if let Some(h) = &a.held {
            let back = quat_from_axis_angle([0.0, 1.0, 0.0], -h.yaw);
            let at = add(h.piece.pivot, [h.offset[0], 0.0, h.offset[1]]);
            p = add(quat_rotate(back, sub(o, at)), h.piece.pivot);
            v = quat_rotate(back, d);
        }
        let (mut near, mut far) = (0.0f32, f32::MAX);
        for i in 0..3 {
            let (x, y) = (
                (a.bounds.min[i] - p[i]) / v[i],
                (a.bounds.max[i] - p[i]) / v[i],
            );
            near = near.max(x.min(y));
            far = far.min(x.max(y));
        }
        if near > far {
            return Vec::new();
        }
        add(o, scale(d, near)).to_vec()
    }

    /// Take the selection out of the room (once: later calls change nothing)
    /// and fill in what it hid. Returns whether the splats changed.
    pub fn arrange_lift(&mut self) -> Result<bool, JsError> {
        let (Some(a), Some(scene)) = (&mut self.arranging, &mut self.scene) else {
            return Ok(false);
        };
        if a.held.is_some() || a.selection.is_empty() {
            return Ok(false);
        }
        let before = scene.clone();
        let piece = match scene.lift(&a.layout, &a.selection) {
            Ok(p) => p,
            Err(e) => {
                *scene = before;
                return Err(err(e));
            }
        };
        if a.undo.len() == UNDO {
            a.undo.remove(0);
        }
        a.undo.push(before);
        a.changed = true;
        let mut shown = scene.splats.clone();
        shown.append_lower_degree(&piece.splats);
        a.bones = vec![0; scene.splats.len()];
        a.bones.resize(shown.len(), 1);
        a.held = Some(Held {
            piece,
            shown,
            offset: [0.0; 2],
            yaw: 0.0,
        });
        Ok(true)
    }

    /// Shift the held piece by metres and turn it by radians.
    pub fn arrange_move(&mut self, dx: f32, dz: f32, turn: f32) {
        let Some(h) = self.arranging.as_mut().and_then(|a| a.held.as_mut()) else {
            return;
        };
        // Its middle stays in the scanned space, where voxels exist.
        let b = self
            .scene
            .as_ref()
            .and_then(|s| s.voxels.as_ref())
            .map(|v| v.grid.bounds());
        let pivot = [h.piece.pivot[0], h.piece.pivot[2]];
        for (i, d) in [dx, dz].into_iter().enumerate() {
            h.offset[i] += d;
            if let Some(b) = &b {
                h.offset[i] = h.offset[i]
                    .max(b.min[2 * i] - pivot[i])
                    .min(b.max[2 * i] - pivot[i]);
            }
        }
        h.yaw += turn;
    }

    /// Put the held piece down where it is. Returns whether there was one.
    pub fn arrange_drop(&mut self) -> Result<bool, JsError> {
        let (Some(a), Some(scene)) = (&mut self.arranging, &mut self.scene) else {
            return Ok(false);
        };
        let Some(h) = a.held.take() else {
            return Ok(false);
        };
        scene.place(h.piece, h.offset, h.yaw).map_err(err)?;
        a.settle(scene)?;
        self.facing = self.inside.then(|| Facing::new(&scene.splats)).flatten();
        Ok(true)
    }

    /// Take the selection away for good.
    pub fn arrange_delete(&mut self) -> Result<bool, JsError> {
        self.arrange_lift()?;
        let (Some(a), Some(scene)) = (&mut self.arranging, &self.scene) else {
            return Ok(false);
        };
        let had = a.held.take().is_some();
        a.settle(scene)?;
        self.facing = self.inside.then(|| Facing::new(&scene.splats)).flatten();
        Ok(had)
    }

    /// Back to before the last move or removal.
    pub fn arrange_undo(&mut self) -> Result<bool, JsError> {
        let (Some(a), Some(scene)) = (&mut self.arranging, &mut self.scene) else {
            return Ok(false);
        };
        let Some(before) = a.undo.pop() else {
            return Ok(false);
        };
        a.held = None;
        *scene = before;
        a.settle(scene)?;
        self.facing = self.inside.then(|| Facing::new(&scene.splats)).flatten();
        Ok(true)
    }

    /// Done: put down what is held, and physics starts in the new room.
    pub fn arrange_end(&mut self) -> Result<(), JsError> {
        self.arrange_drop()?;
        if let (Some(a), Some(scene)) = (self.arranging.take(), &mut self.scene)
            && a.changed
        {
            scene.restamp().map_err(err)?;
        }
        self.rebuild_physics();
        self.relight();
        Ok(())
    }

    /// Put up to four lamps in the room, `[x y z]*`: each splat gets their
    /// light, with the room's own shadows. Draw with `splat_buffer` again.
    pub fn set_lamps(&mut self, at: &[f32]) {
        self.lamps = at.as_chunks::<3>().0.to_vec();
        self.relight();
    }

    fn relight(&mut self) {
        self.light = match self.scene.as_ref().map(|s| (&s.splats, &s.voxels)) {
            Some((splats, Some(v))) => bonk_scene::light::light(splats, &v.grid, &self.lamps),
            _ => Vec::new(),
        };
    }
}

impl Arranging {
    /// After an edit: a new floor plan, nothing selected.
    fn settle(&mut self, scene: &Scene) -> Result<(), JsError> {
        self.layout = Layout::new(scene).map_err(err)?;
        self.selection = Selection::default();
        self.mark(scene);
        Ok(())
    }
}

/// Doors and drawers, in a scan at full detail. (The live twin right after
/// Finish goes without: this takes seconds on a big scan, and its 8 mm
/// surfels blur the gaps it looks for.)
fn find_fronts(scene: &mut Scene) -> Result<(), JsError> {
    if scene.find_joints().map_err(err)? > 0 {
        bonk_material::estimate_all(scene);
    }
    Ok(())
}

/// Splats fused from a gravity-aligned scan → a playable, registered scene.
fn scene_from_scan(
    splats: SplatCloud,
    gravity: GravityFrame,
    voxel_size: f32,
    semantics: Option<&bonk_scene::semantic::SemanticPoints>,
) -> Result<Scene, JsError> {
    if splats.is_empty() {
        return Err(JsError::new(
            "the scan has no surfaces yet — move the phone slowly over the room",
        ));
    }
    let mut scene = Scene::from_source(splats, gravity).map_err(err)?;
    scene
        .bake_voxels(VoxelizeParams {
            voxel_size,
            ..Default::default()
        })
        .map_err(err)?;
    let report = registration::check(&scene, &Thresholds::default()).map_err(err)?;
    if !report.passed {
        return Err(JsError::new(&report.reason.unwrap_or_default()));
    }
    // Loose things become objects (socks, mugs…), not floor.
    scene
        .segment_objects_with(&bonk_scene::segment::SegmentParams::default(), semantics)
        .map_err(err)?;
    bonk_material::estimate_all(&mut scene);
    Ok(scene)
}

/// Live RGB-D fusion for scanner front-ends (iOS LiDAR app, WebXR depth
/// sensing). Frames arrive in the device's gravity-aligned world frame.
#[wasm_bindgen]
pub struct Scanner {
    map: SurfelMap,
    record: Option<Capture>,
    imu_samples: u32,
    views: Vec<View>,
    semantics: Option<bonk_scene::semantic::SemanticPoints>,
}

#[wasm_bindgen]
impl Scanner {
    /// `cell`: surfel size in metres (0.01 = 1 cm). `record`: keep raw frames for `export_capture`.
    #[wasm_bindgen(constructor)]
    pub fn new(device: &str, cell: f32, record: bool) -> Scanner {
        let params = FuseParams {
            cell: cell.clamp(0.003, 0.05),
            // Coarse live cells (the phone, ≥ 1 cm) need one sample per depth
            // pixel, not per colour pixel: a quarter of the work. Fine cells
            // keep every colour pixel for their noise averaging.
            stride: if cell >= 0.008 { 0 } else { 1 },
            // Live cells see fewer samples each: three sightings, not two,
            // before a surfel counts (the phone's twin had 7.8 % stray
            // specks against 0.6 % in a full re-fuse).
            min_observations: if cell >= 0.008 { 3 } else { 2 },
            // Live: the tracker's poses. Drift correction needs the whole
            // capture (see bonk_scene::refine) and runs on re-fuse.
            align: false,
            ..Default::default()
        };
        Scanner {
            map: SurfelMap::new(params),
            record: record.then(|| Capture::gravity_aligned(device, 0)),
            imu_samples: 0,
            views: Vec::new(),
            semantics: None,
        }
    }

    /// The device's scene labels (`.semantic` bytes from Bonk Scan: ARKit's
    /// classified mesh), used as a prior when the twin is segmented on finish.
    pub fn set_semantics(&mut self, bytes: &[u8]) -> Result<u32, JsError> {
        let s = bonk_scene::semantic::SemanticPoints::read(bytes).map_err(|e| JsError::new(&e))?;
        let n = s.points.len() as u32;
        self.semantics = Some(s);
        Ok(n)
    }

    /// Fuse one frame. `pose`: camera-to-world column-major 4×4 (camera looks −Z, +Y up);
    /// `depth`: metres, row-major; `confidence`: 0–2 per pixel or empty; `rgb`: RGB8 at depth resolution.
    /// Returns the number of pixels fused.
    #[allow(clippy::too_many_arguments)]
    pub fn add_frame(
        &mut self,
        frame_id: u32,
        width: u32,
        height: u32,
        intrinsics: &[f32],
        pose: &[f32],
        depth: &[f32],
        confidence: &[u8],
        rgb: &[u8],
        color_width: u32,
        color_height: u32,
        timestamp: f64,
        exposure_offset: f32,
    ) -> Result<u32, JsError> {
        if intrinsics.len() != 4 || pose.len() != 16 {
            return Err(JsError::new(
                "intrinsics must be [fx, fy, cx, cy] and pose 16 floats",
            ));
        }
        let mut p = [0.0f32; 16];
        p.copy_from_slice(pose);
        let frame = Frame {
            width,
            height,
            intrinsics: Intrinsics {
                fx: intrinsics[0],
                fy: intrinsics[1],
                cx: intrinsics[2],
                cy: intrinsics[3],
            },
            pose: p,
            depth: depth.to_vec(),
            confidence: (!confidence.is_empty()).then(|| confidence.to_vec()),
            rgb: rgb.to_vec(),
            color_width: if color_width == 0 { width } else { color_width },
            color_height: if color_height == 0 {
                height
            } else {
                color_height
            },
            timestamp,
            exposure_offset: if exposure_offset.is_finite() {
                exposure_offset
            } else {
                0.0
            },
            tracking_ok: true,
        };
        let used = self.map.integrate(&frame).map_err(|e| JsError::new(&e))?;
        self.imu_samples += 1;
        self.views.push(View {
            id: frame_id,
            pose: frame.pose,
            k: frame.intrinsics,
            width,
            height,
        });
        if let Some(c) = &mut self.record {
            c.frames.push(frame);
        }
        Ok(used as u32)
    }

    pub fn surfel_count(&self) -> usize {
        self.map.len()
    }

    /// Scan quality for the HUD: `{frames, surfels, areaM2, goodPct, quality, detailMm, hint}`.
    pub fn quality_json(&self) -> String {
        serde_json::to_string(&self.map.quality()).unwrap_or_default()
    }

    /// Coverage tiles for the AR overlay: `[tile_size, x,y,z, nx,ny,nz, q, …]`.
    pub fn coverage(&self, tile: f32, max_tiles: usize) -> Vec<f32> {
        let (size, mut tiles) = self.map.coverage(tile, max_tiles);
        tiles.insert(0, size);
        tiles
    }

    /// Preview splats coloured by quality (red → amber → green), at most ~`max`.
    pub fn preview_quality_buffer(&self, max: u32) -> Vec<u32> {
        self.map.preview_words(max as usize, true)
    }

    /// Current surfels, packed like `Playground::splat_buffer` (for a live
    /// preview), at most ~`max` (larger, sparser splats beyond that).
    pub fn preview_buffer(&self, max: u32) -> Vec<u32> {
        self.map.preview_words(max as usize, false)
    }

    pub fn stats_json(&self) -> String {
        serde_json::to_string(&self.map.stats()).unwrap_or_default()
    }

    /// The raw capture as `.bonkcap` bytes (only when constructed with `record`).
    pub fn export_capture(&self) -> Result<Vec<u8>, JsError> {
        let c = self
            .record
            .as_ref()
            .ok_or_else(|| JsError::new("not recording raw frames"))?;
        let mut c = c.clone();
        c.gravity.source = bonk_scene::GravitySource::Imu {
            samples: self.imu_samples,
        };
        c.write().map_err(|e| JsError::new(&e))
    }

    /// Turn the scan into a playable twin (gravity from the device IMU).
    pub fn finish(&mut self, voxel_size: f32) -> Result<Playground, JsError> {
        // The last few frames wait in the drift-alignment delay.
        self.map.flush();
        let gravity = GravityFrame::new(
            [0.0, -1.0, 0.0],
            bonk_scene::GravitySource::Imu {
                samples: self.imu_samples,
            },
        )
        .map_err(|e| JsError::new(&e))?;
        let splats = self.map.to_splats();
        // Free the scanning map before the twin is built: WebAssembly memory
        // never shrinks, and keeping both pushed the phone's web view to
        // 1.3 GB right after Finish.
        self.map = SurfelMap::new(self.map.params);
        let scene = scene_from_scan(
            splats,
            gravity,
            voxel_size.clamp(0.01, 0.1),
            self.semantics.as_ref(),
        )?;
        let mut pg = Playground::empty();
        pg.voxel_size = voxel_size;
        pg.scene = Some(scene);
        pg.views = self.views.clone();
        pg.rebuild_physics();
        Ok(pg)
    }
}

/// Rebuilds a finished scan at full detail, with drift correction, from its
/// raw capture streamed one frame at a time: a phone's capture (~300 MB for
/// five minutes) never has to fit in memory. Feed `next_range`'s bytes of the
/// `.bonkcap` file to `push` until it is empty, then `finish`.
#[wasm_bindgen]
pub struct Sharpener {
    metas: Vec<bonk_scene::capture::FrameMeta>,
    base: usize,
    gravity: GravityFrame,
    plan: bonk_scene::refine::Plan,
    /// (piece, capture frame) in feeding order; fed twice.
    order: Vec<(usize, usize)>,
    pass: usize,
    pos: usize,
    builder: Option<bonk_scene::refine::PieceBuilder>,
    pieces: Vec<bonk_scene::refine::Piece>,
    solution: Option<bonk_scene::refine::Solution>,
    map: Option<SurfelMap>,
}

#[wasm_bindgen]
impl Sharpener {
    /// Bytes of the capture's head to fetch: its first 12 bytes say how long
    /// the manifest is.
    pub fn head_len(prefix: &[u8]) -> Result<usize, JsError> {
        let len = bonk_scene::capture::CaptureManifest::len_from_prefix(prefix)
            .map_err(|e| JsError::new(&e))?;
        Ok(bonk_scene::capture::CaptureManifest::PREFIX + len)
    }

    /// The surfel size a phone can afford for a capture of `frames` keyframes
    /// (0 = too long to sharpen here). Measured with the streamed pass: a
    /// 4.8-minute, 1,037-frame scan peaked at 933 MB of WebAssembly memory at
    /// 6 mm and 678 MB at 8 mm; an 8-minute one needed 1.96 GB at 6 mm.
    /// WebAssembly memory never shrinks, and the phone's web view also holds
    /// the live twin and the GPU buffers.
    pub fn cell_for(frames: usize) -> f32 {
        match frames {
            0..=500 => 0.006,
            501..=1100 => 0.008,
            _ => 0.0,
        }
    }

    /// Keyframes in a capture, from its head.
    pub fn frame_count(head: &[u8]) -> Result<usize, JsError> {
        let (m, _) =
            bonk_scene::capture::CaptureManifest::read(head).map_err(|e| JsError::new(&e))?;
        Ok(m.frames.len())
    }

    /// `head`: the capture's first `head_len` bytes. `cell`: final surfel
    /// size (0.006 = full detail). `piece_cell`: the coarser cell the
    /// alignment pieces are fused at, to save memory.
    #[wasm_bindgen(constructor)]
    pub fn new(head: &[u8], cell: f32, piece_cell: f32) -> Result<Sharpener, JsError> {
        let (m, base) =
            bonk_scene::capture::CaptureManifest::read(head).map_err(|e| JsError::new(&e))?;
        let infos: Vec<_> = m.frames.iter().map(|f| f.info()).collect();
        let skip = bonk_scene::refine::settled_start(&infos);
        let params = FuseParams {
            cell: cell.clamp(0.003, 0.05),
            ..FuseParams::default()
        };
        let plan = bonk_scene::refine::Plan::new(&infos, params, skip).with_piece_cell(piece_cell);
        let order = (0..plan.pieces())
            .flat_map(|p| plan.piece_frames(p).iter().map(move |&i| (p, i)))
            .collect();
        Ok(Sharpener {
            metas: m.frames,
            base,
            gravity: m.gravity,
            plan,
            order,
            pass: 0,
            pos: 0,
            builder: None,
            pieces: Vec::new(),
            solution: None,
            map: None,
        })
    }

    /// The next frame's `[offset, length]` in the capture file, or empty when
    /// every frame has been fed twice.
    pub fn next_range(&self) -> Vec<f64> {
        if self.pass >= 2 {
            return Vec::new();
        }
        let m = &self.metas[self.order[self.pos].1];
        vec![(self.base as u64 + m.offset) as f64, m.length as f64]
    }

    /// Share done, 0…1 (aligning is the first half, fusing the second).
    pub fn progress(&self) -> f32 {
        if self.order.is_empty() || self.pass >= 2 {
            return 1.0;
        }
        (self.pass as f32 + self.pos as f32 / self.order.len() as f32) / 2.0
    }

    /// Feed the bytes `next_range` asked for.
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), JsError> {
        if self.pass >= 2 {
            return Ok(());
        }
        let (p, i) = self.order[self.pos];
        let frame = self.metas[i]
            .decode(chunk)
            .map_err(|e| JsError::new(&format!("frame {i}: {e}")))?;
        if self.pass == 0 {
            let b = self.builder.get_or_insert_with(|| self.plan.piece(p));
            b.add(&frame);
            let last = self.order.get(self.pos + 1).is_none_or(|n| n.0 != p);
            if last && let Some(b) = self.builder.take() {
                self.pieces.push(b.finish());
            }
        } else if let (Some(sol), Some(map)) = (&self.solution, &mut self.map) {
            let mut frame = frame;
            if let Some(pose) = sol.pose(p, &frame) {
                frame.pose = pose;
            }
            let _ = map.integrate(&frame);
        }
        self.pos += 1;
        if self.pos == self.order.len() {
            self.pos = 0;
            self.pass += 1;
            if self.pass == 1 {
                // Aligned: solve (this frees the pieces), then fuse again.
                let sol = self.plan.solve(std::mem::take(&mut self.pieces));
                self.map = Some(sol.new_map());
                self.solution = Some(sol);
            }
        }
        Ok(())
    }

    /// What drift correction did: `{pieces, pairs_kept, corrections…}`.
    pub fn report_json(&self) -> String {
        self.solution
            .as_ref()
            .and_then(|s| serde_json::to_string(&s.report).ok())
            .unwrap_or_default()
    }

    /// The full-detail twin. `semantics`: the phone's scene labels (or empty).
    /// `views_from`: the live twin, whose keyframe views it keeps (for the
    /// phone's object identification).
    pub fn finish(
        &mut self,
        voxel_size: f32,
        semantics: &[u8],
        views_from: &Playground,
    ) -> Result<Playground, JsError> {
        if self.pass < 2 {
            return Err(JsError::new("the capture is not fully fed yet"));
        }
        let map = self
            .map
            .take()
            .ok_or_else(|| JsError::new("already finished"))?;
        let splats = map.to_splats();
        drop(map);
        let labels = if semantics.is_empty() {
            None
        } else {
            Some(
                bonk_scene::semantic::SemanticPoints::read(semantics)
                    .map_err(|e| JsError::new(&e))?,
            )
        };
        let mut scene = scene_from_scan(
            splats,
            self.gravity,
            voxel_size.clamp(0.01, 0.1),
            labels.as_ref(),
        )?;
        find_fronts(&mut scene)?;
        let mut pg = Playground::empty();
        pg.voxel_size = voxel_size;
        pg.scene = Some(scene);
        pg.views = views_from.views.clone();
        pg.rebuild_physics();
        Ok(pg)
    }
}

/// Read frames out of a `.bonkcap` so the browser can replay a recorded scan
/// through exactly the same `Scanner::add_frame` path the phone uses.
#[wasm_bindgen]
pub struct CaptureReader {
    cap: Capture,
}

#[wasm_bindgen]
impl CaptureReader {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<CaptureReader, JsError> {
        Ok(CaptureReader {
            cap: Capture::read(bytes).map_err(|e| JsError::new(&e))?,
        })
    }

    pub fn len(&self) -> usize {
        self.cap.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cap.frames.is_empty()
    }

    pub fn device(&self) -> String {
        self.cap.device.clone()
    }

    /// `{width, height, intrinsics:[fx,fy,cx,cy], pose:[16], timestamp, hasConfidence}`
    pub fn meta_json(&self, i: usize) -> String {
        self.cap.frames.get(i).map_or_else(String::new, |f| {
            serde_json::json!({
                "width": f.width, "height": f.height,
                "intrinsics": [f.intrinsics.fx, f.intrinsics.fy, f.intrinsics.cx, f.intrinsics.cy],
                "pose": f.pose, "timestamp": f.timestamp, "hasConfidence": f.confidence.is_some(),
                "colorWidth": f.color_width, "colorHeight": f.color_height,
                "exposureOffset": f.exposure_offset, "trackingOk": f.tracking_ok,
            })
            .to_string()
        })
    }

    pub fn depth(&self, i: usize) -> Vec<f32> {
        self.cap
            .frames
            .get(i)
            .map(|f| f.depth.clone())
            .unwrap_or_default()
    }

    pub fn confidence(&self, i: usize) -> Vec<u8> {
        self.cap
            .frames
            .get(i)
            .and_then(|f| f.confidence.clone())
            .unwrap_or_default()
    }

    pub fn rgb(&self, i: usize) -> Vec<u8> {
        self.cap
            .frames
            .get(i)
            .map(|f| f.rgb.clone())
            .unwrap_or_default()
    }
}

#[wasm_bindgen]
impl Playground {
    /// Add a robot: `kind` is "rover", "arm", "drone", or "urdf" with `urdf`
    /// text. It is placed on whatever surface is under (x, z). Returns its index.
    pub fn add_robot(
        &mut self,
        kind: &str,
        urdf: &str,
        x: f32,
        z: f32,
        yaw: f32,
    ) -> Result<usize, JsError> {
        let text = if kind == "urdf" {
            urdf.to_string()
        } else {
            bonk_physics::robot::builtin(kind)
                .ok_or_else(|| JsError::new(&format!("unknown robot {kind:?}")))?
                .to_string()
        };
        let y = self.view_bounds()[4] + 0.5;
        let w = self.world()?;
        let id = w
            .add_robot(&text, kind, [x, y, z], yaw)
            .map_err(|e| JsError::new(&e))?;
        let hover_at = w
            .robot_obs(id)
            .map(|o| o.base.position)
            .unwrap_or([x, 0.5, z]);
        self.autopilots.push(Autopilot::for_kind(
            kind,
            [hover_at[0], hover_at[1] + 0.5, hover_at[2]],
        ));
        Ok(id)
    }

    pub fn robot_count(&self) -> usize {
        self.physics.as_ref().map_or(0, |p| p.robot_count())
    }

    /// Everything the robot senses, as JSON (see `bonk_physics::robot::RobotObs`).
    pub fn robot_obs(&self, id: usize) -> Result<String, JsError> {
        let p = self
            .physics
            .as_ref()
            .ok_or_else(|| JsError::new("no physics"))?;
        let obs = p.robot_obs(id).map_err(|e| JsError::new(&e))?;
        serde_json::to_string(&obs).map_err(err)
    }

    /// Command a robot: JSON `{"joints": {"name": {"velocity": 5}|{"position": 0.3}}, "rotors": [..]}`.
    pub fn robot_act(&mut self, id: usize, action: &str) -> Result<(), JsError> {
        let a: bonk_physics::robot::RobotAction = serde_json::from_str(action).map_err(err)?;
        self.world()?
            .robot_act(id, &a)
            .map_err(|e| JsError::new(&e))
    }

    /// Run the built-in controller for every robot whose autopilot is on.
    pub fn run_autopilots(&mut self, dt: f32) -> Result<(), JsError> {
        let Some(p) = self.physics.as_mut() else {
            return Ok(());
        };
        self.sim_time += dt;
        for (id, ap) in self.autopilots.iter_mut().enumerate() {
            if !ap.enabled {
                continue;
            }
            let Ok(obs) = p.robot_obs(id) else { continue };
            let mass = p.robot_total_mass(id);
            let a = ap.step(&obs, mass, dt, self.sim_time);
            p.robot_act(id, &a).map_err(|e| JsError::new(&e))?;
        }
        Ok(())
    }

    pub fn set_autopilot(&mut self, id: usize, on: bool) {
        if let Some(a) = self.autopilots.get_mut(id) {
            a.enabled = on;
        }
    }

    /// Move a drone autopilot's hover target.
    pub fn set_drone_target(&mut self, id: usize, x: f32, y: f32, z: f32) {
        if let Some(Autopilot { drone: Some(d), .. }) = self.autopilots.get_mut(id) {
            d.target = [x, y, z];
        }
    }

    pub fn remove_robots(&mut self) {
        if let Some(p) = &mut self.physics {
            p.remove_robots();
        }
        self.autopilots.clear();
    }

    /// Lidar hits of all robots (xyz each), for display.
    pub fn lidar_points(&self) -> Vec<f32> {
        self.physics
            .as_ref()
            .map_or_else(Vec::new, |p| p.robot_lidar_points())
    }

    /// Joint names, kinds and limits as JSON (for the controller UI).
    pub fn robot_joints(&self, id: usize) -> String {
        let j = self
            .physics
            .as_ref()
            .map_or_else(Vec::new, |p| p.robot_joints(id));
        serde_json::to_string(&j).unwrap_or_default()
    }
}

/// Built-in controllers ("autopilot") for the stock robots.
struct Autopilot {
    kind: String,
    enabled: bool,
    drone: Option<bonk_physics::controllers::DroneHover>,
}

impl Autopilot {
    fn for_kind(kind: &str, hover: [f32; 3]) -> Self {
        Autopilot {
            kind: kind.to_string(),
            enabled: matches!(kind, "rover" | "drone" | "arm"),
            drone: (kind == "drone").then(|| bonk_physics::controllers::DroneHover::new(hover)),
        }
    }

    fn step(
        &mut self,
        obs: &bonk_physics::robot::RobotObs,
        mass: f32,
        dt: f32,
        t: f32,
    ) -> bonk_physics::robot::RobotAction {
        use bonk_physics::controllers::{arm_routine, rover_wander};
        match (self.kind.as_str(), &mut self.drone) {
            ("rover", _) => rover_wander(obs, 0.3),
            ("arm", _) => arm_routine(t),
            ("drone", Some(d)) => d.step(obs, mass, dt),
            _ => bonk_physics::robot::RobotAction::default(),
        }
    }
}

/// Object categories the relabel UI can offer.
#[wasm_bindgen]
pub fn category_names() -> Vec<String> {
    [
        "sock", "towel", "shirt", "fabric", "shoe", "ball", "mug", "book", "keyboard", "mouse",
        "laptop", "phone", "bottle", "monitor", "object",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// Material names the UI can offer.
#[wasm_bindgen]
pub fn material_names() -> Vec<String> {
    bonk_material::priors::material_names()
        .map(String::from)
        .collect()
}

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}
