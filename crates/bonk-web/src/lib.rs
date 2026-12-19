//! # bonk-web
//!
//! The WASM side of the playground. JavaScript owns the GPU and input; this
//! crate owns everything with physical meaning: parsing scenes, the gravity
//! frame, voxel baking, registration and the rigid-body world.
//!
//! Data never leaves the page: files arrive as bytes from a local file picker
//! or the local server, and `export_bundle` hands bytes back for a local save.

use bonk_physics::{BodySpec, PhysicsScene, SimMaterial};
use bonk_scene::registration::{self, Thresholds};
use bonk_scene::{
    GravityFrame, Scene, SplatCloud, VoxelGrid, VoxelProvenance, VoxelizeParams, bundle, ply, spz,
};
use wasm_bindgen::prelude::*;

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
}

fn err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

fn pack_splats(s: &SplatCloud) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len() * SPLAT_WORDS);
    for i in 0..s.len() {
        let p = s.positions[i];
        let c = s.rgb(i);
        let a = s.opacities[i];
        let rgba = [c[0], c[1], c[2], a].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u32);
        let packed = rgba[0] | rgba[1] << 8 | rgba[2] << 16 | rgba[3] << 24;
        let cov = s.covariance(i);
        out.extend_from_slice(&[p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), packed]);
        out.extend_from_slice(&[cov[0].to_bits(), cov[1].to_bits(), cov[2].to_bits(), 0]);
        out.extend_from_slice(&[cov[3].to_bits(), cov[4].to_bits(), cov[5].to_bits(), 0]);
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
        let mut pg = Playground {
            source: None,
            source_pick: None,
            scene: None,
            physics: None,
            accumulator: 0.0,
            instances: Vec::new(),
            voxel_size: 0.02,
        };
        if bundle::is_bundle(bytes) {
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
        match (&self.scene, &self.source) {
            (Some(s), _) => &s.splats,
            (None, Some(s)) => s,
            (None, None) => unreachable!("playground always holds splats"),
        }
    }

    pub fn splat_count(&self) -> usize {
        self.splats().len()
    }

    /// GPU-ready splats: per splat 12 words `[x y z rgba8] [cxx cxy cxz 0] [cyy cyz czz 0]`.
    pub fn splat_buffer(&self) -> Vec<u32> {
        pack_splats(self.splats())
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

    fn rebuild_physics(&mut self) {
        self.physics = self.scene.as_ref().and_then(|s| {
            s.voxels.as_ref().map(|v| {
                PhysicsScene::new(&v.grid, s.gravity.magnitude, SimMaterial::named("wood"))
            })
        });
        self.accumulator = 0.0;
    }

    /// Ray against the scene: collision field once gravity is known, a coarse
    /// source-frame grid before. Returns `[px py pz nx ny nz t]` or empty.
    pub fn raycast(&self, o: &[f32], d: &[f32]) -> Vec<f32> {
        let (origin, dir) = ([o[0], o[1], o[2]], [d[0], d[1], d[2]]);
        if let Some(p) = &self.physics {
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

    /// Advance physics by a rendered frame's `dt` (fixed 120 Hz steps inside).
    pub fn step(&mut self, frame_dt: f32) -> u32 {
        match &mut self.physics {
            Some(p) => p.advance(frame_dt, &mut self.accumulator),
            None => 0,
        }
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
