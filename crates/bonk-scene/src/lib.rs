//! # bonk-scene
//!
//! The Bonk scene container. One source of truth, derived twice
//! (principle 4): a Gaussian splat cloud for rendering and a voxel occupancy
//! field for collision, both in the same gravity-aligned world frame
//! (metres, +Y up). The voxel field records a SHA-256 of the exact splat
//! bytes it was derived from; a mismatch is refused as a data-loss bug.

// Index loops over xyz read clearer than iterator chains in geometry code.
#![allow(clippy::needless_range_loop)]

pub mod arrange;
pub mod articulate;
pub mod bundle;
pub mod capture;
pub mod facing;
pub mod fixture;
pub mod fuse;
pub mod gravity;
pub mod light;
pub mod math;
pub mod object;
pub mod ply;
pub mod refine;
pub mod registration;
pub mod segment;
pub mod semantic;
pub mod splat;
pub mod spz;
pub mod things;
pub mod voxel;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use gravity::{GravityFrame, GravitySource};
pub use object::{
    Estimate, Joint, JointKind, LabelSource, MaterialSource, ObjectId, PhysicalMaterial,
    SceneObject,
};
pub use splat::{Aabb, SplatCloud};
pub use voxel::{VoxelGrid, VoxelizeParams};

/// Where a voxel field came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VoxelProvenance {
    /// Baked by [`voxel::voxelize`] from this scene's splats.
    Baked { params: VoxelizeParams },
    /// Imported from another tool (e.g. PlayCanvas splat-transform `.voxel.json`).
    Imported { tool: String, note: String },
    /// Baked from the scan's own LiDAR surfels; the splats are a different
    /// look for the same place (e.g. trained on its photos, `look` names
    /// it). They lie on the measured surfaces, not inside their voxels, so
    /// registration asks only that they lie within a voxel of them.
    Scan {
        params: VoxelizeParams,
        look: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct VoxelField {
    pub grid: VoxelGrid,
    pub provenance: VoxelProvenance,
    /// SHA-256 (hex) of the SPZ encoding of the splats this field belongs to.
    pub derived_from: String,
}

/// A complete scene in the world (gravity) frame.
#[derive(Debug, Clone)]
pub struct Scene {
    /// Splats in the world frame (+Y up), already quantised to SPZ precision.
    pub splats: SplatCloud,
    pub gravity: GravityFrame,
    pub voxels: Option<VoxelField>,
    pub objects: Vec<SceneObject>,
    pub materials: Vec<PhysicalMaterial>,
    /// Optional per-splat object id (0 = background).
    pub object_ids: Option<Vec<ObjectId>>,
}

#[derive(Debug)]
pub enum SceneError {
    Format(String),
    /// The two representations disagree (stale voxels, drift, wrong frame).
    Registration(String),
}

impl std::fmt::Display for SceneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SceneError::Format(m) => write!(f, "{m}"),
            SceneError::Registration(m) => write!(f, "registration: {m}"),
        }
    }
}

impl std::error::Error for SceneError {}

impl From<spz::SpzError> for SceneError {
    fn from(e: spz::SpzError) -> Self {
        SceneError::Format(e.to_string())
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Default for [`Scene::replace_look`]'s `fill_below`: summed opacity in the
/// 3×3×3 voxels around a measured voxel below which a replaced look counts
/// as thin there, and the scan's own splats fill in. Swept on a real scan
/// (0, 0.25, 0.5, 1, 2): 0.25 was the lowest that filled the floor the look
/// had left bare, and higher values buried the trained detail in scan blotches.
pub const LOOK_FILL: f32 = 0.25;

/// Largest splat (σ, metres) a replaced look keeps: bigger ones are fog.
const MAX_LOOK_SIGMA: f32 = 0.25;

/// SPZ settings used for splats inside a bundle.
pub const BUNDLE_SPZ: spz::WriteOptions = spz::WriteOptions {
    version: 3,
    fractional_bits: 12,
};

/// The canonical byte encoding of a splat cloud inside a bundle.
pub fn encode_splats(splats: &SplatCloud) -> Result<Vec<u8>, SceneError> {
    Ok(spz::write(splats, BUNDLE_SPZ)?)
}

impl Scene {
    /// Build a scene from splats in their *source* frame plus a gravity frame.
    /// Splats are rotated into the world frame and quantised to bundle precision.
    pub fn from_source(mut splats: SplatCloud, gravity: GravityFrame) -> Result<Self, SceneError> {
        splats.validate().map_err(SceneError::Format)?;
        splats.transform(gravity.world_from_source(), [0.0; 3]);
        let splats = spz::quantize(&splats, BUNDLE_SPZ)?;
        Ok(Scene {
            splats,
            gravity,
            voxels: None,
            objects: Vec::new(),
            materials: Vec::new(),
            object_ids: None,
        })
    }

    pub fn splat_digest(&self) -> Result<String, SceneError> {
        Ok(sha256_hex(&encode_splats(&self.splats)?))
    }

    /// Bake (or re-bake) the collision field from the current splats.
    pub fn bake_voxels(&mut self, params: VoxelizeParams) -> Result<(), SceneError> {
        let grid = voxel::voxelize(&self.splats, &params);
        self.voxels = Some(VoxelField {
            grid,
            provenance: VoxelProvenance::Baked { params },
            derived_from: self.splat_digest()?,
        });
        Ok(())
    }

    /// Attach a voxel grid expressed in the *source* frame (e.g. from
    /// splat-transform), resampling it into the world frame.
    pub fn attach_source_voxels(
        &mut self,
        grid: &VoxelGrid,
        provenance: VoxelProvenance,
    ) -> Result<(), SceneError> {
        let q = self.gravity.world_from_source();
        let world = if q == math::QUAT_IDENTITY {
            grid.clone()
        } else {
            grid.transformed(q, [0.0; 3], grid.voxel_size)
        };
        self.voxels = Some(VoxelField {
            grid: world,
            provenance,
            derived_from: self.splat_digest()?,
        });
        Ok(())
    }

    /// Assign per-splat object ids from object bounds (a manual/bounds
    /// segmentation stand-in until learned segmentation lands in Phase 3).
    /// Smaller objects win where bounds overlap.
    pub fn assign_object_ids_by_bounds(&mut self) {
        let mut order: Vec<&SceneObject> = self.objects.iter().collect();
        order.sort_by(|a, b| a.bounds.volume().total_cmp(&b.bounds.volume()));
        let ids = self
            .splats
            .positions
            .iter()
            .map(|&p| {
                order
                    .iter()
                    .find(|o| o.bounds.contains(p))
                    .map_or(object::BACKGROUND, |o| o.id)
            })
            .collect();
        self.object_ids = Some(ids);
    }

    /// Segment the scan into support surfaces and loose objects (see
    /// [`segment`]). Replaces the object table with one movable object per
    /// segment, labelled by its geometric guess, and tags every splat with
    /// its object id. Returns the number of objects found.
    pub fn segment_objects(
        &mut self,
        params: &segment::SegmentParams,
    ) -> Result<usize, SceneError> {
        self.segment_objects_with(params, None)
    }

    /// Like [`Scene::segment_objects`], with the capture device's scene labels
    /// (ARKit's classified mesh) as a prior when there are some.
    pub fn segment_objects_with(
        &mut self,
        params: &segment::SegmentParams,
        semantics: Option<&semantic::SemanticPoints>,
    ) -> Result<usize, SceneError> {
        let v = self
            .voxels
            .as_ref()
            .ok_or_else(|| SceneError::Format("bake voxels before segmenting".into()))?;
        let labels = semantics.map(|s| s.voxel_labels(&v.grid));
        let seg = segment::segment_with(&self.splats, &v.grid, params, labels.as_ref());
        if seg.objects.len() >= ObjectId::MAX as usize {
            return Err(SceneError::Format("too many objects".into()));
        }
        let mut ids = vec![object::BACKGROUND; self.splats.len()];
        self.objects.clear();
        self.materials.clear();
        for (i, o) in seg.objects.iter().enumerate() {
            let id = (i + 1) as ObjectId;
            for &s in &o.splats {
                ids[s as usize] = id;
            }
            self.objects.push(SceneObject {
                id,
                label: o.guess.label().into(),
                bounds: o.bounds.into(),
                material: None,
                mass_kg: None,
                mass_override_kg: None,
                movable: true,
                label_source: LabelSource::Geometry,
                voxels: o.voxels.clone(),
                joint: None,
            });
        }
        self.object_ids = Some(ids);
        Ok(seg.objects.len())
    }

    /// Find the doors and drawers in the furniture (see [`articulate`]) and
    /// add each to the object table with its joint. Run after segmenting (it
    /// takes only what no object owns) and before replacing the look (it
    /// reads the scan's own surfels). Returns how many were found.
    pub fn find_joints(&mut self) -> Result<usize, SceneError> {
        let v = self
            .voxels
            .as_ref()
            .ok_or_else(|| SceneError::Format("bake voxels before looking for joints".into()))?;
        // Joints from an earlier find go; the user's own corrections stay.
        let old: Vec<ObjectId> = self
            .objects
            .iter()
            .filter(|o| o.joint.is_some() && o.label_source != LabelSource::User)
            .map(|o| o.id)
            .collect();
        self.objects.retain(|o| !old.contains(&o.id));
        for x in self.object_ids.iter_mut().flatten() {
            if old.contains(x) {
                *x = object::BACKGROUND;
            }
        }
        let kept: Vec<Joint> = self.objects.iter().filter_map(|o| o.joint).collect();
        // Named furniture gives up its fronts.
        let furniture: std::collections::HashSet<ObjectId> = self
            .objects
            .iter()
            .filter(|o| !o.movable && o.joint.is_none())
            .map(|o| o.id)
            .collect();
        let mut taken: std::collections::HashSet<[i32; 3]> = self
            .objects
            .iter()
            .filter(|o| !furniture.contains(&o.id))
            .flat_map(|o| o.voxels.iter().copied())
            .collect();
        let mut fronts = articulate::find_fronts(&self.splats);
        fronts.retain(|j| !kept.iter().any(|k| articulate::overlap(k, j)));
        let mut ids = match self.object_ids.take() {
            Some(ids) => ids,
            None => vec![object::BACKGROUND; self.splats.len()],
        };
        let mut next = self.objects.iter().map(|o| o.id).max().unwrap_or(0);
        let mut found = 0;
        for joint in fronts {
            let voxels: Vec<[i32; 3]> = articulate::voxels_of(&joint, &v.grid)
                .into_iter()
                .filter(|k| taken.insert(*k))
                .collect();
            if voxels.is_empty() || next == ObjectId::MAX {
                continue;
            }
            next += 1;
            let mut bounds = Aabb::EMPTY;
            for (i, p) in self.splats.positions.iter().enumerate() {
                if (ids[i] == object::BACKGROUND || furniture.contains(&ids[i]))
                    && articulate::on_front(&joint, *p)
                {
                    ids[i] = next;
                    bounds.grow(*p);
                }
            }
            for o in self
                .objects
                .iter_mut()
                .filter(|o| furniture.contains(&o.id))
            {
                o.voxels.retain(|k| !voxels.contains(k));
            }
            self.objects.push(SceneObject {
                id: next,
                label: joint.kind.label().into(),
                bounds: bounds.into(),
                material: None,
                mass_kg: None,
                mass_override_kg: None,
                movable: false,
                label_source: LabelSource::Geometry,
                voxels,
                joint: Some(joint),
            });
            found += 1;
        }
        self.object_ids = Some(ids);
        Ok(found)
    }

    /// Correct how a door or drawer opens; `None` makes it part of the room
    /// again. The user said so, which later finds respect.
    pub fn set_joint(&mut self, id: ObjectId, kind: Option<JointKind>) -> Result<(), SceneError> {
        let i = self
            .objects
            .iter()
            .position(|o| o.id == id && o.joint.is_some())
            .ok_or_else(|| SceneError::Format(format!("object {id} has no joint")))?;
        let Some(kind) = kind else {
            self.objects.remove(i);
            for x in self.object_ids.iter_mut().flatten() {
                if *x == id {
                    *x = object::BACKGROUND;
                }
            }
            return Ok(());
        };
        let o = &mut self.objects[i];
        if let Some(j) = &mut o.joint {
            j.set_kind(kind);
        }
        o.label = kind.label().into();
        o.label_source = LabelSource::User;
        o.mass_kg = None; // a drawer has a box behind its front, a door has not
        Ok(())
    }

    /// Swap in a different look for the same place (e.g. Gaussian splats
    /// trained on the scan's photos, in the world frame), keeping the
    /// geometry: voxels, objects and materials stay as measured. Each new
    /// splat belongs to the object whose voxels it sits in (or next to), so
    /// a knocked-over object carries its new look with it. The voxel field
    /// is re-stamped as derived from the new splats: they register to it.
    ///
    /// Splats farther than a voxel from the measured geometry are dropped:
    /// a look trained on photos grows floaters and fog (on a real scan, 23 %
    /// of the trained splats lay over 5 cm off any measured surface, some
    /// 11 m out). Returns (splats of the look kept, scan splats filled in).
    /// `fill_below`: summed opacity of the look in the 3×3×3 voxels around a
    /// scan splat below which the scan splat stays (0 = never fill;
    /// [`LOOK_FILL`] is the default).
    pub fn replace_look(
        &mut self,
        splats: SplatCloud,
        name: &str,
        fill_below: f32,
    ) -> Result<(usize, usize), SceneError> {
        splats.validate().map_err(SceneError::Format)?;
        let v = self
            .voxels
            .as_ref()
            .ok_or_else(|| SceneError::Format("bake voxels before replacing the look".into()))?;
        // First: does the look sit where the scan is? Judged before pruning,
        // which would otherwise keep whatever happens to land on geometry (a
        // floor shifted sideways is still on the floor). Floaters lower every
        // shift's score alike, so they do not fool the search.
        let fit = registration::check_geometry(
            &splats,
            &v.grid,
            &registration::Thresholds {
                min_coverage_strict: 0.0,
                min_coverage_near: 0.0,
                overlay: true,
                ..Default::default()
            },
        );
        if fit.best_offset_voxels != [0, 0, 0] {
            return Err(SceneError::Registration(format!(
                "the new look is offset from the scan by {:?} voxels: wrong frame or a different capture?",
                fit.best_offset_voxels
            )));
        }
        let splats = splats.retain(|i| {
            v.grid.any_within(v.grid.key_of(splats.positions[i]), 1)
                && splats.max_sigma(i) <= MAX_LOOK_SIGMA
        });
        if splats.is_empty() {
            return Err(SceneError::Registration(
                "no splat of the new look lies on the measured geometry: wrong frame?".into(),
            ));
        }
        // Where the new look is thin on a measured surface (photos dark,
        // blurred or few there: on a real scan the floor showed the grid
        // through it), the measured splats stay and fill in.
        let mut cover: std::collections::HashMap<[i32; 3], f32> = std::collections::HashMap::new();
        for i in 0..splats.len() {
            *cover.entry(v.grid.key_of(splats.positions[i])).or_default() += splats.opacities[i];
        }
        // Thin = next to nothing in the 3×3×3 voxels around it. (Summed over
        // a voxel and its 6 neighbours with a threshold of 1, the real
        // trained look counted as thin almost everywhere: 1.8 M scan splats
        // buried its 0.8 M.)
        let thin = |k: [i32; 3]| {
            let mut sum = 0.0;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        sum += cover
                            .get(&[k[0] + dx, k[1] + dy, k[2] + dz])
                            .copied()
                            .unwrap_or(0.0);
                    }
                }
            }
            sum < fill_below
        };
        let fill = self
            .splats
            .retain(|i| thin(v.grid.key_of(self.splats.positions[i])));
        let (kept, filled) = (splats.len(), fill.len());
        let mut splats = splats;
        facing::face_like(&mut splats, &self.splats);
        splats.append_lower_degree(&fill);
        let splats = spz::quantize(&splats, BUNDLE_SPZ)?;
        let mut owner = std::collections::HashMap::new();
        for o in &self.objects {
            for &k in &o.voxels {
                owner.insert(k, o.id);
            }
        }
        let ids = splats
            .positions
            .iter()
            .map(|&p| {
                let k = v.grid.key_of(p);
                if let Some(&id) = owner.get(&k) {
                    return id;
                }
                // A surface splat may sit just outside its object's voxels.
                for d in [
                    [1, 0, 0],
                    [-1, 0, 0],
                    [0, 1, 0],
                    [0, -1, 0],
                    [0, 0, 1],
                    [0, 0, -1],
                ] {
                    if let Some(&id) = owner.get(&[k[0] + d[0], k[1] + d[1], k[2] + d[2]]) {
                        return id;
                    }
                }
                object::BACKGROUND
            })
            .collect();
        self.splats = splats;
        self.object_ids = Some(ids);
        let digest = self.splat_digest()?;
        if let Some(v) = &mut self.voxels {
            v.derived_from = digest;
            let params = match &v.provenance {
                VoxelProvenance::Baked { params } | VoxelProvenance::Scan { params, .. } => *params,
                VoxelProvenance::Imported { .. } => VoxelizeParams {
                    voxel_size: v.grid.voxel_size,
                    ..Default::default()
                },
            };
            v.provenance = VoxelProvenance::Scan {
                params,
                look: name.into(),
            };
        }
        Ok((kept, filled))
    }

    pub fn stats(&self) -> SceneStats {
        let b = self.splats.bounds();
        SceneStats {
            splat_count: self.splats.len(),
            sh_degree: self.splats.sh_degree,
            bounds_min: b.min,
            bounds_max: b.max,
            gravity_source: format!("{:?}", self.gravity.source),
            gravity_down_in_source: self.gravity.down_in_source,
            voxel_size: self.voxels.as_ref().map(|v| v.grid.voxel_size),
            voxel_dims: self.voxels.as_ref().map(|v| v.grid.dims),
            voxel_occupied: self.voxels.as_ref().map(|v| v.grid.count()),
            voxel_provenance: self.voxels.as_ref().map(|v| v.provenance.clone()),
            objects: self
                .objects
                .iter()
                .map(|o| (o.id, o.label.clone()))
                .collect(),
            materials: self.materials.iter().map(|m| m.name.clone()).collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SceneStats {
    pub splat_count: usize,
    pub sh_degree: u8,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub gravity_source: String,
    pub gravity_down_in_source: [f32; 3],
    pub voxel_size: Option<f32>,
    pub voxel_dims: Option<[u32; 3]>,
    pub voxel_occupied: Option<usize>,
    pub voxel_provenance: Option<VoxelProvenance>,
    pub objects: Vec<(ObjectId, String)>,
    pub materials: Vec<String>,
}
