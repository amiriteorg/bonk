//! The `.bonk` bundle: one file holding the splats, the voxel field derived
//! from them, the object table, materials and the gravity frame.
//!
//! ```text
//! 0      8 bytes  magic "BONKBNDL"
//! 8      u32 LE   container version (1)
//! 12     u32 LE   manifest length M
//! 16     M bytes  manifest (UTF-8 JSON, see `Manifest`)
//! 16+M   ...      chunk payloads, offsets relative to 16+M
//! ```
//!
//! Every chunk carries its SHA-256. The voxel chunk names the digest of the
//! splat chunk it was derived from; readers refuse a bundle where they differ.

use std::io::{Read, Write};

use serde::{Deserialize, Serialize};

use crate::object::{ObjectId, PhysicalMaterial, SceneObject};
use crate::registration::{self, Thresholds};
use crate::{GravityFrame, Scene, SceneError, VoxelField, VoxelGrid, VoxelProvenance, sha256_hex};

pub const MAGIC: &[u8; 8] = b"BONKBNDL";
pub const CONTAINER_VERSION: u32 = 1;
pub const EXTENSION: &str = "bonk";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRef {
    pub offset: u64,
    pub length: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Frame {
    pub units: String,
    pub up: String,
    pub gravity: GravityFrame,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplatsSection {
    pub encoding: String,
    pub count: u64,
    pub chunk: ChunkRef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoxelsSection {
    pub encoding: String,
    pub origin: [f32; 3],
    pub voxel_size: f32,
    pub dims: [u32; 3],
    pub occupied: u64,
    pub derived_from: String,
    pub provenance: VoxelProvenance,
    pub chunk: ChunkRef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectIdsSection {
    pub encoding: String,
    pub chunk: ChunkRef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub generator: String,
    pub frame: Frame,
    pub splats: SplatsSection,
    pub voxels: Option<VoxelsSection>,
    pub object_ids: Option<ObjectIdsSection>,
    pub objects: Vec<SceneObject>,
    pub materials: Vec<PhysicalMaterial>,
}

fn err<T>(m: impl Into<String>) -> Result<T, SceneError> {
    Err(SceneError::Format(m.into()))
}

/// Serialize a scene. Refuses scenes whose voxel field is stale.
pub fn write(scene: &Scene) -> Result<Vec<u8>, SceneError> {
    let splat_bytes = crate::encode_splats(&scene.splats)?;
    let splat_digest = sha256_hex(&splat_bytes);
    let mut payload: Vec<u8> = Vec::new();
    let mut push = |bytes: &[u8]| -> ChunkRef {
        let r = ChunkRef {
            offset: payload.len() as u64,
            length: bytes.len() as u64,
            sha256: sha256_hex(bytes),
        };
        payload.extend_from_slice(bytes);
        r
    };
    let splats = SplatsSection {
        encoding: "spz-v3".into(),
        count: scene.splats.len() as u64,
        chunk: push(&splat_bytes),
    };
    let voxels = match &scene.voxels {
        None => None,
        Some(v) => {
            if v.derived_from != splat_digest {
                return Err(SceneError::Registration(
                    "refusing to write: voxel field is stale (derived from different splats); re-bake it".into(),
                ));
            }
            Some(VoxelsSection {
                encoding: "bitset-u64le-deflate".into(),
                origin: v.grid.origin,
                voxel_size: v.grid.voxel_size,
                dims: v.grid.dims,
                occupied: v.grid.count() as u64,
                derived_from: v.derived_from.clone(),
                provenance: v.provenance.clone(),
                chunk: push(&v.grid.to_compressed()),
            })
        }
    };
    let object_ids = match &scene.object_ids {
        None => None,
        Some(ids) => {
            if ids.len() != scene.splats.len() {
                return err("object_ids length does not match splat count");
            }
            let mut enc =
                flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
            for id in ids {
                enc.write_all(&id.to_le_bytes())
                    .map_err(|e| SceneError::Format(e.to_string()))?;
            }
            let bytes = enc
                .finish()
                .map_err(|e| SceneError::Format(e.to_string()))?;
            Some(ObjectIdsSection {
                encoding: "u16le-deflate".into(),
                chunk: push(&bytes),
            })
        }
    };
    let manifest = Manifest {
        format: "bonk-bundle/1".into(),
        generator: format!("bonk-scene {}", env!("CARGO_PKG_VERSION")),
        frame: Frame {
            units: "m".into(),
            up: "+y".into(),
            gravity: scene.gravity,
        },
        splats,
        voxels,
        object_ids,
        objects: scene.objects.clone(),
        materials: scene.materials.clone(),
    };
    let json =
        serde_json::to_vec_pretty(&manifest).map_err(|e| SceneError::Format(e.to_string()))?;
    let mut out = Vec::with_capacity(16 + json.len() + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    out.extend_from_slice(&payload);
    Ok(out)
}

pub fn is_bundle(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[..8] == MAGIC
}

/// Parse only the manifest (cheap; used by `inspect`).
pub fn read_manifest(bytes: &[u8]) -> Result<(Manifest, usize), SceneError> {
    if !is_bundle(bytes) || bytes.len() < 16 {
        return err("not a .bonk bundle");
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != CONTAINER_VERSION {
        return err(format!("unsupported bundle version {version}"));
    }
    let len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let json = bytes
        .get(16..16 + len)
        .ok_or(SceneError::Format("manifest truncated".into()))?;
    let m: Manifest =
        serde_json::from_slice(json).map_err(|e| SceneError::Format(format!("manifest: {e}")))?;
    if m.format != "bonk-bundle/1" {
        return err(format!("unknown bundle format {:?}", m.format));
    }
    Ok((m, 16 + len))
}

fn chunk<'a>(
    bytes: &'a [u8],
    base: usize,
    c: &ChunkRef,
    name: &str,
) -> Result<&'a [u8], SceneError> {
    let start = base + c.offset as usize;
    let data = bytes
        .get(start..start + c.length as usize)
        .ok_or_else(|| SceneError::Format(format!("{name} chunk out of range")))?;
    if sha256_hex(data) != c.sha256 {
        return err(format!("{name} chunk is corrupt (sha256 mismatch)"));
    }
    Ok(data)
}

/// Read a bundle and verify chunk integrity, provenance and geometric registration.
pub fn read(bytes: &[u8]) -> Result<Scene, SceneError> {
    let scene = read_unchecked(bytes)?;
    if scene.voxels.is_some() {
        let report = registration::check(&scene, &Thresholds::default())?;
        if !report.passed {
            return Err(SceneError::Registration(report.reason.unwrap_or_default()));
        }
    }
    Ok(scene)
}

/// Read a bundle, verifying chunk hashes and the voxel provenance digest but
/// skipping the geometric registration check (for `inspect` on broken files).
pub fn read_unchecked(bytes: &[u8]) -> Result<Scene, SceneError> {
    let (m, base) = read_manifest(bytes)?;
    let splat_bytes = chunk(bytes, base, &m.splats.chunk, "splats")?;
    let splats = crate::spz::read(splat_bytes)?;
    if splats.len() as u64 != m.splats.count {
        return err("splat count does not match manifest");
    }
    let voxels = match &m.voxels {
        None => None,
        Some(v) => {
            if v.derived_from != m.splats.chunk.sha256 {
                return Err(SceneError::Registration(
                    "voxel field was derived from different splats than the ones in this bundle"
                        .into(),
                ));
            }
            let data = chunk(bytes, base, &v.chunk, "voxels")?;
            let grid = VoxelGrid::from_compressed(v.origin, v.voxel_size, v.dims, data)
                .map_err(SceneError::Format)?;
            Some(VoxelField {
                grid,
                provenance: v.provenance.clone(),
                derived_from: v.derived_from.clone(),
            })
        }
    };
    let object_ids = match &m.object_ids {
        None => None,
        Some(o) => {
            let data = chunk(bytes, base, &o.chunk, "object_ids")?;
            let mut raw = Vec::new();
            flate2::read::DeflateDecoder::new(data)
                .read_to_end(&mut raw)
                .map_err(|e| SceneError::Format(e.to_string()))?;
            if raw.len() != splats.len() * 2 {
                return err("object_ids length does not match splat count");
            }
            Some(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| ObjectId::from_le_bytes(*c))
                    .collect(),
            )
        }
    };
    Ok(Scene {
        splats,
        gravity: m.frame.gravity,
        voxels,
        objects: m.objects,
        materials: m.materials,
        object_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{VoxelizeParams, fixture};

    fn desk() -> Scene {
        let f = fixture::desk(fixture::DeskOptions::small());
        let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        s.objects = f.objects;
        s.assign_object_ids_by_bounds();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        s
    }

    #[test]
    fn where_a_trained_look_is_thin_the_scan_fills_in() {
        let mut s = desk();
        let scan = s.splats.clone();
        // A look that only covers the left half of the room.
        let look = scan.retain(|i| scan.positions[i][0] < 0.0);
        let left = look.len();
        let (kept, _) = s.replace_look(look, "half.ply", crate::LOOK_FILL).unwrap();
        let right = s.splats.positions.iter().filter(|p| p[0] > 0.1).count();
        let scan_right = scan.positions.iter().filter(|p| p[0] > 0.1).count();
        assert!(kept == left, "kept {kept} of {left}");
        assert!(
            right * 10 >= scan_right * 9,
            "right half: {right} splats, the scan has {scan_right}"
        );
        read(&write(&s).unwrap()).expect("the player loads it");
    }

    #[test]
    fn a_trained_look_loses_its_floaters_and_still_loads() {
        let mut s = desk();
        // A "trained" look: the scan's splats all 1.5 cm up off their voxels
        // (Gaussians sit on the visible surface, not inside voxels; on a real
        // scan that made the alignment search call it a 2 cm drift), plus a
        // tenth as many floaters out in the air.
        let mut look = s.splats.clone();
        for p in &mut look.positions {
            p[1] += 0.015;
        }
        let mut drifted = s.clone();
        let n = look.len();
        let floaters = look.retain(|i| i % 10 == 0);
        let mut far = floaters.clone();
        for p in &mut far.positions {
            *p = [p[0] * 3.0 + 4.0, p[1] + 2.5, p[2] * 3.0 - 4.0];
        }
        look.positions.extend(far.positions);
        look.log_scales.extend(far.log_scales);
        look.rotations.extend(far.rotations);
        look.opacities.extend(far.opacities);
        look.sh_dc.extend(far.sh_dc);
        look.sh_rest.extend(far.sh_rest);
        let (kept, _) = s.replace_look(look, "test.ply", crate::LOOK_FILL).unwrap();
        assert!(
            kept >= n * 95 / 100 && kept <= n,
            "kept {kept} of {n} (+{} floaters)",
            floaters.len()
        );
        let back = read(&write(&s).unwrap()).expect("the player loads it");
        assert!(matches!(
            back.voxels.unwrap().provenance,
            crate::VoxelProvenance::Scan { .. }
        ));
        // A look that really is off (6 cm) is still refused.
        let mut off = drifted.splats.clone();
        for p in &mut off.positions {
            p[0] += 0.06;
        }
        let e = drifted
            .replace_look(off, "off.ply", crate::LOOK_FILL)
            .unwrap_err();
        assert!(e.to_string().contains("offset"), "{e}");
    }

    #[test]
    fn roundtrip_preserves_everything() {
        let s = desk();
        let bytes = write(&s).unwrap();
        let back = read(&bytes).unwrap();
        assert_eq!(back.splats, s.splats);
        assert_eq!(back.voxels, s.voxels);
        assert_eq!(back.objects, s.objects);
        assert_eq!(back.object_ids, s.object_ids);
        assert_eq!(back.gravity, s.gravity);
        // Deterministic encoding.
        assert_eq!(write(&back).unwrap(), bytes);
    }

    #[test]
    fn refuses_stale_voxels_on_write() {
        let mut s = desk();
        s.splats.positions[0][1] += 0.5;
        assert!(matches!(write(&s), Err(SceneError::Registration(_))));
    }

    #[test]
    fn detects_corruption() {
        let s = desk();
        let mut bytes = write(&s).unwrap();
        let n = bytes.len();
        bytes[n - 10] ^= 0xff;
        assert!(read(&bytes).is_err());
    }
}
