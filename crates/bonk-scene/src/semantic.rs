//! Scene labels from the capture device: ARKit's classified mesh (LiDAR
//! iPhones/iPads) as points with a class. Bonk Scan writes them at Finish
//! (`<scan>.semantic`, next to the `.bonkcap`).
//!
//! Segmentation uses them as a prior: surfaces ARKit calls wall, ceiling,
//! window or door are structure, so whatever leans on them separates from
//! them, and a blob that is mostly wall is never an object.
//!
//! Layout (little-endian): `"BONKSEM1"`, u32 count, then count × (f32 x, y, z,
//! u8 class). Classes are ARMeshClassification raw values.

use std::collections::HashMap;

use crate::math::Vec3;
use crate::voxel::VoxelGrid;

pub const MAGIC: &[u8; 8] = b"BONKSEM1";

pub const NONE: u8 = 0;
pub const WALL: u8 = 1;
pub const FLOOR: u8 = 2;
pub const CEILING: u8 = 3;
pub const TABLE: u8 = 4;
pub const SEAT: u8 = 5;
pub const WINDOW: u8 = 6;
pub const DOOR: u8 = 7;
const CLASSES: usize = 8;

pub fn class_name(c: u8) -> &'static str {
    match c {
        WALL => "wall",
        FLOOR => "floor",
        CEILING => "ceiling",
        TABLE => "table",
        SEAT => "seat",
        WINDOW => "window",
        DOOR => "door",
        _ => "none",
    }
}

/// Wall, ceiling, window, door: the room itself.
pub fn is_structure(c: u8) -> bool {
    matches!(c, WALL | CEILING | WINDOW | DOOR)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SemanticPoints {
    pub points: Vec<(Vec3, u8)>,
}

impl SemanticPoints {
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[..8] != MAGIC {
            return Err("not a .semantic file".into());
        }
        let n = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let body = &bytes[12..];
        if body.len() != n * 13 {
            return Err(format!(
                "semantic file: expected {} points, got {} bytes",
                n,
                body.len()
            ));
        }
        let f = |o: usize| f32::from_le_bytes([body[o], body[o + 1], body[o + 2], body[o + 3]]);
        let points = (0..n)
            .map(|i| {
                let o = i * 13;
                ([f(o), f(o + 4), f(o + 8)], body[o + 12])
            })
            .filter(|(p, c)| p.iter().all(|v| v.is_finite()) && (*c as usize) < CLASSES)
            .collect();
        Ok(Self { points })
    }

    pub fn write(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + self.points.len() * 13);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.points.len() as u32).to_le_bytes());
        for (p, c) in &self.points {
            for v in p {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.push(*c);
        }
        out
    }

    /// The class of each voxel the mesh touches: majority over the points in
    /// the voxel and its 26 neighbours (ARKit's mesh is coarser than the
    /// voxels and sits a few mm off the fused surface). At least 2 votes.
    pub fn voxel_labels(&self, grid: &VoxelGrid) -> HashMap<[i32; 3], u8> {
        let mut counts: HashMap<[i32; 3], [u32; CLASSES]> = HashMap::new();
        for (p, c) in &self.points {
            counts.entry(grid.key_of(*p)).or_default()[*c as usize] += 1;
        }
        let mut out = HashMap::new();
        for k in grid.occupied() {
            let mut sum = [0u32; CLASSES];
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(c) = counts.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                            for (s, v) in sum.iter_mut().zip(c) {
                                *s += v;
                            }
                        }
                    }
                }
            }
            let (best, votes) = sum
                .iter()
                .enumerate()
                .max_by_key(|(_, v)| **v)
                .map(|(i, v)| (i as u8, *v))
                .unwrap_or((NONE, 0));
            if votes >= 2 {
                out.insert(k, best);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_rejects_garbage() {
        let s = SemanticPoints {
            points: vec![([0.1, 0.2, 0.3], WALL), ([1.0, -0.5, 2.0], NONE)],
        };
        assert_eq!(SemanticPoints::read(&s.write()).unwrap(), s);
        assert!(SemanticPoints::read(b"BONKSEM1\x05\x00\x00\x00").is_err());
        assert!(SemanticPoints::read(b"nope").is_err());
    }
}
