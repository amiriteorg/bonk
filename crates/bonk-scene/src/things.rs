//! What a scan's photos show, by name: "bed", "laptop", "wall".
//!
//! Geometry alone cannot tell a bed from the bag beside it, and on real
//! scans most of what [`crate::segment`] finds is lumps of something larger.
//! `python/label_scan.py` finds things in the photos and carries them onto
//! the scan (`<scan>.things`, next to the `.bonkcap`): points, each saying
//! which thing it is on. [`Scene::name_objects`] makes them the scene's
//! objects: loose things can be picked up, furniture stands in the room
//! until it is rearranged ([`crate::arrange`]).
//!
//! Layout (little-endian): `"BONKTHG1"`, u32 things, then per thing u8
//! length + UTF-8 name and f32 confidence; u32 points, then per point f32 x,
//! y, z (world frame) and u16 thing.

use std::collections::{BTreeMap, HashMap};

use crate::math::Vec3;
use crate::object::{BACKGROUND, LabelSource};
use crate::{Aabb, ObjectId, Scene, SceneError, SceneObject};

pub const MAGIC: &[u8; 8] = b"BONKTHG1";

/// Fewer voxels than this is not a thing.
const MIN_VOXELS: usize = 12;

/// The room itself.
pub fn is_structure(name: &str) -> bool {
    matches!(name, "wall" | "floor" | "ceiling" | "window" | "door")
}

/// Stands where it is until someone rearranges the room.
pub fn is_furniture(name: &str) -> bool {
    is_seat(name)
        || matches!(
            name,
            "table" | "cabinet" | "shelf" | "refrigerator" | "oven" | "washer"
        )
}

/// Lumps on these are cushions and covers, not things lying there.
fn is_seat(name: &str) -> bool {
    matches!(name, "bed" | "sofa" | "chair")
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Things {
    /// Name and confidence (0–1) of each.
    pub names: Vec<(String, f32)>,
    pub points: Vec<(Vec3, u16)>,
}

impl Things {
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let mut rest = bytes.strip_prefix(MAGIC).ok_or("not a .things file")?;
        let mut take = |n: usize| -> Result<&[u8], String> {
            if n > rest.len() {
                return Err("things file: cut short".into());
            }
            let (a, b) = rest.split_at(n);
            rest = b;
            Ok(a)
        };
        let word = |b: &[u8]| [b[0], b[1], b[2], b[3]];
        let n = u32::from_le_bytes(word(take(4)?)) as usize;
        if n > ObjectId::MAX as usize {
            return Err(format!("things file: {n} things"));
        }
        let mut names = Vec::with_capacity(n);
        for _ in 0..n {
            let len = take(1)?[0] as usize;
            let name = std::str::from_utf8(take(len)?)
                .map_err(|e| format!("things file: {e}"))?
                .to_owned();
            names.push((name, f32::from_le_bytes(word(take(4)?))));
        }
        let count = u32::from_le_bytes(word(take(4)?)) as usize;
        let body = take(
            count
                .checked_mul(14)
                .ok_or("things file: too many points")?,
        )?;
        let points = body
            .as_chunks::<14>()
            .0
            .iter()
            .map(|b| {
                let p = [0, 4, 8].map(|o| f32::from_le_bytes(word(&b[o..])));
                (p, u16::from_le_bytes([b[12], b[13]]))
            })
            .filter(|(p, t)| p.iter().all(|v| v.is_finite()) && (*t as usize) < names.len())
            .collect();
        Ok(Self { names, points })
    }

    pub fn write(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend((self.names.len() as u32).to_le_bytes());
        for (name, confidence) in &self.names {
            let name = &name.as_bytes()[..name.len().min(255)];
            out.push(name.len() as u8);
            out.extend(name);
            out.extend(confidence.to_le_bytes());
        }
        out.extend((self.points.len() as u32).to_le_bytes());
        for (p, t) in &self.points {
            out.extend(p.iter().flat_map(|v| v.to_le_bytes()));
            out.extend(t.to_le_bytes());
        }
        out
    }
}

impl Scene {
    /// Make the things the photos show the scene's objects. Run after
    /// [`Scene::segment_objects`] and [`Scene::find_joints`], before
    /// [`Scene::replace_look`].
    ///
    /// Objects found from the geometry stay only where the photos have
    /// nothing better to say: not where they are part of a named thing, nor
    /// where they are a lump of bed, wall or floor. Doors and drawers keep
    /// what is theirs. Returns (things named, geometric objects dropped).
    pub fn name_objects(&mut self, things: &Things) -> Result<(usize, usize), SceneError> {
        let grid = &self
            .voxels
            .as_ref()
            .ok_or_else(|| SceneError::Format("bake voxels before naming things".into()))?
            .grid;
        // Which thing each voxel is on: most points in it, or beside it.
        let mut count: HashMap<[i32; 3], BTreeMap<u16, u32>> = HashMap::new();
        for (p, t) in &things.points {
            *count
                .entry(grid.key_of(*p))
                .or_default()
                .entry(*t)
                .or_default() += 1;
        }
        let mut on: HashMap<[i32; 3], u16> = HashMap::new();
        for k in grid.occupied() {
            let mut sum: BTreeMap<u16, u32> = BTreeMap::new();
            for d in 0..27 {
                let n = [k[0] + d % 3 - 1, k[1] + d / 3 % 3 - 1, k[2] + d / 9 - 1];
                let weight = if n == k { 4 } else { 1 };
                for (t, c) in count.get(&n).into_iter().flatten() {
                    *sum.entry(*t).or_default() += weight * c;
                }
            }
            if let Some((t, _)) = sum
                .into_iter()
                .max_by_key(|(t, c)| (*c, std::cmp::Reverse(*t)))
            {
                on.insert(k, t);
            }
        }
        let name = |t: u16| things.names[t as usize].0.as_str();

        let mut voxels: BTreeMap<u16, Vec<[i32; 3]>> = BTreeMap::new();
        for (k, t) in &on {
            if !is_structure(name(*t)) {
                voxels.entry(*t).or_default().push(*k);
            }
        }
        voxels.retain(|_, v| v.len() >= MIN_VOXELS);
        let before = self.objects.len();
        self.objects.retain(|o| {
            if o.joint.is_some() || o.voxels.is_empty() || o.label_source == LabelSource::User {
                return true;
            }
            let (mut part_of, mut lump) = (0, 0);
            for t in o.voxels.iter().filter_map(|k| on.get(k)) {
                let n = name(*t);
                if is_structure(n) || is_seat(n) {
                    lump += 1;
                } else if !is_furniture(n) {
                    part_of += 1;
                }
            }
            // A thing the photos name owns even a third of it: two things
            // that touch come out of the geometry as one.
            2 * lump <= o.voxels.len() && 3 * part_of <= o.voxels.len()
        });
        let dropped = before - self.objects.len();

        let mut owner: HashMap<[i32; 3], ObjectId> = HashMap::new();
        for o in &self.objects {
            owner.extend(o.voxels.iter().map(|k| (*k, o.id)));
        }
        let mut next = self.objects.iter().map(|o| o.id).max().unwrap_or(0);
        let mut named = 0;
        for (t, mut v) in voxels {
            v.retain(|k| !owner.contains_key(k));
            if v.len() < MIN_VOXELS || next == ObjectId::MAX {
                continue;
            }
            v.sort_unstable();
            next += 1;
            named += 1;
            owner.extend(v.iter().map(|k| (*k, next)));
            self.objects.push(SceneObject {
                id: next,
                label: name(t).into(),
                bounds: Aabb::EMPTY.into(),
                material: None,
                mass_kg: None,
                mass_override_kg: None,
                movable: !is_furniture(name(t)),
                label_source: LabelSource::Model {
                    model: "photos".into(),
                    confidence: things.names[t as usize].1,
                },
                voxels: v,
                joint: None,
            });
        }
        let ids: Vec<ObjectId> = self
            .splats
            .positions
            .iter()
            .map(|p| owner.get(&grid.key_of(*p)).copied().unwrap_or(BACKGROUND))
            .collect();
        let mut bounds: HashMap<ObjectId, Aabb> = HashMap::new();
        for (p, id) in self.splats.positions.iter().zip(&ids) {
            bounds.entry(*id).or_insert(Aabb::EMPTY).grow(*p);
        }
        for o in self.objects.iter_mut().filter(|o| !o.voxels.is_empty()) {
            if let Some(b) = bounds.get(&o.id) {
                o.bounds = (*b).into();
            }
        }
        self.object_ids = Some(ids);
        Ok((named, dropped))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{VoxelizeParams, fixture};

    #[test]
    fn file_round_trip() {
        let t = Things {
            names: vec![("bed".into(), 0.9), ("wall".into(), 0.5)],
            points: vec![([1.0, 2.0, 3.0], 1), ([0.5, -2.0, 0.25], 0)],
        };
        let b = t.write();
        assert_eq!(Things::read(&b).unwrap(), t);
        for cut in 0..b.len() {
            assert!(Things::read(&b[..cut]).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn photos_name_the_furniture_and_what_is_on_it() {
        let (scene, things) = named_lounge();
        let find = |l: &str| scene.objects.iter().filter(|o| o.label == l).count();
        assert_eq!((find("sofa"), find("table"), find("shelf")), (1, 1, 1));
        for o in &scene.objects {
            assert_eq!(o.movable, !is_furniture(&o.label), "{}", o.label);
            assert!(!is_structure(&o.label));
        }
        let ids = scene.object_ids.as_ref().unwrap();
        let sofa = scene.objects.iter().find(|o| o.label == "sofa").unwrap();
        let on: Vec<_> = (0..ids.len()).filter(|&i| ids[i] == sofa.id).collect();
        let [lo, hi] = fixture::LOUNGE_SOFA;
        assert!(on.len() > 1000);
        assert!(on.iter().all(|&i| {
            let p = scene.splats.positions[i];
            (0..3).all(|a| p[a] > lo[a] - 0.05 && p[a] < hi[a] + 0.05)
        }));
        assert_eq!(things.names.len(), 5);
    }

    /// The lounge with labels as the photos would give them.
    pub(crate) fn named_lounge() -> (Scene, Things) {
        let f = fixture::lounge();
        let mut scene = Scene::from_source(f.splats_source, f.gravity).unwrap();
        scene.bake_voxels(VoxelizeParams::default()).unwrap();
        scene.segment_objects(&Default::default()).unwrap();
        let things = fixture::lounge_things(&scene);
        scene.name_objects(&things).unwrap();
        (scene, things)
    }
}
