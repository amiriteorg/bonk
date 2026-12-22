//! Volume → mass.
//!
//! Scans see surfaces, not interiors, and objects resting on a table have no
//! bottom. We therefore estimate an *envelope* volume: inside the object's
//! bounds, a point is inside if it lies below the object's top surface in its
//! column (a height map from the voxel field). Monte-Carlo sampling gives the
//! volume with a sampling error; voxel quantisation adds a resolution error.
//! Mass = envelope × solidity × density, fused with the category mass prior.

use bonk_scene::{Estimate, Scene};

use crate::{fuse, priors, product};

/// Envelope volume of an object, m³, by Monte-Carlo sampling.
pub fn envelope_volume(
    scene: &Scene,
    object_index: usize,
    samples: u32,
) -> Result<Estimate, String> {
    let o = scene
        .objects
        .get(object_index)
        .ok_or("object index out of range")?;
    let v = scene.voxels.as_ref().ok_or("scene has no voxel field")?;
    let g = &v.grid;
    let (min, max) = (o.bounds.min, o.bounds.max);
    let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    if size.iter().any(|&s| s <= 0.0) {
        return Err("degenerate bounds".into());
    }
    // Height map of the object's top surface per (x, z) column.
    let k0 = g.key_of(min);
    let k1 = g.key_of(max);
    let (nx, nz) = ((k1[0] - k0[0] + 1) as usize, (k1[2] - k0[2] + 1) as usize);
    let mut top = vec![f32::NEG_INFINITY; nx * nz];
    // Ignore the support surface: voxels at or below the object's base layer.
    let base_key = g.key_of([min[0], min[1] + 0.5 * g.voxel_size, min[2]])[1];
    for x in k0[0]..=k1[0] {
        for z in k0[2]..=k1[2] {
            for y in (base_key + 1..=k1[1]).rev() {
                if g.get([x, y, z]) {
                    let i = (x - k0[0]) as usize + nx * (z - k0[2]) as usize;
                    top[i] = g.center_of([x, y, z])[1] + 0.5 * g.voxel_size;
                    break;
                }
            }
        }
    }
    // Deterministic low-discrepancy samples (R3 sequence).
    let (a1, a2, a3) = (0.819_172_5f64, 0.671_043_5f64, 0.549_700_5f64);
    let mut inside = 0u32;
    for i in 0..samples {
        let f = i as f64 + 0.5;
        let u = [
            (f * a1).fract() as f32,
            (f * a2).fract() as f32,
            (f * a3).fract() as f32,
        ];
        let p = [
            min[0] + u[0] * size[0],
            min[1] + u[1] * size[1],
            min[2] + u[2] * size[2],
        ];
        let k = g.key_of(p);
        let (ix, iz) = (k[0] - k0[0], k[2] - k0[2]);
        if ix < 0 || iz < 0 || ix as usize >= nx || iz as usize >= nz {
            continue;
        }
        if p[1] <= top[ix as usize + nx * iz as usize] {
            inside += 1;
        }
    }
    if inside == 0 {
        return Err("no envelope (object thinner than a voxel or unseen from above)".into());
    }
    let box_vol = size[0] * size[1] * size[2];
    let frac = inside as f32 / samples as f32;
    let mean = frac * box_vol;
    let sampling = box_vol * (frac * (1.0 - frac) / samples as f32).sqrt();
    // Half a voxel of uncertainty on every face of the footprint/height.
    let min_extent = size.iter().copied().fold(f32::INFINITY, f32::min);
    let resolution = mean * (g.voxel_size / min_extent).min(1.0);
    Ok(Estimate::new(
        mean,
        (sampling * sampling + resolution * resolution).sqrt(),
    ))
}

/// Board of a drawer's box, metres (half the front's, as furniture is built).
pub const BOX_BOARD: f32 = 0.009;

/// Mass of an empty door or drawer (kg): its measured face × an assumed board,
/// plus a drawer's assumed box. What is *in* a drawer is not in here.
pub fn front_mass(j: &bonk_scene::Joint) -> Estimate {
    let mut boards = j.width * j.height * j.thickness;
    if j.kind == bonk_scene::JointKind::Slide {
        let walls = (j.width + 2.0 * j.depth) * 0.7 * j.height;
        boards += (walls + j.width * j.depth) * BOX_BOARD;
    }
    // Furniture boards run 12–25 mm; the density is the wood prior's.
    let density = priors::material("wood").map_or(priors::unknown().density, |m| m.density);
    product(Estimate::new(boards, 0.3 * boards), density)
}

/// Mass estimate for one object (kg): user override > fused(volume×density, category prior).
pub fn estimate_object_mass(scene: &Scene, object_index: usize) -> Result<Estimate, String> {
    let o = &scene.objects[object_index];
    if let Some(m) = o.mass_override_kg {
        return Ok(Estimate::exact(m));
    }
    let cat = priors::category(&o.label);
    let density = o
        .material
        .and_then(|i| scene.materials.get(i))
        .map(|m| m.density)
        .or_else(|| priors::material(cat.material).map(|m| m.density))
        .unwrap_or(priors::unknown().density);
    // No usable geometry → the category prior alone (honestly wide).
    let Ok(volume) = envelope_volume(scene, object_index, 20_000) else {
        return Ok(cat.mass);
    };
    let from_geometry = product(product(volume, cat.solidity), density);
    if from_geometry.std.is_nan() || from_geometry.std <= 0.0 {
        return Ok(cat.mass);
    }
    Ok(fuse(from_geometry, cat.mass))
}
