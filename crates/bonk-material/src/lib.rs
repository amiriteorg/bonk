//! # bonk-material
//!
//! Principle 3: physics honesty over visual honesty. Every number here is an
//! [`Estimate`] (mean ± 1σ) and every object accepts a user override that
//! beats any estimate.
//!
//! What exists today:
//! - [`priors`]: a handbook table of common household materials and object categories.
//! - [`mass`]: Monte-Carlo envelope volume from the voxel field × density × solidity,
//!   fused with a category mass prior by inverse-variance weighting.
//! - [`apply_override`]: user overrides stored in the scene (and so in the bundle).
//!
//! Not yet: learned per-object (E, ν, ρ) from VoMP — see `docs/GAPS.md`.

pub mod mass;
pub mod priors;

use bonk_scene::{Estimate, MaterialSource, ObjectId, PhysicalMaterial, Scene};

/// A user statement about one object ("this mug is ceramic, 350 g").
#[derive(Debug, Clone, Default)]
pub struct Override {
    pub material: Option<String>,
    pub mass_kg: Option<f32>,
}

/// Apply a user override to an object. Returns an error for unknown objects or
/// materials, or a non-positive mass.
pub fn apply_override(scene: &mut Scene, id: ObjectId, ov: &Override) -> Result<(), String> {
    let idx = scene
        .objects
        .iter()
        .position(|o| o.id == id)
        .ok_or_else(|| format!("no object with id {id}"))?;
    if let Some(m) = ov.mass_kg {
        if !(m.is_finite() && m > 0.0) {
            return Err(format!("mass must be positive, got {m}"));
        }
        scene.objects[idx].mass_override_kg = Some(m);
    }
    if let Some(name) = &ov.material {
        let prior = priors::material(name).ok_or_else(|| format!("unknown material {name:?}"))?;
        let mat = PhysicalMaterial {
            source: MaterialSource::UserOverride,
            ..prior
        };
        scene.materials.push(mat);
        scene.objects[idx].material = Some(scene.materials.len() - 1);
    }
    Ok(())
}

/// Assign prior materials and estimated masses to every object that has none yet.
pub fn estimate_all(scene: &mut Scene) {
    for i in 0..scene.objects.len() {
        let label = scene.objects[i].label.clone();
        if scene.objects[i].material.is_none() {
            let cat = priors::category(&label);
            let mat = priors::material(cat.material).unwrap_or_else(priors::unknown);
            scene.materials.push(mat);
            scene.objects[i].material = Some(scene.materials.len() - 1);
        }
        if scene.objects[i].mass_kg.is_none() {
            if let Some(j) = scene.objects[i].joint {
                scene.objects[i].mass_kg = Some(mass::front_mass(&j));
            } else if scene.objects[i].movable {
                scene.objects[i].mass_kg = mass::estimate_object_mass(scene, i).ok();
            }
        }
    }
}

/// Combine independent estimates by inverse-variance weighting.
pub fn fuse(a: Estimate, b: Estimate) -> Estimate {
    // A non-finite estimate carries no information.
    if !(a.mean.is_finite() && a.std.is_finite()) {
        return b;
    }
    if !(b.mean.is_finite() && b.std.is_finite()) {
        return a;
    }
    if a.std == 0.0 {
        return a;
    }
    if b.std == 0.0 {
        return b;
    }
    let (wa, wb) = (1.0 / (a.std * a.std), 1.0 / (b.std * b.std));
    Estimate::new(
        (a.mean * wa + b.mean * wb) / (wa + wb),
        (1.0 / (wa + wb)).sqrt(),
    )
}

/// Product of independent estimates (first-order error propagation).
pub fn product(a: Estimate, b: Estimate) -> Estimate {
    let mean = a.mean * b.mean;
    // First-order propagation written without relative errors, so a zero mean
    // (e.g. an empty envelope) stays finite instead of 0 × ∞.
    let std = ((a.std * b.mean).powi(2) + (b.std * a.mean).powi(2)).sqrt();
    Estimate::new(mean, std)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuse_prefers_confident_estimate() {
        assert_eq!(
            fuse(Estimate::new(f32::NAN, f32::NAN), Estimate::new(1.0, 0.1)),
            Estimate::new(1.0, 0.1)
        );
        assert!(
            product(Estimate::new(0.0, 0.0), Estimate::new(800.0, 600.0))
                .std
                .is_finite()
        );
        let f = fuse(Estimate::new(1.0, 0.1), Estimate::new(2.0, 1.0));
        assert!((f.mean - 1.0099).abs() < 1e-3);
        assert!(f.std < 0.1);
        assert_eq!(
            fuse(Estimate::exact(3.0), Estimate::new(1.0, 0.1)),
            Estimate::exact(3.0)
        );
    }

    #[test]
    fn product_propagates() {
        let p = product(Estimate::new(2.0, 0.2), Estimate::new(3.0, 0.3));
        assert!((p.mean - 6.0).abs() < 1e-6);
        assert!((p.relative() - (0.02f32).sqrt()).abs() < 1e-4);
    }
}
