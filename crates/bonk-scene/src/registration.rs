//! Splat ↔ voxel registration check (principle 4: drift is a data-loss bug).
//!
//! Three independent signals:
//! 1. **Provenance**: the voxel field's `derived_from` digest must equal the
//!    digest of the splats it is stored with.
//! 2. **Geometry**: opaque, compact splat centres must land in solid voxels
//!    (`coverage_strict`) or next to one (`coverage_near`).
//! 3. **Alignment**: shifting the splats by −3…+3 voxels along each axis must
//!    not *improve* strict coverage. This catches drift even in dilated
//!    fields (PlayCanvas pads its voxels, so coverage alone stays high under
//!    a 2-voxel shift), and reports the offset that would fit best.

use serde::Serialize;

use crate::{Scene, SplatCloud, VoxelGrid};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Thresholds {
    pub min_opacity: f32,
    pub max_sigma: f32,
    pub min_coverage_strict: f32,
    pub min_coverage_near: f32,
    /// The splats are a look laid over measured geometry (trained on photos):
    /// they sit on its surfaces, a little off the voxel centres, so the
    /// alignment search scores on lying within a voxel, not inside one.
    pub overlay: bool,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            min_opacity: 0.5,
            max_sigma: 0.05,
            min_coverage_strict: 0.80,
            min_coverage_near: 0.95,
            overlay: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub digest_ok: bool,
    pub tested_splats: usize,
    /// Fraction of tested splat centres inside a solid voxel.
    pub coverage_strict: f32,
    /// Fraction within one voxel (26-neighbourhood) of a solid voxel.
    pub coverage_near: f32,
    /// Per-axis shift (in voxels, applied to the splats) that maximises strict coverage.
    /// `[0, 0, 0]` when the fields are registered.
    pub best_offset_voxels: [i32; 3],
    pub passed: bool,
    pub reason: Option<String>,
}

const MAX_SAMPLES: usize = 200_000;
const SEARCH: i32 = 3;
/// A shifted alignment must beat zero offset by this much to count as drift.
const ALIGN_MARGIN: f32 = 0.02;

/// Geometric check only.
pub fn check_geometry(splats: &SplatCloud, grid: &VoxelGrid, t: &Thresholds) -> Report {
    let candidates: Vec<usize> = (0..splats.len())
        .filter(|&i| splats.opacities[i] >= t.min_opacity && splats.max_sigma(i) <= t.max_sigma)
        .collect();
    let stride = candidates.len().div_ceil(MAX_SAMPLES).max(1);
    let tested: Vec<[f32; 3]> = candidates
        .iter()
        .step_by(stride)
        .map(|&i| splats.positions[i])
        .collect();
    let coverage = |offset: [f32; 3]| -> (f32, f32) {
        let (mut strict, mut near) = (0usize, 0usize);
        for p in &tested {
            let k = grid.key_of([p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]);
            if grid.get(k) {
                strict += 1;
                near += 1;
            } else if grid.any_within(k, 1) {
                near += 1;
            }
        }
        let n = tested.len().max(1) as f32;
        (strict as f32 / n, near as f32 / n)
    };
    let (cs, cn) = coverage([0.0; 3]);
    // Splats voxelised into this field (or imported with it) should sit
    // inside it; a look laid over measured geometry sits on its surfaces, a
    // little off the voxel centres, and is judged on lying near them.
    let score = |c: (f32, f32)| if t.overlay { c.1 } else { c.0 };
    let mut best = [0i32; 3];
    for axis in 0..3 {
        let mut best_cov = score((cs, cn));
        for shift in (-SEARCH..=SEARCH).filter(|&s| s != 0) {
            let mut off = [0.0; 3];
            off[axis] = shift as f32 * grid.voxel_size;
            let c = score(coverage(off));
            if c > best_cov + ALIGN_MARGIN {
                best_cov = c;
                best[axis] = shift;
            }
        }
    }
    let reason = if tested.is_empty() {
        Some("no opaque compact splats to test".to_string())
    } else if best != [0, 0, 0] {
        Some(format!(
            "splat↔voxel drift: the fields line up best with the splats shifted by {best:?} voxels ({:.1} cm)",
            best.iter().map(|&b| (b as f32).powi(2)).sum::<f32>().sqrt() * grid.voxel_size * 100.0
        ))
    } else if cs < t.min_coverage_strict || cn < t.min_coverage_near {
        Some(format!(
            "splat↔voxel drift: {:.1}% of splats in solid voxels (need {:.0}%), {:.1}% within one voxel (need {:.0}%)",
            cs * 100.0,
            t.min_coverage_strict * 100.0,
            cn * 100.0,
            t.min_coverage_near * 100.0
        ))
    } else {
        None
    };
    Report {
        digest_ok: true,
        tested_splats: tested.len(),
        coverage_strict: cs,
        coverage_near: cn,
        best_offset_voxels: best,
        passed: reason.is_none(),
        reason,
    }
}

/// Full check of a scene: provenance digest + geometry.
pub fn check(scene: &Scene, t: &Thresholds) -> Result<Report, crate::SceneError> {
    let Some(v) = &scene.voxels else {
        return Err(crate::SceneError::Registration(
            "scene has no voxel field".into(),
        ));
    };
    // Splats that are a look over measured geometry (or voxels from another
    // tool) need only lie near the voxels, not inside them.
    let lenient;
    let t = match v.provenance {
        crate::VoxelProvenance::Baked { .. } => t,
        _ => {
            lenient = Thresholds {
                min_coverage_strict: 0.0,
                overlay: matches!(v.provenance, crate::VoxelProvenance::Scan { .. }),
                ..*t
            };
            &lenient
        }
    };
    let mut r = check_geometry(&scene.splats, &v.grid, t);
    let digest = scene.splat_digest()?;
    if digest != v.derived_from {
        r.digest_ok = false;
        r.passed = false;
        r.reason = Some(format!(
            "voxel field was derived from splats {} but the scene's splats are {}",
            &v.derived_from[..12.min(v.derived_from.len())],
            &digest[..12]
        ));
    }
    Ok(r)
}
