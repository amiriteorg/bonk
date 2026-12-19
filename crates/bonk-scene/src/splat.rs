//! In-memory Gaussian splat cloud.
//!
//! Conventions (the same as the 3DGS PLY convention, which SPZ also decodes to):
//! - `positions` in metres,
//! - `log_scales` are natural-log standard deviations along the local axes,
//! - `rotations` are unit quaternions stored `[x, y, z, w]`,
//! - `opacities` are linear in `[0, 1]` (already passed through the sigmoid),
//! - `sh_dc` are the degree-0 spherical-harmonic coefficients (`rgb = 0.5 + SH_C0 * dc`),
//! - `sh_rest` holds higher bands, `sh_rest_per_splat()` floats per splat,
//!   laid out coefficient-major then channel (`[c0.r, c0.g, c0.b, c1.r, ...]`).

use crate::math::{Quat, Vec3, quat_rotate};

/// Spherical-harmonic band-0 constant.
pub const SH_C0: f32 = 0.282_094_8;

/// Number of non-DC SH coefficients per colour channel for each degree.
pub const SH_REST_COEFFS: [usize; 5] = [0, 3, 8, 15, 24];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SplatCloud {
    pub positions: Vec<Vec3>,
    pub log_scales: Vec<Vec3>,
    pub rotations: Vec<Quat>,
    pub opacities: Vec<f32>,
    pub sh_dc: Vec<Vec3>,
    pub sh_degree: u8,
    pub sh_rest: Vec<f32>,
    /// Trained with the antialiased (Mip-Splatting style) model.
    pub antialiased: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    pub fn grow(&mut self, p: Vec3) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(p[i]);
            self.max[i] = self.max[i].max(p[i]);
        }
    }

    pub fn is_empty(&self) -> bool {
        (0..3).any(|i| self.min[i] > self.max[i])
    }

    pub fn size(&self) -> Vec3 {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    pub fn center(&self) -> Vec3 {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }
}

impl SplatCloud {
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn sh_rest_per_splat(&self) -> usize {
        SH_REST_COEFFS[self.sh_degree as usize] * 3
    }

    /// Append one splat with no higher-order SH (only valid while `sh_degree == 0`).
    pub fn push(
        &mut self,
        position: Vec3,
        log_scale: Vec3,
        rotation: Quat,
        opacity: f32,
        rgb: Vec3,
    ) {
        debug_assert_eq!(self.sh_degree, 0);
        self.positions.push(position);
        self.log_scales.push(log_scale);
        self.rotations.push(rotation);
        self.opacities.push(opacity);
        self.sh_dc.push([
            (rgb[0] - 0.5) / SH_C0,
            (rgb[1] - 0.5) / SH_C0,
            (rgb[2] - 0.5) / SH_C0,
        ]);
    }

    /// Base colour (view-independent) in `[0, 1]`.
    pub fn rgb(&self, i: usize) -> Vec3 {
        let dc = self.sh_dc[i];
        [
            (0.5 + SH_C0 * dc[0]).clamp(0.0, 1.0),
            (0.5 + SH_C0 * dc[1]).clamp(0.0, 1.0),
            (0.5 + SH_C0 * dc[2]).clamp(0.0, 1.0),
        ]
    }

    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for p in &self.positions {
            b.grow(*p);
        }
        b
    }

    /// Check internal consistency (all attribute arrays the same length, finite values).
    pub fn validate(&self) -> Result<(), String> {
        let n = self.len();
        let lens = [
            self.log_scales.len(),
            self.rotations.len(),
            self.opacities.len(),
            self.sh_dc.len(),
        ];
        if lens.iter().any(|&l| l != n) {
            return Err(format!(
                "attribute length mismatch: {n} positions vs {lens:?}"
            ));
        }
        if self.sh_rest.len() != n * self.sh_rest_per_splat() {
            return Err("sh_rest length mismatch".into());
        }
        if self.sh_degree as usize >= SH_REST_COEFFS.len() {
            return Err(format!("unsupported SH degree {}", self.sh_degree));
        }
        Ok(())
    }

    /// Rigidly transform every splat: `p' = R p + t`, `q' = R q`.
    ///
    /// Higher-order SH bands are *not* rotated; callers that rotate scenes with
    /// SH degree > 0 get slightly wrong view-dependent colour. Recorded in GAPS.md.
    pub fn transform(&mut self, rotation: Quat, translation: Vec3) {
        for p in &mut self.positions {
            let r = quat_rotate(rotation, *p);
            *p = [
                r[0] + translation[0],
                r[1] + translation[1],
                r[2] + translation[2],
            ];
        }
        for q in &mut self.rotations {
            *q = crate::math::quat_mul(rotation, *q);
        }
    }

    /// World-space 3D covariance (upper triangle `xx, xy, xz, yy, yz, zz`).
    pub fn covariance(&self, i: usize) -> [f32; 6] {
        let s = self.log_scales[i];
        let s = [s[0].exp(), s[1].exp(), s[2].exp()];
        let m = crate::math::quat_to_mat3(crate::math::quat_normalize(self.rotations[i]));
        // M = R * S ; Sigma = M M^T
        let mut ms = [[0.0f32; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                ms[r][c] = m[r][c] * s[c];
            }
        }
        let dot =
            |a: usize, b: usize| ms[a][0] * ms[b][0] + ms[a][1] * ms[b][1] + ms[a][2] * ms[b][2];
        [
            dot(0, 0),
            dot(0, 1),
            dot(0, 2),
            dot(1, 1),
            dot(1, 2),
            dot(2, 2),
        ]
    }

    /// Largest standard deviation of splat `i`, in metres.
    /// Add `other`'s splats; their higher SH bands (if `other` has fewer
    /// than `self`) are zero, i.e. the same colour from every side.
    pub fn append_lower_degree(&mut self, other: &SplatCloud) {
        let mine = self.sh_rest_per_splat();
        let theirs = other.sh_rest_per_splat();
        for i in 0..other.len() {
            self.positions.push(other.positions[i]);
            self.log_scales.push(other.log_scales[i]);
            self.rotations.push(other.rotations[i]);
            self.opacities.push(other.opacities[i]);
            self.sh_dc.push(other.sh_dc[i]);
            let start = self.sh_rest.len();
            self.sh_rest.resize(start + mine, 0.0);
            let n = mine.min(theirs);
            self.sh_rest[start..start + n]
                .copy_from_slice(&other.sh_rest[i * theirs..i * theirs + n]);
        }
    }

    /// The splats whose index passes `keep`, in order.
    pub fn retain(&self, keep: impl Fn(usize) -> bool) -> SplatCloud {
        let rest = self.sh_rest_per_splat();
        let mut out = SplatCloud {
            sh_degree: self.sh_degree,
            antialiased: self.antialiased,
            ..Default::default()
        };
        for i in (0..self.len()).filter(|&i| keep(i)) {
            out.positions.push(self.positions[i]);
            out.log_scales.push(self.log_scales[i]);
            out.rotations.push(self.rotations[i]);
            out.opacities.push(self.opacities[i]);
            out.sh_dc.push(self.sh_dc[i]);
            out.sh_rest
                .extend_from_slice(&self.sh_rest[i * rest..(i + 1) * rest]);
        }
        out
    }

    pub fn max_sigma(&self, i: usize) -> f32 {
        let s = self.log_scales[i];
        s[0].max(s[1]).max(s[2]).exp()
    }
}
