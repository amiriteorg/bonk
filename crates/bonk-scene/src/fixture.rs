//! Deterministic synthetic "desk corner" scan used by tests, benches and the
//! default playground scene. It is built the way a real capture looks: thin
//! surface splats only (no solid interiors), a floor, a wall, a desk with
//! legs, a keyboard, a mug, a stack of books and a monitor.
//!
//! The scene is generated in a +Y-up world frame and then rotated into a
//! tilted Z-up "capture" frame, so every consumer has to go through the
//! gravity path exactly like a phone scan would.

use crate::gravity::{GravityFrame, GravitySource};
use crate::math::{
    Quat, Vec3, add, cross, normalize, quat_from_axis_angle, quat_normalize, quat_rotate, scale,
};
use crate::object::{AabbDto, SceneObject};
use crate::splat::SplatCloud;

#[derive(Debug, Clone, Copy)]
pub struct DeskOptions {
    /// Multiplier on the sampling spacing (1.0 = full fixture, larger = fewer splats).
    pub spacing_scale: f32,
}

impl DeskOptions {
    pub fn full() -> Self {
        Self { spacing_scale: 1.0 }
    }

    /// ~4× fewer splats, for fast unit tests.
    pub fn small() -> Self {
        Self { spacing_scale: 2.0 }
    }
}

pub struct DeskFixture {
    /// Splats in the tilted capture frame.
    pub splats_source: SplatCloud,
    /// Gravity as a phone IMU would report it in that frame.
    pub gravity: GravityFrame,
    /// Object table in the gravity-aligned world frame.
    pub objects: Vec<SceneObject>,
    /// Rotation from world to capture frame (for tests).
    pub source_from_world: Quat,
}

/// Ground-truth masses for the fixture's movable objects (kg), used by the
/// material benchmarks.
pub const TRUE_MASS_KG: &[(&str, f32)] = &[("mug", 0.35), ("keyboard", 0.62), ("books", 1.1)];

struct Gen {
    cloud: SplatCloud,
    seed: u32,
    spacing_scale: f32,
}

impl Gen {
    fn rnd(&mut self) -> f32 {
        self.seed = self
            .seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (self.seed >> 8) as f32 / (1u32 << 24) as f32
    }

    fn splat(&mut self, p: Vec3, u: Vec3, v: Vec3, sigma_t: f32, rgb: Vec3) {
        let n = normalize(cross(u, v));
        let q = quat_from_basis(normalize(u), normalize(v), n);
        let jitter = 0.06 * (self.rnd() - 0.5);
        let rgb = rgb.map(|c| (c + jitter).clamp(0.0, 1.0));
        self.cloud.push(
            p,
            [sigma_t.ln(), sigma_t.ln(), 0.0012f32.ln()],
            q,
            0.93,
            rgb,
        );
    }

    /// Sample the parallelogram `o + a*u + b*v`, a,b in [0,1].
    fn rect(&mut self, o: Vec3, u: Vec3, v: Vec3, spacing: f32, color: &dyn Fn(f32, f32) -> Vec3) {
        let spacing = spacing * self.spacing_scale;
        let (lu, lv) = (crate::math::length(u), crate::math::length(v));
        let (nu, nv) = (
            ((lu / spacing).ceil() as usize).max(1),
            ((lv / spacing).ceil() as usize).max(1),
        );
        for j in 0..nv {
            for i in 0..nu {
                let a = (i as f32 + 0.5 + 0.3 * (self.rnd() - 0.5)) / nu as f32;
                let b = (j as f32 + 0.5 + 0.3 * (self.rnd() - 0.5)) / nv as f32;
                let p = add(o, add(scale(u, a), scale(v, b)));
                let c = color(a * lu, b * lv);
                self.splat(p, u, v, 0.65 * spacing, c);
            }
        }
    }

    /// Axis-aligned box surface; faces oriented outward. `skip_bottom` for resting objects.
    fn boxy(
        &mut self,
        min: Vec3,
        max: Vec3,
        spacing: f32,
        skip_bottom: bool,
        color: &dyn Fn(Vec3, f32, f32) -> Vec3,
    ) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let (dx, dy, dz) = (x1 - x0, y1 - y0, z1 - z0);
        // (origin, u, v, outward normal) with cross(u, v) == normal.
        let faces: [(Vec3, Vec3, Vec3, Vec3); 6] = [
            (
                [x0, y1, z1],
                [dx, 0.0, 0.0],
                [0.0, 0.0, -dz],
                [0.0, 1.0, 0.0],
            ),
            (
                [x0, y0, z0],
                [dx, 0.0, 0.0],
                [0.0, 0.0, dz],
                [0.0, -1.0, 0.0],
            ),
            (
                [x0, y0, z1],
                [dx, 0.0, 0.0],
                [0.0, dy, 0.0],
                [0.0, 0.0, 1.0],
            ),
            (
                [x1, y0, z0],
                [-dx, 0.0, 0.0],
                [0.0, dy, 0.0],
                [0.0, 0.0, -1.0],
            ),
            (
                [x1, y0, z1],
                [0.0, 0.0, -dz],
                [0.0, dy, 0.0],
                [1.0, 0.0, 0.0],
            ),
            (
                [x0, y0, z0],
                [0.0, 0.0, dz],
                [0.0, dy, 0.0],
                [-1.0, 0.0, 0.0],
            ),
        ];
        for (fi, (o, u, v, n)) in faces.into_iter().enumerate() {
            if skip_bottom && fi == 1 {
                continue;
            }
            self.rect(o, u, v, spacing, &|a, b| color(n, a, b));
        }
    }

    /// Open-topped cylinder shell (outer wall, inner wall, rim, inner floor).
    #[allow(clippy::too_many_arguments)]
    fn cup(
        &mut self,
        base: Vec3,
        r: f32,
        h: f32,
        wall: f32,
        spacing: f32,
        outer: Vec3,
        inner: Vec3,
    ) {
        let s = spacing * self.spacing_scale;
        let ring = |rr: f32| ((std::f32::consts::TAU * rr / s).ceil() as usize).max(8);
        let rows = ((h / s).ceil() as usize).max(2);
        for (rr, col, sign) in [(r, outer, 1.0f32), (r - wall, inner, -1.0)] {
            let nseg = ring(rr);
            for j in 0..rows {
                for i in 0..nseg {
                    let t = (i as f32 + 0.5 * (j % 2) as f32) / nseg as f32 * std::f32::consts::TAU;
                    let y = (j as f32 + 0.5) / rows as f32 * h;
                    let radial = [t.cos(), 0.0, t.sin()];
                    let tangent = [-t.sin() * sign, 0.0, t.cos() * sign];
                    let p = add(base, add(scale(radial, rr), [0.0, y, 0.0]));
                    // cross(tangent, up) = radial*sign
                    let u = tangent;
                    let v = [0.0, -1.0, 0.0];
                    let shade = 0.85 + 0.15 * (t.cos() * 0.5 + 0.5);
                    self.splat(p, u, v, 0.65 * s, col.map(|c| c * shade));
                }
            }
        }
        // Rim and inner floor discs.
        for (y, r0, r1, col) in [(h, r - wall, r, outer), (wall, 0.0, r - wall, inner)] {
            let rings = (((r1 - r0) / s).ceil() as usize).max(1);
            for k in 0..rings {
                let rr = r0 + (k as f32 + 0.5) / rings as f32 * (r1 - r0);
                let nseg = ring(rr);
                for i in 0..nseg {
                    let t = i as f32 / nseg as f32 * std::f32::consts::TAU;
                    let p = add(base, [rr * t.cos(), y, rr * t.sin()]);
                    self.splat(p, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.65 * s, col);
                }
            }
        }
    }

    /// Mug handle: a tube following a half-ring in the XY plane.
    fn handle(&mut self, center: Vec3, ring_r: f32, tube_r: f32, spacing: f32, col: Vec3) {
        let s = spacing * self.spacing_scale;
        let n_major = ((std::f32::consts::PI * ring_r / s).ceil() as usize).max(6);
        let n_minor = ((std::f32::consts::TAU * tube_r / s).ceil() as usize).max(6);
        for i in 0..=n_major {
            let a = -std::f32::consts::FRAC_PI_2 + i as f32 / n_major as f32 * std::f32::consts::PI;
            let c = add(center, [ring_r * a.cos(), ring_r * a.sin(), 0.0]);
            let radial = [a.cos(), a.sin(), 0.0];
            let tangent = [-a.sin(), a.cos(), 0.0];
            for j in 0..n_minor {
                let b = j as f32 / n_minor as f32 * std::f32::consts::TAU;
                let nrm = add(scale(radial, b.cos()), [0.0, 0.0, b.sin()]);
                let p = add(c, scale(nrm, tube_r));
                let u = tangent;
                let v = normalize(cross(nrm, u));
                self.splat(p, u, v, 0.65 * s, col);
            }
        }
    }
}

/// Rotation whose columns are the orthonormal basis (u, v, n).
fn quat_from_basis(u: Vec3, v: Vec3, n: Vec3) -> Quat {
    let m = [[u[0], v[0], n[0]], [u[1], v[1], n[1]], [u[2], v[2], n[2]]];
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        ]
    };
    quat_normalize(q)
}

fn hash2(a: f32, b: f32) -> f32 {
    let h = (a * 127.1 + b * 311.7).sin() * 43_758.547;
    h - h.floor()
}

fn object(id: u16, label: &str, min: Vec3, max: Vec3, movable: bool) -> SceneObject {
    let m = 0.01;
    SceneObject {
        id,
        label: label.into(),
        bounds: AabbDto {
            min: min.map(|v| v - m),
            max: max.map(|v| v + m),
        },
        material: None,
        mass_kg: None,
        mass_override_kg: None,
        movable,
    }
}

/// Desk geometry constants (world frame, metres) shared with tests.
pub mod layout {
    pub const DESK_TOP_Y: f32 = 0.75;
    pub const DESK_MIN: [f32; 3] = [-0.70, 0.71, -0.80];
    pub const DESK_MAX: [f32; 3] = [0.70, 0.75, -0.10];
    pub const KEYBOARD_MIN: [f32; 3] = [-0.22, 0.75, -0.42];
    pub const KEYBOARD_MAX: [f32; 3] = [0.22, 0.78, -0.28];
    pub const MUG_BASE: [f32; 3] = [0.40, 0.75, -0.36];
    pub const MUG_R: f32 = 0.045;
    pub const MUG_H: f32 = 0.10;
    pub const WALL_Z: f32 = -0.90;
}

pub fn desk(opts: DeskOptions) -> DeskFixture {
    use layout::*;
    let mut g = Gen {
        cloud: SplatCloud::default(),
        seed: 0x5eed,
        spacing_scale: opts.spacing_scale,
    };

    // Floor: oak planks 12 cm wide along x.
    g.rect(
        [-1.3, 0.0, 1.0],
        [2.6, 0.0, 0.0],
        [0.0, 0.0, -1.9],
        0.016,
        &|a, b| {
            let plank = (b / 0.12).floor();
            let grain = 0.05 * ((a * 9.0 + plank * 3.7).sin() * (a * 31.0).sin());
            let tone = 0.85 + 0.25 * hash2(plank, 1.0);
            [
                0.52 * tone + grain,
                0.36 * tone + grain,
                0.22 * tone + grain * 0.5,
            ]
        },
    );
    // Back wall.
    g.rect(
        [-1.3, 0.0, WALL_Z],
        [2.6, 0.0, 0.0],
        [0.0, 1.5, 0.0],
        0.02,
        &|a, b| {
            let n = 0.02 * hash2((a * 20.0).floor(), (b * 20.0).floor());
            [0.86 + n, 0.84 + n, 0.79 + n]
        },
    );
    // Skirting board.
    g.rect(
        [-1.3, 0.0, WALL_Z + 0.012],
        [2.6, 0.0, 0.0],
        [0.0, 0.08, 0.0],
        0.012,
        &|_, _| [0.95, 0.95, 0.93],
    );

    // Desk top slab and legs.
    let oak = |n: Vec3, a: f32, b: f32| -> Vec3 {
        if n[1] > 0.5 {
            let grain = 0.06 * ((a * 14.0 + (b * 3.0).sin()).sin());
            [0.78 + grain, 0.61 + grain, 0.41 + grain * 0.6]
        } else {
            [0.62, 0.47, 0.30]
        }
    };
    g.boxy(DESK_MIN, DESK_MAX, 0.01, false, &oak);
    for (lx, lz) in [(-0.66, -0.76), (0.62, -0.76), (-0.66, -0.18), (0.62, -0.18)] {
        g.boxy(
            [lx, 0.0, lz],
            [lx + 0.04, 0.71, lz + 0.04],
            0.012,
            true,
            &|_, _, _| [0.18, 0.18, 0.2],
        );
    }

    // Keyboard: dark body, light keycaps on a grid.
    g.boxy(KEYBOARD_MIN, KEYBOARD_MAX, 0.005, true, &|n, a, b| {
        if n[1] > 0.5 {
            let (cx, cz) = ((a / 0.019).fract(), (b / 0.019).fract());
            if cx > 0.15 && cx < 0.85 && cz > 0.15 && cz < 0.85 && b > 0.012 && b < 0.13 {
                [0.88, 0.88, 0.9]
            } else {
                [0.12, 0.12, 0.14]
            }
        } else {
            [0.1, 0.1, 0.12]
        }
    });

    // Mug: red glaze outside, cream inside, with a handle.
    let red = [0.80, 0.16, 0.13];
    g.cup(MUG_BASE, MUG_R, MUG_H, 0.004, 0.004, red, [0.93, 0.9, 0.82]);
    g.handle(
        add(MUG_BASE, [MUG_R + 0.012, 0.05, 0.0]),
        0.025,
        0.006,
        0.004,
        red,
    );

    // Books: two stacked hardcovers.
    let books_min = [-0.55, 0.75, -0.62];
    g.boxy(books_min, [-0.31, 0.78, -0.45], 0.006, true, &|n, _, _| {
        if n[1].abs() > 0.5 {
            [0.13, 0.30, 0.55]
        } else {
            [0.95, 0.93, 0.86]
        }
    });
    g.boxy(
        [-0.53, 0.78, -0.61],
        [-0.33, 0.805, -0.47],
        0.006,
        true,
        &|n, _, _| {
            if n[1].abs() > 0.5 {
                [0.75, 0.55, 0.14]
            } else {
                [0.95, 0.93, 0.86]
            }
        },
    );

    // Monitor: base, neck, panel.
    let black = |n: Vec3, _: f32, _: f32| {
        if n[2] > 0.5 {
            [0.05, 0.07, 0.12]
        } else {
            [0.08, 0.08, 0.09]
        }
    };
    g.boxy(
        [-0.10, 0.75, -0.72],
        [0.10, 0.76, -0.58],
        0.006,
        true,
        &black,
    );
    g.boxy(
        [-0.02, 0.76, -0.70],
        [0.02, 0.98, -0.67],
        0.006,
        true,
        &black,
    );
    g.boxy(
        [-0.30, 0.95, -0.69],
        [0.30, 1.30, -0.66],
        0.008,
        false,
        &|n, a, b| {
            if n[2] > 0.5 && a > 0.015 && a < 0.585 && b > 0.015 && b < 0.335 {
                let glow = 0.12 + 0.1 * (b / 0.35);
                [0.06, 0.09 + glow * 0.4, 0.2 + glow]
            } else {
                [0.06, 0.06, 0.07]
            }
        },
    );

    let objects = vec![
        object(1, "desk", DESK_MIN, DESK_MAX, false),
        object(2, "keyboard", KEYBOARD_MIN, KEYBOARD_MAX, true),
        object(
            3,
            "mug",
            [MUG_BASE[0] - MUG_R, MUG_BASE[1], MUG_BASE[2] - MUG_R],
            [
                MUG_BASE[0] + MUG_R + 0.043,
                MUG_BASE[1] + MUG_H,
                MUG_BASE[2] + MUG_R,
            ],
            true,
        ),
        object(4, "books", books_min, [-0.31, 0.805, -0.45], true),
        object(
            5,
            "monitor",
            [-0.30, 0.75, -0.72],
            [0.30, 1.30, -0.58],
            false,
        ),
    ];

    // Into a tilted Z-up capture frame: rotate about a horizontal axis only, so
    // the shortest-arc gravity alignment recovers the world frame exactly.
    let source_from_world = quat_from_axis_angle([1.0, 0.0, 0.25], -97f32.to_radians());
    let mut splats_source = g.cloud;
    splats_source.transform(source_from_world, [0.0; 3]);
    let down = quat_rotate(source_from_world, [0.0, -1.0, 0.0]);
    let gravity = GravityFrame::new(down, GravitySource::Synthetic).expect("non-zero");
    DeskFixture {
        splats_source,
        gravity,
        objects,
        source_from_world,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scene;

    #[test]
    fn gravity_path_recovers_world_frame() {
        let f = desk(DeskOptions::small());
        let s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        let b = s.splats.bounds();
        // Floor at y≈0, monitor top at y≈1.30, wall at z≈-0.90.
        assert!(b.min[1].abs() < 0.01, "floor at {}", b.min[1]);
        assert!((b.max[1] - 1.5).abs() < 0.03, "wall top at {}", b.max[1]);
        assert!((b.min[2] - layout::WALL_Z).abs() < 0.01);
    }

    #[test]
    fn deterministic() {
        let a = desk(DeskOptions::small()).splats_source;
        let b = desk(DeskOptions::small()).splats_source;
        assert_eq!(a, b);
    }
}
