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
    Quat, Vec3, add, cross, normalize, quat_from_axis_angle, quat_from_basis, quat_rotate, scale,
};
use crate::object::{AabbDto, SceneObject};
use crate::splat::SplatCloud;

#[derive(Debug, Clone, Copy)]
pub struct DeskOptions {
    /// Multiplier on the sampling spacing (1.0 = full fixture, larger = fewer splats).
    pub spacing_scale: f32,
    /// Add floor clutter (two socks, a shoe, a ball) for segmentation tests.
    pub clutter: bool,
    /// Add what the real scans had and the desk lacked: a bed with a duvet
    /// lump on it, and a backpack leaning on the wall.
    pub furnished: bool,
}

impl DeskOptions {
    pub fn full() -> Self {
        Self {
            spacing_scale: 1.0,
            clutter: false,
            furnished: false,
        }
    }

    /// ~4× fewer splats, for fast unit tests.
    pub fn small() -> Self {
        Self {
            spacing_scale: 2.0,
            clutter: false,
            furnished: false,
        }
    }

    /// The full desk plus clutter on the floor: the "messy room" scene.
    pub fn cluttered() -> Self {
        Self {
            spacing_scale: 1.0,
            clutter: true,
            furnished: false,
        }
    }

    /// The messy room plus a bed (with a duvet lump) and a backpack against the wall.
    pub fn furnished() -> Self {
        Self {
            furnished: true,
            ..Self::cluttered()
        }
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

    /// A soft tube lying on the floor along `path` (a sock): elliptic cross
    /// section `rx` wide × `ry` tall, tapering at both ends.
    fn tube(
        &mut self,
        path: &[Vec3],
        rx: f32,
        ry: f32,
        spacing: f32,
        color: &dyn Fn(f32, f32) -> Vec3,
    ) {
        let s = spacing * self.spacing_scale;
        let total: f32 = path
            .windows(2)
            .map(|w| crate::math::length(crate::math::sub(w[1], w[0])))
            .sum();
        let n_along = ((total / s).ceil() as usize).max(2);
        let n_around = ((std::f32::consts::TAU * rx.max(ry) / s).ceil() as usize).max(8);
        let mut walked = 0.0;
        for w in path.windows(2) {
            let seg = crate::math::sub(w[1], w[0]);
            let len = crate::math::length(seg);
            let dir = normalize(seg);
            let side = normalize(cross(dir, [0.0, 1.0, 0.0]));
            let steps = ((len / total) * n_along as f32).ceil() as usize;
            for i in 0..steps {
                let a = (i as f32 + 0.5) / steps as f32;
                let along = walked + a * len;
                let taper = (along / 0.03).min((total - along) / 0.03).clamp(0.35, 1.0);
                let c = add(w[0], scale(seg, a));
                for j in 0..n_around {
                    let t = j as f32 / n_around as f32 * std::f32::consts::TAU;
                    let (sn, cs) = t.sin_cos();
                    let (rxx, ryy) = (rx * taper, ry * taper.sqrt());
                    let p = [
                        c[0] + side[0] * rxx * cs,
                        ryy + ryy * sn,
                        c[2] + side[2] * rxx * cs,
                    ];
                    if p[1] < 0.002 {
                        continue; // the underside touching the floor is never seen
                    }
                    let nrm = normalize(add(scale(side, cs / rxx), [0.0, sn / ryy, 0.0]));
                    let v = normalize(cross(nrm, dir));
                    self.splat(p, dir, v, 0.65 * s, color(along, t));
                }
            }
            walked += len;
        }
    }

    /// Sphere surface (Fibonacci sampling).
    /// A soft Gaussian bump `h·exp(−r²/2σ²)` rising out of the level surface
    /// at height `c[1]` (a duvet lump on a bed): only the raised part.
    fn bump(&mut self, c: Vec3, h: f32, sigma: f32, spacing: f32, col: Vec3) {
        let s = spacing * self.spacing_scale;
        let half = 3.0 * sigma;
        let n = (2.0 * half / s).ceil() as i32;
        for j in 0..n {
            for i in 0..n {
                let x = -half + (i as f32 + 0.5 + 0.3 * (self.rnd() - 0.5)) * s;
                let z = -half + (j as f32 + 0.5 + 0.3 * (self.rnd() - 0.5)) * s;
                let g = (-(x * x + z * z) / (2.0 * sigma * sigma)).exp();
                let y = h * g;
                if y < 0.004 {
                    continue;
                }
                // Surface normal from the height gradient.
                let (dx, dz) = (-x / (sigma * sigma) * y, -z / (sigma * sigma) * y);
                let nrm = normalize([-dx, 1.0, -dz]);
                let u = normalize(cross([0.0, 0.0, 1.0], nrm));
                let v = cross(nrm, u);
                self.splat([c[0] + x, c[1] + y, c[2] + z], u, v, 0.65 * s, col);
            }
        }
    }

    fn sphere(&mut self, c: Vec3, r: f32, spacing: f32, color: &dyn Fn(Vec3) -> Vec3) {
        let s = spacing * self.spacing_scale;
        let n = ((4.0 * std::f32::consts::PI * r * r) / (s * s)).ceil() as usize;
        let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
        for i in 0..n {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let rad = (1.0 - y * y).sqrt();
            let th = golden * i as f32;
            let nrm = [rad * th.cos(), y, rad * th.sin()];
            let p = add(c, scale(nrm, r));
            if p[1] < 0.002 {
                continue;
            }
            let helper = if nrm[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let u = normalize(cross(helper, nrm));
            let v = cross(nrm, u);
            self.splat(p, u, v, 0.65 * s, color(nrm));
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
        label_source: crate::object::LabelSource::Given,
        voxels: Vec::new(),
        joint: None,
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

/// Ground truth of [`kitchen`]'s fronts: (kind, left, bottom, width, height)
/// in the plane `z = KITCHEN_FRONT_Z`, facing +z.
pub const KITCHEN_FRONTS: [(crate::JointKind, [f32; 4]); 5] = [
    (crate::JointKind::HingeLeft, [-0.80, 0.10, 0.50, 0.74]),
    (crate::JointKind::HingeRight, [-0.30, 0.10, 0.50, 0.74]),
    (crate::JointKind::Slide, [0.20, 0.10, 0.60, 0.30]),
    (crate::JointKind::Slide, [0.20, 0.40, 0.60, 0.26]),
    (crate::JointKind::Slide, [0.20, 0.66, 0.60, 0.18]),
];
pub const KITCHEN_FRONT_Z: f32 = -0.30;
const KITCHEN_TOP_Y: f32 = 0.90;

/// A run of kitchen cupboards against a wall: two doors, three drawers, a
/// mug and a ball on the worktop. Like a real scan of one (see `articulate`),
/// the gaps and the handles are in the colour only, not in the geometry.
pub fn kitchen() -> DeskFixture {
    let mut g = Gen {
        cloud: SplatCloud::default(),
        seed: 0x5eed,
        spacing_scale: 1.0,
    };
    let (front, wall) = (KITCHEN_FRONT_Z, layout::WALL_Z);
    g.rect(
        [-1.3, 0.0, 1.0],
        [2.6, 0.0, 0.0],
        [0.0, 0.0, -1.9],
        0.016,
        &|_, b| {
            let tone = 0.9 + 0.2 * hash2((b / 0.12).floor(), 1.0);
            [0.55 * tone, 0.42 * tone, 0.30 * tone]
        },
    );
    g.rect(
        [-1.3, 0.0, wall],
        [2.6, 0.0, 0.0],
        [0.0, 1.5, 0.0],
        0.02,
        &|_, _| [0.82, 0.84, 0.86],
    );
    // Worktop with an edge, and the two sides of the run.
    let (x0, x1) = (-0.80, 0.80);
    g.boxy(
        [x0, KITCHEN_TOP_Y - 0.03, wall],
        [x1, KITCHEN_TOP_Y, front + 0.02],
        0.008,
        true,
        &|_, _, _| [0.45, 0.46, 0.48],
    );
    for (x, z, dz) in [(x0, wall, front - wall), (x1, front, wall - front)] {
        g.rect(
            [x, 0.0, z],
            [0.0, 0.0, dz],
            [0.0, KITCHEN_TOP_Y - 0.03, 0.0],
            0.01,
            &|_, _| [0.80, 0.72, 0.55],
        );
    }
    // The fronts: one sheet; 6 mm dark gaps and 1.2 cm dark bars painted on.
    g.rect(
        [x0, 0.0, front],
        [x1 - x0, 0.0, 0.0],
        [0.0, KITCHEN_TOP_Y - 0.03, 0.0],
        0.004,
        &|a, b| {
            let x = a + x0;
            if b < 0.10 {
                return [0.30, 0.27, 0.22]; // plinth
            }
            for (kind, [l, y, w, h]) in KITCHEN_FRONTS {
                if x < l || x >= l + w || b < y || b >= y + h {
                    continue;
                }
                let (u, v) = (x - l, b - y);
                if u.min(w - u).min(v).min(h - v) < 0.003 {
                    return [0.16, 0.12, 0.09];
                }
                // Doors: upright at the free edge; drawers: across, near the top.
                let (bar, along, len) = match kind {
                    crate::JointKind::Slide => (h - 0.05 - v, u - 0.5 * w, 0.20),
                    crate::JointKind::HingeLeft => (w - 0.05 - u, v - (h - 0.16), 0.18),
                    crate::JointKind::HingeRight => (0.05 - u, v - (h - 0.16), 0.18),
                };
                if bar.abs() < 0.006 && along.abs() < 0.5 * len {
                    return [0.35, 0.32, 0.30];
                }
            }
            [0.88, 0.78, 0.58]
        },
    );
    let mug = [-0.45, KITCHEN_TOP_Y, -0.50];
    g.cup(mug, 0.045, 0.10, 0.004, 0.004, [0.2, 0.35, 0.7], [0.9; 3]);
    g.sphere([0.35, KITCHEN_TOP_Y + 0.05, -0.55], 0.05, 0.006, &|_| {
        [0.9, 0.45, 0.1]
    });
    in_capture_frame(g.cloud, Vec::new())
}

/// Ground truth of [`lounge`]: name, min and max corner.
pub const LOUNGE_SOFA: [Vec3; 2] = [[-1.0, 0.0, -1.58], [0.9, 0.80, -0.72]];
pub const LOUNGE_SHELF: [Vec3; 2] = [[-1.98, 0.0, -0.4], [-1.68, 1.70, 0.5]];
pub const LOUNGE_TABLE: [Vec3; 2] = [[-0.4, 0.0, 0.1], [0.5, 0.42, 0.7]];
const LOUNGE_WALL_X: f32 = -2.0;
const LOUNGE_WALL_Z: f32 = -1.6;

/// A living room to rearrange: a sofa against the back wall, a bookshelf
/// against the left one, a coffee table with a mug and a ball on it.
pub fn lounge() -> DeskFixture {
    let mut g = Gen {
        cloud: SplatCloud::default(),
        seed: 0x5eed,
        spacing_scale: 1.0,
    };
    let (x0, z0) = (LOUNGE_WALL_X, LOUNGE_WALL_Z);
    g.rect(
        [x0, 0.0, 1.6],
        [4.0, 0.0, 0.0],
        [0.0, 0.0, -3.2],
        0.014,
        &|a, b| {
            let plank = (b / 0.14).floor();
            let tone = 0.85 + 0.25 * hash2(plank, (a / 1.1 + 0.37 * plank).floor());
            [0.56 * tone, 0.40 * tone, 0.25 * tone]
        },
    );
    let paper = |a: f32, _: f32| {
        let stripe = if (a / 0.10).floor() as i32 % 2 == 0 {
            0.03
        } else {
            0.0
        };
        [0.70 + stripe, 0.76 + stripe, 0.72 + stripe]
    };
    g.rect(
        [x0, 0.0, z0],
        [4.0, 0.0, 0.0],
        [0.0, 2.3, 0.0],
        0.018,
        &paper,
    );
    g.rect(
        [x0, 0.0, 1.6],
        [0.0, 0.0, -3.2],
        [0.0, 2.3, 0.0],
        0.018,
        &paper,
    );

    let fabric = |_: Vec3, a: f32, b: f32| {
        let n = 0.05 * hash2((a * 60.0).floor(), (b * 60.0).floor());
        [0.20 + n, 0.36 + n, 0.42 + n]
    };
    let [lo, hi] = LOUNGE_SOFA;
    g.boxy(lo, [hi[0], 0.42, hi[2]], 0.012, false, &fabric);
    g.boxy(
        [lo[0], 0.42, lo[2]],
        [hi[0], hi[1], lo[2] + 0.2],
        0.012,
        false,
        &fabric,
    );
    for x in [lo[0], hi[0] - 0.16] {
        g.boxy(
            [x, 0.42, lo[2] + 0.2],
            [x + 0.16, 0.60, hi[2]],
            0.012,
            false,
            &fabric,
        );
    }
    let [lo, hi] = LOUNGE_SHELF;
    g.boxy(lo, hi, 0.012, false, &|n, a, b| {
        if n[0] < 0.5 {
            return [0.45, 0.32, 0.22];
        }
        // Its face: boards and the backs of books.
        if (b % 0.34) < 0.03 || a < 0.03 || a > 0.87 {
            return [0.45, 0.32, 0.22];
        }
        let book = (a / 0.045).floor() + 40.0 * (b / 0.34).floor();
        [
            0.25 + 0.6 * hash2(book, 1.0),
            0.2 + 0.5 * hash2(book, 2.0),
            0.2 + 0.5 * hash2(book, 3.0),
        ]
    });
    let [lo, hi] = LOUNGE_TABLE;
    g.boxy([lo[0], hi[1] - 0.04, lo[2]], hi, 0.01, false, &|_, _, _| {
        [0.85, 0.83, 0.78]
    });
    for (x, z) in [
        (lo[0], lo[2]),
        (hi[0] - 0.05, lo[2]),
        (lo[0], hi[2] - 0.05),
        (hi[0] - 0.05, hi[2] - 0.05),
    ] {
        g.boxy(
            [x, 0.0, z],
            [x + 0.05, hi[1] - 0.04, z + 0.05],
            0.012,
            true,
            &|_, _, _| [0.8, 0.78, 0.72],
        );
    }
    g.cup(
        [-0.15, hi[1], 0.35],
        0.045,
        0.10,
        0.004,
        0.004,
        [0.85, 0.3, 0.2],
        [0.9; 3],
    );
    g.sphere([0.25, hi[1] + 0.05, 0.45], 0.05, 0.006, &|_| {
        [0.95, 0.7, 0.1]
    });
    in_capture_frame(g.cloud, Vec::new())
}

/// What photos of [`lounge`] would show: its furniture, walls and floor, but
/// not the small things on the table.
pub fn lounge_things(scene: &crate::Scene) -> crate::things::Things {
    let boxes = [LOUNGE_SOFA, LOUNGE_SHELF, LOUNGE_TABLE];
    let names = ["sofa", "shelf", "table", "wall", "floor"];
    let on = |p: Vec3| -> u16 {
        let within = |b: &[Vec3; 2]| (0..3).all(|a| p[a] > b[0][a] - 0.02 && p[a] < b[1][a] + 0.02);
        let room = if p[1] < 0.02 { 4 } else { 3 };
        match boxes.iter().position(within) {
            Some(i) if p[1] >= 0.02 && p[2] > LOUNGE_WALL_Z + 0.01 => i as u16,
            _ => room,
        }
    };
    crate::things::Things {
        names: names.map(|n| (n.to_owned(), 0.9)).to_vec(),
        points: scene
            .splats
            .positions
            .iter()
            .filter(|p| !(p[1] > LOUNGE_TABLE[1][1] + 0.01 && p[2] > -0.5 && p[0] > -1.0))
            .map(|p| (*p, on(*p)))
            .collect(),
    }
}

/// Someone scanning [`lounge`]: round the open side, looking everywhere.
pub fn scan_lounge(splats: &SplatCloud, n: usize, noise: f32) -> crate::capture::Capture {
    walk(splats, n, noise, 2, |i, t| {
        let a = std::f32::consts::PI * (0.02 + 0.55 * t);
        let r = 1.45 + 0.15 * (i % 2) as f32;
        let eye = [
            r * a.cos(),
            1.35 + 0.15 * (i % 2) as f32,
            0.1 + 1.3 * r.min(1.1) * a.sin(),
        ];
        let target = match i % 5 {
            0 => [-1.9, 0.9, 0.0],
            1 => [-0.6, 0.5, -1.4],
            2 => [0.6, 0.5, -1.4],
            3 => [0.0, 0.1, 0.2],
            _ => [-1.2 + 1.6 * t, 1.6, -1.5],
        };
        (eye, target)
    })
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

    let mut clutter_objects = Vec::new();
    // Ground-truth bounds measured from the generated splats (+1 cm, like `object`).
    let measured = |g: &Gen, from: usize, id: u16, label: &str| {
        let mut b = crate::splat::Aabb::EMPTY;
        for p in &g.cloud.positions[from..] {
            b.grow(*p);
        }
        object(id, label, b.min, b.max, true)
    };
    if opts.clutter {
        let start_6 = g.cloud.len();
        // Striped navy sock, heel bent: foot along +x, leg towards +z.
        let sock1 = [[0.20, 0.0, 0.30], [0.42, 0.0, 0.32], [0.47, 0.0, 0.43]];
        g.tube(&sock1, 0.042, 0.014, 0.008, &|along, _| {
            if ((along / 0.025) as i32) % 2 == 0 {
                [0.10, 0.14, 0.35]
            } else {
                [0.90, 0.90, 0.88]
            }
        });
        clutter_objects.push(measured(&g, start_6, 6, "sock"));
        let start_7 = g.cloud.len();
        // Grey sock, straight, rotated.
        let sock2 = [[-0.62, 0.0, 0.42], [-0.38, 0.0, 0.58]];
        g.tube(&sock2, 0.04, 0.013, 0.008, &|_, t| {
            let h = 0.55 + 0.05 * (t * 7.0).sin();
            [h, h, h * 1.02]
        });
        clutter_objects.push(measured(&g, start_7, 7, "sock"));
        let start_8 = g.cloud.len();
        // White sneaker.
        g.boxy(
            [0.66, 0.0, 0.02],
            [0.94, 0.09, 0.13],
            0.008,
            true,
            &|n, a, _| {
                if n[1] > 0.5 && a > 0.12 {
                    [0.15, 0.15, 0.18]
                } else {
                    [0.95, 0.95, 0.93]
                }
            },
        );
        clutter_objects.push(measured(&g, start_8, 8, "shoe"));
        let start_9 = g.cloud.len();
        // Red playground ball.
        g.sphere([-0.20, 0.08, 0.78], 0.08, 0.008, &|n| {
            if n[1].abs() < 0.12 {
                [0.95, 0.9, 0.2]
            } else {
                [0.85, 0.12, 0.1]
            }
        });
        clutter_objects.push(measured(&g, start_9, 9, "ball"));
    }
    if opts.furnished {
        // A bed in the corner: its top is a support plane, like a desk.
        let linen = [0.86, 0.85, 0.82];
        g.boxy(
            [-1.28, 0.0, 0.65],
            [-0.38, 0.45, 2.55],
            0.012,
            true,
            &|_, _, _| linen,
        );
        // A duvet lump on it: part of the bed, not a thing to pick up.
        g.bump([-0.83, 0.45, 1.30], 0.07, 0.08, 0.01, [0.80, 0.80, 0.84]);
        let start_10 = g.cloud.len();
        // A backpack leaning on the back wall, on the floor.
        g.boxy(
            [0.95, 0.0, layout::WALL_Z + 0.004],
            [1.25, 0.42, layout::WALL_Z + 0.20],
            0.01,
            true,
            &|_, _, _| [0.12, 0.25, 0.18],
        );
        clutter_objects.push(measured(&g, start_10, 10, "backpack"));
        let start_11 = g.cloud.len();
        // A duffel bag pushed against a desk leg: on real scans things
        // touching furniture joined it, and were lost with it.
        g.boxy(
            [0.665, 0.0, -0.62],
            [0.90, 0.24, -0.40],
            0.01,
            true,
            &|_, _, _| [0.15, 0.15, 0.32],
        );
        clutter_objects.push(measured(&g, start_11, 11, "duffel"));
    }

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
    let objects = [objects, clutter_objects].concat();

    in_capture_frame(g.cloud, objects)
}

/// Into a tilted Z-up capture frame: rotate about a horizontal axis only, so
/// the shortest-arc gravity alignment recovers the world frame exactly.
fn in_capture_frame(cloud: SplatCloud, objects: Vec<SceneObject>) -> DeskFixture {
    let source_from_world = quat_from_axis_angle([1.0, 0.0, 0.25], -97f32.to_radians());
    let mut splats_source = cloud;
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

/// Render a synthetic LiDAR-like RGB-D frame of `splats` (world frame) from a
/// camera at `eye` looking at `target`: depth at `width × height`, colour at
/// `color_scale ×` that (phones send 2×). Each splat is a small flat disk
/// (radius 2σ in its tangent plane) and every pixel ray is intersected exactly
/// with those disks, so planar surfaces get exact depth at any angle.
/// `noise` scales LiDAR-like depth noise (σ = noise · (4 mm + 0.4 % of range)).
#[allow(clippy::too_many_arguments)]
pub fn render_rgbd(
    splats: &SplatCloud,
    eye: Vec3,
    target: Vec3,
    width: u32,
    height: u32,
    k: crate::capture::Intrinsics,
    color_scale: u32,
    noise: f32,
    seed: u32,
) -> crate::capture::Frame {
    let back = normalize(crate::math::sub(eye, target));
    let right = normalize(cross([0.0, 1.0, 0.0], back));
    let up = cross(back, right);
    let pose = [
        right[0], right[1], right[2], 0.0, up[0], up[1], up[2], 0.0, back[0], back[1], back[2],
        0.0, eye[0], eye[1], eye[2], 1.0,
    ];
    let (mut depth, _) = raster(splats, eye, [right, up, back], width, height, k);
    let s = color_scale.max(1);
    let kc = crate::capture::Intrinsics {
        fx: k.fx * s as f32,
        fy: k.fy * s as f32,
        cx: k.cx * s as f32,
        cy: k.cy * s as f32,
    };
    let (_, rgb) = raster(splats, eye, [right, up, back], width * s, height * s, kc);
    if noise > 0.0 {
        let mut st = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let mut uni = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((st >> 8) as f32 + 0.5) / (1u32 << 24) as f32
        };
        for d in depth.iter_mut().filter(|d| **d > 0.0) {
            let g = (-2.0 * uni().ln()).sqrt() * (std::f32::consts::TAU * uni()).cos();
            *d += g * noise * (0.004 + 0.004 * *d);
        }
    }
    crate::capture::Frame {
        width,
        height,
        intrinsics: k,
        pose,
        depth,
        confidence: None,
        rgb,
        color_width: width * s,
        color_height: height * s,
        timestamp: 0.0,
        exposure_offset: 0.0,
        tracking_ok: true,
    }
}

/// Exact ray–disk rasterisation of splats: (depth along −z, RGB8).
fn raster(
    splats: &SplatCloud,
    eye: Vec3,
    basis: [Vec3; 3],
    width: u32,
    height: u32,
    k: crate::capture::Intrinsics,
) -> (Vec<f32>, Vec<u8>) {
    use crate::math::{dot, length, quat_to_mat3, sub};
    let [right, up, back] = basis;
    let to_cam = |p: Vec3| {
        let d = sub(p, eye);
        [dot(d, right), dot(d, up), dot(d, back)]
    };
    let (w, h) = (width as usize, height as usize);
    let mut depth = vec![0.0f32; w * h];
    let mut rgb = vec![0u8; w * h * 3];
    for i in 0..splats.len() {
        let c = to_cam(splats.positions[i]);
        let z = -c[2];
        if z < 0.1 || splats.opacities[i] < 0.5 {
            continue;
        }
        let ls = splats.log_scales[i];
        let thin = if ls[0] <= ls[1] && ls[0] <= ls[2] {
            0
        } else if ls[1] <= ls[2] {
            1
        } else {
            2
        };
        let m = quat_to_mat3(splats.rotations[i]);
        let nw = [m[0][thin], m[1][thin], m[2][thin]];
        let n = [dot(nw, right), dot(nw, up), dot(nw, back)];
        let radius = 2.0 * ls[0].max(ls[1]).max(ls[2]).exp();
        let uc = c[0] / z * k.fx + k.cx - 0.5;
        let vc = -c[1] / z * k.fy + k.cy - 0.5;
        let rp = (radius / z * k.fx).ceil() as i64 + 1;
        let col = splats.rgb(i).map(|v| (v * 255.0).round() as u8);
        for v in (vc as i64 - rp).max(0)..=(vc as i64 + rp).min(h as i64 - 1) {
            for u in (uc as i64 - rp).max(0)..=(uc as i64 + rp).min(w as i64 - 1) {
                let ray = [
                    (u as f32 + 0.5 - k.cx) / k.fx,
                    -(v as f32 + 0.5 - k.cy) / k.fy,
                    -1.0,
                ];
                let denom = dot(n, ray);
                if denom.abs() < 1e-4 {
                    continue;
                }
                let t = dot(n, c) / denom;
                if t <= 0.0 || length(sub(scale(ray, t), c)) > radius {
                    continue;
                }
                let idx = v as usize * w + u as usize;
                if depth[idx] == 0.0 || t < depth[idx] {
                    depth[idx] = t;
                    rgb[idx * 3..idx * 3 + 3].copy_from_slice(&col);
                }
            }
        }
    }
    (depth, rgb)
}

/// A synthetic LiDAR walk-around of `splats` (world frame): `n` frames, depth
/// 256×192 with iPhone-like intrinsics and colour at 2× (like Bonk Scan),
/// sweeping an arc in front of the desk. `noise`: see [`render_rgbd`].
pub fn scan(splats: &SplatCloud, n: usize, noise: f32) -> crate::capture::Capture {
    scan_with(splats, n, noise, 2)
}

pub fn scan_with(
    splats: &SplatCloud,
    n: usize,
    noise: f32,
    color_scale: u32,
) -> crate::capture::Capture {
    walk(splats, n, noise, color_scale, |i, t| {
        let a = -1.25 + 2.5 * t;
        let r = 1.25 + 0.2 * (i % 3) as f32;
        let eye = [
            r * a.sin(),
            1.05 + 0.25 * (i % 2) as f32,
            -0.45 + r * a.cos(),
        ];
        // Like a person scanning: sweep the desk, and every third frame look
        // down at the floor in front of it.
        let target = if i % 3 == 2 {
            [0.6 * a.sin(), 0.0, 0.45]
        } else {
            [0.25 * a.sin(), 0.6, -0.5]
        };
        (eye, target)
    })
}

/// `n` frames from wherever `pose(frame, 0..1 through the walk)` puts the
/// eye and what it looks at.
fn walk(
    splats: &SplatCloud,
    n: usize,
    noise: f32,
    color_scale: u32,
    pose: impl Fn(usize, f32) -> (Vec3, Vec3),
) -> crate::capture::Capture {
    let k = crate::capture::Intrinsics {
        fx: 212.0,
        fy: 212.0,
        cx: 128.0,
        cy: 96.0,
    };
    let mut cap =
        crate::capture::Capture::gravity_aligned("synthetic LiDAR (bonk scan-fixture)", n as u32);
    for i in 0..n {
        let (eye, target) = pose(i, i as f32 / (n.max(2) - 1) as f32);
        let mut f = render_rgbd(
            splats,
            eye,
            target,
            256,
            192,
            k,
            color_scale,
            noise,
            i as u32,
        );
        f.timestamp = i as f64 * 0.2;
        cap.frames.push(f);
    }
    cap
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
    fn kitchen_is_a_gravity_aligned_room() {
        let f = kitchen();
        let s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        assert!(s.splats.bounds().min[1].abs() < 0.01);
    }

    #[test]
    fn deterministic() {
        let a = desk(DeskOptions::small()).splats_source;
        let b = desk(DeskOptions::small()).splats_source;
        assert_eq!(a, b);
    }
}
