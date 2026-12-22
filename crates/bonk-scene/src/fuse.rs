//! RGB-D fusion: depth frames from a LiDAR phone (or WebXR depth sensing)
//! → a surfel splat cloud in the device's gravity-aligned world frame, with a
//! quality score for every surfel so the scanner can show what is done.
//!
//! - **Detail where you are close.** Surfels live on three grids chosen by
//!   distance: 6 mm within 1 m, 12 mm within 2.2 m, 24 mm beyond. A finer
//!   surfel replaces the coarser ones over the same spot.
//! - **Sharper colour.** Phones send colour at 2× the depth resolution. Each
//!   colour pixel gets a sub-pixel depth by bilinear interpolation between four
//!   consistent depth pixels, so colour detail is not thrown away. Colour is
//!   averaged with weight², favouring the most head-on, closest view instead
//!   of blurring every view together.
//! - **Quality.** Each surfel tracks how often it was seen, its closest
//!   observation distance and its best viewing angle. From those come a 0–1
//!   quality, the achieved detail (mm) and scanning hints.
//!
//! - **Drift correction.** Phone tracking drifts: on real scans, walls came
//!   back doubled 6–16° and 8–9 cm apart on a second pass. Before a frame is
//!   fused, its depth is aligned to the map built so far (point-to-plane ICP
//!   over yaw + horizontal translation; gravity and height are trusted). Frames whose
//!   tracking was limited are skipped; sudden pose jumps get a wider search.
//! - **Exposure.** Each frame's colour is normalised by the camera's exposure
//!   offset, and a dark scan is lifted to a viewable level as a whole.
//!
//! These are **surfel splats**, not optimised 3DGS (ADR-0005). They are
//! metric and immediate; trained splats can replace the render layer later.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

/// Multiply-rotate hasher for small integer keys (the surfel map does a few
/// lookups per colour pixel; SipHash dominated fusion time). Not DoS-safe,
/// which is fine: keys come from our own sensor geometry.
#[derive(Default, Clone, Copy)]
pub struct CellHasher(u64);

impl Hasher for CellHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(i as u64);
    }
    fn write_i32(&mut self, i: i32) {
        self.write_u64(i as u32 as u64);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

pub(crate) type CellMap<K, V> = HashMap<K, V, BuildHasherDefault<CellHasher>>;

use serde::{Deserialize, Serialize};

use crate::capture::Frame;
use crate::math::{Vec3, add, cross, dot, length, normalize, quat_from_basis, scale, sub};
use crate::splat::SplatCloud;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FuseParams {
    /// Finest surfel edge, metres (used within `near`).
    pub cell: f32,
    /// Distance limits for the fine and medium grids (metres).
    pub near: f32,
    pub mid: f32,
    pub min_depth: f32,
    pub max_depth: f32,
    /// Minimum ARKit confidence (0–2) for a pixel to count.
    pub min_confidence: u8,
    /// Samples per cell before it becomes a splat (rejects sensor noise).
    pub min_observations: u32,
    /// One surfel sample per `stride`×`stride` block of colour pixels, its
    /// colour the block average. 1 (default) samples every colour pixel:
    /// each is a bilinear sub-pixel depth sample, and that density is what
    /// averages LiDAR noise out of thin surfaces. 0 = one sample per depth
    /// pixel (≈4× faster with 2× colour, measurably noisier).
    pub stride: u32,
    /// Colour averaging weight = view weight^sharpness (1 = plain average;
    /// higher favours the closest, most head-on view).
    pub color_sharpness: f32,
    /// Align each frame to the map before fusing it (drift correction).
    #[serde(default = "yes")]
    pub align: bool,
    /// Estimate the drift every n-th frame (≥ 1). The phone, fusing live in
    /// WebAssembly, uses a larger step than an offline re-fuse.
    #[serde(default = "two")]
    pub align_every: u32,
}

fn two() -> u32 {
    2
}

fn yes() -> bool {
    true
}

impl Default for FuseParams {
    fn default() -> Self {
        Self {
            cell: 0.006,
            near: 1.0,
            mid: 2.2,
            min_depth: 0.15,
            max_depth: 5.0,
            min_confidence: 1,
            min_observations: 2,
            stride: 1,
            color_sharpness: 2.0,
            // Online (frame-by-frame) drift correction: off by default. On
            // real scans it either ran away on a clean scan or missed real
            // drift; `refine::fuse_capture` corrects a whole capture instead.
            align: false,
            align_every: 2,
        }
    }
}

impl FuseParams {
    fn level_for(&self, d: f32) -> u8 {
        if d < self.near {
            0
        } else if d < self.mid {
            1
        } else {
            2
        }
    }

    fn cell_at(&self, level: u8) -> f32 {
        self.cell * (1 << level) as f32
    }
}

#[derive(Debug, Clone, Copy)]
struct Cell {
    pos: [f64; 3],
    normal: [f32; 3],
    color: [f32; 3],
    color_w: f32,
    weight: f32,
    count: u32,
    /// Closest observation (m) and its pixel footprint (m per colour pixel).
    best_depth: f32,
    best_footprint: f32,
    /// Most head-on observation (cos of view angle).
    best_cos: f32,
    /// Distinct frames that hit this cell, and the last one (1-based).
    frames: u16,
    last_frame: u32,
    /// Capture time (s) the cell was first seen.
    first_seen: f64,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            normal: [0.0; 3],
            color: [0.0; 3],
            color_w: 0.0,
            weight: 0.0,
            count: 0,
            best_depth: f32::MAX,
            best_footprint: f32::MAX,
            best_cos: 0.0,
            frames: 0,
            last_frame: 0,
            first_seen: 0.0,
        }
    }
}

/// Running statistics for UI and benches.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct FuseStats {
    pub frames: u32,
    pub pixels_used: u64,
    pub pixels_rejected: u64,
    pub cells: usize,
    /// Frames whose pose was corrected by alignment to the map.
    pub aligned: u32,
    /// Sudden pose jumps (tracking snapped) seen between frames.
    pub jumps: u32,
    /// Frames skipped because tracking was limited when they were taken.
    pub skipped: u32,
    /// Frames left out because they disagreed with the corrected pose.
    pub held: u32,
    /// Current drift correction: yaw (degrees) and translation (m).
    pub correction_yaw_deg: f32,
    pub correction_m: f32,
}

/// Drift correction applied on top of the tracker's pose: rotation about
/// gravity (+Y) by `yaw`, then translation `t`, in the world frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Correction {
    pub yaw: f32,
    pub t: Vec3,
}

impl Correction {
    fn rot(&self, v: Vec3) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]]
    }

    fn point(&self, p: Vec3) -> Vec3 {
        add(self.rot(p), self.t)
    }

    /// Corrected camera-to-world pose (column-major 4×4).
    pub fn apply(&self, pose: &[f32; 16]) -> [f32; 16] {
        let mut out = *pose;
        for col in 0..3 {
            let v = self.rot([pose[col * 4], pose[col * 4 + 1], pose[col * 4 + 2]]);
            out[col * 4..col * 4 + 3].copy_from_slice(&v);
        }
        let e = self.point([pose[12], pose[13], pose[14]]);
        out[12..15].copy_from_slice(&e);
        out
    }
}

/// What the scanner shows while you scan.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScanQuality {
    pub frames: u32,
    pub surfels: usize,
    /// Surface area covered, m².
    pub area_m2: f32,
    /// Share of that area with quality ≥ 0.67 (0–100).
    pub good_pct: f32,
    /// Area-weighted mean quality (0–1).
    pub quality: f32,
    /// Median achieved detail (mm): the larger of surfel size and pixel footprint.
    pub detail_mm: f32,
    /// Suggestion for the person scanning.
    pub hint: String,
}

#[derive(Debug, Clone, Copy)]
struct FrameSummary {
    t: f64,
    eye: Vec3,
    fwd: Vec3,
    median_depth: f32,
}

type Key = (u8, [i32; 3]);

/// An alignment sample: world point and normal (tracker frame), depth.
pub(crate) type Sample = (Vec3, Vec3, f32);

/// ICP information matrix (Σ JᵀJ) over [yaw·LEVER, tx, ty, tz]: how well a
/// measurement pins each direction (only the floor in view → yaw, x, z ≈ 0).
pub(crate) type Info = [[f64; 4]; 4];

#[derive(Debug, Clone)]
pub struct SurfelMap {
    pub params: FuseParams,
    cells: CellMap<Key, Cell>,
    stats: FuseStats,
    recent: VecDeque<FrameSummary>,
    correction: Correction,
    /// Recent alignment estimates waiting for agreement (see `consider`).
    pending: VecDeque<(u32, Correction)>,
    /// Alignment samples of the last few frames, under their tracker poses.
    window: VecDeque<(f64, Vec<Sample>)>,
    /// Frames waiting to be fused (with their window's estimate), see `integrate`.
    delayed: VecDeque<(Frame, Option<Correction>)>,
    /// The most recent window estimate.
    latest: Option<Correction>,
    /// Recent tracker step lengths (m), for spotting a snap.
    steps: VecDeque<f32>,
    /// When the tracker last snapped.
    jump_time: Option<f64>,
    /// Frames since the last alignment estimate.
    since_align: u32,
    /// Tracker (uncorrected) eye and time of the previous frame, for jump detection.
    last_raw: Option<(f64, Vec3)>,
}

/// Distances (m) for the quality score: full credit up to `Q_NEAR`, none past
/// `Q_FAR`. Real phone scans sit around 1.1 m median range (0.5–2.1 m p10–p90).
const Q_NEAR: f32 = 1.2;
const Q_FAR: f32 = 3.0;

fn quality_of(c: &Cell, _p: &FuseParams) -> f32 {
    let q_obs = 1.0 - (-(c.count as f32) / 4.0).exp();
    let q_dist = ((Q_FAR - c.best_depth) / (Q_FAR - Q_NEAR)).clamp(0.0, 1.0);
    let q_ang = ((c.best_cos - 0.2) / 0.6).clamp(0.0, 1.0);
    q_obs * (0.35 + 0.65 * q_dist) * (0.5 + 0.5 * q_ang)
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Byte → sRGB 0–1 with an under-exposed frame lifted to the camera's own
/// target (−2 EV → ×4 in linear light, at most). Frames at or over target
/// are left alone: Bonk Scan asks for +1 EV on purpose.
fn exposure_lut(offset_ev: f32) -> [f32; 256] {
    let gain = 2f32.powf(-offset_ev).clamp(1.0, 4.0);
    std::array::from_fn(|b| {
        let c = b as f32 / 255.0;
        if (gain - 1.0).abs() < 1e-3 {
            c
        } else {
            linear_to_srgb((srgb_to_linear(c) * gain).min(1.0))
        }
    })
}

/// Gain (linear light) that lifts a dark scan as a whole: ≤ 3×, never
/// clipping the brightest 3 %. 1 for scans that are already well exposed.
fn level_gain(colors: impl Iterator<Item = Vec3>) -> f32 {
    let mut luma: Vec<f32> = colors
        .map(|c| srgb_to_linear(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]))
        .collect();
    if luma.is_empty() {
        return 1.0;
    }
    luma.sort_by(f32::total_cmp);
    let p50 = luma[luma.len() / 2].max(1e-4);
    let p97 = luma[luma.len() * 97 / 100].max(1e-4);
    let gain = (0.16 / p50).min(0.95 / p97).min(3.0);
    if gain < 1.25 { 1.0 } else { gain }
}

/// A frame whose own alignment is this far (m) from the pose it would be
/// fused at is left out rather than doubling a surface.
const HOLD_OFF: f32 = 0.03;

/// Smallest pose change (m, yaw via `LEVER`) alignment is allowed to make.
const ALIGN_DEADBAND: f32 = 0.02;
/// Window estimates (beyond the deadband) that must agree before the pose
/// moves. Consecutive windows share most frames, so two is already a lot.
const ALIGN_VOTES: usize = 2;
/// Frames (and seconds) in the alignment window, and the pixel step of the
/// samples taken from each (~800 per frame).
const ALIGN_WINDOW: usize = 12;
const ALIGN_WINDOW_S: f64 = 8.0;
const ALIGN_STEP: i64 = 8;
/// Frames a frame waits before it is fused (≈ 4 s at Bonk Scan's keyframe
/// rate): about what a revisit's window needs to settle.
const ALIGN_DELAY: usize = 12;

/// A map surfel must have been seen in this many frames to anchor alignment.
const MIN_ALIGN_FRAMES: u16 = 3;
/// …and have been first seen at least this long ago (seconds). Alignment is
/// for coming back to a part of the room: there the tracker's drift since the
/// first visit shows up as a doubled wall (the first real scans: 6–16°).
/// Aligning to what the last few seconds just added instead let the
/// correction itself walk 2.5° along a clean 5-minute scan and double a
/// wall that the tracker had right.
const ALIGN_MIN_AGE_S: f64 = 20.0;

/// Metres per radian of yaw in the alignment's normal equations (a typical
/// distance from the world origin to what is being scanned).
pub(crate) const LEVER: f32 = 1.5;

/// Eigenvalues and unit eigenvectors of a symmetric 4×4 matrix (cyclic Jacobi).
pub(crate) fn eig4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [[0.0f64; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..30 {
        let off: f64 = (0..4)
            .flat_map(|i| (0..4).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off < 1e-20 {
            break;
        }
        for p in 0..3 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-30 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    // Columns of `v` are the eigenvectors; return them as rows.
    let vals = [a[0][0], a[1][1], a[2][2], a[3][3]];
    let vecs = std::array::from_fn(|k| std::array::from_fn(|i| v[i][k]));
    (vals, vecs)
}

/// Red → amber → green for 0 → 0.5 → 1.
pub fn quality_color(q: f32) -> Vec3 {
    let q = q.clamp(0.0, 1.0);
    if q < 0.5 {
        let t = q / 0.5;
        [0.92, 0.22 + 0.5 * t, 0.18]
    } else {
        let t = (q - 0.5) / 0.5;
        [0.92 - 0.7 * t, 0.72 + 0.1 * t, 0.18 + 0.2 * t]
    }
}

/// A surfel's splat: (tangential σ, normal σ) in metres.
///
/// A flat disc is right for a surface seen square-on, but on the real scans
/// discs became the smears and streaks: a disc seen edge-on is a long thin
/// line, and a surfel only ever seen at a glancing angle has a doubtful
/// normal. So: near, well-seen surfels are flat discs; coarser (farther)
/// ones get a little thickness; glancing-only ones become small soft blobs.
fn disc(c: &Cell, level: u8, p: &FuseParams) -> (f32, f32) {
    let st = 0.7 * p.cell_at(level);
    if c.best_cos < GLANCING {
        (0.6 * st, 0.45 * st)
    } else if level > 0 {
        (st, 0.12 * st)
    } else {
        (st, 0.001)
    }
}

/// cos of the view angle below which a surfel counts as only seen glancing (~75°).
const GLANCING: f32 = 0.26;

impl SurfelMap {
    pub fn new(params: FuseParams) -> Self {
        Self {
            params,
            cells: CellMap::default(),
            stats: FuseStats::default(),
            recent: VecDeque::new(),
            correction: Correction::default(),
            pending: VecDeque::new(),
            window: VecDeque::new(),
            delayed: VecDeque::new(),
            latest: None,
            steps: VecDeque::new(),
            jump_time: None,
            since_align: 0,
            last_raw: None,
        }
    }

    /// The drift correction currently applied to incoming poses.
    pub fn correction(&self) -> Correction {
        self.correction
    }

    pub fn stats(&self) -> FuseStats {
        FuseStats {
            cells: self.cells.len(),
            correction_yaw_deg: self.correction.yaw.to_degrees(),
            correction_m: length(self.correction.t),
            ..self.stats
        }
    }

    fn valid_depth(&self, f: &Frame, u: i64, v: i64) -> Option<f32> {
        if u < 0 || v < 0 || u >= f.width as i64 || v >= f.height as i64 {
            return None;
        }
        let i = v as usize * f.width as usize + u as usize;
        let d = f.depth[i];
        if !(d.is_finite() && d >= self.params.min_depth && d <= self.params.max_depth) {
            return None;
        }
        if f.confidence
            .as_ref()
            .is_some_and(|c| c[i] < self.params.min_confidence)
        {
            return None;
        }
        Some(d)
    }

    /// Fuse one frame. Returns the number of samples used.
    pub fn integrate(&mut self, f: &Frame) -> Result<u64, String> {
        f.validate()?;
        if !f.tracking_ok {
            self.stats.skipped += 1;
            return Ok(0);
        }
        // Pose: the tracker's, corrected for drift by aligning this frame's
        // depth to the map so far.
        let raw_eye = f.eye();
        // A tracker snap: a step far beyond how this person is moving. The
        // real scans: a 15 cm snap among ~2 cm steps, a 1.66 m snap back.
        let step = self
            .last_raw
            .map(|(t, e)| (length(sub(raw_eye, e)), f.timestamp - t));
        let jumped = step.is_some_and(|(d, dt)| {
            let mut recent: Vec<f32> = self.steps.iter().copied().collect();
            recent.sort_by(f32::total_cmp);
            let typical = recent.get(recent.len() / 2).copied().unwrap_or(f32::MAX);
            dt < 2.0
                && ((d > 0.12 && d / dt.max(1e-3) as f32 > 2.5)
                    || (recent.len() >= 5 && d > 0.10 && d > 5.0 * typical))
        });
        if let Some((d, _)) = step {
            self.steps.push_back(d);
            if self.steps.len() > 15 {
                self.steps.pop_front();
            }
        }
        if jumped {
            self.stats.jumps += 1;
            self.jump_time = Some(f.timestamp);
        }
        self.last_raw = Some((f.timestamp, raw_eye));
        if !self.params.align {
            return Ok(self.fuse_frame(f));
        }
        // After a tracker jump, or a pause long enough that the window has
        // emptied, what came before was measured in a differently drifted
        // frame: fuse it at the correction it had and start afresh.
        let gap = self
            .delayed
            .back()
            .is_some_and(|(g, _)| f.timestamp - g.timestamp > ALIGN_WINDOW_S);
        if jumped || gap {
            self.flush();
            self.window.clear();
            self.pending.clear();
            self.latest = None;
        }
        let samples = self.sample_frame(f);
        self.window.push_back((f.timestamp, samples));
        while self.window.len() > ALIGN_WINDOW
            || self
                .window
                .front()
                .is_some_and(|(t, _)| f.timestamp - t > ALIGN_WINDOW_S)
        {
            self.window.pop_front();
        }
        // Consecutive windows share 11 of 12 frames: estimating every other
        // frame loses little and halves the cost.
        self.since_align += 1;
        let estimate = if jumped || self.since_align >= self.params.align_every.max(1) {
            self.since_align = 0;
            self.align(f.timestamp, jumped)
        } else {
            None
        };
        if estimate.is_some() {
            self.latest = estimate;
        }
        self.consider(estimate);
        // Fuse with a delay: by the time a frame is fused, the correction has
        // seen the next few frames too. Coming back to a part of the room,
        // the first frames of the revisit would otherwise be fused before the
        // evidence that they are off had piled up.
        self.delayed.push_back((f.clone(), estimate));
        let mut used = 0;
        while self.delayed.len() > ALIGN_DELAY {
            used += self.fuse_delayed();
        }
        Ok(used)
    }

    /// Fuse every frame still waiting in the alignment delay (call once the
    /// capture has ended; `integrate` alone keeps the last few back).
    pub fn flush(&mut self) -> u64 {
        let mut used = 0;
        while !self.delayed.is_empty() {
            used += self.fuse_delayed();
        }
        used
    }

    fn fuse_delayed(&mut self) -> u64 {
        let Some((f, estimate)) = self.delayed.pop_front() else {
            return 0;
        };
        // The map's latest evidence still disagrees with the correction (it
        // has not settled yet): fusing now could add a doubled surface, so
        // leave the frame out. (Comparing with the frame's *own* estimate
        // instead held a fifth of a clean real scan: single estimates are
        // noisy, and a revisit's first estimates undershoot.)
        let _ = estimate;
        if let Some(e) = self.latest {
            let off = length(sub(e.t, self.correction.t))
                .max((e.yaw - self.correction.yaw).abs() * LEVER);
            if off > HOLD_OFF {
                self.stats.held += 1;
                self.stats.frames += 1;
                return 0;
            }
        }
        if self.correction == Correction::default() {
            return self.fuse_frame(&f);
        }
        let corrected = Frame {
            pose: self.correction.apply(&f.pose),
            ..f
        };
        self.fuse_frame(&corrected)
    }

    /// Fuse one frame at its pose as given.
    fn fuse_frame(&mut self, f: &Frame) -> u64 {
        let p = self.params;
        let (w, h) = (f.width as i64, f.height as i64);
        let k = f.intrinsics;
        // 1. Per depth pixel: depth (if valid and not on an edge) and camera-frame normal.
        let n = (w * h) as usize;
        let mut good = vec![false; n];
        let mut normals = vec![[0.0f32; 3]; n];
        let mut depths_seen = Vec::with_capacity(n / 16 + 1);
        for v in 1..h - 1 {
            for u in 1..w - 1 {
                let Some(d) = self.valid_depth(f, u, v) else {
                    continue;
                };
                let nb = [(u - 1, v), (u + 1, v), (u, v - 1), (u, v + 1)]
                    .map(|(x, y)| self.valid_depth(f, x, y));
                if nb
                    .iter()
                    .any(|q| q.is_none_or(|dn| (dn - d).abs() > 0.03 * d + 0.01))
                {
                    continue;
                }
                let px = sub(
                    f.unproject((u + 1) as f32, v as f32, nb[1].unwrap_or(d)),
                    f.unproject((u - 1) as f32, v as f32, nb[0].unwrap_or(d)),
                );
                let py = sub(
                    f.unproject(u as f32, (v + 1) as f32, nb[3].unwrap_or(d)),
                    f.unproject(u as f32, (v - 1) as f32, nb[2].unwrap_or(d)),
                );
                let mut nrm = cross(px, py);
                if length(nrm) < 1e-12 {
                    continue;
                }
                nrm = normalize(nrm);
                let pc = f.unproject(u as f32, v as f32, d);
                if dot(nrm, pc) > 0.0 {
                    nrm = scale(nrm, -1.0);
                }
                let i = (v * w + u) as usize;
                good[i] = true;
                normals[i] = nrm;
                if (u + v) % 16 == 0 {
                    depths_seen.push(d);
                }
            }
        }
        let rot = |v: Vec3| {
            let m = &f.pose;
            [
                m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
                m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
                m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
            ]
        };
        let frame_no = self.stats.frames + 1;
        // Exposure: undo this frame's offset from the auto-exposure target so
        // views of one surface agree (in linear light; at most ±2 stops).
        let lut = exposure_lut(f.exposure_offset);
        // 2. Every colour pixel → sub-pixel depth by bilinear interpolation.
        let (cw, ch) = (f.color_width as i64, f.color_height as i64);
        let (sx, sy) = (cw as f32 / w as f32, ch as f32 / h as f32);
        let stride = if p.stride == 0 {
            (sx.min(sy).round() as i64).max(1)
        } else {
            p.stride as i64
        };
        let (mut used, mut rejected) = (0u64, 0u64);
        let mut cv = 0;
        while cv < ch {
            let mut cu = 0;
            while cu < cw {
                // Block centre in continuous depth-pixel coordinates.
                let bw = stride.min(cw - cu);
                let bh = stride.min(ch - cv);
                let x = (cu as f32 + 0.5 * bw as f32) / sx;
                let y = (cv as f32 + 0.5 * bh as f32) / sy;
                let block = (cu, cv, bw, bh);
                let (x0, y0) = ((x - 0.5).floor() as i64, (y - 0.5).floor() as i64);
                let (tx, ty) = (x - 0.5 - x0 as f32, y - 0.5 - y0 as f32);
                cu += stride;
                if x0 < 1 || y0 < 1 || x0 + 1 >= w - 1 || y0 + 1 >= h - 1 {
                    continue;
                }
                let idx = |u: i64, v: i64| (v * w + u) as usize;
                let corners = [
                    idx(x0, y0),
                    idx(x0 + 1, y0),
                    idx(x0, y0 + 1),
                    idx(x0 + 1, y0 + 1),
                ];
                if corners.iter().any(|&i| !good[i]) {
                    rejected += 1;
                    continue;
                }
                let ds = corners.map(|i| f.depth[i]);
                let (dmin, dmax) = ds
                    .iter()
                    .fold((f32::MAX, f32::MIN), |a, &d| (a.0.min(d), a.1.max(d)));
                if dmax - dmin > 0.02 * dmin + 0.005 {
                    rejected += 1;
                    continue;
                }
                let d = ds[0] * (1.0 - tx) * (1.0 - ty)
                    + ds[1] * tx * (1.0 - ty)
                    + ds[2] * (1.0 - tx) * ty
                    + ds[3] * tx * ty;
                let nearest = idx((x - 0.5).round() as i64, (y - 0.5).round() as i64);
                let nrm = normals[if good[nearest] { nearest } else { corners[0] }];
                let pc = [(x - k.cx) / k.fx * d, -(y - k.cy) / k.fy * d, -d];
                let cos = dot(nrm, normalize(scale(pc, -1.0)));
                if cos < 0.15 {
                    rejected += 1;
                    continue;
                }
                let pw = f.to_world(pc);
                let mut nw = rot(nrm);
                let rgb = {
                    let (bu, bv, bw, bh) = block;
                    let mut acc = [0u32; 3];
                    for yy in bv..bv + bh {
                        for xx in bu..bu + bw {
                            let ci = (yy * cw + xx) as usize * 3;
                            for j in 0..3 {
                                acc[j] += f.rgb[ci + j] as u32;
                            }
                        }
                    }
                    let n = (bw * bh) as f32 * 255.0;
                    acc.map(|c| lut[((c as f32 / (n / 255.0)).round() as usize).min(255)])
                };
                let weight = cos / (d * d).max(0.04);
                let level = p.level_for(d);
                let cell_size = p.cell_at(level);
                let footprint = d / (k.fx * sx);
                let key = self.snap_key(level, cell_size, pw, nw, d);
                let c = self.cells.entry(key).or_default();
                if dot(c.normal, nw) < 0.0 {
                    nw = scale(nw, -1.0);
                }
                let wc = weight.powf(p.color_sharpness);
                for j in 0..3 {
                    c.pos[j] += (pw[j] * weight) as f64;
                    c.normal[j] += nw[j] * weight;
                    c.color[j] += rgb[j] * wc;
                }
                c.color_w += wc;
                c.weight += weight;
                c.count += 1;
                if c.last_frame != frame_no {
                    if c.frames == 0 {
                        c.first_seen = f.timestamp;
                    }
                    c.last_frame = frame_no;
                    c.frames = c.frames.saturating_add(1);
                }
                if d < c.best_depth {
                    c.best_depth = d;
                    c.best_footprint = footprint;
                }
                c.best_cos = c.best_cos.max(cos);
                used += 1;
            }
            cv += stride;
        }
        self.stats.frames += 1;
        self.stats.pixels_used += used;
        self.stats.pixels_rejected += rejected;
        depths_seen.sort_by(f32::total_cmp);
        self.recent.push_back(FrameSummary {
            t: f.timestamp,
            eye: f.eye(),
            fwd: normalize(rot([0.0, 0.0, -1.0])),
            median_depth: depths_seen
                .get(depths_seen.len() / 2)
                .copied()
                .unwrap_or(0.0),
        });
        if self.recent.len() > 12 {
            self.recent.pop_front();
        }
        used
    }

    /// Align a frame to the map: point-to-plane ICP over yaw (about gravity)
    /// and translation, starting from the current correction. Returns the new
    /// correction, or `None` (keep the old one) when the frame does not
    /// overlap the map well enough to trust the result.
    /// Well-measured depth samples with normals, in the tracker's (uncorrected) world frame.
    pub(crate) fn sample_frame(&self, f: &Frame) -> Vec<Sample> {
        let (w, h) = (f.width as i64, f.height as i64);
        let rot = |v: Vec3| {
            let m = &f.pose;
            [
                m[0] * v[0] + m[4] * v[1] + m[8] * v[2],
                m[1] * v[0] + m[5] * v[1] + m[9] * v[2],
                m[2] * v[0] + m[6] * v[1] + m[10] * v[2],
            ]
        };
        let mut samples: Vec<Sample> = Vec::with_capacity(1000);
        let step = ALIGN_STEP;
        for v in (step..h - step).step_by(step as usize) {
            for u in (step..w - step).step_by(step as usize) {
                let i = (v * w + u) as usize;
                if f.confidence.as_ref().is_some_and(|c| c[i] < 2) {
                    continue;
                }
                let Some(d) = self.valid_depth(f, u, v).filter(|&d| d < 3.0) else {
                    continue;
                };
                let nb = [(u - 1, v), (u + 1, v), (u, v - 1), (u, v + 1)]
                    .map(|(x, y)| self.valid_depth(f, x, y));
                if nb
                    .iter()
                    .any(|q| q.is_none_or(|dn| (dn - d).abs() > 0.03 * d + 0.01))
                {
                    continue;
                }
                let [l, r, t, b] = nb.map(|q| q.unwrap_or(d));
                let px = sub(
                    f.unproject((u + 1) as f32, v as f32, r),
                    f.unproject((u - 1) as f32, v as f32, l),
                );
                let py = sub(
                    f.unproject(u as f32, (v + 1) as f32, b),
                    f.unproject(u as f32, (v - 1) as f32, t),
                );
                let mut nrm = cross(px, py);
                if length(nrm) < 1e-12 {
                    continue;
                }
                nrm = normalize(nrm);
                let pc = f.unproject(u as f32, v as f32, d);
                if dot(nrm, pc) > 0.0 {
                    nrm = scale(nrm, -1.0);
                }
                if dot(nrm, normalize(scale(pc, -1.0))) < 0.3 {
                    continue;
                }
                samples.push((f.to_world(pc), rot(nrm), d));
            }
        }
        samples
    }

    /// Align the recent window of frames (their samples, under the tracker's
    /// poses) to the established map: point-to-plane ICP over yaw about
    /// gravity and horizontal translation, starting from the current
    /// correction. On real scans one frame's estimate was too noisy (several
    /// cm) to act on; a window of ~12 frames averages that down and sees more
    /// of the room at once. Returns `None` when the window does not overlap
    /// the established map well enough to trust the result.
    fn align(&self, now: f64, jumped: bool) -> Option<Correction> {
        if self.cells.len() < 3000 {
            return None;
        }
        let samples: Vec<(Vec3, Vec3, f32)> = self
            .window
            .iter()
            .flat_map(|(_, s)| s.iter().copied())
            .collect();
        if samples.len() < 400 {
            return None;
        }
        let (c, inliers, rms, _) = self.icp(&samples, self.correction, self.anchor_cutoff(now))?;
        let dyaw = (c.yaw - self.correction.yaw).abs();
        let dt = length(sub(c.t, self.correction.t));
        let (max_yaw, max_t) = if jumped {
            (15f32.to_radians(), 0.40)
        } else {
            // Wide enough to see a whole doubled wall (real scans: up to 16°)
            // so those frames are held out; the votes in `consider` keep a
            // single wild estimate from moving the pose.
            (12f32.to_radians(), 0.25)
        };
        (inliers * 3 >= samples.len() && rms < 0.015 && dyaw < max_yaw && dt < max_t).then_some(c)
    }

    /// Point-to-plane ICP of `samples` (world point, normal, depth) against
    /// this map's surfels first seen before `cutoff`, over yaw about gravity
    /// and translation, from `init`. Returns (correction, inliers, rms).
    pub(crate) fn icp(
        &self,
        samples: &[Sample],
        init: Correction,
        cutoff: f64,
    ) -> Option<(Correction, usize, f32, Info)> {
        // Coarse to fine from 30 cm: a revisit can be 6–16° off (≈ 15–40 cm
        // at room scale), and a search that starts narrower settles on the
        // wrong copy of the wall.
        let gates: &[f32] = &[0.30, 0.18, 0.10, 0.06, 0.04, 0.03, 0.025, 0.02, 0.02];
        let mut c = init;
        let mut last = (0usize, 0.0f32);
        let mut info = [[0.0f64; 4]; 4];
        for &gate in gates {
            let (s, co) = c.yaw.sin_cos();
            let mut hm = [[0.0f64; 4]; 4];
            let mut g = [0.0f64; 4];
            let (mut inliers, mut sse) = (0usize, 0.0f32);
            for &(q, n0, d) in samples {
                let pt = c.point(q);
                let n = c.rot(n0);
                let Some((cp, nc)) = self.nearest_surface(pt, n, gate, cutoff) else {
                    continue;
                };
                let r = dot(nc, sub(pt, cp));
                // Huber: full weight within 1 cm (plus range noise), then 1/|r|.
                let delta = 0.01 + 0.004 * d;
                let wgt = if r.abs() < delta {
                    1.0
                } else {
                    delta / r.abs()
                };
                let dq = [-s * q[0] + co * q[2], 0.0, -co * q[0] - s * q[2]];
                // Yaw is scaled by a lever arm so the unknowns are all in metres.
                // Height is solved too: the fourth real scan's tracker sank
                // 6 cm between passes and doubled the floor. (With single-frame
                // estimates a free height let noise lift a synthetic floor;
                // the 12-frame window and votes now average that away.)
                // Height only from level surfaces (floor, table tops): a sloped
                // attic ceiling, walls and furniture seen from different sides
                // biased real pieces 4–7 cm up or down.
                let ny = if nc[1].abs() > 0.9 { nc[1] } else { 0.0 };
                let j = [dot(nc, dq) / LEVER, nc[0], ny, nc[2]].map(|v| v as f64);
                for a in 0..4 {
                    for b in 0..4 {
                        hm[a][b] += (wgt as f64) * j[a] * j[b];
                    }
                    g[a] += (wgt * r) as f64 * j[a];
                }
                inliers += 1;
                sse += r * r;
            }
            if inliers < 300 {
                return None;
            }
            // Only move along directions the view actually constrains: with
            // just the floor and one wall in view, sliding along the wall is
            // unobservable, and solving for it anyway lets noise walk the
            // pose (seen: a 4 cm jump on a clean synthetic scan).
            info = hm;
            let (vals, vecs) = eig4(hm);
            let top = vals.iter().copied().fold(0.0f64, f64::max);
            let mut dx = [0.0f64; 4];
            for k in 0..4 {
                if vals[k] < 0.005 * top || vals[k] <= 0.0 {
                    continue;
                }
                let v = vecs[k];
                let coef = -(0..4).map(|i| v[i] * g[i]).sum::<f64>() / vals[k];
                for i in 0..4 {
                    dx[i] += coef * v[i];
                }
            }
            c.yaw += (dx[0] / LEVER as f64) as f32;
            for i in 0..3 {
                c.t[i] += dx[i + 1] as f32;
            }
            last = (inliers, (sse / inliers as f32).sqrt());
            // Converged (sub-millimetre step) once the gate is tight.
            if gate <= 0.03 && dx.iter().all(|v| v.abs() < 3e-4) {
                break;
            }
        }
        let (inliers, rms) = last;
        Some((c, inliers, rms, info))
    }

    /// Surfaces first seen before this time anchor alignment: ≥ 20 s old
    /// (coming back to part of the room), or, for a while after a tracker
    /// snap, everything seen before the snap.
    fn anchor_cutoff(&self, now: f64) -> f64 {
        let old = now - ALIGN_MIN_AGE_S;
        match self.jump_time {
            Some(j) if now - j < ALIGN_MIN_AGE_S => old.max(j - 0.05),
            _ => old,
        }
    }

    /// Decide whether an alignment estimate moves the pose. One frame's
    /// alignment is good to ~5 mm, with occasional 1–2 cm outliers; moving the
    /// pose on every estimate lets that noise walk (on a clean synthetic scan:
    /// 4 cm over 48 frames). So the pose follows the median of the recent
    /// estimates, and only once that is beyond the deadband (after a tracker
    /// snap the anchors are everything seen before it; see `anchor_cutoff`).
    fn consider(&mut self, estimate: Option<Correction>) {
        let dist = |a: &Correction, b: &Correction| {
            length(sub(a.t, b.t)).max((a.yaw - b.yaw).abs() * LEVER)
        };
        let now = self.stats.frames;
        // Estimates older than a few frames no longer describe the drift.
        self.pending.retain(|(t, _)| now - t <= 12);
        let Some(c) = estimate else {
            return;
        };
        // Within the deadband: no news (a floor-only view, say, cannot see yaw).
        if dist(&c, &self.correction) <= ALIGN_DEADBAND {
            return;
        }
        self.pending.push_back((now, c));
        if self.pending.len() > ALIGN_VOTES {
            self.pending.pop_front();
        }
        if self.pending.len() < ALIGN_VOTES {
            return;
        }
        // …and they must tell the same story (within 1.5 cm of each other).
        let spread = self
            .pending
            .iter()
            .all(|(_, a)| self.pending.iter().all(|(_, b)| dist(a, b) < 0.015));
        if !spread {
            return;
        }
        // Component-wise median of the recent estimates: one outlier can't move the pose.
        let med = |get: &dyn Fn(&Correction) -> f32| {
            let mut v: Vec<f32> = self.pending.iter().map(|(_, a)| get(a)).collect();
            v.sort_by(f32::total_cmp);
            if v.len() % 2 == 1 {
                v[v.len() / 2]
            } else {
                0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
            }
        };
        let m = Correction {
            yaw: med(&|a| a.yaw),
            t: [med(&|a| a.t[0]), med(&|a| a.t[1]), med(&|a| a.t[2])],
        };
        if dist(&m, &self.correction) > ALIGN_DEADBAND {
            self.correction = m;
            self.stats.aligned += 1;
        }
    }

    /// Closest map surface to `pt` along its normal `n` within `gate` metres:
    /// (surfel centre, unit normal). Searches every grid level.
    fn nearest_surface(&self, pt: Vec3, n: Vec3, gate: f32, cutoff: f64) -> Option<(Vec3, Vec3)> {
        let axis = (0..3)
            .max_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs()))
            .unwrap_or(1);
        let mut best: Option<(f32, Vec3, Vec3)> = None;
        for level in 0..3u8 {
            let cell = self.params.cell_at(level);
            let base = pt.map(|c| (c / cell).floor() as i32);
            // ±4 cells per level: wide gates are served by the coarser grids.
            let reach = ((gate / cell).ceil() as i32).min(4);
            for step in -reach..=reach {
                let mut k = base;
                k[axis] += step;
                let Some(c) = self.cells.get(&(level, k)) else {
                    continue;
                };
                // Only surfaces confirmed by several earlier frames: aligning to
                // what the last frame or two just added lets small errors walk.
                if c.frames < MIN_ALIGN_FRAMES || c.first_seen > cutoff || length(c.normal) < 1e-9 {
                    continue;
                }
                let nc = normalize(c.normal);
                // Same side only: fused normals face the camera that saw them,
                // and matching the far face of a desk leg or a monitor to the
                // near one (abs) pulled pieces 4 cm sideways on clean data.
                if dot(nc, n) < 0.8 {
                    continue;
                }
                let wi = 1.0 / c.weight as f64;
                let cp = c.pos.map(|v| (v * wi) as f32);
                let off = sub(pt, cp);
                let r = dot(nc, off).abs();
                let tangential = length(sub(off, scale(nc, dot(nc, off))));
                if r > gate || tangential > 1.5 * cell {
                    continue;
                }
                if best.is_none_or(|(br, _, _)| r < br) {
                    best = Some((r, cp, nc));
                }
            }
        }
        best.map(|(_, cp, nc)| (cp, nc))
    }

    /// Key for a new sample. Depth noise lies along the surface normal, so a
    /// noisy sample that lands a cell or two above/below an existing surfel
    /// with the same orientation joins it instead of starting a parallel
    /// layer — the surface stays one cell thick and averages its noise away.
    fn snap_key(&self, level: u8, cell: f32, pw: Vec3, nw: Vec3, d: f32) -> Key {
        let base = pw.map(|c| (c / cell).floor() as i32);
        if self.cells.contains_key(&(level, base)) {
            return (level, base);
        }
        // Expected noise along the normal: a few mm plus ~0.5 % of range.
        let tol = 0.004 + 0.006 * d;
        let reach = ((2.5 * tol) / cell).ceil().min(4.0) as i32;
        let axis = (0..3)
            .max_by(|&a, &b| nw[a].abs().total_cmp(&nw[b].abs()))
            .unwrap_or(1);
        let mut best: Option<(f32, [i32; 3])> = None;
        for step in 1..=reach {
            for sign in [-1, 1] {
                let mut k = base;
                k[axis] += sign * step;
                let Some(c) = self.cells.get(&(level, k)) else {
                    continue;
                };
                if c.weight <= 0.0 || dot(normalize(c.normal), nw).abs() < 0.8 {
                    continue;
                }
                let mean = c.pos.map(|v| (v / c.weight as f64) as f32);
                let off = dot(sub(pw, mean), normalize(c.normal)).abs();
                if off < 2.5 * tol && best.is_none_or(|(b, _)| off < b) {
                    best = Some((off, k));
                }
            }
        }
        (level, best.map_or(base, |(_, k)| k))
    }

    /// Cells that become surfels: seen enough, and not covered by a finer cell.
    fn visible(&self) -> Vec<(&Key, &Cell)> {
        let p = self.params;
        let ok = |c: &Cell| c.count >= p.min_observations;
        let mut out: Vec<(&Key, &Cell)> = self
            .cells
            .iter()
            .filter(|(_, c)| ok(c))
            .filter(|((level, _), c)| {
                if *level == 0 {
                    return true;
                }
                let pos = c.pos.map(|v| (v / c.weight as f64) as f32);
                // A finer surfel at (or right next to) this spot wins.
                !(0..*level).any(|fine| {
                    let s = p.cell_at(fine);
                    let k = pos.map(|v| (v / s).floor() as i32);
                    self.cells.get(&(fine, k)).is_some_and(ok)
                })
            })
            .collect();
        out.sort_unstable_by_key(|(k, _)| **k);
        out
    }

    fn to_splats_with(&self, color: impl Fn(&Cell) -> Vec3) -> SplatCloud {
        let p = self.params;
        let mut cloud = SplatCloud::default();
        for ((level, _), c) in self.visible() {
            if length(c.normal) < 1e-9 {
                continue;
            }
            let wi = 1.0 / c.weight;
            let pos = c.pos.map(|v| (v * wi as f64) as f32);
            let n = normalize(c.normal);
            let helper = if n[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let t1 = normalize(cross(helper, n));
            let t2 = cross(n, t1);
            let q = quat_from_basis(t1, t2, n);
            let (st, sn) = disc(c, *level, &p);
            cloud.push(pos, [st.ln(), st.ln(), sn.ln()], q, 0.95, color(c));
        }
        cloud
    }

    /// A live preview, packed for the renderer (12 words per splat: position,
    /// RGBA8, covariance xx xy xz, bone 0, yy yz zz, 0), at most about `max`
    /// splats. Built straight from the cells: no sorted copy, no SplatCloud.
    /// Building those for 2 million surfels every second (~150 bytes each)
    /// is what ran the phone out of memory. When the map is bigger than
    /// `max`, every n-th surfel is drawn, n× as large, so the room stays closed.
    pub fn preview_words(&self, max: usize, quality: bool) -> Vec<u32> {
        let p = self.params;
        let ok = |c: &Cell| c.count >= p.min_observations;
        let base = |c: &Cell| c.color.map(|v| (v / c.color_w.max(1e-12)).clamp(0.0, 1.0));
        let gain = if quality {
            1.0
        } else {
            level_gain(self.cells.values().step_by(7).filter(|c| ok(c)).map(base))
        };
        let step = self.cells.len().div_ceil(max.max(1)).max(1);
        let grow = (step as f32).sqrt();
        let mut out = Vec::with_capacity((self.cells.len() / step + 1) * 12);
        for (i, ((level, _), c)) in self.cells.iter().enumerate() {
            if i % step != 0 || !ok(c) || length(c.normal) < 1e-9 {
                continue;
            }
            let wi = 1.0 / c.weight as f64;
            let pos = c.pos.map(|v| (v * wi) as f32);
            if *level > 0 {
                // A finer surfel at this spot wins.
                let covered = (0..*level).any(|fine| {
                    let sz = p.cell_at(fine);
                    let k = pos.map(|v| (v / sz).floor() as i32);
                    self.cells.get(&(fine, k)).is_some_and(ok)
                });
                if covered {
                    continue;
                }
            }
            let n = normalize(c.normal);
            let (st, sn) = disc(c, *level, &p);
            let (st, sn) = (st * grow, if sn > 0.001 { sn * grow } else { sn });
            let (t2, n2) = (st * st, sn * sn);
            // Σ = σt² (I − n nᵀ) + σn² n nᵀ
            let cov = |a: usize, b: usize| {
                let id = if a == b { 1.0 } else { 0.0 };
                t2 * (id - n[a] * n[b]) + n2 * n[a] * n[b]
            };
            let rgb = if quality {
                quality_color(quality_of(c, &p))
            } else if gain == 1.0 {
                base(c)
            } else {
                base(c).map(|v| linear_to_srgb((srgb_to_linear(v) * gain).min(1.0)))
            };
            let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
            let rgba = b(rgb[0]) | b(rgb[1]) << 8 | b(rgb[2]) << 16 | b(0.95) << 24;
            out.extend_from_slice(&[pos[0].to_bits(), pos[1].to_bits(), pos[2].to_bits(), rgba]);
            out.extend_from_slice(&[
                cov(0, 0).to_bits(),
                cov(0, 1).to_bits(),
                cov(0, 2).to_bits(),
                0,
            ]);
            out.extend_from_slice(&[
                cov(1, 1).to_bits(),
                cov(1, 2).to_bits(),
                cov(2, 2).to_bits(),
                0,
            ]);
        }
        out
    }

    /// Current surfels as splats (deterministic order).
    pub fn to_splats(&self) -> SplatCloud {
        let base = |c: &Cell| c.color.map(|v| (v / c.color_w.max(1e-12)).clamp(0.0, 1.0));
        // Sampled: the median of every 7th surfel is plenty for a gain.
        let gain = level_gain(
            self.cells
                .values()
                .step_by(7)
                .filter(|c| c.count >= 2)
                .map(base),
        );
        if gain == 1.0 {
            return self.to_splats_with(base);
        }
        self.to_splats_with(|c| {
            base(c).map(|v| linear_to_srgb((srgb_to_linear(v) * gain).min(1.0)))
        })
    }

    /// The same surfels coloured by quality (red = needs another pass, green = done).
    pub fn to_quality_splats(&self) -> SplatCloud {
        let p = self.params;
        self.to_splats_with(|c| quality_color(quality_of(c, &p)))
    }

    /// Coverage tiles for an AR overlay: `[x, y, z, nx, ny, nz, quality]` per
    /// tile, at least `tile` metres wide, grown until at most `max_tiles`.
    pub fn coverage(&self, tile: f32, max_tiles: usize) -> (f32, Vec<f32>) {
        let p = self.params;
        let visible = self.visible();
        let mut size = tile.max(0.005);
        loop {
            let mut tiles: HashMap<[i32; 3], (Vec3, Vec3, f32, f32)> = HashMap::new();
            for ((level, _), c) in &visible {
                let pos = c.pos.map(|v| (v / c.weight as f64) as f32);
                let a = p.cell_at(*level).powi(2);
                let e = tiles
                    .entry(pos.map(|v| (v / size).floor() as i32))
                    .or_insert(([0.0; 3], [0.0; 3], 0.0, 0.0));
                e.0 = add(e.0, scale(pos, a));
                e.1 = add(e.1, scale(normalize(c.normal), a));
                e.2 += quality_of(c, &p) * a;
                e.3 += a;
            }
            if tiles.len() <= max_tiles || size > 0.5 {
                let mut keys: Vec<_> = tiles.keys().copied().collect();
                keys.sort_unstable();
                let mut out = Vec::with_capacity(keys.len() * 7);
                for k in keys {
                    let (ps, ns, qs, a) = tiles[&k];
                    let n = normalize(ns);
                    let c = scale(ps, 1.0 / a);
                    out.extend_from_slice(&[c[0], c[1], c[2], n[0], n[1], n[2], qs / a]);
                }
                return (size, out);
            }
            size *= 1.5;
        }
    }

    /// Scan summary and a hint for the person holding the phone.
    pub fn quality(&self) -> ScanQuality {
        let p = self.params;
        let visible = self.visible();
        let (mut area, mut good, mut qsum) = (0.0f32, 0.0f32, 0.0f32);
        let mut details: Vec<f32> = Vec::with_capacity(visible.len());
        for ((level, _), c) in &visible {
            let cs = p.cell_at(*level);
            let a = cs * cs;
            let q = quality_of(c, &p);
            area += a;
            qsum += q * a;
            if q >= 0.67 {
                good += a;
            }
            details.push(cs.max(c.best_footprint));
        }
        details.sort_by(f32::total_cmp);
        let good_pct = if area > 0.0 { 100.0 * good / area } else { 0.0 };
        let quality = if area > 0.0 { qsum / area } else { 0.0 };
        ScanQuality {
            frames: self.stats.frames,
            surfels: visible.len(),
            area_m2: area,
            good_pct,
            quality,
            detail_mm: details.get(details.len() / 2).copied().unwrap_or(0.0) * 1000.0,
            hint: self.hint(good_pct).to_string(),
        }
    }

    fn hint(&self, good_pct: f32) -> &'static str {
        let frames = self.stats.frames;
        if frames < 5 {
            return "Walk slowly around the room, phone at chest height";
        }
        let r: Vec<&FrameSummary> = self.recent.iter().collect();
        // Net motion over the recent window (~2 s at 5 Hz): hand jitter and
        // glancing between desk and floor cancel out, a hurried sweep doesn't.
        if let (Some(a), Some(b)) = (r.first(), r.last()) {
            let dt = (b.t - a.t) as f32;
            if dt > 0.05 && r.len() >= 4 {
                let speed = length(sub(b.eye, a.eye)) / dt;
                let turn = dot(a.fwd, b.fwd).clamp(-1.0, 1.0).acos().to_degrees() / dt;
                if speed > 0.6 || turn > 70.0 {
                    return "Slow down — smooth, steady sweeps";
                }
            }
        }
        let recent_depth = {
            let mut d: Vec<f32> = self
                .recent
                .iter()
                .rev()
                .take(5)
                .map(|s| s.median_depth)
                .filter(|&d| d > 0.0)
                .collect();
            d.sort_by(f32::total_cmp);
            d.get(d.len() / 2).copied().unwrap_or(0.0)
        };
        if recent_depth > 1.8 {
            return "Move closer for more detail";
        }
        if recent_depth > 0.0 && recent_depth < 0.35 {
            return "Too close — hold the phone about 1 m from surfaces";
        }
        if frames > 25 && good_pct < 50.0 {
            return "Sweep over the red areas again";
        }
        if good_pct > 85.0 && frames > 40 {
            return "Great coverage — tap Finish when you're ready";
        }
        "Looking good — keep going"
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::{Capture, Intrinsics};
    use crate::fixture::{self, layout};
    use crate::registration::{Thresholds, check_geometry};
    use crate::{Scene, VoxelizeParams};

    fn truth() -> Scene {
        let f = fixture::desk(fixture::DeskOptions::full());
        let mut truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        truth.bake_voxels(VoxelizeParams::default()).unwrap();
        truth
    }

    /// With online (frame-by-frame) drift correction on.
    fn fuse_online(cap: &Capture) -> SurfelMap {
        let mut map = SurfelMap::new(FuseParams {
            align: true,
            ..Default::default()
        });
        for f in &cap.frames {
            map.integrate(f).unwrap();
        }
        map.flush();
        map
    }

    fn fuse(cap: &Capture) -> SurfelMap {
        let mut map = SurfelMap::new(FuseParams::default());
        for f in &cap.frames {
            map.integrate(f).unwrap();
        }
        map.flush();
        map
    }

    fn check_twin(truth: &Scene, fused: SplatCloud, cap: &Capture) {
        // Every fused surfel lies on the true surface (within one 2 cm voxel).
        let r = check_geometry(
            &fused,
            &truth.voxels.as_ref().unwrap().grid,
            &Thresholds {
                min_coverage_strict: 0.0,
                ..Default::default()
            },
        );
        assert!(r.passed && r.coverage_near > 0.97, "{r:?}");
        let mut twin = Scene::from_source(fused, cap.gravity).unwrap();
        twin.bake_voxels(VoxelizeParams::default()).unwrap();
        let g = &twin.voxels.as_ref().unwrap().grid;
        let height = |g: &crate::VoxelGrid, x: f32, z: f32| {
            g.raycast([x, 1.5, z], [0.0, -1.0, 0.0], 3.0)
                .map(|h| 1.5 - h.t)
        };
        let gt = &truth.voxels.as_ref().unwrap().grid;
        for (x, z, true_y) in [
            (0.0, -0.2, layout::DESK_TOP_Y),
            (0.5, -0.15, layout::DESK_TOP_Y),
            (0.3, 0.3, 0.0),
        ] {
            let twin_y = height(g, x, z).expect("surface seen by the scan");
            let gt_y = height(gt, x, z).expect("ground truth");
            assert!(
                (twin_y - gt_y).abs() < 0.012,
                "({x}, {z}): twin {twin_y} vs ground-truth bake {gt_y}"
            );
            assert!(
                (twin_y - true_y).abs() <= g.voxel_size,
                "({x}, {z}): twin {twin_y} vs true {true_y}"
            );
        }
    }

    #[test]
    fn fused_scan_registers_with_ground_truth() {
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 28, 0.0);
        let map = fuse(&cap);
        let fused = map.to_splats();
        assert!(fused.len() > 40_000, "only {} surfels", fused.len());
        check_twin(&truth, fused, &cap);
    }

    #[test]
    fn noisy_lidar_still_registers() {
        // LiDAR-like depth noise (σ ≈ 4 mm + 0.4 % of range) must not break the twin.
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 28, 1.0);
        let fused = fuse(&cap).to_splats();
        check_twin(&truth, fused, &cap);
    }

    fn on_surface(truth: &Scene, fused: &SplatCloud) -> f32 {
        check_geometry(
            fused,
            &truth.voxels.as_ref().unwrap().grid,
            &Thresholds {
                min_coverage_strict: 0.0,
                ..Default::default()
            },
        )
        .coverage_strict
    }

    #[test]
    fn alignment_undoes_tracker_drift() {
        // What the real scans showed: a second pass over the same room comes
        // back rotated 6°, shifted 9 cm and 6 cm lower (tracker drift or
        // relocalisation), which doubles every wall and the floor unless the
        // second pass is aligned to the first.
        let truth = truth();
        let first = fixture::scan(&truth.splats, 36, 1.0);
        let mut second = fixture::scan(&truth.splats, 36, 1.0);
        // The second pass walks back the other way, a minute later.
        second.frames.reverse();
        // The drift built up while the first pass was out of sight of where
        // the second one starts, so the second pass carries it throughout.
        for (i, f) in second.frames.iter_mut().enumerate() {
            // …and sank 6 cm, as the fourth real scan did.
            let d = Correction {
                yaw: 6f32.to_radians(),
                t: [0.07, -0.06, -0.055],
            };
            f.pose = d.apply(&f.pose);
            f.timestamp = 60.0 + 0.5 * i as f64;
        }
        let mut cap = first;
        cap.frames.extend(second.frames);
        let fuse_with = |align: bool| {
            let mut map = SurfelMap::new(FuseParams {
                align,
                ..Default::default()
            });
            for f in &cap.frames {
                map.integrate(f).unwrap();
            }
            map.flush();
            map
        };
        let raw = on_surface(&truth, &fuse_with(false).to_splats());
        let map = fuse_with(true);
        let aligned = on_surface(&truth, &map.to_splats());
        let st = map.stats();
        // The same two passes without drift: the best this metric gets with noise.
        let best = {
            let mut clean = fixture::scan(&truth.splats, 36, 1.0);
            let mut back = fixture::scan(&truth.splats, 36, 1.0);
            back.frames.reverse();
            clean.frames.extend(back.frames);
            on_surface(&truth, &fuse(&clean).to_splats())
        };
        assert!(
            // Within the 2 cm deadband of a drift-free scan.
            aligned > best - 0.035 && raw < best - 0.15,
            "on-surface share: aligned {aligned:.3}, drifting {raw:.3}, no drift {best:.3}; {st:?}"
        );
        // The correction ends near the inverse of the injected drift.
        assert!((st.correction_yaw_deg + 6.0).abs() < 1.5, "{st:?}");
    }

    #[test]
    fn alignment_leaves_a_good_scan_alone() {
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 48, 1.0);
        let raw = {
            let mut m = SurfelMap::new(FuseParams {
                align: false,
                ..Default::default()
            });
            for f in &cap.frames {
                m.integrate(f).unwrap();
            }
            on_surface(&truth, &m.to_splats())
        };
        let map = fuse_online(&cap);
        let st = map.stats();
        let aligned = on_surface(&truth, &map.to_splats());
        // Alignment noise stays inside one 2 cm voxel and costs nothing.
        assert!(
            st.correction_yaw_deg.abs() < 1.0 && st.correction_m < 0.025 && aligned > raw - 0.01,
            "aligned {aligned:.3} vs {raw:.3}; {st:?}"
        );
        check_twin(&truth, map.to_splats(), &cap);
    }

    #[test]
    fn a_long_clean_scan_does_not_grow_a_wall_copy() {
        // The third real scan: 5 minutes, slow, tracker right all along. The
        // desk stays in view the whole time, so alignment has old anchors
        // throughout — and must not walk.
        let truth = truth();
        let mut cap = fixture::scan(&truth.splats, 96, 1.0);
        for (i, f) in cap.frames.iter_mut().enumerate() {
            f.timestamp = 0.6 * i as f64;
        }
        let raw = {
            let mut m = SurfelMap::new(FuseParams {
                align: false,
                ..Default::default()
            });
            for f in &cap.frames {
                m.integrate(f).unwrap();
            }
            on_surface(&truth, &m.to_splats())
        };
        let map = fuse_online(&cap);
        let st = map.stats();
        let aligned = on_surface(&truth, &map.to_splats());
        assert!(
            st.correction_yaw_deg.abs() < 1.0 && st.correction_m < 0.025 && aligned > raw - 0.01,
            "aligned {aligned:.3} vs {raw:.3}; {st:?}"
        );
    }

    #[test]
    fn limited_tracking_frames_are_skipped_and_exposure_is_normalised() {
        let truth = truth();
        let mut cap = fixture::scan(&truth.splats, 12, 0.0);
        cap.frames[3].tracking_ok = false;
        let map = fuse(&cap);
        assert_eq!(map.stats().skipped, 1);
        // −1 EV: the frame came out a stop dark; undoing it brightens in linear light.
        let lut = exposure_lut(-1.0);
        assert!((srgb_to_linear(lut[100]) / srgb_to_linear(100.0 / 255.0) - 2.0).abs() < 0.02);
        assert_eq!(exposure_lut(0.0)[77], 77.0 / 255.0);
        assert_eq!(exposure_lut(1.0)[77], 77.0 / 255.0);
        // A dark scan is lifted as a whole; a normal one is left alone.
        assert_eq!(level_gain([[0.5f32, 0.45, 0.4]; 10].into_iter()), 1.0);
        let g = level_gain([[0.08f32, 0.07, 0.06]; 10].into_iter());
        assert!(g > 2.0 && g <= 3.0, "{g}");
        // A tracker that slid and snapped back early: fusion starts after the snap.
        let mut slid = fixture::scan(&truth.splats, 12, 0.0);
        assert_eq!(slid.settled_start(), 0);
        for f in &mut slid.frames[..2] {
            f.pose[12] += 1.2;
        }
        assert_eq!(slid.settled_start(), 2);
        // The capture round trip keeps both.
        let mut cap2 = fixture::scan(&truth.splats, 2, 0.0);
        cap2.frames[0].tracking_ok = false;
        cap2.frames[1].exposure_offset = -1.5;
        let back = Capture::read(&cap2.write().unwrap()).unwrap();
        assert!(!back.frames[0].tracking_ok && back.frames[1].tracking_ok);
        assert_eq!(back.frames[1].exposure_offset, -1.5);
    }

    #[test]
    fn quality_and_coverage_describe_the_scan() {
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 28, 0.0);
        let map = fuse(&cap);
        let q = map.quality();
        assert!(q.area_m2 > 2.0, "{q:?}");
        assert!(q.detail_mm > 5.0 && q.detail_mm < 20.0, "{q:?}");
        assert!(q.quality > 0.3 && q.quality <= 1.0, "{q:?}");
        assert!(!q.hint.is_empty());
        let (tile, tiles) = map.coverage(0.03, 40_000);
        assert!(
            tile >= 0.03 && tiles.len() % 7 == 0 && tiles.len() / 7 > 1000,
            "{tile} {}",
            tiles.len() / 7
        );
        assert!(tiles.chunks(7).all(|t| (0.0..=1.0).contains(&t[6])));
        // A tight budget grows the tiles instead of dropping coverage.
        let (big, few) = map.coverage(0.03, 500);
        assert!(big > tile && few.len() / 7 <= 500);
        // The quality-coloured cloud has the same geometry.
        assert_eq!(map.to_quality_splats().positions, map.to_splats().positions);
    }

    #[test]
    fn upsampled_colour_is_not_worse() {
        // Colour sampled at 2× depth resolution (what Bonk Scan sends) must
        // reproduce the true surface colours better than 1×.
        let truth = truth();
        let cell = 0.005;
        let mut index: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
        for i in 0..truth.splats.len() {
            index
                .entry(truth.splats.positions[i].map(|v| (v / cell).floor() as i32))
                .or_default()
                .push(i);
        }
        // Colour error against the truly nearest ground-truth splat (≤ 1 cm away).
        let err = |cloud: SplatCloud| {
            let (mut sum, mut n) = (0.0f32, 0u32);
            for i in 0..cloud.len() {
                let p = cloud.positions[i];
                let k = p.map(|v| (v / cell).floor() as i32);
                let mut best: Option<(f32, usize)> = None;
                for dz in -2..=2 {
                    for dy in -2..=2 {
                        for dx in -2..=2 {
                            for &t in index
                                .get(&[k[0] + dx, k[1] + dy, k[2] + dz])
                                .map(Vec::as_slice)
                                .unwrap_or(&[])
                            {
                                let d = length(sub(truth.splats.positions[t], p));
                                if d < 0.01 && best.is_none_or(|(b, _)| d < b) {
                                    best = Some((d, t));
                                }
                            }
                        }
                    }
                }
                if let Some((_, t)) = best {
                    let (a, b) = (cloud.rgb(i), truth.splats.rgb(t));
                    sum += (0..3).map(|c| (a[c] - b[c]).abs()).sum::<f32>();
                    n += 1;
                }
            }
            sum / n.max(1) as f32
        };
        let lo = err(fuse(&fixture::scan_with(&truth.splats, 12, 0.0, 1)).to_splats());
        let hi = err(fuse(&fixture::scan_with(&truth.splats, 12, 0.0, 2)).to_splats());
        // Measured: no gain on this synthetic scene (its textures are no finer
        // than the depth resolution); real camera images are. Guard against
        // the 2× path making colour worse.
        assert!(hi < lo * 1.05, "colour error 2× {hi:.4} vs 1× {lo:.4}");
    }

    #[test]
    fn noise_does_not_thicken_surfaces() {
        // A noisy floor must fuse into a thin layer: surfel heights over a
        // patch of open floor stay within a few mm of the floor.
        let truth = truth();
        let cap = fixture::scan(&truth.splats, 28, 1.0);
        let fused = fuse(&cap).to_splats();
        let floor: Vec<f32> = fused
            .positions
            .iter()
            .filter(|p| p[1] < 0.1 && (0.1..0.5).contains(&p[0]) && (0.2..0.5).contains(&p[2]))
            .map(|p| p[1])
            .collect();
        assert!(floor.len() > 200, "floor patch not scanned");
        let mean = floor.iter().sum::<f32>() / floor.len() as f32;
        let sd =
            (floor.iter().map(|y| (y - mean).powi(2)).sum::<f32>() / floor.len() as f32).sqrt();
        assert!(
            mean.abs() < 0.006 && sd < 0.006,
            "floor surfels: mean {mean:.4} m, sd {sd:.4} m"
        );
    }

    #[test]
    fn hints_react_to_how_you_scan() {
        let truth = truth();
        // Fast motion: the same frames 20 ms apart.
        let mut fast = fixture::scan(&truth.splats, 10, 0.0);
        for (i, f) in fast.frames.iter_mut().enumerate() {
            f.timestamp = i as f64 * 0.02;
        }
        assert!(
            fuse(&fast).quality().hint.contains("Slow down"),
            "{}",
            fuse(&fast).quality().hint
        );
        let few = fixture::scan(&truth.splats, 3, 0.0);
        assert!(fuse(&few).quality().hint.contains("Walk slowly"));
    }

    #[test]
    fn capture_roundtrip() {
        let truth = truth();
        let small = fixture::scan(&truth.splats, 3, 0.0);
        let back = Capture::read(&small.write().unwrap()).unwrap();
        assert_eq!(back.frames.len(), 3);
        assert_eq!(back.gravity, small.gravity);
        for (a, b) in back.frames.iter().zip(&small.frames) {
            assert_eq!(a.rgb, b.rgb);
            assert_eq!(
                (a.color_width, a.color_height),
                (b.color_width, b.color_height)
            );
            assert_eq!(a.pose, b.pose);
            for (x, y) in a.depth.iter().zip(&b.depth) {
                assert!((x - y).abs() <= 0.0005 + 1e-6 || (*y == 0.0 && *x == 0.0));
            }
        }
    }

    #[test]
    fn rejects_noise_and_bad_frames() {
        let mut map = SurfelMap::new(FuseParams::default());
        let k = Intrinsics {
            fx: 100.0,
            fy: 100.0,
            cx: 8.0,
            cy: 8.0,
        };
        let mut pose = [0.0f32; 16];
        pose[0] = 1.0;
        pose[5] = 1.0;
        pose[10] = 1.0;
        pose[15] = 1.0;
        // Salt-and-pepper depth: every pixel is a depth edge, nothing is fused.
        let depth: Vec<f32> = (0..256)
            .map(|i| if i % 2 == 0 { 1.0 } else { 3.0 })
            .collect();
        let f = Frame {
            width: 16,
            height: 16,
            intrinsics: k,
            pose,
            depth,
            confidence: None,
            rgb: vec![128; 768],
            color_width: 16,
            color_height: 16,
            timestamp: 0.0,
            exposure_offset: 0.0,
            tracking_ok: true,
        };
        assert_eq!(map.integrate(&f).unwrap(), 0);
        let bad = Frame {
            rgb: vec![0; 10],
            ..f
        };
        assert!(map.integrate(&bad).is_err());
    }
}
