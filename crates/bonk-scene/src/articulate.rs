//! Doors and drawers: the parts of a scan's furniture that open.
//!
//! A phone's LiDAR does not see them. On a real scan of a kitchen the fused
//! depth of a run of cupboards is one smooth sheet: no gaps between fronts
//! (3 mm) and no handles (1 cm bars). The scan's *colour* shows both. So:
//!
//! 1. **Fronts.** Flat upright surfaces ending under a horizontal top that
//!    reaches back from them (a worktop, a chest of drawers, a nightstand).
//!    A wall goes on above a shelf, so a wall is not a front.
//! 2. **Panels.** The front's rectified colour is cut in two along the dark
//!    straight line that spans it best (the gap between two fronts), and each
//!    half again, until no line spans. A handle or a scratch never spans.
//! 3. **Joints.** A low wide panel is a drawer; a tall one is a door, hinged
//!    away from its handle.
//!
//! What this cannot see is stated, not guessed at quietly: cupboards on the
//! wall (their top is out of view), fronts without visible gaps, and the
//! hinge side of a door whose handle did not show. The user corrects those.

use crate::math::{Vec3, add, cross, dot, scale, sub};
use crate::object::{Handle, Joint, JointKind};
use crate::segment::thin_axis;
use crate::splat::SplatCloud;
use crate::voxel::VoxelGrid;

/// Rectified image cell, metres (the finest surfel).
const CELL: f32 = 0.006;
/// Splats this far off a front's plane still belong to it: real scans bend a
/// 2.5 m run of cupboards by about this much.
const BAND: f32 = 0.05;
/// How dark a gap must be, relative to what is beside it (mean over its length).
const SEAM_CONTRAST: f32 = 0.07;
/// Share of a gap's length that must be darker than both sides.
const SEAM_SPAN: f32 = 0.7;
/// At least one of a panel's gaps must score this (contrast × span).
const CLEAR_GAP: f32 = 0.12;
/// ... and stand out this much from the panel's own texture. On nine real
/// scans the fronts of a kitchen scored 8.8–82, everything else (chairs, a
/// stove, bedding, a cat tree) at most 6.4.
const GAP_TO_TEXTURE: f32 = 7.5;
/// Panel sizes, metres.
const PANEL_W: std::ops::RangeInclusive<f32> = 0.2..=1.3;
const PANEL_H: std::ops::RangeInclusive<f32> = 0.08..=1.0;

struct Surfel {
    p: Vec3,
    n: Vec3,
    sigma: f32,
    luma: f32,
}

/// Find the fronts that open, in the scan's own (fused) surfels: their thin
/// axis points at the side they were seen from.
pub fn find_fronts(splats: &SplatCloud) -> Vec<Joint> {
    let mut upright = Vec::new();
    let mut tops = Vec::new();
    for i in 0..splats.len() {
        if splats.opacities[i] < 0.05 {
            continue;
        }
        let n = thin_axis(splats, i);
        if n[1] > 0.9 {
            tops.push(splats.positions[i]);
        } else if n[1].abs() < 0.3 {
            let c = splats.rgb(i);
            upright.push(Surfel {
                p: splats.positions[i],
                n,
                sigma: splats.max_sigma(i),
                luma: 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2],
            });
        }
    }
    let mut found: Vec<(f32, Joint)> = Vec::new();
    for deg in facings(&upright) {
        let a = (deg as f32).to_radians();
        let out = [a.cos(), 0.0, a.sin()];
        let mine: Vec<&Surfel> = upright.iter().filter(|s| dot(s.n, out) > 0.94).collect();
        for off in offsets(&mine, out) {
            let band: Vec<&Surfel> = mine
                .iter()
                .copied()
                .filter(|s| (dot(s.p, out) - off).abs() < BAND)
                .collect();
            for f in fronts_under_tops(&band, &tops, out, off) {
                found.extend(f.panels());
            }
        }
    }
    // The same front seen as two planes (drift) or two facings: the view that
    // shows the most of the furniture wins (a partial one ends mid-panel).
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<Joint> = Vec::new();
    for (_, j) in found {
        if !kept.iter().any(|k| overlap(k, &j)) {
            kept.push(j);
        }
    }
    kept.sort_by(|a, b| {
        let key = |j: &Joint| [j.center[0], j.center[2], -j.center[1]];
        key(a)
            .partial_cmp(&key(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    kept
}

/// Do two panels cover the same patch of furniture?
pub fn overlap(a: &Joint, b: &Joint) -> bool {
    let d = sub(b.center, a.center);
    dot(a.out, b.out) > 0.8
        && dot(d, a.out).abs() < 0.12
        && dot(d, a.along()).abs() < 0.4 * (a.width + b.width)
        && d[1].abs() < 0.4 * (a.height + b.height)
}

/// Whole degrees most upright surface faces, strongest first.
fn facings(s: &[Surfel]) -> Vec<usize> {
    let mut hist = [0.0f32; 360];
    for x in s {
        let deg = x.n[2].atan2(x.n[0]).to_degrees().rem_euclid(360.0) as usize % 360;
        hist[deg] += x.sigma * x.sigma;
    }
    let smooth: Vec<f32> = (0..360)
        .map(|i| (0..5).map(|d| hist[(i + 358 + d) % 360]).sum())
        .collect();
    peaks(&smooth, 8, true, 16)
}

/// Offsets along `out` where a flat surface lies.
fn offsets(s: &[&Surfel], out: Vec3) -> Vec<f32> {
    let d: Vec<f32> = s.iter().map(|x| dot(x.p, out)).collect();
    let (lo, hi) = d
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    if lo > hi {
        return Vec::new();
    }
    let bin = 0.02;
    let mut hist = vec![0.0f32; ((hi - lo) / bin) as usize + 1];
    for (x, v) in s.iter().zip(&d) {
        // Area a surfel stands for (they lie about 1.5 σ apart).
        hist[((v - lo) / bin) as usize] += (1.5 * x.sigma).powi(2);
    }
    peaks(&hist, 2, false, 200)
        .into_iter()
        .filter(|&i| {
            hist[i.saturating_sub(1)..(i + 2).min(hist.len())]
                .iter()
                .sum::<f32>()
                > 0.04
        })
        .map(|i| lo + (i as f32 + 0.5) * bin)
        .collect()
}

/// Indices of local maxima at least `apart` bins from a stronger one.
fn peaks(h: &[f32], apart: usize, wrap: bool, most: usize) -> Vec<usize> {
    let n = h.len();
    let mut order: Vec<usize> = (0..n).filter(|&i| h[i] > 0.0).collect();
    order.sort_by(|&a, &b| h[b].total_cmp(&h[a]).then(a.cmp(&b)));
    let mut out: Vec<usize> = Vec::new();
    for i in order {
        let near = |j: usize| {
            let d = i.abs_diff(j);
            (if wrap { d.min(n - d) } else { d }) <= apart
        };
        if out.len() < most && !out.iter().any(|&j| near(j)) {
            out.push(i);
        }
    }
    out
}

/// A flat upright front under a top, as a rectified luma image.
struct Front {
    out: Vec3,
    along: Vec3,
    /// Along-coordinate of column 0's left edge, height of row 0's bottom edge.
    u0: f32,
    y0: f32,
    w: usize,
    h: usize,
    /// Row-major from the bottom; NaN where nothing was seen.
    luma: Vec<f32>,
    /// Offset along `out` per cell (NaN where nothing was seen).
    off: Vec<f32>,
    depth: f32,
}

/// Coarse cell for finding fronts.
const COARSE: f32 = 0.02;

fn fronts_under_tops(band: &[&Surfel], tops: &[Vec3], out: Vec3, off: f32) -> Vec<Front> {
    let along = cross([0.0, 1.0, 0.0], out);
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for s in band {
        let q = [dot(s.p, along), s.p[1]];
        for a in 0..2 {
            lo[a] = lo[a].min(q[a]);
            hi[a] = hi[a].max(q[a]);
        }
    }
    if lo[0] > hi[0] {
        return Vec::new();
    }
    let nu = ((hi[0] - lo[0]) / COARSE) as usize + 1;
    let ny = ((hi[1] - lo[1]) / COARSE) as usize + 1;
    let mut seen = vec![false; nu * ny];
    for s in band {
        let (u, y) = (dot(s.p, along) - lo[0], s.p[1] - lo[1]);
        // Far surfels are 2.4 cm apart: mark what the surfel covers.
        let r = 1.2 * s.sigma;
        let cell = |v: f32, n: usize| ((v / COARSE).max(0.0) as usize).min(n - 1);
        for iy in cell(y - r, ny)..=cell(y + r, ny) {
            for iu in cell(u - r, nu)..=cell(u + r, nu) {
                seen[iy * nu + iu] = true;
            }
        }
    }
    // How far back the top reaches behind the front, per column and height.
    const BACK: usize = 32;
    let mut behind = vec![0u32; nu * (ny + 5)];
    for p in tops {
        let d = off - dot(*p, out);
        if !(0.0..BACK as f32 * COARSE).contains(&d) {
            continue;
        }
        let (u, y) = (dot(*p, along) - lo[0], p[1] - lo[1]);
        if u < 0.0 || y < 0.0 {
            continue;
        }
        let (iu, iy) = ((u / COARSE) as usize, (y / COARSE) as usize);
        if iu < nu && iy < ny + 5 {
            behind[iy * nu + iu] |= 1 << (d / COARSE) as usize;
        }
    }
    let share = |iu: usize, a: usize, b: usize| {
        let b = b.min(ny);
        if a >= b {
            return 0.0;
        }
        (a..b).filter(|&iy| seen[iy * nu + iu]).count() as f32 / (b - a) as f32
    };
    // Per column: the height of the top the front ends under, if any.
    let m = |metres: f32| (metres / COARSE).round() as usize;
    let top_of = |iu: usize| -> Option<usize> {
        (m(0.2)..ny + 5).rev().find(|&t| {
            let back = behind[t * nu + iu] | if t > 0 { behind[(t - 1) * nu + iu] } else { 0 };
            // A top, not a ledge: seen over 10 cm of the first 30 behind it.
            (back & 0x7fff).count_ones() >= 5
                && share(iu, t.saturating_sub(m(0.24)), t.saturating_sub(m(0.04))) >= 0.7
                && share(iu, t + m(0.08), t + m(0.3)) <= 0.3
        })
    };
    let tops_at: Vec<Option<usize>> = (0..nu).map(top_of).collect();
    // Runs of columns under the same top (5 cm of missing columns bridged).
    let mut runs: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for (iu, t) in tops_at.iter().enumerate() {
        let Some(t) = *t else { continue };
        match runs.last_mut() {
            Some((_, end, ts)) if iu - *end <= 3 && ts[ts.len() - 1].abs_diff(t) <= 2 => {
                *end = iu;
                ts.push(t);
            }
            _ => runs.push((iu, iu, vec![t])),
        }
    }
    let mut fronts = Vec::new();
    for (a, b, mut ts) in runs {
        if ((b + 1 - a) as f32) * COARSE < 0.25 {
            continue;
        }
        ts.sort_unstable();
        let top = ts[ts.len() / 2].min(ny);
        // Down to where the front stops being there.
        let row = |iy: usize| {
            (a..=b).filter(|&iu| seen[iy * nu + iu]).count() as f32 / (b + 1 - a) as f32
        };
        let mut bottom = top.saturating_sub(m(0.05));
        let mut gap = 0;
        for iy in (0..bottom).rev() {
            if row(iy) >= 0.5 {
                bottom = iy;
                gap = 0;
            } else {
                gap += 1;
                if gap > 3 {
                    break;
                }
            }
        }
        // The top's reach behind the front: the deepest column seen by a
        // tenth of the run.
        let reach = (0..BACK)
            .rev()
            .find(|&d| {
                let n = (a..=b)
                    .filter(|&iu| {
                        (top.saturating_sub(2)..(top + 3).min(ny + 5))
                            .any(|iy| behind[iy * nu + iu] >> d & 1 == 1)
                    })
                    .count();
                n * 10 >= b + 1 - a
            })
            .map_or(0.0, |d| (d + 1) as f32 * COARSE);
        fronts.push(Front::rectify(
            band,
            out,
            [lo[0] + a as f32 * COARSE, lo[0] + (b + 1) as f32 * COARSE],
            [lo[1] + bottom as f32 * COARSE, lo[1] + top as f32 * COARSE],
            reach,
        ));
    }
    fronts
}

/// A panel being cut: columns `u0..u1`, rows `y0..y1`, and how dark the gaps
/// seen at its left, right, bottom and top are (0 = the front's own edge).
#[derive(Clone, Copy)]
struct Rect {
    u0: usize,
    u1: usize,
    y0: usize,
    y1: usize,
    gaps: [f32; 4],
}

impl Front {
    fn rectify(band: &[&Surfel], out: Vec3, u: [f32; 2], y: [f32; 2], depth: f32) -> Front {
        let along = cross([0.0, 1.0, 0.0], out);
        let w = (((u[1] - u[0]) / CELL) as usize).max(1);
        let h = (((y[1] - y[0]) / CELL) as usize).max(1);
        let (mut l, mut o, mut sum) = (vec![0.0f32; w * h], vec![0.0f32; w * h], vec![0.0; w * h]);
        for s in band {
            // Surfels seen close up are smaller and sharper: where they
            // exist they decide the colour.
            let r = (1.5 * s.sigma).clamp(0.6 * CELL, 0.03);
            let weight = (CELL / r).powi(6);
            let (cu, cy) = (
                (dot(s.p, along) - u[0]) / CELL - 0.5,
                (s.p[1] - y[0]) / CELL - 0.5,
            );
            let k = r / CELL;
            for iy in (cy - k).ceil().max(0.0) as usize..((cy + k).floor() + 1.0).max(0.0) as usize
            {
                for iu in
                    (cu - k).ceil().max(0.0) as usize..((cu + k).floor() + 1.0).max(0.0) as usize
                {
                    if iu < w && iy < h {
                        let c = iy * w + iu;
                        l[c] += weight * s.luma;
                        o[c] += weight * dot(s.p, out);
                        sum[c] += weight;
                    }
                }
            }
        }
        for c in 0..w * h {
            l[c] /= sum[c]; // 0/0 = NaN: nothing seen
            o[c] /= sum[c];
        }
        Front {
            out,
            along,
            u0: u[0],
            y0: y[0],
            w,
            h,
            luma: l,
            off: o,
            depth,
        }
    }

    /// How much darker a cell is than the front 2 cm to both sides of it,
    /// across a line running along the rows (`flat`) or columns. Relative;
    /// NaN where any of the three was not seen.
    fn contrast(&self, iu: usize, iy: usize, flat: bool) -> f32 {
        const K: usize = 3;
        let at = |du: isize, dy: isize| {
            let (u, y) = (iu as isize + du, iy as isize + dy);
            if u < 0 || y < 0 || u >= self.w as isize || y >= self.h as isize {
                return f32::NAN;
            }
            self.luma[y as usize * self.w + u as usize]
        };
        let k = K as isize;
        let (a, b) = if flat {
            (at(0, -k), at(0, k))
        } else {
            (at(-k, 0), at(k, 0))
        };
        (a.min(b) - at(0, 0)) / (0.5 * (a + b)).max(0.02) + (a + b) * 0.0
    }

    /// The best line spanning `r`, as (score, position).
    fn seam(&self, r: &Rect, flat: bool) -> Option<(f32, usize)> {
        let (across, len) = if flat {
            (r.y0..r.y1, r.u1 - r.u0)
        } else {
            (r.u0..r.u1, r.y1 - r.y0)
        };
        let margin = (0.05 / CELL) as usize;
        let mut best: Option<(f32, usize)> = None;
        for pos in across.start + margin..across.end.saturating_sub(margin) {
            let (mut n, mut dark, mut sum) = (0usize, 0usize, 0.0f32);
            for t in 0..len {
                // The gap may wander a cell or two along its length (drift).
                let c = (-1..=1)
                    .map(|d| {
                        let p = (pos as isize + d) as usize;
                        if flat {
                            self.contrast(r.u0 + t, p, true)
                        } else {
                            self.contrast(p, r.y0 + t, false)
                        }
                    })
                    .fold(f32::NAN, f32::max);
                if c.is_finite() {
                    n += 1;
                    sum += c.clamp(-0.2, 0.4);
                    dark += (c > 0.03) as usize;
                }
            }
            // Seen along most of its length, or it proves nothing.
            if (n as f32) < 0.6 * len as f32 {
                continue;
            }
            let (mean, span) = (sum / n as f32, dark as f32 / n as f32);
            if mean >= SEAM_CONTRAST && span >= SEAM_SPAN && best.is_none_or(|b| mean * span > b.0)
            {
                best = Some((mean * span, pos));
            }
        }
        best
    }

    /// Cut the front along its gaps and turn the pieces into joints, each
    /// with the front's area (for choosing between overlapping finds).
    fn panels(&self) -> Vec<(f32, Joint)> {
        let (y0, y1) = self.between_boards();
        let mut todo = vec![Rect {
            u0: 0,
            u1: self.w,
            y0,
            y1,
            gaps: [0.0; 4],
        }];
        let mut out = Vec::new();
        while let Some(r) = todo.pop() {
            let (v, f) = (self.seam(&r, false), self.seam(&r, true));
            let flat = match (v, f) {
                (None, None) => {
                    out.extend(self.joint(&r).map(|j| ((self.w * self.h) as f32, j)));
                    continue;
                }
                (Some(a), Some(b)) => b.0 > a.0,
                (a, _) => a.is_none(),
            };
            let (mut a, mut b) = (r, r);
            if let (true, Some((s, p))) = (flat, f) {
                (a.y1, b.y0) = (p, p + 1);
                // The shadow under a worktop and the line along the floor
                // are on every table and box: they cut, but prove nothing.
                let edge = (0.17 / CELL) as usize;
                let s = if p < edge || p + edge / 2 > self.h {
                    0.0
                } else {
                    s
                };
                (a.gaps[3], b.gaps[2]) = (s, s);
            } else if let Some((s, p)) = v {
                (a.u1, b.u0) = (p, p + 1);
                (a.gaps[1], b.gaps[0]) = (s, s);
            }
            todo.extend([a, b]);
        }
        out
    }

    /// The rows between the plinth (the recessed, darker board along the
    /// floor) and the worktop's edge: where the brightness steps, near the
    /// bottom and near the top. All rows if it does not.
    fn between_boards(&self) -> (usize, usize) {
        let mean = |y: usize| {
            let row = &self.luma[y * self.w..(y + 1) * self.w];
            let (n, sum) = row
                .iter()
                .filter(|l| l.is_finite())
                .fold((0, 0.0), |(n, s), l| (n + 1, s + l));
            sum / n as f32
        };
        // The biggest step into something darker, going down or up.
        let step = |rows: std::ops::Range<usize>, down: bool| {
            rows.filter_map(|y| {
                let above = (0..4).map(|d| mean(y + d)).sum::<f32>();
                let below = (1..5).map(|d| mean(y - d)).sum::<f32>();
                let (front, board) = if down { (above, below) } else { (below, above) };
                let s = (front - board) / front;
                (s > 0.12).then_some((s, y))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, y)| y)
        };
        let h = self.h;
        if h < 24 {
            return (0, h);
        }
        let low = ((0.18 / CELL) as usize).min(h / 3);
        let high = ((0.08 / CELL) as usize).min(h / 3);
        (
            step(4..low, true).unwrap_or(0),
            step(h - high..h - 4, false).unwrap_or(h),
        )
    }

    /// Typical |contrast| inside a panel: its texture and the scan's noise.
    fn texture(&self, r: &Rect) -> f32 {
        let m = 5;
        let mut c: Vec<f32> = Vec::new();
        for y in r.y0 + m..r.y1.saturating_sub(m) {
            for u in r.u0 + m..r.u1.saturating_sub(m) {
                c.extend(
                    [true, false]
                        .map(|flat| self.contrast(u, y, flat).abs())
                        .iter()
                        .filter(|c| c.is_finite()),
                );
            }
        }
        if c.is_empty() {
            return f32::INFINITY;
        }
        let i = c.len() / 2;
        *c.select_nth_unstable_by(i, f32::total_cmp).1
    }

    fn joint(&self, r: &Rect) -> Option<Joint> {
        let (w, h) = ((r.u1 - r.u0) as f32 * CELL, (r.y1 - r.y0) as f32 * CELL);
        if !PANEL_W.contains(&w) || !PANEL_H.contains(&h) {
            return None;
        }
        // The board along the floor under the cupboards.
        if r.gaps[2] == 0.0 && r.y0 < 3 && h < 0.17 && self.h > (0.4 / CELL) as usize {
            return None;
        }
        let mut offs: Vec<f32> = (r.y0..r.y1)
            .flat_map(|y| (r.u0..r.u1).map(move |u| y * self.w + u))
            .map(|c| self.off[c])
            .filter(|o| o.is_finite())
            .collect();
        if (offs.len() as f32) < 0.7 * ((r.u1 - r.u0) * (r.y1 - r.y0)) as f32 {
            return None;
        }
        let handle = self.handle(r);
        // A front has a gap beside it, clearly dark, and either a second one
        // or a handle. (On nine real scans, dark blotches on chairs, boxes
        // and a cat tree passed for handles; none of those had a gap.)
        let gaps = r.gaps.iter().filter(|g| **g > 0.0).count();
        let gap = r.gaps.iter().fold(0.0f32, |a, &b| a.max(b));
        if gap < CLEAR_GAP
            || gap < GAP_TO_TEXTURE * self.texture(r)
            || gaps + (handle.is_some() as usize) < 2
        {
            return None;
        }
        let mid = offs.len() / 2;
        let off = *offs.select_nth_unstable_by(mid, f32::total_cmp).1;
        let u = self.u0 + 0.5 * (r.u0 + r.u1) as f32 * CELL;
        let y = self.y0 + 0.5 * (r.y0 + r.y1) as f32 * CELL;
        let kind = if h <= 0.45 && w >= 0.9 * h {
            JointKind::Slide
        } else {
            match &handle {
                Some(x) if x.center[0] < 0.0 => JointKind::HingeRight,
                _ => JointKind::HingeLeft,
            }
        };
        let mut j = Joint {
            kind,
            center: add(
                add(scale(self.along, u), scale(self.out, off)),
                [0.0, y, 0.0],
            ),
            out: self.out,
            width: w - 0.004,
            height: h - 0.004,
            thickness: 0.018,
            limit: 0.0,
            handle,
            depth: self.depth.clamp(0.2, 0.6),
        };
        j.set_kind(kind);
        Some(j)
    }

    /// A handle bar: the longest straight dark line inside the panel, 6–50 cm
    /// long and at least 2.5 cm from its edges.
    fn handle(&self, r: &Rect) -> Option<Handle> {
        let m = (0.025 / CELL) as usize;
        let mut best: Option<(usize, bool, usize, usize)> = None; // length, flat, line, start
        for flat in [true, false] {
            let (lines, cells) = if flat {
                (
                    r.y0 + m..r.y1.saturating_sub(m),
                    r.u0 + m..r.u1.saturating_sub(m),
                )
            } else {
                (
                    r.u0 + m..r.u1.saturating_sub(m),
                    r.y0 + m..r.y1.saturating_sub(m),
                )
            };
            for line in lines {
                let (mut start, mut miss) = (None, 0);
                for t in cells.clone() {
                    let c = if flat {
                        self.contrast(t, line, true)
                    } else {
                        self.contrast(line, t, false)
                    };
                    if c > 0.08 {
                        let s = *start.get_or_insert(t);
                        miss = 0;
                        let len = t + 1 - s;
                        if best.is_none_or(|b| len > b.0) {
                            best = Some((len, flat, line, s));
                        }
                    } else {
                        miss += 1;
                        if miss > 1 {
                            start = None;
                        }
                    }
                }
            }
        }
        let (len, flat, line, start) = best?;
        let l = len as f32 * CELL;
        if !(0.06..=0.5).contains(&l) {
            return None;
        }
        let mid = start as f32 + 0.5 * len as f32;
        let line = line as f32 + 0.5;
        let (u, y) = if flat { (mid, line) } else { (line, mid) };
        Some(Handle {
            center: [
                (u - 0.5 * (r.u0 + r.u1) as f32) * CELL,
                (y - 0.5 * (r.y0 + r.y1) as f32) * CELL,
            ],
            size: if flat { [l, 0.012] } else { [0.012, l] },
            reach: 0.03,
        })
    }
}

/// Position in the front's frame: along, up, out (metres from its centre).
pub fn local(j: &Joint, p: Vec3) -> Vec3 {
    let d = sub(p, j.center);
    [dot(d, j.along()), d[1], dot(d, j.out)]
}

/// Is `p` on this front (its face, or its handle)?
pub fn on_front(j: &Joint, p: Vec3) -> bool {
    let q = local(j, p);
    q[0].abs() <= 0.5 * j.width && q[1].abs() <= 0.5 * j.height && (-0.04..=0.05).contains(&q[2])
}

/// The solid voxels of a front.
pub fn voxels_of(j: &Joint, grid: &VoxelGrid) -> Vec<[i32; 3]> {
    let r = 0.5 * (j.width.powi(2) + j.height.powi(2)).sqrt() + 0.05;
    let lo = grid.key_of(j.center.map(|c| c - r));
    let hi = grid.key_of(j.center.map(|c| c + r));
    let mut out = Vec::new();
    for y in lo[1]..=hi[1] {
        for z in lo[2]..=hi[2] {
            for x in lo[0]..=hi[0] {
                let k = [x, y, z];
                if grid.get(k) && on_front(j, grid.center_of(k)) {
                    out.push(k);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{self, KITCHEN_FRONT_Z, KITCHEN_FRONTS};
    use crate::{LabelSource, Scene, VoxelizeParams};

    /// The kitchen as a phone sees it: noisy synthetic LiDAR frames, fused.
    fn scanned_kitchen() -> Scene {
        let f = fixture::kitchen();
        let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        let cap = fixture::scan(&truth.splats, 48, 1.0);
        let mut map = crate::fuse::SurfelMap::new(Default::default());
        for fr in &cap.frames {
            map.integrate(fr).unwrap();
        }
        map.flush();
        let mut s = Scene::from_source(map.to_splats(), cap.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        s.segment_objects(&Default::default()).unwrap();
        s
    }

    #[test]
    fn a_scanned_kitchen_has_its_doors_and_drawers() {
        let mut s = scanned_kitchen();
        let loose = s.objects.len();
        assert_eq!(s.find_joints().unwrap(), KITCHEN_FRONTS.len());
        for (kind, [l, y, w, h]) in KITCHEN_FRONTS {
            let truth = [l + 0.5 * w, y + 0.5 * h, KITCHEN_FRONT_Z];
            let o = s
                .objects
                .iter()
                .find(|o| {
                    o.joint
                        .is_some_and(|j| crate::math::length(sub(j.center, truth)) < 0.05)
                })
                .unwrap_or_else(|| panic!("no front at {truth:?}"));
            let j = o.joint.unwrap();
            assert_eq!(j.kind, kind, "front at {truth:?}");
            assert!((j.width - w).abs() < 0.04, "{} wide, is {w}", j.width);
            assert!((j.height - h).abs() < 0.05, "{} high, is {h}", j.height);
            assert!(j.out[2] > 0.98, "faces {:?}", j.out);
            assert!(j.handle.is_some(), "handle at {truth:?}");
            assert!(!o.movable && !o.voxels.is_empty());
        }
        // Finding again replaces, it does not add.
        s.find_joints().unwrap();
        assert_eq!(s.objects.len(), loose + KITCHEN_FRONTS.len());

        // The user's word stays, through another find and a save.
        let id = s.objects.iter().find(|o| o.label == "door").unwrap().id;
        let drawer = s.objects.iter().find(|o| o.label == "drawer").unwrap().id;
        s.set_joint(id, Some(JointKind::Slide)).unwrap();
        s.set_joint(drawer, None).unwrap();
        assert!(s.object_ids.as_ref().unwrap().iter().all(|i| *i != drawer));
        s.find_joints().unwrap();
        let o = s.objects.iter().find(|o| o.id == id).unwrap();
        assert_eq!(o.joint.unwrap().kind, JointKind::Slide);
        assert_eq!(o.label_source, LabelSource::User);
        let back = crate::bundle::read(&crate::bundle::write(&s).unwrap()).unwrap();
        assert_eq!(back.objects, s.objects);
        assert!(s.set_joint(9999, None).is_err());
    }

    #[test]
    fn a_desk_and_a_furnished_room_have_none() {
        for o in [
            fixture::DeskOptions::cluttered(),
            fixture::DeskOptions::furnished(),
        ] {
            let f = fixture::desk(o);
            let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
            assert_eq!(find_fronts(&truth.splats), Vec::new());
        }
    }

    #[test]
    fn joints_open_outwards() {
        let mut j = Joint {
            kind: JointKind::HingeLeft,
            center: [0.0, 0.5, 0.0],
            out: [0.0, 0.0, 1.0],
            width: 0.5,
            height: 0.7,
            thickness: 0.018,
            limit: 0.0,
            handle: None,
            depth: 0.5,
        };
        for kind in [JointKind::HingeLeft, JointKind::HingeRight] {
            j.set_kind(kind);
            // The free edge swings towards the viewer.
            let free = sub(j.center, sub(j.origin(), j.center));
            let arm = sub(free, j.origin());
            assert!(dot(cross(j.axis(), arm), j.out) > 0.49, "{kind:?}");
        }
        // Left is the viewer's left: looking along -z, that is -x.
        j.set_kind(JointKind::HingeLeft);
        assert!(j.origin()[0] < -0.24);
        j.set_kind(JointKind::Slide);
        assert_eq!(j.axis(), j.out);
    }
}
