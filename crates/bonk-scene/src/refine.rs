//! Offline drift correction for a whole capture: piecewise rigid, solved
//! globally (a small pose graph), then fused once.
//!
//! Why not correct frame by frame while fusing: on the real scans every
//! online variant we tried either ran away on a clean scan (it aligns to a map
//! its own earlier corrections built: errors feed back) or missed real drift.
//! Here nothing is aligned to corrected data:
//!
//! 1. The capture is cut into short pieces (~10 s, and at tracker snaps).
//!    Over 10 s the tracker is locally accurate.
//! 2. Each piece is fused on its own, at the tracker's poses.
//! 3. Every pair of pieces that overlap in space is aligned (point-to-plane
//!    ICP over yaw about gravity and translation): "piece j sits c off piece i".
//! 4. One correction per piece is solved for, by weighted least squares over
//!    all pairwise measurements plus a weak "neighbours in time agree" prior,
//!    rejecting measurements that do not fit.
//! 5. Frames are fused once, with the correction interpolated in time.

use crate::capture::{Capture, Frame};
use crate::fuse::{Correction, FuseParams, Info, LEVER, Sample, SurfelMap, eig4};
use crate::math::{Vec3, length, sub};
use crate::splat::Aabb;

/// Seconds per piece.
const PIECE_S: f64 = 10.0;
/// Alignment samples kept per piece.
const MAX_SAMPLES: usize = 12_000;
/// A measurement must fit the solution within this (m; yaw via the lever).
const FIT_TOL: f32 = 0.03;
/// A pair overlapping less than this is a sliver: it may refine a piece that
/// is tied in otherwise, but not move one on its own.
const SLIVER: f32 = 0.12;

#[derive(Debug, Clone, serde::Serialize)]
pub struct RefineReport {
    pub pieces: usize,
    /// Pairwise measurements tried / accepted by ICP / kept by the solve.
    pub pairs_tried: usize,
    pub pairs_measured: usize,
    pub pairs_kept: usize,
    /// Per piece: (start s, end s, yaw °, |t| m).
    pub corrections: Vec<(f64, f64, f32, f32)>,
    /// Per piece: full correction [yaw °, tx, ty, tz] (m).
    pub piece_corrections: Vec<[f32; 4]>,
    /// Every pair used: (i, j, [yaw °, tx, ty, tz], inliers, rms m, share, kept by the solve).
    pub pairs: Vec<PairReport>,
    /// Pairs ICP ran on but that were too weak to use (same layout, kept = false).
    pub rejected_pairs: Vec<PairReport>,
}

/// (i, j, [yaw °, tx, ty, tz], inliers, rms m, overlap share, kept).
pub type PairReport = (usize, usize, [f32; 4], usize, f32, f32, bool);

/// A pairwise measurement: piece j sits `c` off piece i, pinned as `info` says.
type Edge = (usize, usize, Correction, Info);

pub struct Piece {
    t0: f64,
    t1: f64,
    map: SurfelMap,
    samples: Vec<Sample>,
    bounds: Aabb,
}

/// What planning needs of a frame: no pixels.
#[derive(Debug, Clone, Copy)]
pub struct FrameInfo {
    pub timestamp: f64,
    pub eye: Vec3,
    pub tracking_ok: bool,
}

impl From<&Frame> for FrameInfo {
    fn from(f: &Frame) -> Self {
        Self {
            timestamp: f.timestamp,
            eye: f.eye(),
            tracking_ok: f.tracking_ok,
        }
    }
}

/// See `Capture::settled_start`: the first frame after the tracker's
/// start-up jumps (a jump of over 0.5 m in the first fifth of the scan).
pub fn settled_start(infos: &[FrameInfo]) -> usize {
    let limit = infos.len() / 5;
    let mut start = 0;
    for i in 1..=limit.min(infos.len().saturating_sub(1)) {
        let (a, b) = (&infos[i - 1], &infos[i]);
        let dt = (b.timestamp - a.timestamp).max(1e-3) as f32;
        let d = length(sub(b.eye, a.eye));
        if d > 0.5 && d / dt > 2.5 {
            start = i;
        }
    }
    start
}

/// Fuse a whole capture with global drift correction. `params.align` is
/// ignored (the pieces and the final pass fuse at the poses given).
pub fn fuse_capture(cap: &Capture, params: FuseParams, skip: usize) -> (SurfelMap, RefineReport) {
    fuse_capture_with(cap, params, skip, params.cell)
}

/// `fuse_capture`, with the alignment pieces fused at `piece_cell`.
pub fn fuse_capture_with(
    cap: &Capture,
    params: FuseParams,
    skip: usize,
    piece_cell: f32,
) -> (SurfelMap, RefineReport) {
    let (map, report, _) = fuse_capture_poses(cap, params, skip, piece_cell);
    (map, report)
}

/// `fuse_capture_with`, also returning each capture frame's pose as fused
/// (drift-corrected), or `None` for a frame that was left out.
pub fn fuse_capture_poses(
    cap: &Capture,
    params: FuseParams,
    skip: usize,
    piece_cell: f32,
) -> (SurfelMap, RefineReport, Vec<Option<[f32; 16]>>) {
    let infos: Vec<FrameInfo> = cap.frames.iter().map(FrameInfo::from).collect();
    let plan = Plan::new(&infos, params, skip).with_piece_cell(piece_cell);
    let mut poses = vec![None; cap.frames.len()];
    let ids: Vec<usize> = (0..plan.pieces()).collect();
    let pieces = par_map(&ids, |&p| {
        let mut b = plan.piece(p);
        for &i in plan.piece_frames(p) {
            b.add(&cap.frames[i]);
        }
        b.finish()
    });
    let solution = plan.solve(pieces);
    let mut map = solution.new_map();
    for p in 0..plan.pieces() {
        for &i in plan.piece_frames(p) {
            let f = &cap.frames[i];
            match solution.pose(p, f) {
                None => {
                    let _ = map.integrate(f);
                    poses[i] = Some(f.pose);
                }
                Some(pose) => {
                    let _ = map.integrate(&Frame { pose, ..f.clone() });
                    poses[i] = Some(pose);
                }
            }
        }
    }
    (map, solution.report, poses)
}

/// How a capture is cut into pieces. Frames can be fed one at a time, so a
/// capture too big to hold in memory (a phone's) streams through: every
/// piece's frames in order, `solve`, then every piece's frames again through
/// the `Solution`.
pub struct Plan {
    plain: FuseParams,
    piece_params: FuseParams,
    /// Capture frame indices that are fused (tracking ok, after `skip`).
    frames: Vec<usize>,
    /// Pieces, as inclusive ranges of `frames`.
    cuts: Vec<(usize, usize)>,
    times: Vec<f64>,
}

impl Plan {
    pub fn new(infos: &[FrameInfo], params: FuseParams, skip: usize) -> Plan {
        let plain = FuseParams {
            align: false,
            ..params
        };
        let frames: Vec<usize> = (skip..infos.len())
            .filter(|&i| infos[i].tracking_ok)
            .collect();
        // Tracker snaps: a step far beyond how this person moves (the real
        // scans: a 15 cm snap among ~2 cm steps, a 1.66 m snap back).
        let steps: Vec<f32> = (1..frames.len())
            .map(|k| length(sub(infos[frames[k]].eye, infos[frames[k - 1]].eye)))
            .collect();
        let is_snap = |k: usize| -> bool {
            // Step from frames[k-1] to frames[k].
            let d = steps[k - 1];
            let dt = (infos[frames[k]].timestamp - infos[frames[k - 1]].timestamp).max(1e-3);
            let lo = k.saturating_sub(16);
            let mut recent: Vec<f32> = steps[lo..k - 1].to_vec();
            recent.sort_by(f32::total_cmp);
            let typical = recent.get(recent.len() / 2).copied().unwrap_or(f32::MAX);
            (d > 0.25 && d as f64 / dt > 2.5)
                || (recent.len() >= 5 && d > 0.10 && d > 5.0 * typical)
        };
        // Pieces: by time, and cut at tracker snaps.
        let mut cuts: Vec<(usize, usize)> = Vec::new();
        let mut start = 0;
        for k in 1..=frames.len() {
            let end_piece = k == frames.len() || {
                is_snap(k) || infos[frames[k]].timestamp - infos[frames[start]].timestamp > PIECE_S
            };
            if end_piece {
                cuts.push((start, k - 1));
                start = k;
            }
        }
        // A short tail piece (< 5 s) joins the one before it when they follow on.
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (a, b) in cuts {
            let span = infos[frames[b]].timestamp - infos[frames[a]].timestamp;
            if let Some(prev) = merged.last_mut() {
                let gap = infos[frames[a]].timestamp - infos[frames[prev.1]].timestamp;
                let snap = is_snap(a);
                if span < 5.0 && gap < 2.0 && !snap {
                    prev.1 = b;
                    continue;
                }
            }
            merged.push((a, b));
        }
        // A piece of one or two frames between tracker snaps is not worth a
        // correction of its own: those frames are left out.
        let cuts: Vec<(usize, usize)> = merged.into_iter().filter(|&(a, b)| b >= a + 2).collect();
        Plan {
            plain,
            piece_params: plain,
            frames,
            cuts,
            times: infos.iter().map(|f| f.timestamp).collect(),
        }
    }

    /// Fuse the pieces (alignment targets only) at a coarser `cell`: less
    /// memory where the whole scan must fit (a phone), the final pass keeps
    /// the plan's own cell.
    pub fn with_piece_cell(mut self, cell: f32) -> Plan {
        self.piece_params.cell = cell.max(self.plain.cell);
        self
    }

    pub fn pieces(&self) -> usize {
        self.cuts.len()
    }

    /// Capture frame indices of piece `p`, in order.
    pub fn piece_frames(&self, p: usize) -> &[usize] {
        let (a, b) = self.cuts[p];
        &self.frames[a..=b]
    }

    /// Frames fed per pass (each pass feeds every piece's frames).
    pub fn frame_count(&self) -> usize {
        self.cuts.iter().map(|&(a, b)| b + 1 - a).sum()
    }

    pub fn piece(&self, p: usize) -> PieceBuilder {
        let (a, b) = self.cuts[p];
        PieceBuilder {
            map: SurfelMap::new(self.piece_params),
            samples: Vec::new(),
            t0: self.times[self.frames[a]],
            t1: self.times[self.frames[b]],
        }
    }

    /// Measure every overlapping pair of pieces and solve for one correction
    /// per piece. The pieces' maps are dropped here.
    pub fn solve(&self, pieces: Vec<Piece>) -> Solution {
        assert_eq!(
            pieces.len(),
            self.pieces(),
            "one built piece per planned piece"
        );
        let n = pieces.len();
        // 3. Pairwise measurements: piece j's samples against piece i's map.
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
            .filter(|&(i, j)| {
                overlaps(&pieces[i].bounds, &pieces[j].bounds) && pieces[j].samples.len() >= 500
            })
            .collect();
        let tried = pairs.len();
        // Every tried pair, with its ICP numbers; `ok` = good enough to use.
        let measure = |&(i, j): &(usize, usize)| -> Option<(Edge, (usize, f32, f32), bool)> {
            let (c, inliers, rms, info) =
                pieces[i]
                    .map
                    .icp(&pieces[j].samples, Correction::default(), f64::INFINITY)?;
            // A partial overlap is still a measurement: on the real scans the
            // pairs that saw 5–7° of drift overlapped only 7–27 % but fitted to
            // ≤ 1.1 cm with 1,300–2,700 points.
            let share = inliers as f32 / pieces[j].samples.len() as f32;
            // A small overlap with a very tight fit still ties a piece in (a real
            // scan's first piece matched its neighbour with 555 points at < 1 cm).
            let enough = inliers >= 800 || (inliers >= 400 && rms <= 0.010);
            let ok = share >= 0.05 && rms <= 0.012 && enough;
            Some(((i, j, c, scale_info(info, rms)), (inliers, rms, share), ok))
        };
        let all: Vec<_> = par_map(&pairs, measure).into_iter().flatten().collect();
        let rejected: Vec<PairReport> = all
            .iter()
            .filter(|a| !a.2)
            .map(|(e, st, _)| {
                let c = [e.2.yaw.to_degrees(), e.2.t[0], e.2.t[1], e.2.t[2]];
                (e.0, e.1, c, st.0, st.1, st.2, false)
            })
            .collect();
        let (edges, stats): (Vec<Edge>, Vec<(usize, f32, f32)>) = all
            .into_iter()
            .filter(|a| a.2)
            .map(|(e, st, _)| (e, st))
            .unzip();
        // A piece tied in only by slivers (< 12 % overlap) stays where the
        // tracker put it: on a real scan one 8 % pair turned a whole piece 6° and
        // blurred the wall it saw best.
        let strong = |k: usize| -> bool {
            edges
                .iter()
                .zip(&stats)
                .any(|(e, st)| (e.0 == k || e.1 == k) && st.2 >= SLIVER)
        };
        let lonely: Vec<bool> = (0..n).map(|k| !strong(k)).collect();
        let (edges_kept, stats_kept): (Vec<Edge>, Vec<(usize, f32, f32)>) = edges
            .iter()
            .copied()
            .zip(stats.iter().copied())
            .filter(|(e, st)| st.2 >= SLIVER || !(lonely[e.0] || lonely[e.1]))
            .unzip();
        let (mut edges, stats) = (edges_kept, stats_kept);
        let measured = edges.len();
        let gaps: Vec<f64> = pieces
            .windows(2)
            .map(|w| (w[1].t0 - w[0].t1).max(0.0))
            .collect();
        // 4. Solve per piece (piece 0 fixed), dropping measurements that don't fit;
        // then measure each kept pair again starting from the solution (ICP from
        // zero can stop short of a large offset) and solve once more.
        let (x0, keep0) = robust_solve(n, &edges, &gaps);
        for (k, e) in edges.iter_mut().enumerate() {
            if !keep0[k] {
                continue;
            }
            let init = Correction {
                yaw: x0[e.1].yaw - x0[e.0].yaw,
                t: sub(x0[e.1].t, x0[e.0].t),
            };
            if let Some((c, inliers, rms, info)) =
                pieces[e.0]
                    .map
                    .icp(&pieces[e.1].samples, init, f64::INFINITY)
                && rms < 0.015
                && inliers >= 800
            {
                e.2 = c;
                e.3 = scale_info(info, rms);
            }
        }
        let (mut x, keep) = robust_solve(n, &edges, &gaps);
        // Height gauge: only relative corrections are measured. The solve holds
        // one piece fixed; if that piece barely saw the floor, its height decided
        // the floor's (a clean real scan's floor came out 4 cm high). Then the
        // heights are re-levelled to keep the floor, on average over the pieces
        // that see it, where the tracker put it.
        let floor_w: Vec<f64> = pieces
            .iter()
            .map(|p| p.samples.iter().filter(|s| s.1[1] > 0.9).count() as f64)
            .collect();
        let fw: f64 = floor_w.iter().sum();
        let fixed = reference(n, &edges, &keep);
        let best_floor = floor_w.iter().copied().fold(0.0f64, f64::max);
        if fw > 0.0 && floor_w[fixed] < 0.3 * best_floor {
            let dy = (x
                .iter()
                .zip(&floor_w)
                .map(|(c, w)| c.t[1] as f64 * w)
                .sum::<f64>()
                / fw) as f32;
            for c in &mut x {
                c.t[1] -= dy;
            }
        }
        let report = RefineReport {
            pieces: n,
            pairs_tried: tried,
            pairs_measured: measured,
            pairs_kept: keep.iter().filter(|&&k| k).count(),
            corrections: pieces
                .iter()
                .zip(&x)
                .map(|(p, c)| (p.t0, p.t1, c.yaw.to_degrees(), length(c.t)))
                .collect(),
            piece_corrections: x
                .iter()
                .map(|c| [c.yaw.to_degrees(), c.t[0], c.t[1], c.t[2]])
                .collect(),
            rejected_pairs: rejected,
            pairs: edges
                .iter()
                .zip(&stats)
                .zip(&keep)
                .map(|((e, st), k)| {
                    (
                        e.0,
                        e.1,
                        [e.2.yaw.to_degrees(), e.2.t[0], e.2.t[1], e.2.t[2]],
                        st.0,
                        st.1,
                        st.2,
                        *k,
                    )
                })
                .collect(),
        };
        Solution {
            plain: self.plain,
            spans: pieces.iter().map(|p| (p.t0, p.t1)).collect(),
            x,
            report,
        }
    }
}

/// One piece being fused, frame by frame.
pub struct PieceBuilder {
    map: SurfelMap,
    samples: Vec<Sample>,
    t0: f64,
    t1: f64,
}

impl PieceBuilder {
    pub fn add(&mut self, f: &Frame) {
        let _ = self.map.integrate(f);
        self.samples.extend(self.map.sample_frame(f));
    }

    pub fn finish(mut self) -> Piece {
        if self.samples.len() > MAX_SAMPLES {
            let step = self.samples.len().div_ceil(MAX_SAMPLES);
            self.samples = self.samples.into_iter().step_by(step).collect();
        }
        let mut bounds = Aabb::EMPTY;
        for s in &self.samples {
            bounds.grow(s.0);
        }
        Piece {
            t0: self.t0,
            t1: self.t1,
            map: self.map,
            samples: self.samples,
            bounds,
        }
    }
}

/// The solved corrections: fuse every frame once more through `pose`.
pub struct Solution {
    plain: FuseParams,
    /// Each piece's (start, end) time.
    spans: Vec<(f64, f64)>,
    x: Vec<Correction>,
    pub report: RefineReport,
}

impl Solution {
    pub fn new_map(&self) -> SurfelMap {
        SurfelMap::new(self.plain)
    }

    /// Frame `f` of piece `p`: its corrected pose, or `None` if it stays as
    /// tracked. Each frame takes its piece's correction, blended towards a
    /// neighbouring piece's only when the two are contiguous in time (no
    /// blending across a pause: the second pass a minute later is its own).
    pub fn pose(&self, p: usize, f: &Frame) -> Option<[f32; 16]> {
        let c = blend(&self.spans, &self.x, p, f.timestamp);
        (c != Correction::default()).then(|| c.apply(&f.pose))
    }
}

/// Solve, then drop the worst measurement that doesn't fit the solution and
/// solve again, until everything left fits.
fn robust_solve(n: usize, edges: &[Edge], gaps: &[f64]) -> (Vec<Correction>, Vec<bool>) {
    let mut keep = vec![true; edges.len()];
    let mut x = vec![Correction::default(); n];
    for _ in 0..edges.len().max(1) {
        x = solve(n, edges, &keep, gaps);
        // Drop the single worst-fitting measurement, if it misfits, and only
        // while more measurements remain than pieces to place.
        let mut worst: Option<(usize, f64)> = None;
        for (k, &(i, j, c, info)) in edges.iter().enumerate() {
            if !keep[k] {
                continue;
            }
            let r = [
                (x[j].yaw - x[i].yaw - c.yaw) * LEVER,
                x[j].t[0] - x[i].t[0] - c.t[0],
                x[j].t[1] - x[i].t[1] - c.t[1],
                x[j].t[2] - x[i].t[2] - c.t[2],
            ];
            // Only along directions this measurement actually pins.
            let (vals, vecs) = eig4(info);
            let top = vals.iter().copied().fold(0.0f64, f64::max);
            let off = (0..4)
                .filter(|&q| vals[q] > 0.05 * top)
                .map(|q| (0..4).map(|a| vecs[q][a] * r[a] as f64).sum::<f64>().abs())
                .fold(0.0f64, f64::max);
            if off > FIT_TOL as f64 && worst.is_none_or(|(_, w)| off > w) {
                worst = Some((k, off));
            }
        }
        let kept = keep.iter().filter(|&&k| k).count();
        let changed = match worst {
            Some((k, _)) if kept + 1 > n => {
                keep[k] = false;
                true
            }
            _ => false,
        };
        if !changed {
            break;
        }
    }
    (x, keep)
}

/// `items.iter().map(f).collect()`, spread over the machine's cores.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(items.len().max(1));
    if threads <= 1 {
        return items.iter().map(&f).collect();
    }
    let chunk = items.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let f = &f;
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().map(f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("refine worker panicked"))
            .collect()
    })
}

fn overlaps(a: &Aabb, b: &Aabb) -> bool {
    let m = 0.2;
    (0..3).all(|k| a.min[k] - m < b.max[k] && b.min[k] - m < a.max[k])
}

/// The piece held fixed: the earliest one tied in at least half as well as
/// the best (the scan's own start when it can be, so a good first pass stays
/// where the tracker put it), not simply the first: on a real scan piece 0
/// was a 3 s scrap that matched nothing, which left every correction pinned
/// near zero by the time prior.
fn reference(n: usize, edges: &[Edge], keep: &[bool]) -> usize {
    let mut tie = vec![0.0f64; n];
    for (e, k) in edges.iter().zip(keep) {
        if *k {
            let t: f64 = (0..4).map(|r| e.3[r][r]).sum();
            tie[e.0] += t;
            tie[e.1] += t;
        }
    }
    let best = tie.iter().copied().fold(0.0f64, f64::max);
    (0..n).find(|&k| tie[k] >= 0.5 * best).unwrap_or(0)
}

/// Least squares for the per-piece corrections (piece 0 fixed), all four
/// components together in [yaw·LEVER, tx, ty, tz]: each kept measurement
/// says x_j − x_i = c_ij with its ICP information matrix as weight, so a
/// measurement that could not see a direction (one wall and the floor: no
/// sliding along the wall) says nothing about it. Neighbours in time agree
/// unless measured otherwise: when they follow on, and hardly at all across a
/// pause of more than a few seconds (drift builds up with time).
fn solve(n: usize, edges: &[Edge], keep: &[bool], gaps: &[f64]) -> Vec<Correction> {
    if n <= 1 {
        return vec![Correction::default(); n];
    }
    let fixed = reference(n, edges, keep);
    let slot = |k: usize| -> Option<usize> {
        match k.cmp(&fixed) {
            std::cmp::Ordering::Less => Some(k),
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(k - 1),
        }
    };
    let m = 4 * (n - 1);
    let mut a = vec![vec![0.0f64; m]; m];
    let mut b = vec![0.0f64; m];
    let mut add = |i: usize, j: usize, c: [f64; 4], w: &Info| {
        let (si, sj) = (slot(i), slot(j));
        for r in 0..4 {
            for q in 0..4 {
                let v = w[r][q];
                if let Some(sj) = sj {
                    a[4 * sj + r][4 * sj + q] += v;
                }
                if let Some(si) = si {
                    a[4 * si + r][4 * si + q] += v;
                }
                if let (Some(si), Some(sj)) = (si, sj) {
                    a[4 * si + r][4 * sj + q] -= v;
                    a[4 * sj + r][4 * si + q] -= v;
                }
            }
            let wc: f64 = (0..4).map(|q| w[r][q] * c[q]).sum();
            if let Some(sj) = sj {
                b[4 * sj + r] += wc;
            }
            if let Some(si) = si {
                b[4 * si + r] -= wc;
            }
        }
    };
    let mut mean_trace = 0.0;
    let mut kept = 0;
    for (e, k) in edges.iter().zip(keep) {
        if !*k {
            continue;
        }
        let c = [
            (e.2.yaw * LEVER) as f64,
            e.2.t[0] as f64,
            e.2.t[1] as f64,
            e.2.t[2] as f64,
        ];
        add(e.0, e.1, c, &e.3);
        mean_trace += (0..4).map(|r| e.3[r][r]).sum::<f64>() / 4.0;
        kept += 1;
    }
    let base = if kept > 0 {
        mean_trace / kept as f64
    } else {
        1.0
    };
    for (k, gap) in gaps.iter().enumerate() {
        let w = 0.1 * base * (-gap / 5.0).exp();
        let mut id = [[0.0; 4]; 4];
        for (r, row) in id.iter_mut().enumerate() {
            row[r] = w;
        }
        add(k, k + 1, [0.0; 4], &id);
    }
    let xs = gauss(a, b);
    let mut out = vec![Correction::default(); n];
    for k in 0..n {
        let Some(sk) = slot(k) else { continue };
        let v = &xs[4 * sk..4 * sk + 4];
        out[k] = Correction {
            yaw: (v[0] / LEVER as f64) as f32,
            t: [v[1] as f32, v[2] as f32, v[3] as f32],
        };
    }
    out
}

/// ICP information rescaled so measurements compare: per inlier, and by
/// how well the pair fitted (a 1 cm rms fit weighs 1).
fn scale_info(info: Info, rms: f32) -> Info {
    let s = 1e-4 / (rms as f64).max(0.003).powi(2) / 1000.0;
    info.map(|row| row.map(|v| v * s))
}

fn gauss(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap_or(col);
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        if d.abs() < 1e-12 {
            continue;
        }
        for row in col + 1..n {
            let f = a[row][col] / d;
            if f == 0.0 {
                continue;
            }
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = if a[row][row].abs() < 1e-12 {
            0.0
        } else {
            (b[row] - s) / a[row][row]
        };
    }
    x
}

/// Piece `p`'s correction at time `t`, linearly blended with the previous
/// or next piece's between their mid-times when they follow on directly.
fn blend(spans: &[(f64, f64)], x: &[Correction], p: usize, t: f64) -> Correction {
    let mid = |k: usize| 0.5 * (spans[k].0 + spans[k].1);
    let lerp = |a: &Correction, b: &Correction, u: f32| Correction {
        yaw: a.yaw + u * (b.yaw - a.yaw),
        t: [0, 1, 2].map(|i| a.t[i] + u * (b.t[i] - a.t[i])),
    };
    let contiguous = |a: usize, b: usize| spans[b].0 - spans[a].1 < 2.0;
    if t < mid(p) && p > 0 && contiguous(p - 1, p) {
        let u = ((t - mid(p - 1)) / (mid(p) - mid(p - 1)).max(1e-9)) as f32;
        return lerp(&x[p - 1], &x[p], u.clamp(0.0, 1.0));
    }
    if t > mid(p) && p + 1 < spans.len() && contiguous(p, p + 1) {
        let u = ((t - mid(p)) / (mid(p + 1) - mid(p)).max(1e-9)) as f32;
        return lerp(&x[p], &x[p + 1], u.clamp(0.0, 1.0));
    }
    x[p]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use crate::registration::{Thresholds, check_geometry};
    use crate::{Scene, VoxelizeParams};

    fn truth() -> Scene {
        let f = fixture::desk(fixture::DeskOptions::full());
        let mut truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        truth.bake_voxels(VoxelizeParams::default()).unwrap();
        truth
    }

    /// Share of surfels on the true surfaces, after levelling the twin's
    /// floor to the truth's (the overall height of a corrected twin is a
    /// choice of reference, not a measurement).
    fn on_surface(truth: &Scene, map: &SurfelMap) -> f32 {
        let mut cloud = map.to_splats();
        let mut floor: Vec<f32> = cloud
            .positions
            .iter()
            .map(|p| p[1])
            .filter(|y| y.abs() < 0.1)
            .collect();
        floor.sort_by(f32::total_cmp);
        let dy = floor.get(floor.len() / 2).copied().unwrap_or(0.0);
        for p in &mut cloud.positions {
            p[1] -= dy;
        }
        check_geometry(
            &cloud,
            &truth.voxels.as_ref().unwrap().grid,
            &Thresholds {
                min_coverage_strict: 0.0,
                ..Default::default()
            },
        )
        .coverage_strict
    }

    fn plain(cap: &Capture) -> SurfelMap {
        let mut m = SurfelMap::new(FuseParams {
            align: false,
            ..Default::default()
        });
        for f in &cap.frames {
            m.integrate(f).unwrap();
        }
        m
    }

    /// Two passes; the second comes back rotated, shifted and lower.
    fn two_passes(truth: &Scene, drift: Correction) -> Capture {
        let mut cap = fixture::scan(&truth.splats, 36, 1.0);
        for (i, f) in cap.frames.iter_mut().enumerate() {
            f.timestamp = 0.5 * i as f64;
        }
        let mut second = fixture::scan(&truth.splats, 36, 1.0);
        second.frames.reverse();
        for (i, f) in second.frames.iter_mut().enumerate() {
            f.pose = drift.apply(&f.pose);
            f.timestamp = 60.0 + 0.5 * i as f64;
        }
        cap.frames.extend(second.frames);
        cap
    }

    #[test]
    fn a_drifted_second_pass_is_put_back() {
        // The real scans: second passes 6–16° and 8–15 cm off, and 6 cm lower.
        let truth = truth();
        let drift = Correction {
            yaw: 6f32.to_radians(),
            t: [0.07, -0.06, -0.055],
        };
        let cap = two_passes(&truth, drift);
        let clean = on_surface(&truth, &plain(&two_passes(&truth, Correction::default())));
        let raw = on_surface(&truth, &plain(&cap));
        let (map, report) = fuse_capture(&cap, FuseParams::default(), 0);
        let fixed = on_surface(&truth, &map);
        assert!(
            fixed > clean - 0.02 && raw < clean - 0.15,
            "refined {fixed:.3}, raw {raw:.3}, no drift {clean:.3}; {report:?}"
        );
    }

    #[test]
    fn streamed_with_coarse_pieces_still_puts_drift_back() {
        // The phone's path: frames fed one at a time from the file, through
        // pieces fused at 12 mm (less memory), the final pass at 6 mm.
        let truth = truth();
        let drift = Correction {
            yaw: 6f32.to_radians(),
            t: [0.07, -0.06, -0.055],
        };
        let cap = two_passes(&truth, drift);
        let bytes = cap.write().unwrap();
        let (m, base) = crate::capture::CaptureManifest::read(&bytes).unwrap();
        let frame = |i: usize| {
            let fm = &m.frames[i];
            let at = base + fm.offset as usize;
            fm.decode(&bytes[at..at + fm.length as usize]).unwrap()
        };
        let infos: Vec<FrameInfo> = m.frames.iter().map(|f| f.info()).collect();
        let plan =
            Plan::new(&infos, FuseParams::default(), settled_start(&infos)).with_piece_cell(0.012);
        let mut pieces = Vec::new();
        for p in 0..plan.pieces() {
            let mut b = plan.piece(p);
            for &i in plan.piece_frames(p) {
                b.add(&frame(i));
            }
            pieces.push(b.finish());
        }
        let sol = plan.solve(pieces);
        let mut map = sol.new_map();
        for p in 0..plan.pieces() {
            for &i in plan.piece_frames(p) {
                let mut f = frame(i);
                if let Some(pose) = sol.pose(p, &f) {
                    f.pose = pose;
                }
                map.integrate(&f).unwrap();
            }
        }
        let clean = on_surface(&truth, &plain(&two_passes(&truth, Correction::default())));
        let fixed = on_surface(&truth, &map);
        assert!(
            fixed > clean - 0.02,
            "streamed {fixed:.3}, no drift {clean:.3}; {:?}",
            sol.report
        );
    }

    #[test]
    fn a_clean_scan_is_left_alone() {
        // The third real scan: 5 minutes, tracker right throughout. Online
        // alignment once walked 2.5° on it and later ran away to 37 cm.
        let truth = truth();
        let mut cap = fixture::scan(&truth.splats, 96, 1.0);
        for (i, f) in cap.frames.iter_mut().enumerate() {
            f.timestamp = 0.6 * i as f64;
        }
        let raw = on_surface(&truth, &plain(&cap));
        let (map, report) = fuse_capture(&cap, FuseParams::default(), 0);
        let refined = on_surface(&truth, &map);
        let worst = report
            .corrections
            .iter()
            .map(|c| c.2.abs() * 0.026 + c.3)
            .fold(0.0f32, f32::max);
        assert!(
            refined > raw - 0.01 && worst < 0.02,
            "refined {refined:.3} vs {raw:.3}; {report:?}"
        );
    }
}
