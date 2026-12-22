//! Object segmentation: separate the things lying around (socks on the
//! floor, a mug on the desk) from the structure that holds them up.
//!
//! Geometry-only, so it runs anywhere (phone, browser, CLI) on any scan:
//! 1. **Support planes.** Horizontal layers of the voxel field with a large
//!    connected region of top-surface voxels (floor, desk top, shelves). Each
//!    plane is flood-filled over its whole layer so the floor under a sock
//!    stays floor.
//! 2. **Candidates.** 26-connected components of the remaining voxels.
//! 3. **Objects** are components that rest on a plane, hold nothing up (a
//!    component directly under a plane voxel is a leg or a wall) and fit in
//!    `max_extent`.
//!
//! Each object gets its voxels, its splats and a geometric guess at what it
//! is. Identification proper (sock vs. book) comes from a classifier on the
//! capture's keyframes or from the user; see [`Guess`].

use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::splat::{Aabb, SplatCloud};
use crate::voxel::VoxelGrid;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SegmentParams {
    /// Minimum area of a support plane, m². Large enough that a keyboard or a
    /// book (≈ 0.06 m²) is an object, small enough for a side table or shelf.
    pub min_plane_area: f32,
    /// Largest movable object (any bounding-box side), metres.
    pub max_extent: f32,
    /// Lowest object top above its plane, metres.
    pub min_height: f32,
    /// Smallest object, in voxels (6 × 2 cm voxels ≈ a stacked pair of
    /// dice; smaller blobs on real scans were noise: 2–5 g "balls").
    pub min_voxels: usize,
}

impl Default for SegmentParams {
    fn default() -> Self {
        Self {
            min_plane_area: 0.12,
            max_extent: 0.8,
            min_voxels: 6,
            min_height: 0.012,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SupportPlane {
    /// Voxel layer index of the plane.
    pub layer: i32,
    /// Measured surface height (metres, from the splats lying on it).
    pub height: f32,
    pub area: f32,
    /// Seen from below (a ceiling, the underside of a sloped roof): fused
    /// surfels carry the side they were seen from, and nothing rests on these.
    #[serde(default)]
    pub faces_down: bool,
    /// A bed: big (≥ 1.5 m²) and 25–80 cm above the floor. Duvet folds on it
    /// are part of it; only things with sides rest on it.
    #[serde(default)]
    pub soft: bool,
}

/// What the geometry suggests an object is. A real classifier or the user
/// replaces this; it only seeds the material until then.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Guess {
    /// Thin, flat and lying on a support: clothing, a towel, a sock.
    Fabric,
    /// Roughly as tall as it is wide in every direction: a ball.
    Ball,
    Object,
}

impl Guess {
    pub fn label(self) -> &'static str {
        match self {
            Guess::Fabric => "fabric",
            Guess::Ball => "ball",
            Guess::Object => "object",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub voxels: Vec<[i32; 3]>,
    pub splats: Vec<u32>,
    pub bounds: Aabb,
    /// Index into [`Segmentation::planes`] of the surface it rests on.
    pub support: usize,
    pub guess: Guess,
}

#[derive(Debug, Clone, Default)]
pub struct Segmentation {
    pub planes: Vec<SupportPlane>,
    pub objects: Vec<Segment>,
}

const N26: [[i32; 3]; 26] = {
    let mut out = [[0; 3]; 26];
    let mut i = 0;
    let mut z = -1;
    while z <= 1 {
        let mut y = -1;
        while y <= 1 {
            let mut x = -1;
            while x <= 1 {
                if !(x == 0 && y == 0 && z == 0) {
                    out[i] = [x, y, z];
                    i += 1;
                }
                x += 1;
            }
            y += 1;
        }
        z += 1;
    }
    out
};

fn add(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn segment(splats: &SplatCloud, grid: &VoxelGrid, p: &SegmentParams) -> Segmentation {
    segment_with(splats, grid, p, None)
}

/// [`segment`] with per-voxel scene labels from the capture device
/// ([`crate::semantic`]): voxels it calls wall, ceiling, window or door are
/// structure, like the big vertical surfaces found from the geometry.
pub fn segment_with(
    splats: &SplatCloud,
    grid: &VoxelGrid,
    p: &SegmentParams,
    labels: Option<&HashMap<[i32; 3], u8>>,
) -> Segmentation {
    let vs = grid.voxel_size;
    let occupied: HashSet<[i32; 3]> = grid.occupied().collect();
    let is_top = |k: [i32; 3]| occupied.contains(&k) && !occupied.contains(&add(k, [0, 1, 0]));

    // 1. Support planes: per layer, connected regions of top voxels, then
    //    flood-fill the region across the whole occupied layer.
    let mut layers: HashMap<i32, Vec<[i32; 3]>> = HashMap::new();
    for &k in &occupied {
        if is_top(k) {
            layers.entry(k[1]).or_default().push(k);
        }
    }
    let min_cells = (p.min_plane_area / (vs * vs)).ceil() as usize;
    let mut plane_of: HashMap<[i32; 3], usize> = HashMap::new();
    let mut planes = Vec::new();
    let mut layer_keys: Vec<i32> = layers.keys().copied().collect();
    layer_keys.sort_unstable();
    for y in layer_keys {
        let tops: HashSet<[i32; 3]> = layers[&y].iter().copied().collect();
        let mut seen: HashSet<[i32; 3]> = HashSet::new();
        let mut seeds: Vec<[i32; 3]> = layers[&y].clone();
        seeds.sort_unstable();
        for seed in seeds {
            if seen.contains(&seed) || plane_of.contains_key(&seed) {
                continue;
            }
            // 2D flood over top voxels of this layer.
            let mut region = vec![seed];
            let mut q = VecDeque::from([seed]);
            seen.insert(seed);
            while let Some(k) = q.pop_front() {
                for (dx, dz) in [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, 1),
                    (-1, 1),
                    (1, -1),
                ] {
                    let n = [k[0] + dx, y, k[2] + dz];
                    if tops.contains(&n) && seen.insert(n) {
                        region.push(n);
                        q.push_back(n);
                    }
                }
            }
            if region.len() < min_cells {
                continue;
            }
            // Extend over every occupied voxel of the layer connected to it
            // (the floor under a sock is not a top voxel, but it is floor).
            let id = planes.len();
            let mut q: VecDeque<[i32; 3]> = region.iter().copied().collect();
            for &k in &region {
                plane_of.insert(k, id);
            }
            while let Some(k) = q.pop_front() {
                for (dx, dz) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let n = [k[0] + dx, y, k[2] + dz];
                    if occupied.contains(&n) && !plane_of.contains_key(&n) {
                        plane_of.insert(n, id);
                        q.push_back(n);
                    }
                }
            }
            planes.push(SupportPlane {
                layer: y,
                height: grid.center_of([0, y, 0])[1] + 0.5 * vs,
                area: region.len() as f32 * vs * vs,
                faces_down: false,
                soft: false,
            });
        }
    }

    // Measured plane heights from the splats that lie flat on them.
    let mut sums = vec![(0.0f64, 0usize, 0.0f64); planes.len()];
    for i in 0..splats.len() {
        let k = grid.key_of(splats.positions[i]);
        if let Some(&pid) = plane_of.get(&k)
            && is_top(k)
            && flat(splats, i)
        {
            sums[pid].0 += splats.positions[i][1] as f64;
            sums[pid].1 += 1;
            sums[pid].2 += normal_y(splats, i) as f64;
        }
    }
    for (pl, (s, n, ny)) in planes.iter_mut().zip(&sums) {
        if *n > 0 {
            pl.height = (*s / *n as f64) as f32;
            // Unsigned splats (trained 3DGS) average to ~0 and stay supports.
            pl.faces_down = *ny / (*n as f64) < -0.5;
        }
    }
    // One surface often comes out as several planes, one per voxel layer (a
    // floor that is not perfectly level, a mattress: 0.12–0.22 m² each on
    // real scans). Planes within 8 cm of each other whose footprints touch
    // form one surface, for telling the floor and a bed apart.
    let surface = surfaces(&planes, &plane_of);
    let mut s_area: HashMap<usize, f32> = HashMap::new();
    let mut s_h: HashMap<usize, f32> = HashMap::new();
    for (i, pl) in planes.iter().enumerate() {
        if pl.faces_down {
            continue;
        }
        *s_area.entry(surface[i]).or_default() += pl.area;
        *s_h.entry(surface[i]).or_default() += pl.area * pl.height;
    }
    let floor = s_area
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(&s, &a)| (s, s_h[&s] / a));
    if let Some((_, fh)) = floor {
        for (i, pl) in planes.iter_mut().enumerate() {
            let s = surface[i];
            let (area, h) = match s_area.get(&s) {
                Some(&a) => (a, s_h[&s] / a),
                None => continue,
            };
            // A bed: big and at sitting height. A desk (≈ 0.75 m) is higher.
            pl.soft = !pl.faces_down && area >= 0.9 && (0.25..0.65).contains(&(h - fh));
        }
    }

    // 2. Components of the remaining voxels, after taking out big vertical
    // surfaces (walls, wardrobe fronts): on real scans a backpack and a vacuum
    // leaning on a wall joined the wall's component and were never found.
    let mut structure = vertical_structure(splats, grid);
    if let Some(labels) = labels {
        structure.extend(
            labels
                .iter()
                .filter(|(_, c)| crate::semantic::is_structure(**c))
                .map(|(k, _)| *k),
        );
    }
    let free = |k: &[i32; 3]| !plane_of.contains_key(k) && !structure.contains(k);
    let mut comp_of: HashMap<[i32; 3], usize> = HashMap::new();
    let mut comps: Vec<Vec<[i32; 3]>> = Vec::new();
    let mut keys: Vec<[i32; 3]> = occupied.iter().copied().filter(|k| free(k)).collect();
    let _ = &mut comp_of;
    keys.sort_unstable();
    for seed in keys {
        if comp_of.contains_key(&seed) {
            continue;
        }
        let id = comps.len();
        let mut members = vec![seed];
        comp_of.insert(seed, id);
        let mut q = VecDeque::from([seed]);
        while let Some(k) = q.pop_front() {
            for d in N26 {
                let n = add(k, d);
                if occupied.contains(&n) && free(&n) && !comp_of.contains_key(&n) {
                    comp_of.insert(n, id);
                    members.push(n);
                    q.push_back(n);
                }
            }
        }
        comps.push(members);
    }

    // 3. On real scans the room stays one component even without its walls
    // (furniture, a sloped ceiling, cables tie it together: 121k–167k voxels,
    // 3–4 m across) and every loose thing joined to it was lost with it. So a
    // component too big to be an object, or one holding a plane up, is split
    // into the short stacks standing on a plane (see `stacks`); each group of
    // neighbouring stacks is a candidate of its own.
    let mut candidates: Vec<Vec<[i32; 3]>> = Vec::new();
    // Stacks know the plane they stand on (perhaps one seen 40 cm away).
    let mut known_support: HashMap<usize, usize> = HashMap::new();
    for members in &comps {
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for k in members {
            for a in 0..3 {
                lo[a] = lo[a].min(k[a]);
                hi[a] = hi[a].max(k[a]);
            }
        }
        let extent = (0..3)
            .map(|a| (hi[a] - lo[a] + 1) as f32 * vs)
            .fold(0.0, f32::max);
        let tall = (hi[1] - lo[1] + 1) as f32 * vs > 0.25;
        let gap = if tall { (0.16 / vs).ceil() as i32 } else { 3 };
        let holds_plane = members
            .iter()
            .any(|&k| (1..=gap).any(|dy| plane_of.contains_key(&add(k, [0, dy, 0]))));
        if extent > p.max_extent || holds_plane {
            for (g, pid) in stacks(members, &plane_of, vs, p.max_extent) {
                known_support.insert(candidates.len(), pid);
                candidates.push(g);
            }
        } else {
            candidates.push(members.clone());
        }
    }
    let mut comp_of: HashMap<[i32; 3], usize> = HashMap::new();
    for (ci, members) in candidates.iter().enumerate() {
        for k in members {
            comp_of.insert(*k, ci);
        }
    }
    let comps = candidates;

    // 4. Keep candidates that rest on a plane and support nothing.
    let mut objects = Vec::new();
    let mut object_of_comp: HashMap<usize, usize> = HashMap::new();
    for (ci, members) in comps.iter().enumerate() {
        if members.len() < p.min_voxels {
            continue;
        }
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for k in members {
            for a in 0..3 {
                lo[a] = lo[a].min(k[a]);
                hi[a] = hi[a].max(k[a]);
            }
        }
        let extent = (0..3)
            .map(|a| (hi[a] - lo[a] + 1) as f32 * vs)
            .fold(0.0, f32::max);
        if extent > p.max_extent {
            continue;
        }
        // Holding a plane up (legs, walls). A real scan rarely closes the joint
        // between a leg and the table top, so allow a gap: 3 voxels, or 16 cm
        // for tall posts whose tops hide under the table.
        let tall = (hi[1] - lo[1] + 1) as f32 * vs > 0.25;
        let gap = if tall { (0.16 / vs).ceil() as i32 } else { 3 };
        let supports_something = members
            .iter()
            .any(|&k| (1..=gap).any(|dy| plane_of.contains_key(&add(k, [0, dy, 0]))));
        if supports_something {
            continue;
        }
        // Rests on a plane: a plane voxel directly (or diagonally) below, or
        // beside it in the plane's own layer (the object sits in the layer).
        const BELOW: [[i32; 3]; 9] = [
            [0, -1, 0],
            [1, -1, 0],
            [-1, -1, 0],
            [0, -1, 1],
            [0, -1, -1],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 0, 1],
            [0, 0, -1],
        ];
        let support = known_support.get(&ci).copied().or_else(|| {
            members.iter().find_map(|&k| {
                BELOW
                    .iter()
                    .find_map(|&d| plane_of.get(&add(k, d)).copied())
            })
        });
        let Some(support) = support else { continue };
        // Left over from a wall (its foot, a skirting board): almost every
        // voxel touches the wall. A backpack leaning on it touches with its
        // back only.
        let on_wall = members
            .iter()
            .filter(|&&k| N26.iter().any(|&d| structure.contains(&add(k, d))))
            .count();
        if on_wall * 10 > members.len() * 6 {
            continue;
        }
        if planes[support].faces_down {
            continue;
        }
        // A body that is both tall and broad is furniture (a nightstand, a
        // chair's base), even when its top was not seen well enough to be a
        // plane. A backpack or a speaker is either lower or narrower.
        let footprint: HashSet<(i32, i32)> = members.iter().map(|k| (k[0], k[2])).collect();
        let height = (hi[1] - lo[1] + 1) as f32 * vs;
        if height > 0.45 && footprint.len() as f32 * vs * vs > 0.15 {
            continue;
        }
        // A post or a sheet: tall and slender (a desk or chair leg the scan saw
        // only part of), or tall and one or two voxels thin (the face of one).
        // A bottle or a lamp is under 5× as tall as it is wide, and thicker.
        let wide = ((hi[0] - lo[0]).max(hi[2] - lo[2]) + 1) as f32 * vs;
        let thin = ((hi[0] - lo[0]).min(hi[2] - lo[2]) + 1) as f32 * vs;
        if height > 0.25 && (height > 5.0 * wide || thin <= 2.0 * vs) {
            continue;
        }
        // A standing sheet taller than it is wide, one voxel deep, or two and
        // against a wall: a strip of the wall the structure pass missed (they
        // appear at the wall's foot when the cells are coarse). Two-voxel
        // slivers away from walls were as often real (a box's edge, a strap).
        if height > 0.1
            && height > wide
            && (thin <= vs || (thin <= 2.0 * vs && on_wall * 10 > members.len() * 3))
        {
            continue;
        }
        object_of_comp.insert(ci, objects.len());
        objects.push(Segment {
            voxels: members.clone(),
            splats: Vec::new(),
            bounds: Aabb::EMPTY,
            support,
            guess: Guess::Object,
        });
    }

    // 5. Pieces of one thing come back together: candidates on the same
    // support whose voxels touch merge, as long as the result still fits in
    // `max_extent`. On real scans v15 returned 3.8 objects per thing found
    // (a vacuum in up to 25), from stacks cut apart at heights and gaps.
    // Mean colour per voxel, to tell a piece of the same thing (the grey
    // halves of a vacuum) from a different thing touching it (a backpack on a
    // clothes pile, a cable by a duffel, a vacuum nozzle against a nightstand).
    let mut vox_rgb: HashMap<[i32; 3], ([f32; 3], u32)> = HashMap::new();
    for i in 0..splats.len() {
        if splats.opacities[i] < 0.05 {
            continue;
        }
        let e = vox_rgb
            .entry(grid.key_of(splats.positions[i]))
            .or_insert(([0.0; 3], 0));
        let c = splats.rgb(i);
        for q in 0..3 {
            e.0[q] += c[q];
        }
        e.1 += 1;
    }
    let colour_of = |voxels: &[[i32; 3]]| {
        let (mut sum, mut n) = ([0.0f32; 3], 0u32);
        for k in voxels {
            if let Some((c, m)) = vox_rgb.get(k) {
                for q in 0..3 {
                    sum[q] += c[q];
                }
                n += m;
            }
        }
        sum.map(|v| v / n.max(1) as f32)
    };
    let colours: Vec<[f32; 3]> = objects.iter().map(|o| colour_of(&o.voxels)).collect();
    let (mut objects, remap) = merge_touching(objects, &colours, &surface, vs, p.max_extent);
    let object_of_comp: HashMap<usize, usize> = object_of_comp
        .into_iter()
        .map(|(c, o)| (c, remap[o]))
        .collect();

    // Splats: those inside an object's voxels, plus those just above the
    // support surface in the plane layer under the object's columns.
    let mut columns: HashMap<(i32, i32), usize> = HashMap::new();
    for (oi, o) in objects.iter().enumerate() {
        for k in &o.voxels {
            columns.insert((k[0], k[2]), oi);
        }
    }
    for i in 0..splats.len() {
        if splats.opacities[i] < 0.05 {
            continue;
        }
        let k = grid.key_of(splats.positions[i]);
        let owner = comp_of
            .get(&k)
            .and_then(|c| object_of_comp.get(c))
            .copied()
            .or_else(|| {
                let pid = *plane_of.get(&k)?;
                let oi = *columns.get(&(k[0], k[2]))?;
                (objects[oi].support == pid
                    && splats.positions[i][1] > planes[pid].height + 0.003
                    && !flat_at(splats, i, planes[pid].height))
                .then_some(oi)
            });
        if let Some(oi) = owner {
            objects[oi].splats.push(i as u32);
            objects[oi].bounds.grow(splats.positions[i]);
        }
    }
    // A blob that barely rises off its plane is a cable, a seam or a noisy
    // patch of floor, not a thing to pick up (socks stand ≥ 2 cm).
    objects.retain(|o| {
        !o.splats.is_empty()
            && o.bounds.max[1] - planes[o.support].height > p.min_height
            && !soft_lump(o, &planes, splats, vs)
    });
    for o in &mut objects {
        let noise = surface_noise(o, &planes, splats, vs, |k| {
            plane_of.get(&grid.key_of(k)).copied()
        });
        o.guess = guess(o, &planes, splats, vs, noise);
    }
    Segmentation { planes, objects }
}

/// Merge a piece into a touching (26-neighbour) object on the same surface
/// when the piece is small next to it (under a quarter of its voxels, or
/// under 40), the two have about the same colour, and the merged bounds stay
/// within `max_extent`. Fragments join
/// their body; two substantial things side by side (a duffel and a storage
/// box, a clothes pile and a backpack) stay apart. Surfaces, not planes: one
/// floor comes out as several voxel layers, and pieces of one thing stand on
/// different ones. Returns the merged objects and old index → new index.
fn merge_touching(
    objects: Vec<Segment>,
    colours: &[[f32; 3]],
    surface: &[usize],
    vs: f32,
    max_extent: f32,
) -> (Vec<Segment>, Vec<usize>) {
    let n = objects.len();
    let mut owner: HashMap<[i32; 3], usize> = HashMap::new();
    for (i, o) in objects.iter().enumerate() {
        for k in &o.voxels {
            owner.insert(*k, i);
        }
    }
    let span = |o: &Segment| {
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for k in &o.voxels {
            for a in 0..3 {
                lo[a] = lo[a].min(k[a]);
                hi[a] = hi[a].max(k[a]);
            }
        }
        (lo, hi)
    };
    let mut boxes: Vec<([i32; 3], [i32; 3])> = objects.iter().map(span).collect();
    let mut size: Vec<usize> = objects.iter().map(|o| o.voxels.len()).collect();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    // Touching pairs, biggest objects first so small pieces join big bodies.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(objects[i].voxels.len()));
    for &i in &order {
        for k in &objects[i].voxels {
            for d in N26 {
                let Some(&j) = owner.get(&add(*k, d)) else {
                    continue;
                };
                if j == i || surface[objects[j].support] != surface[objects[i].support] {
                    continue;
                }
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                if ri == rj {
                    continue;
                }
                let (big, small) = (size[ri].max(size[rj]), size[ri].min(size[rj]));
                if small * 4 >= big && small >= 40 {
                    continue;
                }
                // Same thing, same colour: the pieces' own mean colours (sRGB)
                // must be close. Geometry alone glued clothes to a backpack.
                let (ci, cj) = (colours[i], colours[j]);
                let dist = ((0..3).map(|q| (ci[q] - cj[q]).powi(2)).sum::<f32>()).sqrt();
                if dist > 0.12 {
                    continue;
                }
                let (a, b) = (boxes[ri], boxes[rj]);
                let lo = [0, 1, 2].map(|q| a.0[q].min(b.0[q]));
                let hi = [0, 1, 2].map(|q| a.1[q].max(b.1[q]));
                if (0..3).all(|q| (hi[q] - lo[q] + 1) as f32 * vs <= max_extent) {
                    parent[rj] = ri;
                    boxes[ri] = (lo, hi);
                    size[ri] += size[rj];
                }
            }
        }
    }
    let mut root_to_new: HashMap<usize, usize> = HashMap::new();
    let mut merged: Vec<Segment> = Vec::new();
    let mut remap = vec![0; n];
    for (i, o) in objects.into_iter().enumerate() {
        let r = find(&mut parent, i);
        let idx = *root_to_new.entry(r).or_insert_with(|| {
            merged.push(Segment {
                voxels: Vec::new(),
                splats: Vec::new(),
                bounds: Aabb::EMPTY,
                support: o.support,
                guess: Guess::Object,
            });
            merged.len() - 1
        });
        merged[idx].voxels.extend(o.voxels);
        remap[i] = idx;
    }
    (merged, remap)
}

/// Union planes into surfaces: within 8 cm in height, footprints touching.
fn surfaces(planes: &[SupportPlane], plane_of: &HashMap<[i32; 3], usize>) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..planes.len()).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut by_col: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (k, &pid) in plane_of {
        let v = by_col.entry((k[0], k[2])).or_default();
        if !v.contains(&pid) {
            v.push(pid);
        }
    }
    for (&(x, z), ids) in &by_col {
        for dx in -1..=1 {
            for dz in -1..=1 {
                let Some(nb) = by_col.get(&(x + dx, z + dz)) else {
                    continue;
                };
                for &a in ids {
                    for &b in nb {
                        if a != b
                            && (planes[a].height - planes[b].height).abs() < 0.08
                            && planes[a].faces_down == planes[b].faces_down
                        {
                            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                            if ra != rb {
                                parent[ra] = rb;
                            }
                        }
                    }
                }
            }
        }
    }
    (0..planes.len()).map(|i| find(&mut parent, i)).collect()
}

/// A column's short stack: the plane it stands on, and its voxels.
type Stack = (usize, Vec<[i32; 3]>);

/// Split a component too big to be an object into the short stacks of it
/// that stand on a support plane: per column, the run of voxels rising
/// from the plane layer (gaps of one voxel bridged). A run that climbs
/// into another plane (a desk leg, a bed's body) or above 1 m (a wall, a
/// wardrobe) is furniture; one only a voxel high is floor noise or a cable.
/// The rest, grouped with their 8-neighbour columns on the same plane, are
/// candidates: a backpack, a duffel, a clothes pile, wherever they touch.
fn stacks(
    members: &[[i32; 3]],
    plane_of: &HashMap<[i32; 3], usize>,
    vs: f32,
    max_extent: f32,
) -> Vec<(Vec<[i32; 3]>, usize)> {
    let mine: HashSet<[i32; 3]> = members.iter().copied().collect();
    // Plane layers by column, to find the support under a column whose own
    // floor was never seen (under a backpack, a clothes pile: on real scans
    // only their rims were found, as 1–8 cm slices).
    let mut plane_cols: HashMap<(i32, i32), Vec<(i32, usize)>> = HashMap::new();
    for (k, &pid) in plane_of {
        plane_cols
            .entry((k[0], k[2]))
            .or_default()
            .push((k[1], pid));
    }
    let reach = (0.4 / vs).ceil() as i32;
    let rise = (0.35 / vs).ceil() as i32;
    let support_for = |x: i32, z: i32, y0: i32| -> Option<(usize, i32)> {
        for r in 0..=reach {
            let mut best: Option<(i32, usize)> = None;
            for dx in -r..=r {
                for dz in -r..=r {
                    if dx.abs() != r && dz.abs() != r {
                        continue;
                    }
                    for &(layer, pid) in plane_cols.get(&(x + dx, z + dz)).into_iter().flatten() {
                        if layer <= y0 && y0 - layer <= rise && best.is_none_or(|b| layer > b.0) {
                            best = Some((layer, pid));
                        }
                    }
                }
            }
            if let Some((layer, pid)) = best {
                return Some((pid, layer));
            }
        }
        None
    };
    // A plane up to 24 cm above a run means the run holds it up (a desk leg
    // with a hole in it, or one stopping short of the top it carries).
    let under_plane = |x: i32, z: i32, top: i32| {
        (1..=(0.24 / vs).ceil() as i32).any(|d| plane_of.contains_key(&[x, top + d, z]))
    };
    let mut cols: HashMap<(i32, i32), Vec<i32>> = HashMap::new();
    for k in members {
        cols.entry((k[0], k[2])).or_default().push(k[1]);
    }
    let tall = (1.0 / vs).ceil() as i32;
    // (column) -> (plane, voxels of its short stack)
    let mut runs: HashMap<(i32, i32), Stack> = HashMap::new();
    for (&(x, z), ys) in &cols {
        let mut ys = ys.clone();
        ys.sort_unstable();
        // The plane this column stands on: right under it, or the level of
        // the nearest visible plane around it.
        let y0 = ys[0];
        let Some((pid, base)) = support_for(x, z, y0) else {
            continue;
        };
        // Climb, bridging single-voxel gaps.
        let mut top = y0;
        let mut run = vec![[x, y0, z]];
        let mut into_plane = false;
        loop {
            let next = (1..=2)
                .map(|d| top + d)
                .find(|y| mine.contains(&[x, *y, z]));
            let Some(y) = next else {
                into_plane = under_plane(x, z, top);
                break;
            };
            top = y;
            run.push([x, y, z]);
            if top - base > tall {
                break;
            }
        }
        if into_plane || top - base > tall || top - base < 2 {
            continue;
        }
        runs.insert((x, z), (pid, run));
    }
    // Group neighbouring columns standing on the same plane. Things that
    // touch on the floor join one group; a group too big to be one thing is
    // cut where it is low (where separate things meet) — raising the cut
    // until every piece fits, as a coast emerges at falling tide.
    let height = |c: &(i32, i32)| {
        let r = &runs[c].1;
        r.last().map_or(0, |k| k[1]) - r.first().map_or(0, |k| k[1])
    };
    let group = |cols: &[(i32, i32)]| -> Vec<Vec<(i32, i32)>> {
        let set: HashSet<(i32, i32)> = cols.iter().copied().collect();
        let mut seen: HashSet<(i32, i32)> = HashSet::new();
        let mut out = Vec::new();
        let mut keys = cols.to_vec();
        keys.sort_unstable();
        for seed in keys {
            if !seen.insert(seed) {
                continue;
            }
            let pid = runs[&seed].0;
            let mut g = Vec::new();
            let mut q = VecDeque::from([seed]);
            while let Some((x, z)) = q.pop_front() {
                g.push((x, z));
                for dx in -1..=1 {
                    for dz in -1..=1 {
                        let n = (x + dx, z + dz);
                        if set.contains(&n) && runs[&n].0 == pid && seen.insert(n) {
                            q.push_back(n);
                        }
                    }
                }
            }
            out.push(g);
        }
        out
    };
    let fits = |g: &[(i32, i32)]| {
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for c in g {
            for k in &runs[c].1 {
                for a in 0..3 {
                    lo[a] = lo[a].min(k[a]);
                    hi[a] = hi[a].max(k[a]);
                }
            }
        }
        (0..3).all(|a| (hi[a] - lo[a] + 1) as f32 * vs <= max_extent)
    };
    let mut out = Vec::new();
    let all: Vec<(i32, i32)> = runs.keys().copied().collect();
    let mut pending = group(&all);
    for cut_m in [0.0, 0.04, 0.08, 0.12, 0.18, 0.25, 0.35] {
        let cut = (cut_m / vs).round() as i32;
        let mut next = Vec::new();
        for g in pending {
            let kept: Vec<(i32, i32)> = g.iter().copied().filter(|c| height(c) >= cut).collect();
            for piece in group(&kept) {
                if fits(&piece) {
                    let pid = runs[&piece[0]].0;
                    out.push((
                        piece
                            .iter()
                            .flat_map(|c| runs[c].1.iter().copied())
                            .collect(),
                        pid,
                    ));
                } else {
                    next.push(piece);
                }
            }
        }
        pending = next;
        if pending.is_empty() {
            break;
        }
    }
    out
}

/// Voxels on big vertical surfaces: splats whose thin axis is horizontal,
/// binned by facing (3°) and offset (3 cm); a plane counts when it covers
/// ≥ 0.5 m² and spans ≥ 0.7 m of height (walls, wardrobe and door fronts —
/// not a bed's side, a box or a backpack).
fn vertical_structure(splats: &SplatCloud, grid: &VoxelGrid) -> HashSet<[i32; 3]> {
    struct Bin {
        keys: HashSet<[i32; 3]>,
        lo: f32,
        hi: f32,
    }
    let mut bins: HashMap<(i32, i32), Bin> = HashMap::new();
    for i in 0..splats.len() {
        if splats.opacities[i] < 0.05 {
            continue;
        }
        let n = thin_axis(splats, i);
        if n[1].abs() > 0.3 {
            continue;
        }
        let l = (n[0] * n[0] + n[2] * n[2]).sqrt();
        if l < 1e-6 {
            continue;
        }
        let (mut hx, mut hz) = (n[0] / l, n[2] / l);
        if hx < 0.0 || (hx == 0.0 && hz < 0.0) {
            hx = -hx;
            hz = -hz;
        }
        let p = splats.positions[i];
        let angle = hz.atan2(hx).to_degrees();
        let key = (
            (angle / 3.0).floor() as i32,
            ((hx * p[0] + hz * p[2]) / 0.03).floor() as i32,
        );
        let b = bins.entry(key).or_insert(Bin {
            keys: HashSet::new(),
            lo: f32::MAX,
            hi: f32::MIN,
        });
        b.keys.insert(grid.key_of(p));
        b.lo = b.lo.min(p[1]);
        b.hi = b.hi.max(p[1]);
    }
    let vs = grid.voxel_size;
    let mut out = HashSet::new();
    for (&(a, o), b) in &bins {
        // The bin itself must be a sizeable, tall surface; its neighbours
        // (the same wall a few degrees or cm off) only add area. Summing them
        // all made a desk's legs plus a monitor's screen into a "wall".
        if b.hi - b.lo < 0.6 || b.keys.len() as f32 * vs * vs < 0.2 {
            continue;
        }
        let mut cells: HashSet<[i32; 3]> = HashSet::new();
        for da in -1..=1 {
            for d_o in -1..=1 {
                if let Some(nb) = bins.get(&(a + da, o + d_o)) {
                    cells.extend(nb.keys.iter().copied());
                }
            }
        }
        if cells.len() as f32 * vs * vs >= 0.5 {
            out.extend(b.keys.iter().copied());
        }
    }
    out
}

/// A soft lump rising out of its support (a fold of duvet on a bed): wide,
/// low, and its edges melt into the surface instead of standing up from it.
/// A box, a backpack or a shoe has sides; a sock is too low to ask.
fn soft_lump(o: &Segment, planes: &[SupportPlane], splats: &SplatCloud, vs: f32) -> bool {
    // Only on a bed. On the floor this removed rigid flat things (a power
    // strip, a speaker) and found few real lumps.
    if !planes[o.support].soft {
        return false;
    }
    let size = o.bounds.size();
    let wide = size[0].max(size[2]);
    let base = planes[o.support].height;
    let peak = o.bounds.max[1] - base;
    if !(0.02..0.4).contains(&peak) || wide < 0.08 {
        return false;
    }
    let mut tops: HashMap<(i32, i32), f32> = HashMap::new();
    for &i in &o.splats {
        let p = splats.positions[i as usize];
        let k = ((p[0] / vs).floor() as i32, (p[2] / vs).floor() as i32);
        let t = tops.entry(k).or_insert(f32::MIN);
        *t = t.max(p[1]);
    }
    let mut edge: Vec<f32> = tops
        .iter()
        .filter(|((x, z), _)| {
            [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .any(|(dx, dz)| !tops.contains_key(&(x + dx, z + dz)))
        })
        .map(|(_, &t)| t - base)
        .collect();
    if edge.len() < 4 {
        return false;
    }
    edge.sort_by(f32::total_cmp);
    edge[edge.len() / 2] < 0.5 * peak
}

/// A splat's thin axis (unit; its sign is the side it was seen from, for
/// fused surfels, and arbitrary for trained splats).
pub(crate) fn thin_axis(s: &SplatCloud, i: usize) -> [f32; 3] {
    let ls = s.log_scales[i];
    let thin = if ls[0] <= ls[1] && ls[0] <= ls[2] {
        0
    } else if ls[1] <= ls[2] {
        1
    } else {
        2
    };
    let m = crate::math::quat_to_mat3(crate::math::quat_normalize(s.rotations[i]));
    [m[0][thin], m[1][thin], m[2][thin]]
}

/// Signed vertical component of a splat's thin axis: fused surfels point it
/// at the side they were seen from (+ = seen from above).
fn normal_y(s: &SplatCloud, i: usize) -> f32 {
    let ls = s.log_scales[i];
    let thin = if ls[0] <= ls[1] && ls[0] <= ls[2] {
        0
    } else if ls[1] <= ls[2] {
        1
    } else {
        2
    };
    let m = crate::math::quat_to_mat3(crate::math::quat_normalize(s.rotations[i]));
    m[1][thin]
}

/// Splat lies flat (thin axis vertical).
fn flat(s: &SplatCloud, i: usize) -> bool {
    let ls = s.log_scales[i];
    let thin = if ls[0] <= ls[1] && ls[0] <= ls[2] {
        0
    } else if ls[1] <= ls[2] {
        1
    } else {
        2
    };
    let m = crate::math::quat_to_mat3(crate::math::quat_normalize(s.rotations[i]));
    m[1][thin].abs() > 0.95
}

/// A flat splat at the plane's own height is the plane, not the object.
fn flat_at(s: &SplatCloud, i: usize, h: f32) -> bool {
    flat(s, i) && (s.positions[i][1] - h).abs() < 0.004
}

/// Spread (std-dev, metres) of the top surface over the object's footprint
/// columns. Fabric is curved and lumpy, its sides falling away to the
/// floor; keyboards, books and boxes are flat right up to their edges.
fn top_roughness(o: &Segment, splats: &SplatCloud, vs: f32) -> f32 {
    let mut tops: HashMap<(i32, i32), f32> = HashMap::new();
    for &i in &o.splats {
        let p = splats.positions[i as usize];
        let k = ((p[0] / vs).floor() as i32, (p[2] / vs).floor() as i32);
        let t = tops.entry(k).or_insert(f32::MIN);
        *t = t.max(p[1]);
    }
    let interior: Vec<f32> = tops.values().copied().collect();
    if interior.len() < 3 {
        return 0.0;
    }
    let mean = interior.iter().sum::<f32>() / interior.len() as f32;
    (interior.iter().map(|h| (h - mean).powi(2)).sum::<f32>() / interior.len() as f32).sqrt()
}

/// How rough the bare support surface around an object reads — sensor noise,
/// measured the same way as [`top_roughness`] so the two compare directly.
fn surface_noise(
    o: &Segment,
    planes: &[SupportPlane],
    splats: &SplatCloud,
    vs: f32,
    plane_at: impl Fn([f32; 3]) -> Option<usize>,
) -> f32 {
    let (lo, hi) = (o.bounds.min, o.bounds.max);
    let h = planes[o.support].height;
    let margin = 0.25;
    let mut tops: HashMap<(i32, i32), f32> = HashMap::new();
    for p in &splats.positions {
        let inside_ring = p[0] > lo[0] - margin
            && p[0] < hi[0] + margin
            && p[2] > lo[2] - margin
            && p[2] < hi[2] + margin;
        let on_object =
            p[0] > lo[0] - vs && p[0] < hi[0] + vs && p[2] > lo[2] - vs && p[2] < hi[2] + vs;
        if !inside_ring || on_object || (p[1] - h).abs() > 0.03 || plane_at(*p) != Some(o.support) {
            continue;
        }
        let k = ((p[0] / vs).floor() as i32, (p[2] / vs).floor() as i32);
        let t = tops.entry(k).or_insert(f32::MIN);
        *t = t.max(p[1]);
    }
    if tops.len() < 8 {
        return 0.0;
    }
    let n = tops.len() as f32;
    let mean = tops.values().sum::<f32>() / n;
    (tops.values().map(|t| (t - mean).powi(2)).sum::<f32>() / n).sqrt()
}

fn guess(o: &Segment, planes: &[SupportPlane], splats: &SplatCloud, vs: f32, noise: f32) -> Guess {
    let size = o.bounds.size();
    let height = o.bounds.max[1] - planes[o.support].height;
    let (a, b) = (size[0].max(size[2]), size[0].min(size[2]));
    // Fabric: low, wide and wrinkled — wrinkled beyond what the sensor's own
    // noise does to the bare surface next to it (a noisy keyboard is not a sock).
    let rough = || top_roughness(o, splats, vs);
    if height < 0.045 && a > 0.1 && {
        let r = rough();
        r > 0.003 && r > 1.3 * noise
    } {
        Guess::Fabric
    } else if (a - b).abs() < 0.2 * a && (height - a).abs() < 0.25 * a {
        Guess::Ball
    } else {
        Guess::Object
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{self, DeskOptions};
    use crate::{Scene, VoxelizeParams};

    /// IoU against the true extent (fixture bounds carry a 1 cm margin).
    fn iou(a: &Aabb, b: &crate::object::AabbDto) -> f32 {
        let b = crate::object::AabbDto {
            min: b.min.map(|v| v + 0.01),
            max: b.max.map(|v| v - 0.01),
        };
        let inter: f32 = (0..3)
            .map(|i| (a.max[i].min(b.max[i]) - a.min[i].max(b.min[i])).max(0.0))
            .product();
        let va: f32 = a.size().iter().product();
        inter / (va + b.volume() - inter)
    }

    #[test]
    fn socks_are_not_floor() {
        let f = fixture::desk(DeskOptions::cluttered());
        let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        let grid = &s.voxels.as_ref().unwrap().grid;
        let seg = segment(&s.splats, grid, &SegmentParams::default());

        // Floor and desk top are found as support planes.
        let heights: Vec<f32> = seg.planes.iter().map(|p| p.height).collect();
        assert!(
            heights.iter().any(|h| h.abs() < 0.01),
            "no floor plane in {heights:?}"
        );
        assert!(
            heights.iter().any(|h| (h - 0.75).abs() < 0.01),
            "no desk plane in {heights:?}"
        );

        // Every movable ground-truth object is exactly one segment.
        for o in f.objects.iter().filter(|o| o.movable) {
            let hits: Vec<_> = seg
                .objects
                .iter()
                .filter(|g| iou(&g.bounds, &o.bounds) > 0.25)
                .collect();
            assert_eq!(hits.len(), 1, "{} matched {} segments", o.label, hits.len());
            let best = iou(&hits[0].bounds, &o.bounds);
            assert!(
                best > 0.6,
                "{}: IoU {best} seg {:?} truth {:?}",
                o.label,
                hits[0].bounds,
                o.bounds
            );
        }
        // Nothing structural became an object: no segment reaches into a desk
        // leg (legs run from the floor to the desk top) or is wall-sized.
        for g in &seg.objects {
            assert!(g.bounds.size().iter().all(|&d| d < 0.8), "{:?}", g.bounds);
            let in_leg_band = g.bounds.min[1] < 0.3 && g.bounds.max[1] > 0.5;
            assert!(!in_leg_band, "a desk leg was segmented: {:?}", g.bounds);
        }
        // The socks look like fabric, the ball like a ball.
        let by_label = |label: &str| {
            f.objects
                .iter()
                .filter(|o| o.label == label)
                .map(|o| {
                    seg.objects
                        .iter()
                        .max_by(|a, b| {
                            iou(&a.bounds, &o.bounds).total_cmp(&iou(&b.bounds, &o.bounds))
                        })
                        .unwrap()
                        .guess
                })
                .collect::<Vec<_>>()
        };
        assert!(
            by_label("sock").iter().all(|&g| g == Guess::Fabric),
            "{:?}",
            by_label("sock")
        );
        assert_eq!(by_label("ball"), vec![Guess::Ball]);
        assert_eq!(by_label("shoe"), vec![Guess::Object]);
        assert_eq!(
            by_label("keyboard"),
            vec![Guess::Object],
            "a flat keyboard is not fabric"
        );
        assert_eq!(by_label("books"), vec![Guess::Object]);
    }

    #[test]
    fn things_against_walls_are_found_and_duvet_lumps_are_not_things() {
        // The real scans: a backpack and a vacuum leaning on walls were never
        // found (they joined the wall), and lumps of duvet on the bed were.
        let f = fixture::desk(DeskOptions::furnished());
        let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        let grid = &s.voxels.as_ref().unwrap().grid;
        let seg = segment(&s.splats, grid, &SegmentParams::default());
        for label in ["backpack", "duffel"] {
            let thing = f.objects.iter().find(|o| o.label == label).unwrap();
            let hits = seg
                .objects
                .iter()
                .filter(|g| iou(&g.bounds, &thing.bounds) > 0.4)
                .count();
            assert_eq!(
                hits,
                1,
                "{label}: {:?}",
                seg.objects.iter().map(|o| o.bounds).collect::<Vec<_>>()
            );
        }
        let lump = [-0.83, 0.48, 1.30];
        assert!(
            !seg.objects
                .iter()
                .any(|o| (0..3).all(|k| o.bounds.min[k] <= lump[k] && lump[k] <= o.bounds.max[k])),
            "the duvet lump became an object"
        );
        // Everything on the floor is still found.
        for o in f
            .objects
            .iter()
            .filter(|o| o.movable && o.bounds.min[1] < 0.05)
        {
            assert!(
                seg.objects.iter().any(|g| iou(&g.bounds, &o.bounds) > 0.25),
                "{} lost",
                o.label
            );
        }
    }

    #[test]
    fn device_scene_labels_mark_structure() {
        // ARKit calls the backpack's surfaces "door": then it is structure.
        let f = fixture::desk(DeskOptions::furnished());
        let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        let backpack = f.objects.iter().find(|o| o.label == "backpack").unwrap();
        let inside = |p: [f32; 3]| {
            (0..3).all(|k| backpack.bounds.min[k] <= p[k] && p[k] <= backpack.bounds.max[k])
        };
        let labels = crate::semantic::SemanticPoints {
            points: s
                .splats
                .positions
                .iter()
                .filter(|p| inside(**p))
                .map(|p| (*p, crate::semantic::DOOR))
                .collect(),
        };
        let found = |sem: Option<&crate::semantic::SemanticPoints>| {
            let mut t = s.clone();
            t.segment_objects_with(&SegmentParams::default(), sem)
                .unwrap();
            t.objects
                .iter()
                .any(|o| iou(&o.bounds.into(), &backpack.bounds) > 0.4)
        };
        assert!(found(None));
        assert!(!found(Some(&labels)));
    }

    #[test]
    fn floor_under_a_sock_stays_floor() {
        let f = fixture::desk(DeskOptions::cluttered());
        let mut s = Scene::from_source(f.splats_source, f.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        let grid = &s.voxels.as_ref().unwrap().grid;
        let seg = segment(&s.splats, grid, &SegmentParams::default());
        let mut statics = grid.clone();
        for o in &seg.objects {
            for &k in &o.voxels {
                statics.set(k, false);
            }
        }
        // Under the middle of the striped sock there must still be a floor.
        let hit = statics
            .raycast([0.32, 0.5, 0.31], [0.0, -1.0, 0.0], 1.0)
            .expect("floor under the sock");
        let y = 0.5 - hit.t;
        assert!(y.abs() < 0.02, "floor at {y}");
        // And the sock voxels are gone from the static field.
        let before = 0.5
            - grid
                .raycast([0.32, 0.5, 0.31], [0.0, -1.0, 0.0], 1.0)
                .unwrap()
                .t;
        assert!(
            before > y + 0.005,
            "sock was not above the floor ({before} vs {y})"
        );
    }

    #[test]
    fn phone_scan_of_a_messy_room_finds_the_socks() {
        // The full phone path: synthetic LiDAR frames → fusion → twin → segments.
        let f = fixture::desk(DeskOptions::cluttered());
        let truth = Scene::from_source(f.splats_source, f.gravity).unwrap();
        let cap = fixture::scan(&truth.splats, 48, 1.0);
        let mut map = crate::fuse::SurfelMap::new(crate::fuse::FuseParams::default());
        for fr in &cap.frames {
            map.integrate(fr).unwrap();
        }
        map.flush();
        let mut s = Scene::from_source(map.to_splats(), cap.gravity).unwrap();
        s.bake_voxels(VoxelizeParams::default()).unwrap();
        s.segment_objects(&SegmentParams::default()).unwrap();
        let count = |label: &str| s.objects.iter().filter(|o| o.label == label).count();
        assert_eq!(
            count("fabric"),
            2,
            "both socks: {:?}",
            s.objects.iter().map(|o| &o.label).collect::<Vec<_>>()
        );
        assert_eq!(count("ball"), 1);
        for o in &s.objects {
            let tall = o.bounds.max[1] - o.bounds.min[1];
            assert!(
                !(o.bounds.min[1] < 0.05 && tall > 0.3),
                "a desk leg became object #{}: {:?}",
                o.id,
                o.bounds
            );
        }
        // Each sock is near where it really is.
        for o in f.objects.iter().filter(|o| o.label == "sock") {
            let c = [0, 1, 2].map(|i| 0.5 * (o.bounds.min[i] + o.bounds.max[i]));
            assert!(
                s.objects
                    .iter()
                    .any(|g| g.label == "fabric" && g.bounds.contains(c)),
                "no fabric segment at sock centre {c:?}"
            );
        }
    }
}
