//! Rearranging a scanned room: take a piece of furniture out, fill the floor
//! and wall it hid, put it back somewhere else (or not at all).
//!
//! **Parts.** Furniture in a real room touches: bed, desk, boxes and chair
//! come out as one lump however they are connected in 3D. What tells them
//! apart is height, so the floor plan is split where the top surface steps
//! by more than [`STEP`]; small patches (a lamp on a desk) join the
//! neighbour they share most border with, and so do larger ones that share
//! most of their outline with it (a sofa's back). Some furniture still comes
//! out in pieces: a [`Selection`] is any set of parts, and everything on them
//! goes along.
//!
//! **Named furniture** ([`crate::things`]) needs none of that: each piece the
//! photos name is one part, whatever it touches and however its height
//! varies. Loose things standing on the floor are then not part of it; those
//! on it still go along. Height tells apart only what has no name.
//!
//! **Walls** are upright surfaces reaching [`WALL_TOP`]; they stay. So does a
//! wardrobe that reaches it.
//!
//! **What was behind** was never scanned. It is made up: the surrounding
//! floor or wall colour carried inwards, with the texture of a nearby patch
//! laid over it. Plausible, not measured.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::facing::normal;
use crate::math::{Vec3, add, dot, quat_from_axis_angle, quat_from_to, quat_rotate, sub};
use crate::object::{AabbDto, BACKGROUND};
use crate::segment::thin_axis;
use crate::splat::{Aabb, SplatCloud};
use crate::{BUNDLE_SPZ, ObjectId, Scene, SceneError, SceneObject, spz};

/// Floor-plan cell, metres.
const CELL: f32 = 0.03;
/// Height step between neighbouring cells that parts two pieces.
const STEP: f32 = 0.05;
/// Parts smaller than this (m²) join a neighbour, if they touch one.
const MIN_AREA: f32 = 0.15;
/// A part shares this much of its outline (walls aside) with one neighbour:
/// the back of a sofa, a pillow on a bed. A bedside table shares a third.
const BELONGS: f32 = 0.6;
/// Parts smaller than this that touch nothing are noise.
const NOISE_AREA: f32 = 0.03;
/// Upright surfaces that reach this high are walls.
const WALL_TOP: f32 = 2.0;
/// Lowest top of a piece; below it is rug, cable, floor noise.
const LOW: f32 = 0.12;
/// Air above a surface that separates what hangs there (a lamp over a table),
/// from this height up: a table top over a chair's seat does not hang.
const HANGING_GAP: f32 = 0.35;
const HANGING: f32 = 1.1;
/// A loose thing whose lowest point is under this stands on the floor.
const STANDS: f32 = 0.1;
/// Things nearer the floor than this belong to it.
const FLOOR_SKIN: f32 = 0.03;
/// Spacing of made-up surfels.
const FILL: f32 = 0.01;
/// Cosine from which a splat lies in a wall or floor. One of a trained look
/// says which way its surface faces to within 55°.
const ALIKE: f32 = 0.57;
/// Deepest window recess.
const RECESS: f32 = 0.5;

/// A patch of the floor plan with something of one height on it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Part {
    pub id: u16,
    pub area: f32,
    /// Median height of its top above the floor.
    pub height: f32,
    pub min: Vec3,
    pub max: Vec3,
    /// The named furniture this is ([`BACKGROUND`]: told apart by height).
    pub object: ObjectId,
}

/// An upright plane: `n · (x, z) = d`, `n` pointing into the room.
#[derive(Debug, Clone, Copy)]
struct Wall {
    n: [f32; 2],
    d: f32,
}

impl Wall {
    /// Distance in front of the wall.
    fn front(&self, p: Vec3) -> f32 {
        self.n[0] * p[0] + self.n[1] * p[2] - self.d
    }

    /// Position along the wall.
    fn along(&self, p: Vec3) -> f32 {
        self.n[1] * p[0] - self.n[0] * p[2]
    }

    fn point(&self, along: f32, y: f32) -> Vec3 {
        [
            self.n[0] * self.d + self.n[1] * along,
            y,
            self.n[1] * self.d - self.n[0] * along,
        ]
    }
}

/// The floor plan of a scene.
#[derive(Debug, Clone)]
pub struct Layout {
    pub floor: f32,
    pub parts: Vec<Part>,
    min: [f32; 2],
    dims: [usize; 2],
    /// Part id per cell; 0 = none.
    part_of: Vec<u16>,
    /// Height above the floor of what stands in each cell.
    top: Vec<f32>,
    wall: Vec<bool>,
    walls: Vec<Wall>,
    /// Named furniture, and loose things standing on the floor: neither goes
    /// along with another piece.
    apart: HashSet<ObjectId>,
}

/// Parts and loose objects to move together.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Selection {
    pub parts: Vec<u16>,
    pub objects: Vec<ObjectId>,
}

impl Selection {
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty() && self.objects.is_empty()
    }

    /// Add `other`'s pieces, or take them out if all are in already.
    pub fn toggle(&mut self, other: &Selection) {
        fn flip<T: PartialEq + Copy>(mine: &mut Vec<T>, theirs: &[T], out: bool) {
            mine.retain(|x| !theirs.contains(x));
            if !out {
                mine.extend(theirs);
            }
        }
        let out = other.parts.iter().all(|x| self.parts.contains(x))
            && other.objects.iter().all(|x| self.objects.contains(x));
        flip(&mut self.parts, &other.parts, out);
        flip(&mut self.objects, &other.objects, out);
    }
}

/// A piece taken out of a scene by [`Scene::lift`].
#[derive(Debug, Clone)]
pub struct Piece {
    pub splats: SplatCloud,
    ids: Vec<ObjectId>,
    /// Whether each splat lay in a solid voxel.
    solid: Vec<bool>,
    /// Centres of its voxels.
    voxels: Vec<Vec3>,
    objects: Vec<SceneObject>,
    /// What it turns about: the middle of its bounds, at floor height.
    pub pivot: Vec3,
    /// Made-up surfels left in its place.
    pub filled: usize,
}

impl Layout {
    fn cell(&self, x: f32, z: f32) -> Option<usize> {
        let c = [(x - self.min[0]) / CELL, (z - self.min[1]) / CELL].map(|v| v.floor());
        if c[0] < 0.0 || c[1] < 0.0 {
            return None;
        }
        let c = c.map(|v| v as usize);
        (c[0] < self.dims[0] && c[1] < self.dims[1]).then(|| c[1] * self.dims[0] + c[0])
    }

    fn center(&self, i: usize) -> [f32; 2] {
        [i % self.dims[0], i / self.dims[0]]
            .iter()
            .zip(self.min)
            .map(|(c, m)| m + (*c as f32 + 0.5) * CELL)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_default()
    }

    /// The part standing at `p`, or right beside it.
    pub fn part_at(&self, p: Vec3) -> Option<u16> {
        for r in 0..=2 {
            let r = r as f32 * CELL;
            for (dx, dz) in [(0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)] {
                if let Some(i) = self.cell(p[0] + dx, p[2] + dz)
                    && self.part_of[i] > 0
                    && p[1] - self.floor < self.top[i] + 0.1
                {
                    return Some(self.part_of[i]);
                }
            }
        }
        None
    }

    /// The floor plan of `scene`, which must have its voxels.
    pub fn new(scene: &Scene) -> Result<Layout, SceneError> {
        let s = &scene.splats;
        let b = s.bounds();
        if s.is_empty() || scene.voxels.is_none() {
            return Err(SceneError::Format("nothing scanned to rearrange".into()));
        }
        let min = [b.min[0] - CELL, b.min[2] - CELL];
        let dims = [b.max[0] - min[0], b.max[2] - min[1]].map(|v| (v / CELL) as usize + 2);
        let n = dims[0] * dims[1];
        let mut out = Layout {
            floor: floor_height(s)
                .ok_or_else(|| SceneError::Format("no floor in this scan".into()))?,
            parts: Vec::new(),
            min,
            dims,
            part_of: vec![0; n],
            top: vec![0.0; n],
            wall: vec![false; n],
            walls: Vec::new(),
            apart: HashSet::new(),
        };
        let named = out.named(scene);
        // Per cell: which 5 cm layers hold a surface, which an upright one.
        const LAYER: f32 = 0.05;
        let layers = (3.2 / LAYER) as i32;
        let (mut any, mut upright) = (vec![0u64; n], vec![0u64; n]);
        for i in 0..s.len() {
            let p = s.positions[i];
            let l = ((p[1] - out.floor) / LAYER).floor() as i32;
            if s.opacities[i] < 0.1 || p[1] - out.floor < FLOOR_SKIN || l >= layers {
                continue;
            }
            if let Some(c) = out.cell(p[0], p[2]) {
                any[c] |= 1 << l;
                if thin_axis(s, i)[1].abs() < 0.35 {
                    upright[c] |= 1 << l;
                }
            }
        }
        // Walls: over 3×3 cells (they are never quite plumb), upright
        // surfaces up to WALL_TOP with little missing above table height.
        let near = |v: &[u64], i: usize| neighbours(dims, i, 1).fold(0, |a, j| a | v[j]);
        let high = !0u64 << (1.2 / LAYER) as u32;
        let tall: Vec<bool> = (0..n)
            .map(|i| {
                let u = near(&upright, i);
                (u >> (WALL_TOP / LAYER) as u32) != 0 && (u & high).count_ones() >= 9
            })
            .collect();
        out.wall = (0..n)
            .map(|i| named[i] == BACKGROUND && (tall[i] || neighbours(dims, i, 1).any(|j| tall[j])))
            .collect();
        // What stands in each cell, from the lowest surface up to a gap.
        let gap = (HANGING_GAP / LAYER) as u32;
        let below = (WALL_TOP / LAYER) as u32;
        let last: Vec<i32> = (0..n)
            .map(|i| {
                let bits = any[i] & ((1 << below) - 1);
                if out.wall[i] || bits == 0 {
                    return -1;
                }
                let mut at = bits.trailing_zeros();
                loop {
                    let next = bits & !((2u64 << at) - 1);
                    let to = next.trailing_zeros();
                    if next == 0 || (to - at > gap && to >= (HANGING / LAYER) as u32) {
                        break at as i32;
                    }
                    at = to;
                }
            })
            .collect();
        // Its true height: in 5 cm layers a table top broke into eight.
        let mut top = vec![0.0f32; n];
        for (p, _) in s
            .positions
            .iter()
            .zip(&s.opacities)
            .filter(|(_, o)| **o >= 0.1)
        {
            let h = p[1] - out.floor;
            if let Some(c) = out.cell(p[0], p[2])
                && h >= LOW
                && (h / LAYER).floor() as i32 <= last[c]
            {
                top[c] = top[c].max(h);
            }
        }
        // Close pinholes, then take the noise out.
        for _ in 0..2 {
            let before = top.clone();
            for i in (0..n).filter(|&i| before[i] == 0.0 && !out.wall[i]) {
                let v: Vec<f32> = neighbours(dims, i, 1)
                    .map(|j| before[j])
                    .filter(|t| *t > 0.0)
                    .collect();
                if v.len() >= 5 {
                    top[i] = median(v);
                }
            }
        }
        out.top = (0..n)
            .map(|i| {
                if top[i] == 0.0 {
                    return 0.0;
                }
                median(
                    neighbours(dims, i, 2)
                        .chain([i])
                        .map(|j| top[j])
                        .filter(|t| *t > 0.0)
                        .collect(),
                )
            })
            .collect();
        out.split(&named);
        out.walls = walls(s, &out);
        Ok(out)
    }

    /// Per cell, the named furniture in it (the highest), or the loose thing
    /// standing there on the floor; [`BACKGROUND`] if neither.
    fn named(&mut self, scene: &Scene) -> Vec<ObjectId> {
        let mut out = vec![BACKGROUND; self.top.len()];
        let furniture: HashSet<ObjectId> = scene
            .objects
            .iter()
            .filter(|o| !o.movable && o.joint.is_none() && !o.voxels.is_empty())
            .map(|o| o.id)
            .collect();
        let Some(ids) = scene.object_ids.as_ref().filter(|_| !furniture.is_empty()) else {
            return out;
        };
        let standing = scene
            .objects
            .iter()
            .filter(|o| o.movable && o.bounds.min[1] < self.floor + STANDS);
        self.apart = furniture
            .iter()
            .copied()
            .chain(standing.map(|o| o.id))
            .collect();
        // (is furniture, height) of what each cell shows so far.
        let mut best = vec![(false, 0.0f32); self.top.len()];
        for (i, p) in scene.splats.positions.iter().enumerate() {
            let h = p[1] - self.floor;
            if h < FLOOR_SKIN || scene.splats.opacities[i] < 0.1 || !self.apart.contains(&ids[i]) {
                continue;
            }
            if let Some(c) = self.cell(p[0], p[2]) {
                let this = (furniture.contains(&ids[i]), h);
                if this > best[c] {
                    best[c] = this;
                    out[c] = ids[i];
                }
            }
        }
        out
    }

    /// Named furniture, regions of smooth height, and the small ones of
    /// those merged into neighbours.
    fn split(&mut self, named: &[ObjectId]) {
        let n = self.top.len();
        let mut region = vec![0u32; n];
        let mut size = vec![0usize];
        // One region each, connected or not.
        let mut object = vec![BACKGROUND];
        let mut region_of: HashMap<ObjectId, u32> = HashMap::new();
        for i in (0..n).filter(|&i| named[i] != BACKGROUND && self.top[i] > 0.0) {
            let id = *region_of.entry(named[i]).or_insert_with(|| {
                size.push(0);
                object.push(named[i]);
                size.len() as u32 - 1
            });
            region[i] = id;
            size[id as usize] += 1;
        }
        for seed in 0..n {
            if self.top[seed] == 0.0 || region[seed] > 0 {
                continue;
            }
            let id = size.len() as u32;
            size.push(0);
            object.push(BACKGROUND);
            region[seed] = id;
            let mut stack = vec![seed];
            while let Some(i) = stack.pop() {
                size[id as usize] += 1;
                for j in sides(self.dims, i) {
                    if self.top[j] > 0.0
                        && region[j] == 0
                        && (self.top[j] - self.top[i]).abs() < STEP
                    {
                        region[j] = id;
                        stack.push(j);
                    }
                }
            }
        }
        let cells = |area: f32| (area / (CELL * CELL)) as usize;
        // Borders between regions, kept up to date while merging.
        let mut border: Vec<HashMap<u32, usize>> = vec![HashMap::new(); size.len()];
        // Outline towards nothing: neither a region nor a wall.
        let mut open = vec![0usize; size.len()];
        for i in 0..n {
            let at_wall = region[i] > 0 && neighbours(self.dims, i, 3).any(|j| self.wall[j]);
            for j in sides(self.dims, i) {
                if region[i] > 0 && region[j] == 0 && !at_wall {
                    open[region[i] as usize] += 1;
                }
                if region[i] > 0 && region[j] > 0 && region[i] != region[j] {
                    *border[region[i] as usize].entry(region[j]).or_default() += 1;
                }
            }
        }
        let mut into: Vec<u32> = (0..size.len() as u32).collect();
        let mut todo: std::collections::BTreeSet<(usize, u32)> =
            (1..size.len()).map(|r| (size[r], r as u32)).collect();
        todo.retain(|(_, r)| object[*r as usize] == BACKGROUND);
        while let Some((_, r)) = todo.pop_first() {
            let Some((&to, &shared)) = border[r as usize]
                .iter()
                .max_by_key(|(id, len)| (**len, std::cmp::Reverse(**id)))
            else {
                continue;
            };
            let outline = open[r as usize] + border[r as usize].values().sum::<usize>();
            if size[r as usize] >= cells(MIN_AREA) && (shared as f32) < BELONGS * outline as f32 {
                continue;
            }
            todo.remove(&(size[to as usize], to));
            into[r as usize] = to;
            size[to as usize] += size[r as usize];
            open[to as usize] += open[r as usize];
            for (x, len) in std::mem::take(&mut border[r as usize]) {
                border[x as usize].remove(&r);
                if x != to {
                    *border[x as usize].entry(to).or_default() += len;
                    *border[to as usize].entry(x).or_default() += len;
                    if object[x as usize] == BACKGROUND {
                        todo.insert((size[x as usize], x)); // shares more with `to` now
                    }
                }
            }
            if object[to as usize] == BACKGROUND {
                todo.insert((size[to as usize], to));
            }
        }
        let root = |mut r: u32| {
            while into[r as usize] != r {
                r = into[r as usize];
            }
            r
        };
        let mut members: std::collections::BTreeMap<u32, Vec<usize>> = Default::default();
        for i in (0..n).filter(|&i| region[i] > 0) {
            members.entry(root(region[i])).or_default().push(i);
        }
        for (r, cells_of) in members {
            let area = cells_of.len() as f32 * CELL * CELL;
            if area < NOISE_AREA || self.parts.len() >= u16::MAX as usize {
                continue;
            }
            let id = self.parts.len() as u16 + 1;
            let mut b = Aabb::EMPTY;
            for &i in &cells_of {
                self.part_of[i] = id;
                let [x, z] = self.center(i);
                b.grow([x, self.floor, z]);
                b.grow([x, self.floor + self.top[i], z]);
            }
            self.parts.push(Part {
                id,
                area,
                height: median(cells_of.iter().map(|&i| self.top[i]).collect()),
                min: b.min,
                max: b.max,
                object: object[r as usize],
            });
        }
    }

    /// Which splats of `scene` go with `sel`. An object goes whole or stays
    /// whole, whichever most of it does.
    pub fn members(&self, scene: &Scene, sel: &Selection) -> Vec<bool> {
        let s = &scene.splats;
        let chosen = |i: usize| self.part_of[i] > 0 && sel.parts.contains(&self.part_of[i]);
        // Beside a wall, cells belong to the wall; what stands in front of
        // its plane there is the back of the piece.
        let mut beside: HashMap<usize, f32> = HashMap::new();
        // Its own edge, spilling into cells that are nobody's.
        let mut edge: HashMap<usize, f32> = HashMap::new();
        for i in (0..self.top.len()).filter(|&i| chosen(i)) {
            for (r, of_wall, to) in [(5, true, &mut beside), (2, false, &mut edge)] {
                for j in neighbours(self.dims, i, r) {
                    if self.part_of[j] == 0 && self.wall[j] == of_wall {
                        let t = to.entry(j).or_default();
                        *t = t.max(self.top[i]);
                    }
                }
            }
        }
        let id = |i: usize| scene.object_ids.as_ref().map_or(BACKGROUND, |ids| ids[i]);
        let mut out: Vec<bool> = (0..s.len())
            .map(|i| {
                let p = s.positions[i];
                let h = p[1] - self.floor;
                let Some(c) = self.cell(p[0], p[2]) else {
                    return false;
                };
                // Down there only what stands up is not floor.
                if h < FLOOR_SKIN && (h < -FLOOR_SKIN || thin_axis(s, i)[1].abs() > 0.7) {
                    return false;
                }
                if let Some(top) = edge.get(&c) {
                    return h > FLOOR_SKIN && h < top + 0.05;
                }
                if chosen(c) {
                    // The smoothed top can cut into an edge: a little slack.
                    let top = neighbours(self.dims, c, 1)
                        .filter(|&j| chosen(j))
                        .fold(self.top[c], |a, j| a.max(self.top[j]));
                    return h < top + 0.12;
                }
                beside.get(&c).is_some_and(|top| {
                    h < top + 0.05
                        && self
                            .walls
                            .iter()
                            .map(|w| w.front(p))
                            .filter(|d| d.abs() < 0.3)
                            .min_by(|a, b| a.abs().total_cmp(&b.abs()))
                            .is_some_and(|d| d > 0.04)
                })
            })
            .collect();
        let own: Vec<ObjectId> = self
            .parts
            .iter()
            .filter(|p| p.object != BACKGROUND && sel.parts.contains(&p.id))
            .map(|p| p.object)
            .collect();
        let mut votes: HashMap<ObjectId, (usize, usize)> = HashMap::new();
        for (i, m) in out.iter().enumerate() {
            let v = votes.entry(id(i)).or_default();
            v.0 += usize::from(*m);
            v.1 += 1;
        }
        for (i, m) in out.iter_mut().enumerate() {
            let o = id(i);
            if o != BACKGROUND {
                let (yes, all) = votes[&o];
                *m = sel.objects.contains(&o)
                    || own.contains(&o)
                    || (2 * yes > all && !self.apart.contains(&o));
            }
        }
        out
    }
}

impl Layout {
    /// Surfels of the floor and walls right where the piece touches them.
    /// They blend both colours, so they are neither's: left behind they draw
    /// its outline. They go, and the fill takes their place.
    fn seam(&self, s: &SplatCloud, member: &[bool]) -> Vec<bool> {
        const TOUCH: f32 = 0.06;
        // Where on the floor (key 0) and on each wall it touches.
        let spot = |plane: usize, p: Vec3| -> (usize, i32, i32) {
            let (a, b) = match plane {
                0 => (p[0], p[2]),
                w => (self.walls[w - 1].along(p), p[1]),
            };
            (plane, (a / 0.02).floor() as i32, (b / 0.02).floor() as i32)
        };
        let off = |plane: usize, p: Vec3| match plane {
            0 => p[1] - self.floor,
            w => self.walls[w - 1].front(p),
        };
        let mut touched: HashSet<(usize, i32, i32)> = HashSet::new();
        for (p, _) in s.positions.iter().zip(member).filter(|(_, m)| **m) {
            for plane in 0..=self.walls.len() {
                if off(plane, *p).abs() < TOUCH {
                    let (w, a, b) = spot(plane, *p);
                    for da in -1..=1 {
                        touched.extend((-1..=1).map(|db| (w, a + da, b + db)));
                    }
                }
            }
        }
        s.positions
            .iter()
            .zip(member)
            .map(|(p, m)| {
                !m && (0..=self.walls.len())
                    .any(|w| off(w, *p).abs() < TOUCH && touched.contains(&spot(w, *p)))
            })
            .collect()
    }
}

impl Scene {
    /// What a ray meets first, as something to select: the loose object, or
    /// the part of the furniture. `None` for floor, wall and air.
    pub fn pick_piece(&self, layout: &Layout, origin: Vec3, dir: Vec3) -> Option<Selection> {
        let grid = &self.voxels.as_ref()?.grid;
        let d = crate::math::normalize(dir);
        let hit = grid.raycast(origin, d, 100.0)?;
        // Just inside the voxel that was hit.
        let p = add(origin, crate::math::scale(d, hit.t + 0.1 * grid.voxel_size));
        let k = grid.key_of(p);
        if let Some(o) = self
            .objects
            .iter()
            .find(|o| o.movable && o.voxels.contains(&k))
        {
            return Some(Selection {
                parts: vec![],
                objects: vec![o.id],
            });
        }
        if p[1] - layout.floor < FLOOR_SKIN {
            return None;
        }
        // Named furniture is what it is, wherever on it you tap.
        let named = |id: ObjectId| {
            let part = layout.parts.iter().find(|p| p.object == id);
            part.filter(|_| id != BACKGROUND).map(|p| p.id)
        };
        self.objects
            .iter()
            .find(|o| !o.movable && o.voxels.contains(&k))
            .and_then(|o| named(o.id))
            .or_else(|| layout.part_at(p))
            .map(|id| Selection {
                parts: vec![id],
                objects: vec![],
            })
    }

    /// Take the selection out of the scene, with all that rests on it, and
    /// fill in the floor and walls it hid. [`Scene::place`] puts it back;
    /// dropping the piece deletes it. [`Scene::restamp`] when done.
    pub fn lift(&mut self, layout: &Layout, sel: &Selection) -> Result<Piece, SceneError> {
        let member = layout.members(self, sel);
        if !member.contains(&true) {
            return Err(SceneError::Format("nothing selected".into()));
        }
        let seam = layout.seam(&self.splats, &member);
        let ids = self
            .object_ids
            .clone()
            .unwrap_or_else(|| vec![BACKGROUND; self.splats.len()]);
        let gone: HashSet<ObjectId> = ids
            .iter()
            .zip(&member)
            .filter(|(id, m)| **m && **id != BACKGROUND)
            .map(|(id, _)| *id)
            .collect();
        let v = self
            .voxels
            .as_mut()
            .ok_or_else(|| SceneError::Format("bake voxels first".into()))?;
        let grid = &mut v.grid;
        let mut keep: HashSet<[i32; 3]> = HashSet::new();
        let mut take: HashSet<[i32; 3]> = HashSet::new();
        for (i, p) in self.splats.positions.iter().enumerate() {
            if member[i] || seam[i] {
                &mut take
            } else {
                &mut keep
            }
            .insert(grid.key_of(*p));
        }
        let (objects, stay): (Vec<_>, Vec<_>) = std::mem::take(&mut self.objects)
            .into_iter()
            .partition(|o| gone.contains(&o.id));
        self.objects = stay;
        take.extend(objects.iter().flat_map(|o| o.voxels.iter().copied()));
        let select = |want: &dyn Fn(usize) -> bool| -> (SplatCloud, Vec<ObjectId>) {
            (
                self.splats.retain(want),
                (0..ids.len())
                    .filter(|&i| want(i))
                    .map(|i| ids[i])
                    .collect(),
            )
        };
        let (splats, piece_ids) = select(&|i| member[i]);
        let (mut rest, mut rest_ids) = select(&|i| !member[i] && !seam[i]);
        let solid = splats
            .positions
            .iter()
            .map(|p| grid.get(grid.key_of(*p)))
            .collect();
        // Also the voxels next to it that only its surfels' edges filled.
        // They go along, less the skin of floor and wall it touched.
        let mut voxels = Vec::new();
        for &[x, y, z] in &take {
            for d in 0..27 {
                let k = [x + d % 3 - 1, y + d / 3 % 3 - 1, z + d / 9 - 1];
                if !keep.contains(&k) && grid.get(k) {
                    grid.set(k, false);
                    let p = grid.center_of(k);
                    if p[1] - layout.floor > FLOOR_SKIN
                        && layout.walls.iter().all(|w| w.front(p).abs() > FLOOR_SKIN)
                    {
                        voxels.push(p);
                    }
                }
            }
        }
        let b = splats.bounds();
        let pivot = [b.center()[0], layout.floor, b.center()[2]];

        let fill = fill_behind(&rest, layout, sel, &splats);
        for p in &fill.positions {
            grid.set(grid.key_of(*p), true);
        }
        // Only what is new needs rounding to the bundle's precision.
        if !fill.is_empty() {
            rest.append_lower_degree(&spz::quantize(&fill, BUNDLE_SPZ)?);
        }
        rest_ids.resize(rest.len(), BACKGROUND);
        self.splats = rest;
        self.object_ids = Some(rest_ids);
        Ok(Piece {
            splats,
            ids: piece_ids,
            solid,
            voxels,
            objects,
            pivot,
            filled: fill.len(),
        })
    }

    /// Put a lifted piece down, moved by `(dx, dz)` and turned by `yaw`
    /// (radians, anticlockwise from above) about its [`Piece::pivot`].
    pub fn place(
        &mut self,
        mut piece: Piece,
        [dx, dz]: [f32; 2],
        yaw: f32,
    ) -> Result<(), SceneError> {
        let q = quat_from_axis_angle([0.0, 1.0, 0.0], yaw);
        let to = add(piece.pivot, [dx, 0.0, dz]);
        let shift = sub(to, quat_rotate(q, piece.pivot));
        let moved = |p: Vec3| add(quat_rotate(q, p), shift);
        piece.splats.transform(q, shift);
        let v = self
            .voxels
            .as_mut()
            .ok_or_else(|| SceneError::Format("bake voxels first".into()))?;
        for p in piece.voxels {
            v.grid.set(v.grid.key_of(moved(p)), true);
        }
        let mut of_object: HashMap<ObjectId, (HashSet<[i32; 3]>, Aabb)> = HashMap::new();
        for i in 0..piece.splats.len() {
            let p = piece.splats.positions[i];
            let k = v.grid.key_of(p);
            if piece.solid[i] {
                v.grid.set(k, true);
            }
            if piece.ids[i] != BACKGROUND {
                let e = of_object
                    .entry(piece.ids[i])
                    .or_insert_with(|| (HashSet::new(), Aabb::EMPTY));
                e.1.grow(p);
                if v.grid.get(k) {
                    e.0.insert(k);
                }
            }
        }
        for mut o in piece.objects {
            if let Some((voxels, b)) = of_object.remove(&o.id) {
                let mut voxels: Vec<_> = voxels.into_iter().collect();
                voxels.sort_unstable();
                o.voxels = voxels;
                o.bounds = AabbDto {
                    min: b.min,
                    max: b.max,
                };
            }
            if let Some(j) = &mut o.joint {
                j.center = moved(j.center);
                j.out = quat_rotate(q, j.out);
            }
            self.objects.push(o);
        }
        self.objects.sort_by_key(|o| o.id);
        self.splats
            .append_lower_degree(&spz::quantize(&piece.splats, BUNDLE_SPZ)?);
        self.object_ids
            .get_or_insert_with(Vec::new)
            .extend(piece.ids);
        Ok(())
    }

    /// After [`Scene::lift`] and [`Scene::place`]: the voxel field was edited
    /// along with the splats, so it is theirs again. Until then the scene is
    /// refused as out of step. (Apart, because it takes a second on a big
    /// scan and once is enough.)
    pub fn restamp(&mut self) -> Result<(), SceneError> {
        let digest = self.splat_digest()?;
        if let Some(v) = &mut self.voxels {
            v.derived_from = digest;
        }
        Ok(())
    }
}

/// Cells within `r` of `i` (Chebyshev), without `i`.
fn neighbours(dims: [usize; 2], i: usize, r: i32) -> impl Iterator<Item = usize> {
    let (x, z) = ((i % dims[0]) as i32, (i / dims[0]) as i32);
    let (w, h) = (dims[0] as i32, dims[1] as i32);
    ((z - r).max(0)..=(z + r).min(h - 1)).flat_map(move |b| {
        ((x - r).max(0)..=(x + r).min(w - 1))
            .filter(move |&a| (a, b) != (x, z))
            .map(move |a| (b * w + a) as usize)
    })
}

/// The up to four cells sharing a side with `i`.
fn sides(dims: [usize; 2], i: usize) -> impl Iterator<Item = usize> {
    let (x, z) = (i % dims[0], i / dims[0]);
    [
        (x > 0).then(|| i - 1),
        (x + 1 < dims[0]).then_some(i + 1),
        (z > 0).then(|| i - dims[0]),
        (z + 1 < dims[1]).then_some(i + dims[0]),
    ]
    .into_iter()
    .flatten()
}

fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f32::total_cmp).1
}

/// The lowest level that covers a third of the largest one: a bed may be
/// larger than what shows of the floor.
fn floor_height(s: &SplatCloud) -> Option<f32> {
    const BAND: f32 = 0.04;
    let mut bands: std::collections::BTreeMap<i32, HashSet<[i32; 2]>> = Default::default();
    for i in 0..s.len() {
        if s.opacities[i] > 0.1 && thin_axis(s, i)[1].abs() > 0.8 {
            let p = s.positions[i];
            bands
                .entry((p[1] / BAND).floor() as i32)
                .or_default()
                .insert([p[0], p[2]].map(|v| (v / BAND).floor() as i32));
        }
    }
    let most = bands.values().map(HashSet::len).max()?;
    let area = |b: i32| bands.get(&b).map_or(0, HashSet::len);
    let low = *bands.iter().find(|(_, c)| 3 * c.len() > most)?.0;
    let band = if area(low + 1) > area(low) {
        low + 1
    } else {
        low
    };
    let ys: Vec<f32> = (0..s.len())
        .filter(|&i| thin_axis(s, i)[1].abs() > 0.8)
        .map(|i| s.positions[i][1])
        .filter(|y| (y / BAND - band as f32 - 0.5).abs() < 1.0)
        .collect();
    Some(median(ys))
}

/// The planes of the walls, largest first.
fn walls(s: &SplatCloud, l: &Layout) -> Vec<Wall> {
    let mut left: Vec<(Vec3, [f32; 2])> = (0..s.len())
        .filter_map(|i| {
            let (p, n) = (s.positions[i], thin_axis(s, i));
            let len = n[0].hypot(n[2]);
            (n[1].abs() < 0.35 && l.wall[l.cell(p[0], p[2])?])
                .then_some((p, [n[0] / len, n[2] / len]))
        })
        .collect();
    let mut out = Vec::new();
    while out.len() < 12 {
        // Surface (5 cm patches) per facing (6°, either side) and offset (4 cm).
        let mut bins: HashMap<(i32, i32), HashSet<[i32; 3]>> = HashMap::new();
        let key = |p: Vec3, n: [f32; 2]| {
            let a = n[1].atan2(n[0]).rem_euclid(std::f32::consts::PI);
            let a = (a.to_degrees() / 6.0).floor();
            let mid = ((a + 0.5) * 6.0).to_radians();
            let d = mid.cos() * p[0] + mid.sin() * p[2];
            (a as i32, (d / 0.04).floor() as i32)
        };
        for (p, n) in &left {
            bins.entry(key(*p, *n))
                .or_default()
                .insert(p.map(|v| (v / 0.05).floor() as i32));
        }
        let Some((best, cells)) = bins
            .into_iter()
            .max_by_key(|(k, c)| (c.len(), std::cmp::Reverse(*k)))
        else {
            break;
        };
        if (cells.len() as f32) * 0.0025 < 0.4 {
            break;
        }
        // The side most of it was seen from is the room.
        let own: Vec<_> = left.iter().filter(|(p, n)| key(*p, *n) == best).collect();
        let mid = ((best.0 as f32 + 0.5) * 6.0).to_radians();
        let mut n = [mid.cos(), mid.sin()];
        let seen: f32 = own
            .iter()
            .map(|(_, m)| (m[0] * n[0] + m[1] * n[1]).signum())
            .sum();
        if seen < 0.0 {
            n = n.map(|v| -v);
        }
        let mut w = Wall { n, d: 0.0 };
        w.d = median(own.iter().map(|(p, _)| w.front(*p)).collect());
        // Fit the line to all points near it: averaged normals were a degree
        // out, 3 cm at the end of a wall.
        for reach in [0.10, 0.06, 0.04] {
            let near: Vec<Vec3> = left
                .iter()
                .map(|(p, _)| *p)
                .filter(|p| w.front(*p).abs() < reach)
                .collect();
            let k = near.len() as f32;
            let (mut a0, mut f0) = (0.0, 0.0);
            for p in &near {
                a0 += w.along(*p) / k;
                f0 += w.front(*p) / k;
            }
            let (mut aa, mut af) = (0.0, 0.0);
            for p in &near {
                let a = w.along(*p) - a0;
                aa += a * a;
                af += a * (w.front(*p) - f0);
            }
            let slope = if aa > 0.0 { af / aa } else { 0.0 };
            let at = w.point(a0, 0.0);
            let at = [at[0] + w.n[0] * f0, at[2] + w.n[1] * f0];
            // `along` runs in direction (n1, -n0).
            let m = [w.n[0] - slope * w.n[1], w.n[1] + slope * w.n[0]];
            let len = m[0].hypot(m[1]);
            w.n = [m[0] / len, m[1] / len];
            w.d = w.n[0] * at[0] + w.n[1] * at[1];
        }
        left.retain(|(p, _)| w.front(*p).abs() > 0.08);
        out.push(w);
    }
    out
}

/// Surfels for the floor and walls that were hidden by `sel`.
fn fill_behind(rest: &SplatCloud, l: &Layout, sel: &Selection, piece: &SplatCloud) -> SplatCloud {
    let mut out = SplatCloud::default();
    // The footprint: the parts, or for a loose object its own shadow.
    let mut foot: HashMap<usize, f32> = HashMap::new();
    for p in &piece.positions {
        if let Some(c) = l.cell(p[0], p[2]) {
            let t = foot.entry(c).or_default();
            *t = t.max(p[1] - l.floor);
        }
    }
    for i in (0..l.top.len()).filter(|&i| sel.parts.contains(&l.part_of[i]) && l.part_of[i] > 0) {
        let t = foot.entry(i).or_default();
        *t = t.max(l.top[i]);
    }
    // What of it stood on the floor (not a mug on a table that stays).
    let low = piece
        .positions
        .iter()
        .map(|p| p[1] - l.floor)
        .fold(f32::MAX, f32::min);
    let mut spread: HashSet<usize> = HashSet::new();
    if low < 0.25 || !sel.parts.is_empty() {
        for &i in foot.keys() {
            spread.insert(i);
            spread.extend(neighbours(l.dims, i, 2));
        }
    }
    let in_room = |p: Vec3| {
        // Not beyond a wall this piece stands at.
        l.walls.iter().all(|w| {
            let d = w.front(p);
            !(-0.4..0.0).contains(&d)
        })
    };
    let floor_cells: Vec<[f32; 2]> = spread
        .iter()
        .map(|&i| l.center(i))
        .filter(|[x, z]| in_room([*x, l.floor, *z]))
        .collect();
    let up = [0.0, 1.0, 0.0];
    patch(
        &mut out,
        rest,
        up,
        |p| [p[0], p[2], p[1] - l.floor],
        |a, b, h| [a, l.floor + h, b],
        0.05,
        &floor_cells,
        |a, b| in_room([a, l.floor, b]),
        0.0,
    );
    for w in &l.walls {
        // Columns of the wall with some of the piece within reach of it.
        let mut column: HashMap<i32, f32> = HashMap::new();
        for (&i, &t) in &foot {
            let [x, z] = l.center(i);
            let p = [x, l.floor, z];
            if (-0.1..0.6).contains(&w.front(p)) {
                let c = (w.along(p) / CELL).floor() as i32;
                for c in c - 1..=c + 1 {
                    let h = column.entry(c).or_default();
                    *h = h.max(t);
                }
            }
        }
        if column.is_empty() {
            continue;
        }
        // Only where the wall is known to run: between its seen ends, and no
        // higher than it is seen to go there (under a sloping roof).
        let mut ends = [f32::MAX, f32::MIN];
        let n = [w.n[0], 0.0, w.n[1]];
        let mut tops: BTreeMap<i32, f32> = BTreeMap::new();
        for (i, p) in rest.positions.iter().enumerate() {
            if w.front(*p).abs() < 0.04 && thin_axis(rest, i)[1].abs() < 0.35 {
                let a = w.along(*p);
                ends = [ends[0].min(a), ends[1].max(a)];
                // Not the side wall in the corner.
                if dot(normal(rest, i), n).abs() > ALIKE {
                    let top = tops.entry((a / CELL).floor() as i32).or_default();
                    *top = top.max(p[1] - l.floor);
                }
            }
        }
        let top = |a: f32| {
            let c = (a / CELL).floor() as i32;
            // The median of the nearest few: one can be a stray.
            let mut near: Vec<_> = tops.range(..=c).rev().take(4).collect();
            near.extend(tops.range(c + 1..).take(4));
            near.sort_by_key(|(k, _)| (**k - c).abs());
            median(near.iter().take(5).map(|(_, t)| **t).collect())
        };
        let mut cells = Vec::new();
        for (&c, &t) in &column {
            let a = (c as f32 + 0.5) * CELL;
            if a < ends[0] || a > ends[1] {
                continue;
            }
            for j in 0..((t + 0.06).min(top(a)) / CELL).ceil() as i32 {
                cells.push([a, (j as f32 + 0.5) * CELL]);
            }
        }
        patch(
            &mut out,
            rest,
            n,
            |p| [w.along(p), p[1] - l.floor, w.front(p)],
            |a, b, h| add(w.point(a, l.floor + b), [w.n[0] * h, 0.0, w.n[1] * h]),
            0.04,
            &cells,
            |a, b| a > ends[0] && a < ends[1] && b > 0.0 && b < top(a),
            RECESS,
        );
    }
    out
}

/// Fill the unseen part of `cells` (in the plane's own two coordinates) on a
/// plane with normal `n`, and what is unseen right around it, which the piece
/// kept from view, as far as the surface goes (`ends`). `flat` maps the world
/// to (a, b, height off the plane), `lift` maps back. Where something facing
/// the same way is seen up to `recess` behind the plane, the plane has an
/// opening: a window.
#[allow(clippy::too_many_arguments)]
fn patch(
    out: &mut SplatCloud,
    rest: &SplatCloud,
    n: Vec3,
    flat: impl Fn(Vec3) -> Vec3,
    lift: impl Fn(f32, f32, f32) -> Vec3,
    thick: f32,
    cells: &[[f32; 2]],
    ends: impl Fn(f32, f32) -> bool,
    recess: f32,
) {
    const SHADOW: f32 = 0.35;
    // How far around the hole to look for its colour and texture.
    const AROUND: f32 = 1.2;
    if cells.is_empty() {
        return;
    }
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for c in cells {
        for a in 0..2 {
            lo[a] = lo[a].min(c[a] - AROUND);
            hi[a] = hi[a].max(c[a] + AROUND);
        }
    }
    let dims = [0, 1].map(|a| ((hi[a] - lo[a]) / FILL) as usize + 1);
    let at = |a: f32, b: f32| -> Option<usize> {
        let c = [(a - lo[0]) / FILL, (b - lo[1]) / FILL].map(|v| v.floor() as i32);
        (c[0] >= 0 && c[1] >= 0 && (c[0] as usize) < dims[0] && (c[1] as usize) < dims[1])
            .then(|| c[1] as usize * dims[0] + c[0] as usize)
    };
    // Seen: mean colour and height per cell.
    let mut sum = vec![[0.0f32; 5]; dims[0] * dims[1]];
    let mut open = vec![false; sum.len()];
    for (i, &p) in rest.positions.iter().enumerate() {
        let [a, b, h] = flat(p);
        if h > thick || h < -thick.max(recess) || rest.opacities[i] < 0.1 {
            continue;
        }
        let facing = dot(normal(rest, i), n);
        if h < -thick {
            if facing > ALIKE
                && let Some(c) = at(a, b)
            {
                open[c] = true;
                neighbours(dims, c, 1).for_each(|j| open[j] = true);
            }
            continue;
        }
        if facing.abs() < ALIKE {
            continue;
        }
        if let Some(c) = at(a, b) {
            let rgb = rest.rgb(i);
            for (s, v) in sum[c].iter_mut().zip([rgb[0], rgb[1], rgb[2], h, 1.0]) {
                *s += v;
            }
        }
    }
    let mut seen: Vec<Option<[f32; 4]>> = sum
        .iter()
        .map(|s| (s[4] > 0.0).then(|| [0, 1, 2, 3].map(|k| s[k] / s[4])))
        .collect();
    if !seen.iter().any(Option::is_some) {
        return; // no floor or wall seen anywhere near: nothing to go by
    }
    // Surfels stand a little apart: close the pinholes between them.
    for _ in 0..2 {
        let before = seen.clone();
        for i in (0..seen.len()).filter(|&i| before[i].is_none()) {
            let near: Vec<[f32; 4]> = neighbours(dims, i, 1).filter_map(|j| before[j]).collect();
            if near.len() >= 4 {
                seen[i] = Some(
                    [0, 1, 2, 3]
                        .map(|k| near.iter().map(|v| v[k]).sum::<f32>() / near.len() as f32),
                );
            }
        }
    }
    for _ in 0..2 {
        let before = open.clone();
        for i in (0..open.len()).filter(|&i| !before[i]) {
            open[i] = neighbours(dims, i, 1).filter(|&j| before[j]).count() >= 3;
        }
    }
    // A window is an area, not a speck of a trained look behind the wall.
    let before = open.clone();
    for i in (0..open.len()).filter(|&i| before[i]) {
        let (mut all, mut of) = (0, 0);
        for j in neighbours(dims, i, 8) {
            all += 1;
            of += usize::from(before[j]);
        }
        open[i] = 5 * of >= 2 * all;
    }
    let mut hole = Vec::new();
    let half = (CELL / FILL / 2.0).ceil() as i32;
    let mut marked = vec![false; seen.len()];
    for c in cells {
        for da in -half..=half {
            for db in -half..=half {
                if let Some(i) = at(c[0] + da as f32 * FILL, c[1] + db as f32 * FILL)
                    && seen[i].is_none()
                    && !open[i]
                    && !std::mem::replace(&mut marked[i], true)
                {
                    hole.push(i);
                }
            }
        }
    }
    let mut ring = hole.clone();
    for _ in 0..(SHADOW / FILL) as usize {
        let mut next = Vec::new();
        for i in ring {
            for j in sides(dims, i) {
                let a = lo[0] + ((j % dims[0]) as f32 + 0.5) * FILL;
                let b = lo[1] + ((j / dims[0]) as f32 + 0.5) * FILL;
                if seen[j].is_none()
                    && !open[j]
                    && ends(a, b)
                    && !std::mem::replace(&mut marked[j], true)
                {
                    next.push(j);
                }
            }
        }
        hole.extend(&next);
        ring = next;
    }
    hole.sort_unstable();
    let made = inpaint(dims, &seen, &hole);
    let rotation = quat_from_to([0.0, 0.0, 1.0], n);
    let scale = [(0.7 * FILL).ln(), (0.7 * FILL).ln(), 0.002f32.ln()];
    for (&i, v) in hole.iter().zip(made) {
        let a = lo[0] + ((i % dims[0]) as f32 + 0.5) * FILL;
        let b = lo[1] + ((i / dims[0]) as f32 + 0.5) * FILL;
        let rgb = [v[0], v[1], v[2]].map(|c| c.clamp(0.0, 1.0));
        out.push(lift(a, b, v[3]), scale, rotation, 0.95, rgb);
    }
}

/// Values for the `hole` cells of a grid: what surrounds it carried inwards,
/// plus the fine texture of the best-fitting seen patch.
fn inpaint(dims: [usize; 2], seen: &[Option<[f32; 4]>], hole: &[usize]) -> Vec<[f32; 4]> {
    let smooth = carry_inwards(dims, seen);
    // Fine texture = a seen cell less its 9×9 neighbourhood.
    let detail = |i: usize| -> Option<[f32; 3]> {
        let v = seen[i]?;
        let (mut m, mut k) = ([0.0; 3], 0.0);
        for j in neighbours(dims, i, 4) {
            if let Some(w) = seen[j] {
                m = [m[0] + w[0], m[1] + w[1], m[2] + w[2]];
                k += 1.0;
            }
        }
        (k > 30.0).then(|| [0, 1, 2].map(|a| v[a] - m[a] / k))
    };
    let detail: Vec<Option<[f32; 3]>> = (0..seen.len()).map(detail).collect();
    // Planks and wallpaper pass, but not the edge of a window frame, and what
    // is next to it.
    let strength = |d: &[f32; 3]| d.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let usual = median(detail.iter().flatten().map(strength).collect());
    let mut plain = detail.clone();
    for (i, d) in detail.iter().enumerate() {
        if d.as_ref().is_some_and(|d| strength(d) > 4.0 * usual) {
            plain[i] = None;
            neighbours(dims, i, 4).for_each(|j| plain[j] = None);
        }
    }
    // Shifts of the hole onto seen cells, best first: the one covering most
    // of what is still bare, a nearer one if equal.
    let shifted = |i: usize, t: [i32; 2]| -> Option<usize> {
        let (x, y) = ((i % dims[0]) as i32 + t[0], (i / dims[0]) as i32 + t[1]);
        (x >= 0 && y >= 0 && (x as usize) < dims[0] && (y as usize) < dims[1])
            .then(|| y as usize * dims[0] + x as usize)
    };
    let mut bare: Vec<usize> = (0..hole.len()).collect();
    let mut out: Vec<[f32; 4]> = hole.iter().map(|&i| smooth[i]).collect();
    for _ in 0..5 {
        if bare.is_empty() {
            break;
        }
        let sample: Vec<usize> = bare.iter().copied().step_by(1 + bare.len() / 400).collect();
        let step = 7;
        let (rx, ry) = (dims[0] as i32 / step, dims[1] as i32 / step);
        let best = (-ry..=ry)
            .flat_map(|y| (-rx..=rx).map(move |x| [x * step, y * step]))
            .map(|t| {
                let hits = sample
                    .iter()
                    .filter(|&&h| shifted(hole[h], t).is_some_and(|j| plain[j].is_some()))
                    .count() as f32;
                let far = (t[0] as f32).hypot(t[1] as f32) * FILL;
                (hits / sample.len() as f32 - 0.05 * far, t)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, t)) = best else { break };
        let before = bare.len();
        bare.retain(|&h| match shifted(hole[h], t).and_then(|j| plain[j]) {
            Some(d) => {
                for a in 0..3 {
                    out[h][a] += d[a];
                }
                false
            }
            None => true,
        });
        if bare.len() == before {
            break;
        }
    }
    out
}

/// Every cell of the grid: seen ones as they are, the rest a smooth blend of
/// what surrounds them (halve the grid until nothing is missing, then refine
/// back up).
fn carry_inwards(dims: [usize; 2], seen: &[Option<[f32; 4]>]) -> Vec<[f32; 4]> {
    if let Some(all) = seen.iter().copied().collect::<Option<Vec<_>>>() {
        return all;
    }
    let half = dims.map(|d| d.div_ceil(2));
    if half == dims {
        return vec![[0.5, 0.5, 0.5, 0.0]; seen.len()]; // one unseen cell
    }
    let mut sum = vec![[0.0f32; 5]; half[0] * half[1]];
    for (i, v) in seen.iter().enumerate() {
        if let Some(v) = v {
            let c = (i / dims[0] / 2) * half[0] + (i % dims[0]) / 2;
            for (s, x) in sum[c].iter_mut().zip([v[0], v[1], v[2], v[3], 1.0]) {
                *s += x;
            }
        }
    }
    let coarse: Vec<Option<[f32; 4]>> = sum
        .iter()
        .map(|s| (s[4] > 0.0).then(|| [0, 1, 2, 3].map(|k| s[k] / s[4])))
        .collect();
    let coarse = carry_inwards(half, &coarse);
    let mut out: Vec<[f32; 4]> = (0..seen.len())
        .map(|i| {
            seen[i].unwrap_or_else(|| {
                // Bilinear from the coarse grid.
                let f = |p: usize, n: usize| {
                    let c = (p as f32 - 0.5) / 2.0;
                    let a = c.floor().max(0.0);
                    let (a, t) = (a as usize, (c - a).clamp(0.0, 1.0));
                    (a.min(n - 1), (a + 1).min(n - 1), t)
                };
                let (x0, x1, tx) = f(i % dims[0], half[0]);
                let (y0, y1, ty) = f(i / dims[0], half[1]);
                [0, 1, 2, 3].map(|k| {
                    let g = |x: usize, y: usize| coarse[y * half[0] + x][k];
                    (g(x0, y0) * (1.0 - tx) + g(x1, y0) * tx) * (1.0 - ty)
                        + (g(x0, y1) * (1.0 - tx) + g(x1, y1) * tx) * ty
                })
            })
        })
        .collect();
    for _ in 0..3 {
        let before = out.clone();
        for i in (0..out.len()).filter(|&i| seen[i].is_none()) {
            let (mut m, mut k) = ([0.0; 4], 0.0);
            for j in sides(dims, i) {
                m = [0, 1, 2, 3].map(|a| m[a] + before[j][a]);
                k += 1.0;
            }
            out[i] = m.map(|v| v / k);
        }
    }
    out
}

#[cfg(test)]
mod tests;
