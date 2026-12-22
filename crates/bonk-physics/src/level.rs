//! Flat surfaces, flat again.
//!
//! Voxels are 2 cm. A floor or a table top whose height falls between two
//! layers comes out of a scan as a patchwork of both, with pinholes, and every
//! step stops whatever slides over it: a block that should have gone 25 cm
//! went 2. So each large surface that lies within two layers gets one height,
//! the one most of it has. That moves no part of it by more than a voxel,
//! which is as well as the grid knows it anyway.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use bonk_scene::VoxelGrid;

/// Smaller patches keep their steps (columns of 2 cm: 0.15 m²).
const MIN_COLUMNS: usize = 375;
/// Holes and bumps in a surface up to this many columns are taken for noise.
const SPECK: usize = 12;

type Column = (i32, i32);

/// The columns that `near` connects to each other (diagonals too).
fn patches(columns: &BTreeSet<Column>) -> Vec<Vec<Column>> {
    let mut left = columns.clone();
    let mut out = Vec::new();
    while let Some(first) = left.pop_first() {
        let mut patch = vec![first];
        let mut i = 0;
        while i < patch.len() {
            let (x, z) = patch[i];
            for dx in -1..=1 {
                for dz in -1..=1 {
                    if left.remove(&(x + dx, z + dz)) {
                        patch.push((x + dx, z + dz));
                    }
                }
            }
            i += 1;
        }
        out.push(patch);
    }
    out
}

/// Give the flat surfaces of `solid` one height each, and set the loose
/// `things` (their voxels) down on them.
pub(crate) fn flatten(solid: &mut VoxelGrid, things: &mut [Vec<[i32; 3]>]) {
    // What faces up, with room above it, by layer.
    let mut layers: BTreeMap<i32, BTreeSet<Column>> = BTreeMap::new();
    for k in solid.occupied() {
        if !solid.get([k[0], k[1] + 1, k[2]]) && !solid.get([k[0], k[1] + 2, k[2]]) {
            layers.entry(k[1]).or_default().insert((k[0], k[2]));
        }
    }
    let none = BTreeSet::new();
    let mut found: Vec<(i32, Vec<Column>)> = Vec::new();
    for (&y, here) in &layers {
        // (A pair whose lower layer is empty is covered by the pair below.)
        let both: BTreeSet<Column> = here
            .union(layers.get(&(y + 1)).unwrap_or(&none))
            .copied()
            .collect();
        found.extend(
            patches(&both)
                .into_iter()
                .filter(|p| p.len() >= MIN_COLUMNS)
                .map(|p| (y, p)),
        );
    }
    found.sort_by_key(|(y, p)| (std::cmp::Reverse(p.len()), *y, p[0]));

    // By column, the heights things may stand at.
    let mut heights: HashMap<Column, Vec<i32>> = HashMap::new();
    for (low, patch) in found {
        // Without what a larger surface, one layer off, already took.
        let patch: BTreeSet<Column> = patch
            .into_iter()
            .filter(|c| {
                heights
                    .get(c)
                    .is_none_or(|h| h.iter().all(|h| (h - low).abs() > 2))
            })
            .collect();
        if patch.len() < MIN_COLUMNS {
            continue;
        }
        let upper = patch
            .iter()
            .filter(|&&(x, z)| solid.get([x, low + 1, z]))
            .count();
        let level = low + i32::from(2 * upper > patch.len());

        // Pinholes and bumps: small patches with the surface all around.
        let (mut lo, mut hi) = ((i32::MAX, i32::MAX), (i32::MIN, i32::MIN));
        for c in &patch {
            lo = (lo.0.min(c.0), lo.1.min(c.1));
            hi = (hi.0.max(c.0), hi.1.max(c.1));
        }
        let gaps: BTreeSet<Column> = (lo.0 - 1..=hi.0 + 1)
            .flat_map(|x| (lo.1 - 1..=hi.1 + 1).map(move |z| (x, z)))
            .filter(|c| !patch.contains(c))
            .collect();
        let mut surface = patch;
        for gap in patches(&gaps) {
            // Taller than a bump: something stands there.
            let noise = gap.len() <= SPECK
                && gap
                    .iter()
                    .all(|&(x, z)| !solid.get([x, low + 3, z]) && !solid.get([x, low + 4, z]));
            if noise {
                surface.extend(gap);
            }
        }
        for &(x, z) in &surface {
            solid.set([x, level, z], true);
            for y in level + 1..=low + 2 {
                solid.set([x, y, z], false);
            }
            heights.entry((x, z)).or_default().push(level);
        }
    }

    for thing in things {
        let Some(lowest) = thing.iter().map(|k| k[1]).min() else {
            continue;
        };
        let level_at = |k: &[i32; 3]| {
            heights
                .get(&(k[0], k[2]))
                .and_then(|h| h.iter().find(|h| (*h + 1 - lowest).abs() <= 2))
        };
        // Sunk into the surface: cut that off, or lift a thing too thin.
        let above: Vec<[i32; 3]> = thing
            .iter()
            .filter(|k| level_at(k).is_none_or(|h| k[1] > *h))
            .copied()
            .collect();
        if 2 * above.len() >= thing.len() {
            *thing = above;
        } else {
            let up = thing
                .iter()
                .filter_map(|k| level_at(k).map(|h| h + 1 - lowest))
                .max()
                .unwrap_or(0);
            thing.iter_mut().for_each(|k| k[1] += up);
        }
        // Left hanging a layer or two above it: let its feet down.
        let lowest = thing.iter().map(|k| k[1]).min().unwrap_or(lowest);
        let feet: Vec<[i32; 3]> = thing
            .iter()
            .filter(|k| k[1] == lowest)
            .filter_map(|k| level_at(k).map(|h| (k, *h)))
            .flat_map(|(k, h)| (h + 1..lowest).map(move |y| [k[0], y, k[2]]))
            .collect();
        thing.extend(feet);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A floor between layers 4 and 5, with pinholes.
    fn patchwork() -> VoxelGrid {
        let mut g = VoxelGrid::new([0.0; 3], 0.02, [40, 30, 40]);
        for x in 0..40 {
            for z in 0..40 {
                let n = (x * 7 + z * 13 + x * z) % 10;
                g.set([x, 4, z], n != 0);
                g.set([x, 5, z], (1..4).contains(&n));
            }
        }
        g
    }

    #[test]
    fn a_patchwork_floor_becomes_flat() {
        let mut g = patchwork();
        // A chair leg on it, and a shelf above: neither is noise.
        for y in 4..20 {
            g.set([20, y, 20], true);
        }
        for x in 0..10 {
            g.set([x, 25, 3], true);
        }
        // One thing sunk into it, one left on a bump.
        let mut things = [
            vec![[10, 4, 10], [10, 5, 10], [10, 6, 10], [10, 7, 10]],
            vec![[30, 6, 30], [30, 7, 30]],
        ];
        flatten(&mut g, &mut things);
        for x in 1..39 {
            for z in 1..39 {
                assert!(g.get([x, 4, z]), "a hole at {x} {z}");
                assert_eq!(g.get([x, 5, z]), (x, z) == (20, 20), "{x} {z}");
            }
        }
        assert!(g.get([20, 19, 20]) && g.get([5, 25, 3]));
        assert_eq!(things[0], [[10, 5, 10], [10, 6, 10], [10, 7, 10]]);
        assert_eq!(things[1], [[30, 6, 30], [30, 7, 30], [30, 5, 30]]);
    }

    #[test]
    fn steps_and_small_things_stay() {
        // Two flat floors 6 cm apart, and a 20 cm box lid two layers up.
        let mut g = VoxelGrid::new([0.0; 3], 0.02, [80, 30, 40]);
        for x in 0..80 {
            for z in 0..40 {
                g.set([x, if x < 40 { 4 } else { 7 }, z], true);
            }
        }
        for x in 10..20 {
            for z in 10..20 {
                for y in 5..7 {
                    g.set([x, y, z], true);
                }
            }
        }
        let before = g.clone();
        flatten(&mut g, &mut []);
        assert!(before.occupied().eq(g.occupied()));
    }
}
