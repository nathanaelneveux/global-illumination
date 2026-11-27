//! Space the host declared empty (`VoxelGiInput::pages_empty`): one bit per
//! page, in cells of 8³ pages (the engine proves air a cell at a time). It
//! is GI's knowledge, not scene geometry: a change publishes no scene, only
//! this table to the GPU, where strict rays cross a known-empty page as air
//! instead of unknown (`known_empty` in `voxel_path.wgsl`).
use bevy::platform::collections::HashMap;
use bevy::prelude::*;

use super::super::sampling::pcg;

/// Pages per cell edge.
const CELL: i32 = 8;
/// Words a cell's GPU slot takes: its key and occupied flag, its 512 page
/// bits, 64 bits for its 2³-page blocks and 8 for its 4³-page blocks (set
/// when every page in the block is empty), and one word of padding.
pub(crate) const SLOT_WORDS: usize = 4 + 16 + 2 + 1 + 1;
/// Slots the GPU probes at most before deciding a cell is absent.
const MAX_PROBES: u32 = 32;

/// Declared-empty pages, by cell.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct EmptySpace {
    cells: HashMap<IVec3, [u64; 8]>,
}

fn locate(page: IVec3) -> (IVec3, usize) {
    let cell = page.div_euclid(IVec3::splat(CELL));
    let local = page.rem_euclid(IVec3::splat(CELL));
    (cell, (local.x + CELL * (local.y + CELL * local.z)) as usize)
}

/// `hash_voxel` in `voxel_traversal.wgsl`.
fn hash_cell(cell: IVec3) -> u32 {
    pcg(pcg(pcg(cell.x as u32) ^ cell.y as u32) ^ cell.z as u32)
}

impl EmptySpace {
    pub(crate) fn contains(&self, page: IVec3) -> bool {
        let (cell, bit) = locate(page);
        self.cells
            .get(&cell)
            .is_some_and(|mask| mask[bit / 64] & (1 << (bit % 64)) != 0)
    }

    /// Sets (`empty`, where `settable`) or clears every page in the
    /// inclusive box; whether anything changed.
    pub(crate) fn set_box(
        &mut self,
        min: IVec3,
        max: IVec3,
        empty: bool,
        settable: impl Fn(IVec3) -> bool,
    ) -> bool {
        let mut changed = false;
        for z in min.z..=max.z {
            for y in min.y..=max.y {
                for x in min.x..=max.x {
                    let page = IVec3::new(x, y, z);
                    if !empty || settable(page) {
                        changed |= self.set(page, empty);
                    }
                }
            }
        }
        changed
    }

    pub(crate) fn set(&mut self, page: IVec3, empty: bool) -> bool {
        let (cell, bit) = locate(page);
        let word = 1u64 << (bit % 64);
        if empty {
            let mask = self.cells.entry(cell).or_default();
            let changed = mask[bit / 64] & word == 0;
            mask[bit / 64] |= word;
            changed
        } else if let Some(mask) = self.cells.get_mut(&cell) {
            let changed = mask[bit / 64] & word != 0;
            mask[bit / 64] &= !word;
            if mask.iter().all(|&w| w == 0) {
                self.cells.remove(&cell);
            }
            changed
        } else {
            false
        }
    }

    /// Inclusive bounds of the empty pages, in 16³ regions (the traversal's
    /// units), or None. Exactly the declared pages: a cell's undeclared
    /// pages inside the bounds would be unknown space rays must not enter.
    pub(crate) fn region_bounds(&self) -> Option<(IVec3, IVec3)> {
        let mut bounds: Option<(IVec3, IVec3)> = None;
        for (cell, mask) in &self.cells {
            for (word, bits) in mask.iter().enumerate() {
                let mut bits = *bits;
                while bits != 0 {
                    let bit = word as i32 * 64 + bits.trailing_zeros() as i32;
                    bits &= bits - 1;
                    let local = IVec3::new(bit % CELL, bit / CELL % CELL, bit / (CELL * CELL));
                    let page = *cell * CELL + local;
                    bounds = Some(
                        bounds.map_or((page, page), |(min, max)| (min.min(page), max.max(page))),
                    );
                }
            }
        }
        // A page is 2 regions.
        bounds.map(|(min, max)| (min * 2, max * 2 + 1))
    }

    /// The GPU table: four header words (slot count, probe limit, 0, 0),
    /// then open-addressed slots of `SLOT_WORDS`: cell x, y, z, occupied (2
    /// when every page is empty, so rays cross the cell in one step), the
    /// cell's 512 page bits as 16 little-endian words, then its 2³- and
    /// 4³-page block bits, so rays cross open space in large steps.
    pub(crate) fn gpu_words(&self) -> Vec<u32> {
        if self.cells.is_empty() {
            return vec![0; 4];
        }
        let slots = (self.cells.len() * 2).next_power_of_two();
        let mut words = vec![0u32; 4 + slots * SLOT_WORDS];
        words[0] = slots as u32;
        words[1] = MAX_PROBES.min(slots as u32);
        let mut cells: Vec<_> = self.cells.iter().collect();
        cells.sort_unstable_by_key(|(cell, _)| cell.to_array());
        for (cell, mask) in cells {
            let mut slot = hash_cell(*cell) as usize & (slots - 1);
            while words[4 + slot * SLOT_WORDS + 3] != 0 {
                slot = (slot + 1) & (slots - 1);
            }
            let base = 4 + slot * SLOT_WORDS;
            words[base..base + 3].copy_from_slice(&cell.to_array().map(|c| c as u32));
            words[base + 3] = if mask.iter().all(|&w| w == u64::MAX) {
                2
            } else {
                1
            };
            for (i, bits) in mask.iter().enumerate() {
                words[base + 4 + 2 * i] = *bits as u32;
                words[base + 5 + 2 * i] = (*bits >> 32) as u32;
            }
            let page = |p: IVec3| {
                let bit = (p.x + CELL * (p.y + CELL * p.z)) as usize;
                mask[bit / 64] & (1 << (bit % 64)) != 0
            };
            let block = |corner: IVec3, edge: i32| {
                (0..edge.pow(3)).all(|i| {
                    page(corner + IVec3::new(i % edge, i / edge % edge, i / (edge * edge)))
                })
            };
            let mut pairs = 0u64;
            for i in 0..64 {
                let at = IVec3::new(i % 4, i / 4 % 4, i / 16);
                if block(at * 2, 2) {
                    pairs |= 1 << i;
                }
            }
            let mut quads = 0u32;
            for i in 0..8 {
                let at = IVec3::new(i % 2, i / 2 % 2, i / 4);
                if block(at * 4, 4) {
                    quads |= 1 << i;
                }
            }
            words[base + 20] = pairs as u32;
            words[base + 21] = (pairs >> 32) as u32;
            words[base + 22] = quads;
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_slot(empty: &EmptySpace) -> usize {
        let slots = empty.gpu_words()[0] as usize;
        hash_cell(IVec3::ONE) as usize & (slots - 1)
    }

    #[test]
    fn boxes_set_and_clear_pages_and_the_table_finds_them() {
        let mut empty = EmptySpace::default();
        assert!(empty.set_box(IVec3::new(-9, 0, 3), IVec3::new(-7, 1, 3), true, |_| true));
        assert!(!empty.set_box(IVec3::new(-8, 0, 3), IVec3::new(-8, 0, 3), true, |_| true));
        assert!(empty.contains(IVec3::new(-9, 1, 3)) && empty.contains(IVec3::new(-7, 0, 3)));
        assert!(!empty.contains(IVec3::new(-6, 0, 3)));
        assert!(empty.set(IVec3::new(-9, 1, 3), false));
        assert!(!empty.contains(IVec3::new(-9, 1, 3)));
        // Two cells (x -2 and -1); bounds are the pages', in regions.
        assert_eq!(
            empty.region_bounds(),
            Some((IVec3::new(-18, 0, 6), IVec3::new(-13, 3, 7)))
        );
        // The table answers as the shader reads it.
        let words = empty.gpu_words();
        let slots = words[0] as usize;
        let lookup = |page: IVec3| {
            let (cell, bit) = locate(page);
            let mut slot = hash_cell(cell) as usize & (slots - 1);
            for _ in 0..words[1] {
                let base = 4 + slot * SLOT_WORDS;
                if words[base + 3] == 0 {
                    return false;
                }
                if words[base..base + 3] == cell.to_array().map(|c| c as u32) {
                    return words[base + 4 + bit / 32] >> (bit % 32) & 1 != 0;
                }
                slot = (slot + 1) & (slots - 1);
            }
            false
        };
        for x in -12..-4 {
            for y in -1..3 {
                let page = IVec3::new(x, y, 3);
                assert_eq!(lookup(page), empty.contains(page), "{page}");
            }
        }
        // A cell with every page empty is flagged for one-step crossing.
        let mut full = EmptySpace::default();
        full.set_box(IVec3::splat(8), IVec3::splat(15), true, |_| true);
        assert_eq!(full.gpu_words()[4 + full_slot(&full) * SLOT_WORDS + 3], 2);
        full.set(IVec3::splat(9), false);
        assert_eq!(full.gpu_words()[4 + full_slot(&full) * SLOT_WORDS + 3], 1);
        // Blocks: pages 8..11 in each axis (cell 1's first 4³ block) are
        // all empty; so are its 2³ blocks; clearing one page breaks the
        // 4³ block and that page's 2³ block only.
        let mut blocks = EmptySpace::default();
        blocks.set_box(IVec3::splat(8), IVec3::splat(11), true, |_| true);
        let base = |e: &EmptySpace| 4 + full_slot(e) * SLOT_WORDS;
        let words = blocks.gpu_words();
        assert_eq!(words[base(&blocks) + 22], 1);
        assert_eq!(words[base(&blocks) + 20] & 0b11, 0b11);
        blocks.set(IVec3::splat(8), false);
        let words = blocks.gpu_words();
        assert_eq!(words[base(&blocks) + 22], 0);
        assert_eq!(words[base(&blocks) + 20] & 0b11, 0b10);
        // Clearing the last page of a cell drops it.
        empty.set_box(IVec3::new(-9, 0, 3), IVec3::new(-7, 1, 3), false, |_| true);
        assert_eq!(empty.region_bounds(), None);
        assert_eq!(empty.gpu_words(), [0; 4]);
    }
}
