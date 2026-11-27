//! What GI knows about each page, from the host's declarations alone: the
//! pages it declared with their boundary faces, and the pages it declared
//! empty. Demand ranks undeclared space by what this implies (`Belief`).
use super::{AIR, FACE_OFFSETS, PAGE_EDGE, PageVoxels};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;

/// The face across from `face` (`FACE_OFFSETS` order: +x, -x, +y, -y, +z,
/// -z), the neighbour's face it touches.
pub(crate) const fn opposite(face: usize) -> usize {
    face ^ 1
}

/// What a declared page's boundary holds: per face, whether its outermost
/// voxel layer has air (light crosses there) and whether it has solid (a
/// surface or rock reaches the boundary). Plus whether the page holds any
/// solid at all, and whether it is solid throughout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct PageFaces(u16);

const AIR_BITS: u16 = 0b11_1111;
const SOLID_SHIFT: u16 = 6;
const ANY_SOLID: u16 = 1 << 12;
const ALL_SOLID: u16 = 1 << 13;

impl PageFaces {
    /// A page of air.
    pub(crate) const AIR: Self = Self(AIR_BITS);
    /// A page solid throughout.
    pub(crate) const SOLID: Self = Self((AIR_BITS << SOLID_SHIFT) | ANY_SOLID | ALL_SOLID);

    /// The faces of a page's voxels (`32³`, x fastest).
    pub(crate) fn of(voxels: &PageVoxels) -> Self {
        let materials = match voxels {
            PageVoxels::Uniform(AIR) => return Self::AIR,
            PageVoxels::Uniform(_) => return Self::SOLID,
            PageVoxels::Dense(materials) => materials,
        };
        let edge = PAGE_EDGE as usize;
        let last = edge - 1;
        let index = |x: usize, y: usize, z: usize| x + edge * (y + edge * z);
        let mut bits = 0u16;
        let mut mark = |face: usize, material: u16| {
            bits |= if material == AIR {
                1 << face
            } else {
                1 << (face as u16 + SOLID_SHIFT)
            };
        };
        for a in 0..edge {
            for b in 0..edge {
                mark(0, materials[index(last, a, b)]);
                mark(1, materials[index(0, a, b)]);
                mark(2, materials[index(a, last, b)]);
                mark(3, materials[index(a, 0, b)]);
                mark(4, materials[index(a, b, last)]);
                mark(5, materials[index(a, b, 0)]);
            }
        }
        let any_air = materials.contains(&AIR);
        let any_solid = !any_air || materials.iter().any(|&m| m != AIR);
        if any_solid {
            bits |= ANY_SOLID;
        }
        if !any_air {
            bits |= ALL_SOLID;
        }
        Self(bits)
    }

    /// Light can cross this face: its boundary layer has air.
    pub(crate) fn open(self, face: usize) -> bool {
        self.0 & (1 << face) != 0
    }

    /// A surface reaches this face: its boundary layer has air and solid,
    /// so the neighbour across it probably continues the surface.
    pub(crate) fn crossed(self, face: usize) -> bool {
        self.open(face) && self.0 & (1 << (face as u16 + SOLID_SHIFT)) != 0
    }

    /// The page holds geometry.
    pub(crate) fn any_solid(self) -> bool {
        self.0 & ANY_SOLID != 0
    }

    /// The page is solid throughout: light neither enters nor crosses it.
    pub(crate) fn all_solid(self) -> bool {
        self.0 & ALL_SOLID != 0
    }

    /// Some face lets light in.
    pub(crate) fn any_open(self) -> bool {
        self.0 & AIR_BITS != 0
    }
}

/// Pages the host declared empty: a 512-bit mask per `8³`-page cell.
#[derive(Clone, Debug, Default, PartialEq)]
struct EmptyPages(HashMap<IVec3, [u64; 8]>);

impl EmptyPages {
    fn locate(page: IVec3) -> (IVec3, usize) {
        let cell = page.div_euclid(IVec3::splat(8));
        let local = page.rem_euclid(IVec3::splat(8));
        (cell, (local.x + 8 * (local.y + 8 * local.z)) as usize)
    }

    fn contains(&self, page: IVec3) -> bool {
        let (cell, bit) = Self::locate(page);
        self.0
            .get(&cell)
            .is_some_and(|mask| mask[bit / 64] & (1 << (bit % 64)) != 0)
    }

    /// Sets or clears every page in the inclusive box; whether any changed.
    fn set_box(&mut self, min: IVec3, max: IVec3, empty: bool) -> bool {
        let mut changed = false;
        for z in min.z..=max.z {
            for y in min.y..=max.y {
                for x in min.x..=max.x {
                    let (cell, bit) = Self::locate(IVec3::new(x, y, z));
                    let word = 1u64 << (bit % 64);
                    if empty {
                        let mask = self.0.entry(cell).or_default();
                        changed |= mask[bit / 64] & word == 0;
                        mask[bit / 64] |= word;
                    } else if let Some(mask) = self.0.get_mut(&cell) {
                        changed |= mask[bit / 64] & word != 0;
                        mask[bit / 64] &= !word;
                        if mask.iter().all(|&w| w == 0) {
                            self.0.remove(&cell);
                        }
                    }
                }
            }
        }
        changed
    }
}

/// What GI believes a page holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Belief {
    /// Declared, with geometry.
    Geometry(PageFaces),
    /// Declared air, or declared empty.
    Empty,
    /// Undeclared, beside a declared surface that reaches their shared
    /// face: it probably continues that surface.
    Expected,
    /// Undeclared, with no evidence: probably air.
    Open,
}

/// GI's knowledge of the world, from declarations alone (never from the
/// cameras, so belief cannot oscillate with the view).
#[derive(Clone, Debug, Default)]
pub(crate) struct PageKnowledge {
    faces: HashMap<IVec3, PageFaces>,
    empty: EmptyPages,
    /// Changes whenever anything above does.
    version: u64,
}

impl PageKnowledge {
    pub(crate) fn version(&self) -> u64 {
        self.version
    }

    /// Declared pages and their faces.
    pub(crate) fn declared(&self) -> impl Iterator<Item = (IVec3, PageFaces)> + '_ {
        self.faces.iter().map(|(page, faces)| (*page, *faces))
    }

    /// A built page's faces (its contents as GI traces them).
    pub(crate) fn set_faces(&mut self, page: IVec3, faces: PageFaces) {
        if self.faces.insert(page, faces) != Some(faces) {
            self.version += 1;
        }
    }

    /// An unloaded page: unknown again, unless declared empty.
    pub(crate) fn remove(&mut self, page: IVec3) {
        if self.faces.remove(&page).is_some() {
            self.version += 1;
        }
    }

    /// The host declared (or withdrew) emptiness for an inclusive box.
    pub(crate) fn set_empty(&mut self, min: IVec3, max: IVec3, empty: bool) {
        if self.empty.set_box(min, max, empty) {
            self.version += 1;
        }
    }

    pub(crate) fn belief(&self, page: IVec3) -> Belief {
        if let Some(&faces) = self.faces.get(&page) {
            return if faces.any_solid() {
                Belief::Geometry(faces)
            } else {
                Belief::Empty
            };
        }
        if self.empty.contains(page) {
            return Belief::Empty;
        }
        let expected = FACE_OFFSETS.iter().enumerate().any(|(face, &offset)| {
            self.faces
                .get(&(page + offset))
                .is_some_and(|neighbour| neighbour.crossed(opposite(face)))
        });
        if expected {
            Belief::Expected
        } else {
            Belief::Open
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::PAGE_SIZE;

    fn page(solid: impl Fn(usize, usize, usize) -> bool) -> PageVoxels {
        let edge = PAGE_EDGE as usize;
        let mut materials = vec![AIR; PAGE_SIZE.element_product() as usize];
        for z in 0..edge {
            for y in 0..edge {
                for x in 0..edge {
                    if solid(x, y, z) {
                        materials[x + edge * (y + edge * z)] = 0;
                    }
                }
            }
        }
        PageVoxels::Dense(materials)
    }

    #[test]
    fn faces_record_where_surfaces_reach_the_boundary() {
        // Ground filling the lower half: the sides are crossed, the bottom
        // closed, the top open air.
        let ground = PageFaces::of(&page(|_, y, _| y < 16));
        for face in [0, 1, 4, 5] {
            assert!(ground.crossed(face), "{face}");
        }
        assert!(!ground.open(3) && !ground.crossed(3));
        assert!(ground.open(2) && !ground.crossed(2));
        assert!(ground.any_solid() && !ground.all_solid());
        assert_eq!(PageFaces::of(&PageVoxels::Uniform(AIR)), PageFaces::AIR);
        assert_eq!(PageFaces::of(&PageVoxels::Uniform(3)), PageFaces::SOLID);
        assert!(!PageFaces::AIR.any_solid() && PageFaces::SOLID.all_solid());
        assert!(!PageFaces::SOLID.any_open());
        // A dense page that happens to be solid throughout is solid.
        assert_eq!(PageFaces::of(&page(|_, _, _| true)), PageFaces::SOLID);
    }

    #[test]
    fn belief_follows_declared_surfaces_and_emptiness() {
        let mut knowledge = PageKnowledge::default();
        let ground = PageFaces::of(&page(|_, y, _| y < 16));
        knowledge.set_faces(IVec3::ZERO, ground);
        assert_eq!(knowledge.belief(IVec3::ZERO), Belief::Geometry(ground));
        // Beside the ground its surface continues; above is open air; below
        // the closed bottom nothing suggests a surface.
        assert_eq!(knowledge.belief(IVec3::X), Belief::Expected);
        assert_eq!(knowledge.belief(IVec3::NEG_Z), Belief::Expected);
        assert_eq!(knowledge.belief(IVec3::Y), Belief::Open);
        assert_eq!(knowledge.belief(IVec3::NEG_Y), Belief::Open);
        assert_eq!(knowledge.belief(IVec3::new(5, 0, 0)), Belief::Open);
        // Declared empty beats expected, and withdrawing restores it.
        let version = knowledge.version();
        knowledge.set_empty(IVec3::X, IVec3::new(9, 0, 0), true);
        assert!(knowledge.version() > version);
        assert_eq!(knowledge.belief(IVec3::X), Belief::Empty);
        assert_eq!(knowledge.belief(IVec3::new(9, 0, 0)), Belief::Empty);
        knowledge.set_empty(IVec3::X, IVec3::X, false);
        assert_eq!(knowledge.belief(IVec3::X), Belief::Expected);
        // Declared air is empty; unloading makes a page unknown again.
        knowledge.set_faces(IVec3::Y, PageFaces::AIR);
        assert_eq!(knowledge.belief(IVec3::Y), Belief::Empty);
        knowledge.remove(IVec3::ZERO);
        assert_eq!(knowledge.belief(IVec3::ZERO), Belief::Open);
        assert_eq!(knowledge.belief(IVec3::X), Belief::Open);
        // Negative coordinates land in their own cells.
        knowledge.set_empty(IVec3::splat(-9), IVec3::splat(-8), true);
        assert_eq!(knowledge.belief(IVec3::splat(-9)), Belief::Empty);
        assert_eq!(knowledge.belief(IVec3::splat(-10)), Belief::Open);
        // Re-declaring the same faces is no change.
        knowledge.set_faces(IVec3::Y, PageFaces::AIR);
        let version = knowledge.version();
        knowledge.set_faces(IVec3::Y, PageFaces::AIR);
        assert_eq!(knowledge.version(), version);
    }
}
