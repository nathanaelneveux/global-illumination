//! The names from `voxel_face_record.wgsl` that Rust reads or writes; that
//! file says what each record and flag holds. A `resident.rs` test reads
//! each WGSL constant back through reflection.

pub(super) const FACE_RECORDS: u32 = 9;
pub(super) const RESULT_RECORDS: u32 = 6;
pub(super) const FACE_MEAN: u32 = 0;
pub(super) const FACE_SAMPLES: u32 = 1;
pub(super) const FACE_MOMENT: u32 = 2;
pub(super) const FACE_SHOWN_COPY: u32 = 3;
pub(super) const FACE_DIRECT: u32 = 4;
pub(super) const FACE_CUSTOM_DIRECT: u32 = 5;
pub(super) const FACE_SHOWN: u32 = 6;
pub(super) const FACE_STAMPS: u32 = 7;

pub(super) const READBACK_COUNT: u32 = 0x3fff_ffff;
pub(super) const SETTLED: u32 = 0x8000_0000;

pub(super) const SLOT_RECORDS: u32 = 3;
pub(super) const SLOT_IDENTITY: u32 = 0;
pub(super) const SLOT_SCHEDULE: u32 = 1;

pub(super) const LIVE: u32 = 8;
pub(super) const MATERIAL_SHIFT: u32 = 16;

/// Components of a uint4.
pub(super) const X: u32 = 0;
pub(super) const Y: u32 = 1;
pub(super) const Z: u32 = 2;
pub(super) const W: u32 = 3;

/// The word of `record`'s `component` within one face's records.
pub(super) const fn word(record: u32, component: u32) -> usize {
    (record * 4 + component) as usize
}

/// The metadata word of `record`'s `component` for `slot`.
pub(super) const fn slot_word(slot: u32, record: u32, component: u32) -> u32 {
    (slot * SLOT_RECORDS + record) * 4 + component
}

/// `SLOT_IDENTITY.w` of a live slot.
pub(super) fn identity_word(face: usize, material: u8) -> u32 {
    face as u32 | LIVE | (u32::from(material) << MATERIAL_SHIFT)
}
