// The world cache's per-face record and per-slot metadata, by name. Each
// consumer binds the buffers under its own name (`state`, `shared_state`,
// `cache_state`; `slot_meta`, `shared_meta`), so this holds names only.
// gpu/face_record.rs mirrors what Rust reads or writes; a resident.rs test
// checks it.

// Each face owns FACE_RECORDS uint4s from slot * FACE_RECORDS. The first
// RESULT_RECORDS are shaped as a trace result (voxel_trace.wgsl
// `write_result`), so a readback or statistics mirror copies them whole.
const FACE_RECORDS: u32 = 9u;
const RESULT_RECORDS: u32 = 6u;
// Raw mean incident RGB (f32).
const FACE_MEAN: u32 = 0u;
// (unused, sample count | CHANGED, next path sequence, FACE_SHOWN red).
const FACE_SAMPLES: u32 = 1u;
// Raw second moment RGB (f32).
const FACE_MOMENT: u32 = 2u;
// (unused, FACE_SHOWN green, blue and w): with FACE_SAMPLES.w, the copy of
// the presentation the result records carry.
const FACE_SHOWN_COPY: u32 = 3u;
// Direct light at the face (f32).
const FACE_DIRECT: u32 = 4u;
// (unused, custom direct RGB (f32)).
const FACE_CUSTOM_DIRECT: u32 = 5u;
// The presentation: RGB and confidence (f32), blended over time by
// `accumulate` or stored by the view tier.
const FACE_SHOWN: u32 = 6u;
// (incarnation, worker-clock ms of the last merge, nonzero once that clock
// is set, unused).
const FACE_STAMPS: u32 = 7u;
// (the corner sunlight word the view tier last saw (zero: none), unused).
const FACE_SUNLIGHT: u32 = 8u;

// FACE_SAMPLES.y in the state: the sample count, and CHANGED marks a face an
// edit's change binds this batch (cached light does not end paths there).
const SAMPLE_COUNT: u32 = 0x7fffffffu;
const CHANGED: u32 = 0x80000000u;
// FACE_SAMPLES.y as read back (a result or mirror record), and a pick
// record's count: the low 30 bits count, SETTLED is the GPU's verdict.
const READBACK_COUNT: u32 = 0x3fffffffu;
const SETTLED: u32 = 0x80000000u;

// Each slot owns SLOT_RECORDS uint4s of metadata from slot * SLOT_RECORDS.
const SLOT_RECORDS: u32 = 3u;
// (voxel.xyz, face | LIVE | material << MATERIAL_SHIFT).
const SLOT_IDENTITY: u32 = 0u;
// (pending predicted change (f32), schedule, revision tag, transport tag).
const SLOT_SCHEDULE: u32 = 1u;
// The ranking record: (noise per sample (f32), last merge ms, brightest
// visible band (f32), MEASURED | URGENT | MIRROR_STALE | count).
const SLOT_RANK: u32 = 2u;

// SLOT_IDENTITY.w.
const IDENTITY_FACE: u32 = 7u;
const LIVE: u32 = 8u;
const MATERIAL_SHIFT: u32 = 16u;

// SLOT_SCHEDULE.y: stable batches (at most STABLE_LIMIT) and FRESH in
// SCHEDULE_FLAGS, then from CPU_BATCH_SHIFT the batch of the last CPU job
// (BATCH_ID: batch ids are 28 bits). Fresh and STABLE_LIMIT stable is settled.
const STABLE_BATCHES: u32 = 7u;
const FRESH: u32 = 8u;
const SCHEDULE_FLAGS: u32 = 15u;
const STABLE_LIMIT: u32 = 4u;
const CPU_BATCH_SHIFT: u32 = 4u;
const BATCH_ID: u32 = 0x0fffffffu;

// SLOT_RANK.w: three flags over a 29-bit count.
const MEASURED: u32 = 0x80000000u;
const URGENT: u32 = 0x40000000u;
const MIRROR_STALE: u32 = 0x20000000u;
const RANK_COUNT: u32 = 0x1fffffffu;

// A face-index entry's w: the face from INDEX_FACE_SHIFT, the slot below it.
const INDEX_FACE_SHIFT: u32 = 29u;
const INDEX_SLOT: u32 = 0x1fffffffu;
