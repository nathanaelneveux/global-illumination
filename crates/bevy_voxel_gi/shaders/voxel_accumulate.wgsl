// Persistent measurement storage, independent of the ray estimator. Each face
// owns FACE_RECORDS uint4s and each slot SLOT_RECORDS of metadata, named in
// voxel_face_record.wgsl. Readback is a snapshot of this state, never the
// authority for advancing rays.
// counts: (faces this batch, samples per face, clock ms, history limit);
// records: (input records, retention events, slot high water, retention
// influence radius^2); retention: (response seconds, history recency,
// measured-retention constant, unused); schedule: (transport revision tag,
// stable error (f32), stable samples, audit interval ms); focus: (voxel.xyz,
// GPU pick budget); batch: (CPU traced faces, batch id (28 bits, never 0),
// first and end slot this batch's rotating classification covers); edits:
// (positions to measure, measure entries, urgent radius^2 for a measured /
// an unknown edit); mirror: (statistics-mirror records per batch, unused).
struct Controls {
    counts: vec4<u32>, records: vec4<u32>, retention: vec4<f32>, schedule: vec4<u32>,
    focus: vec4<u32>, batch: vec4<u32>, edits: vec4<u32>, mirror: vec4<u32>,
}
@group(0) @binding(0) var<uniform> settings: Controls;
@group(0) @binding(1) var<storage, read_write> tasks: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<u32>>;
// #include voxel_face_record.wgsl
@group(0) @binding(3) var<storage, read_write> state: array<vec4<u32>>;
// Per batch: CPU traced faces, then GPU pick records (written by
// `select_emit`; unused ones stay 0xffffffff), then cap and seed records.
// Word y (resident.rs mirrors these): a seed index below NO_SEED; otherwise
// ROLLBACK asks to undo the last merge, and INPUT_CAP holds a history cap.
@group(0) @binding(4) var<storage, read_write> inputs: array<vec4<u32>>;
const NO_SEED: u32 = 0x80000000u;
const ROLLBACK: u32 = 0x40000000u;
const INPUT_CAP: u32 = 0x3fffffffu;
@group(0) @binding(5) var<storage, read> seeds: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> face_index: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read> index_scatter: array<u32>;

// Changed face-index entries from the worker's authoritative table. The table
// is hashed, so changes are scattered: one record upload per batch replaces
// one buffer write per changed run. Word 0 is the count, then (index, entry).
// Per slot: statistics before its last merge (mean, second moment, then
// [aux x, count, aux x, unused]). When the CPU rejects a merged batch (it was
// selected before an edit and still in flight then), the next selection asks
// for a rollback, so stale pre-edit light never stays in the GPU state.
@group(0) @binding(12) var<storage, read_write> checkpoint: array<vec4<u32>>;
@group(0) @binding(10) var<storage, read_write> scatter_target: array<u32>;
@group(0) @binding(11) var<storage, read> word_scatter: array<u32>;
// Per slot, SLOT_RECORDS uint4s: SLOT_IDENTITY, SLOT_SCHEDULE and SLOT_RANK
// (voxel_face_record.wgsl). Selection reads these and one state word per
// slot, not the 144-byte state.
@group(0) @binding(13) var<storage, read_write> slot_meta: array<vec4<u32>>;
// Retention events: limits.y headers of three uint4s, then bounds records of
// two uint4s. See resident.rs `encode_events`.
@group(0) @binding(14) var<storage, read_write> events: array<vec4<u32>>;
// Luminance albedo and emission per material id (slot identity bits 16+).
@group(0) @binding(19) var<storage, read> material_light: array<vec2<f32>>;
// Edit bounds whose flux the GPU measures, three uint4s each: (bound record,
// first position, positions, changed voxels), (scan min, base flux), (scan
// size, 0). measure_max stores nonnegative luminance bits with bit 31 marking
// an actual observation. An absent cache neighbourhood is not measured black.
@group(0) @binding(20) var<storage, read> measures: array<vec4<u32>>;
@group(0) @binding(21) var<storage, read_write> measure_max: array<atomic<u32>>;
// Selection scratch, cleared per batch: three 256-bucket histograms, then
// per-class threshold buckets, remainders and tie counters, then the total.
@group(0) @binding(15) var<storage, read_write> selection: array<atomic<u32>>;
// Per slot: its class and key bucket this batch (group << 8 | bucket), or
// 0xffffffff when not a candidate. Written by classify, read by emit.
@group(0) @binding(16) var<storage, read_write> slot_keys: array<u32>;
// The CPU's statistics mirror for faces the GPU picked: per record (slot,
// incarnation, revision tag, 0) and the face's six result uint4s; the
// record count is selection[SEL_MIRRORS]. Classification emits faces whose mirror is
// stale, up to mirror.x per batch; the CPU merges only these.
@group(0) @binding(17) var<storage, read_write> mirror_out: array<vec4<u32>>;

// Word updates to a persistent buffer (slot metadata): word 0 is
// the count, then (word index, value) pairs. Indices are unique per batch.
@compute @workgroup_size(64)
fn scatter_words(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= word_scatter[0] { return; }
    scatter_target[word_scatter[1u + id.x * 2u]] = word_scatter[2u + id.x * 2u];
}

@compute @workgroup_size(64)
fn scatter_face_index(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= index_scatter[0] { return; }
    let r = 1u + id.x * 5u;
    face_index[index_scatter[r]] = vec4(
        index_scatter[r + 1u], index_scatter[r + 2u], index_scatter[r + 3u], index_scatter[r + 4u]);
}

@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    let control = settings.counts;
    let i = id.x;
    if i >= settings.records.x { return; }
    let input = inputs[i];
    if input.x == 0xffffffffu { return; }
    let base = input.x * FACE_RECORDS;
    // Word y: a seed index (below NO_SEED) for a new slot. Otherwise ROLLBACK
    // asks to undo the last merge (the CPU rejected it) and INPUT_CAP holds a
    // hard history cap (all set: none). GPU state is authoritative: an
    // existing slot is never re-seeded from the CPU.
    let cp = input.x * 3u;
    if input.y < NO_SEED {
        for (var word = 0u; word < FACE_RECORDS; word += 1u) {
            state[base + word] = seeds[input.y * FACE_RECORDS + word];
        }
    } else {
        if (input.y & ROLLBACK) != 0u {
            let saved = checkpoint[cp + 2u];
            state[base + FACE_MEAN] = checkpoint[cp];
            state[base + FACE_MOMENT] = checkpoint[cp + 1u];
            state[base + FACE_SAMPLES].x = saved.x;
            state[base + FACE_SAMPLES].y = saved.y;
            state[base + FACE_SHOWN_COPY].x = saved.z;
        }
        state[base + FACE_SAMPLES].y = min(state[base + FACE_SAMPLES].y, input.y & INPUT_CAP);
    }
    // Word z: the source-change cap (none: 0xffffffff). Retention from
    // edits and streaming is applied by `apply_events`, to every face.
    state[base + FACE_SAMPLES].y = min(state[base + FACE_SAMPLES].y, input.z);
    mirror_count(input.x);
    if input.w != 0xffffffffu {
        begin_trace(base, input.w);
        // A CPU job owns the face for its in-flight window: no GPU pick.
        let index = input.x * SLOT_RECORDS + SLOT_SCHEDULE;
        slot_meta[index].y = (slot_meta[index].y & SCHEDULE_FLAGS) | (settings.batch.y << CPU_BATCH_SHIFT);
        slot_keys[input.x] = 0xffffffffu;
    }
}

// Selection reads a slot's count from its ranking record, never the state.
fn mirror_count(slot: u32) {
    let index = slot * SLOT_RECORDS + SLOT_RANK;
    slot_meta[index].w = (slot_meta[index].w & ~RANK_COUNT)
        | (state[slot * FACE_RECORDS + FACE_SAMPLES].y & RANK_COUNT);
}

// A face about to be traced: its task takes the current GPU sequence.
fn begin_trace(base: u32, task: u32) {
    tasks[task * 2u + 1u].x = state[base + FACE_SAMPLES].z;
}

@compute @workgroup_size(64)
fn accumulate(@builtin(global_invocation_id) id: vec3<u32>) {
    let control = settings.counts;
    let i = id.x;
    if i >= control.x || inputs[i].x == 0xffffffffu { return; }
    let base = inputs[i].x * FACE_RECORDS;
    let result = i * RESULT_RECORDS;
    let cp = inputs[i].x * 3u;
    checkpoint[cp] = state[base + FACE_MEAN];
    checkpoint[cp + 1u] = state[base + FACE_MOMENT];
    checkpoint[cp + 2u] = vec4(state[base + FACE_SAMPLES].x, state[base + FACE_SAMPLES].y & SAMPLE_COUNT,
        state[base + FACE_SHOWN_COPY].x, 0u);
    // Samples that reached unloaded space carry no information and were not
    // averaged; only the known count advances history.
    let fresh_count = u32(bitcast<f32>(output[result + FACE_SAMPLES].y));
    // Retention marked by `mark_changed`: the predicted change accumulated
    // since this face was last traced. Consumed whether or not it binds, but
    // only by a batch with known paths: an all-unknown batch defers it
    // (`mark_changed` flags the face again on its next trace).
    let meta_index = inputs[i].x * SLOT_RECORDS + SLOT_SCHEDULE;
    let pending = bitcast<f32>(slot_meta[meta_index].x);
    if fresh_count > 0u { slot_meta[meta_index].x = 0u; }
    // Physical retention: keep H = c * sigma^2 / D^2 samples, the MSE optimum
    // for a change of size D (predicted by `apply_events`). sigma^2 is
    // the retained per-sample variance. A face that was dark relative to the
    // change has no retained noise to go on, so it uses the fresh batch's.
    // Lit faces never trust the fresh batch: right after an edit it still reads
    // neighbours' stale cached light. Measuring costs no extra rays.
    var previous_count = state[base + FACE_SAMPLES].y & SAMPLE_COUNT;
    let physical = settings.retention.z;
    let change = select(0.0, pending, (state[base + FACE_SAMPLES].y & CHANGED) != 0u);
    if physical > 0.0 && fresh_count > 0u && change > 0.0 {
        let old_mean = bitcast<vec4<f32>>(state[base + FACE_MEAN]).rgb;
        let old_variance = max(bitcast<vec4<f32>>(state[base + FACE_MOMENT]).rgb - old_mean * old_mean, vec3(0.0));
        let fresh_mean = bitcast<vec4<f32>>(output[result + FACE_MEAN]).rgb;
        let fresh_variance = max(bitcast<vec4<f32>>(output[result + FACE_MOMENT]).rgb - fresh_mean * fresh_mean, vec3(0.0));
        let variance = select(dot(LUMINANCE, old_variance), dot(LUMINANCE, fresh_variance), dot(LUMINANCE, old_mean) < 0.05 * change);
        let keep = physical * variance / (change * change);
        previous_count = min(previous_count, u32(min(keep, 65536.0)));
        // The change is consumed now: a rollback of this merge restores the
        // retained history, never the pre-change count.
        checkpoint[cp + 2u].y = min(checkpoint[cp + 2u].y, previous_count);
    }
    let count = min(previous_count + fresh_count, control.w);
    // Recency k >= 1 weights sample i of n by (i/n)^(k-1); k = 1 is the mean.
    let recency = settings.retention.y;
    let alpha = select(0.0, min(recency * f32(fresh_count) / f32(max(count, 1u)), 1.0), fresh_count > 0u);
    let mean = bitcast<vec4<f32>>(output[result + FACE_MEAN]);
    let second = bitcast<vec4<f32>>(output[result + FACE_MOMENT]);
    let previous_mean = bitcast<vec4<f32>>(state[base + FACE_MEAN]);
    let previous_second = bitcast<vec4<f32>>(state[base + FACE_MOMENT]);
    state[base + FACE_MEAN] = bitcast<vec4<u32>>(previous_mean + (mean - previous_mean) * alpha);
    state[base + FACE_MOMENT] = bitcast<vec4<u32>>(previous_second + (second - previous_second) * alpha);
    state[base + FACE_SAMPLES].y = count;
    state[base + FACE_SAMPLES].z += control.y;
    state[base + FACE_DIRECT] = output[result + FACE_DIRECT];
    state[base + FACE_CUSTOM_DIRECT] = output[result + FACE_CUSTOM_DIRECT];
    let radiance = bitcast<vec4<f32>>(state[base + FACE_MEAN]).rgb;
    let moment = bitcast<vec4<f32>>(state[base + FACE_MOMENT]).rgb;
    let error = sqrt(max(moment - radiance * radiance, vec3(0.0)) / max(f32(count), 1.0));
    let uncertainty = select(min(8.0, max3(error / (vec3(0.02) + abs(radiance)))), 1.0, count < 2u);
    let noise = select(min(8.0, max3(error / (vec3(0.002) + abs(radiance)))), 1.0, count < 2u);
    let elapsed = select(1.0 / 60.0, f32(control.z - state[base + FACE_STAMPS].y) * 0.001,
        state[base + FACE_STAMPS].z != 0u);
    let time_alpha = 1.0 - exp(-elapsed / settings.retention.x);
    let evidence = f32(count) / (f32(count) + 32.0);
    let blend = min(time_alpha, evidence / (1.0 + 16.0 * noise * noise));
    let previous = bitcast<vec4<f32>>(state[base + FACE_SHOWN]);
    let old_weight = (1.0 - blend) / (0.25 + max3(previous.rgb));
    let new_weight = blend / (0.25 + max3(radiance));
    let alpha_display = min(blend, new_weight / max(old_weight + new_weight, 0.0000001));
    let confidence = clamp(f32(count) / (f32(count) + 8.0) / (1.0 + uncertainty), 0.125, 1.0);
    state[base + FACE_SHOWN] = bitcast<vec4<u32>>(vec4(
        mix(previous.rgb, radiance, alpha_display),
        mix(previous.a, confidence, blend),
    ));
    state[base + FACE_STAMPS].y = control.z;
    // Nonzero: the temporal clock (FACE_STAMPS.y) is valid.
    state[base + FACE_STAMPS].z = 0xffffffffu;
    // Spare result words carry the resolved presentation and its measurement
    // time without enlarging the snapshot.
    state[base + FACE_SAMPLES].w = state[base + FACE_SHOWN].x;
    state[base + FACE_SHOWN_COPY] = vec4(state[base + FACE_SHOWN_COPY].x, state[base + FACE_SHOWN].yzw);
    for (var word = 0u; word < RESULT_RECORDS; word += 1u) {
        output[result + word] = state[base + word];
    }
    // A GPU pick's result is not read back: its CPU mirror is now stale.
    // Its record reports the merged count instead (after any retention cap).
    if i >= settings.batch.x { inputs[i].z = count; }
    record_stability(inputs[i].x, previous_mean, i >= settings.batch.x);
    // Readback-only flag: the resident count stays untouched. Slim CPU
    // receivers need the GPU verdict, not a duplicate of all its moments.
    output[result + FACE_SAMPLES].y |= settled_flag(inputs[i].x);
}

fn settled_flag(slot: u32) -> u32 {
    let schedule = slot_meta[slot * SLOT_RECORDS + SLOT_SCHEDULE].y;
    return select(0u, SETTLED, (schedule & SCHEDULE_FLAGS) == (FRESH | STABLE_LIMIT));
}

// Per-face stability after a merge (scheduling.rs record_face_batch): stable
// batches advance while the face stays in the same transport revision, its
// display has settled on its mean, it has its required samples, and both its
// relative error and its drift in this batch are small. Then fresh.
fn record_stability(slot: u32, before: vec4<f32>, picked: bool) {
    let base = slot * FACE_RECORDS;
    let index = slot * SLOT_RECORDS + SLOT_SCHEDULE;
    let schedule = slot_meta[index];
    let same_revision = (schedule.y & FRESH) != 0u && schedule.w == settings.schedule.x;
    let count = state[base + FACE_SAMPLES].y & SAMPLE_COUNT;
    let after = bitcast<vec4<f32>>(state[base + FACE_MEAN]);
    let tolerance = bitcast<f32>(settings.schedule.y);
    let drift = max3(abs(before.xyz - after.xyz) / (vec3(0.002) + max(abs(before.xyz), abs(after.xyz))));
    let display = bitcast<vec4<f32>>(state[base + FACE_SHOWN]).rgb;
    let settled = max3(abs(display - after.xyz)) <= 0.001 + max3(after.xyz) * tolerance * 0.5;
    let stable = select(
        0u,
        min((schedule.y & STABLE_BATCHES) + 1u, STABLE_LIMIT),
        same_revision && settled && count >= required_samples(after.xyz)
            && refinement_error(base, count) <= tolerance && drift <= tolerance * 0.5,
    );
    slot_meta[index].y = (schedule.y & ~SCHEDULE_FLAGS) | FRESH | stable;
    slot_meta[index].w = settings.schedule.x;
    slot_meta[slot * SLOT_RECORDS + SLOT_RANK] = vec4(
        bitcast<u32>(sample_noise(base)),
        settings.counts.z,
        bitcast<u32>(max3(after.xyz)),
        MEASURED | count | select(slot_meta[slot * SLOT_RECORDS + SLOT_RANK].w & MIRROR_STALE, MIRROR_STALE, picked),
    );
}

// Worst per-channel relative standard deviation of one sample (RGB, 0.002
// floor): refinement_error is this over sqrt(count), at most 8.
fn sample_noise(base: u32) -> f32 {
    let mean = bitcast<vec4<f32>>(state[base + FACE_MEAN]).rgb;
    let second = bitcast<vec4<f32>>(state[base + FACE_MOMENT]).rgb;
    return max3(sqrt(max(second - mean * mean, vec3(0.0))) / (vec3(0.002) + abs(mean)));
}

fn required_samples(mean: vec3<f32>) -> u32 {
    // Dark faces need more evidence before resting (scheduling.rs).
    return select(settings.schedule.z, max(settings.schedule.z, 256u), max3(mean) < 0.02);
}

// scheduling.rs refinement_error: worst per-channel relative standard error
// (RGB), with a 0.002 energy floor, at most 8.
fn refinement_error(base: u32, count: u32) -> f32 {
    if count < 2u { return 1.0; }
    let mean = bitcast<vec4<f32>>(state[base + FACE_MEAN]).rgb;
    let second = bitcast<vec4<f32>>(state[base + FACE_MOMENT]).rgb;
    return min(max3(sqrt(max(second - mean * mean, vec3(0.0)) / f32(count)) / (vec3(0.002) + abs(mean))), 8.0);
}

fn max3(value: vec3<f32>) -> f32 { return max(value.x, max(value.y, value.z)); }

// #include voxel_retention.wgsl

// Retention for every resident face, at publication of each change, from
// the face's own statistics (retention.rs `resolve` is the CPU statement).
// Unknown flux, or the curve rule, caps the count now. A known measured
// change accumulates; `mark_changed` decides whether it binds when the face
// is next traced, and accumulate then applies it.
@compute @workgroup_size(64)
fn apply_events(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = id.x;
    if slot >= settings.records.z { return; }
    let identity = slot_meta[slot * SLOT_RECORDS + SLOT_IDENTITY];
    if (identity.w & LIVE) == 0u { return; }
    let p = bitcast<vec3<i32>>(identity.xyz);
    let reach = settings.records.w;
    let event_count = settings.records.y;
    let resolved = resolve_retention(p, event_count, reach, settings.retention.z > 0.0, settings.edits.z, settings.edits.w);
    let limit = resolved.limit;
    let measured = resolved.measured;
    let change = resolved.change;
    let urgent_if_binding = resolved.urgent_if_binding;
    let woken = resolved.woken;
    var urgent = resolved.urgent;
    if limit != NO_LIMIT {
        let base = slot * FACE_RECORDS;
        state[base + FACE_SAMPLES].y = min(state[base + FACE_SAMPLES].y, limit);
        mirror_count(slot);
        // A later rollback restores the pre-merge statistics: cap them too.
        checkpoint[slot * 3u + 2u].y = min(checkpoint[slot * 3u + 2u].y, limit);
    }
    if measured && change > 0.0 {
        let index = slot * SLOT_RECORDS + SLOT_SCHEDULE;
        slot_meta[index].x = bitcast<u32>(bitcast<f32>(slot_meta[index].x) + change);
    }
    if urgent_if_binding {
        let pending = bitcast<f32>(slot_meta[slot * SLOT_RECORDS + SLOT_SCHEDULE].x);
        urgent = urgent || !measured || (pending > 0.0 && binds(slot, pending));
    }
    if woken || urgent {
        slot_meta[slot * SLOT_RECORDS + SLOT_SCHEDULE].y &= ~SCHEDULE_FLAGS;
    }
    if urgent {
        slot_meta[slot * SLOT_RECORDS + SLOT_RANK].w |= URGENT;
    }
}

// Measured retention: does a change of this size cut the face's history
// (c sigma^2 / D^2 below its count), or was the face dark relative to it?
fn binds(slot: u32, change: f32) -> bool {
    let base = slot * FACE_RECORDS;
    let mean = bitcast<vec4<f32>>(state[base + FACE_MEAN]).rgb;
    let variance = max(bitcast<vec4<f32>>(state[base + FACE_MOMENT]).rgb - mean * mean, vec3(0.0));
    let lit = dot(LUMINANCE, mean) >= 0.05 * change;
    let keep = settings.retention.z * dot(LUMINANCE, variance) / max(change * change, 1e-30);
    return !lit || keep < f32(state[base + FACE_SAMPLES].y & SAMPLE_COUNT);
}

// #include voxel_common.wgsl

// The face index (voxel_trace.wgsl cached_energy): a face's slot or none.
fn face_slot(voxel: vec3<i32>, face: u32) -> u32 {
    let header = face_index[0];
    var probe = (hash_voxel(voxel) ^ pcg(face + 1u)) & header.x;
    for (var attempt = 0u; attempt < header.y; attempt += 1u) {
        let entry = face_index[probe + 1u];
        if entry.w == 0xffffffffu { return NO_LIMIT; }
        if all(bitcast<vec3<i32>>(entry.xyz) == voxel) && (entry.w >> INDEX_FACE_SHIFT) == face {
            return entry.w & INDEX_SLOT;
        }
        probe = (probe + 1u) & header.x;
    }
    return NO_LIMIT;
}

// An edit's flux, measured from the GPU's own statistics (publication.rs
// brightest_outgoing did this from the CPU mirror): the brightest outgoing
// luminance (albedo times incident, plus emission) of any face within one
// voxel of the edit, one position per thread.
@compute @workgroup_size(64)
fn measure_edits(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.x;
    if t >= settings.edits.x { return; }
    var e = 0u;
    for (var i = 0u; i < settings.edits.y; i += 1u) {
        let a = measures[i * 3u];
        if t >= a.y && t < a.y + a.z { e = i; break; }
    }
    let a = measures[e * 3u];
    let size = measures[e * 3u + 2u].xyz;
    let local = t - a.y;
    let offset = vec3(local % size.x, (local / size.x) % size.y, local / (size.x * size.y));
    let p = bitcast<vec3<i32>>(measures[e * 3u + 1u].xyz) + vec3<i32>(offset);
    var brightest = 0.0;
    var observed = false;
    for (var face = 0u; face < 6u; face += 1u) {
        let slot = face_slot(p, face);
        if slot == NO_LIMIT { continue; }
        let identity = slot_meta[slot * SLOT_RECORDS + SLOT_IDENTITY];
        if (identity.w & LIVE) == 0u { continue; }
        let base = slot * FACE_RECORDS;
        if (state[base + FACE_SAMPLES].y & SAMPLE_COUNT) == 0u { continue; }
        observed = true;
        let incident = dot(LUMINANCE, bitcast<vec4<f32>>(state[base + FACE_MEAN]).rgb)
            + dot(LUMINANCE, bitcast<vec4<f32>>(state[base + FACE_DIRECT]).rgb);
        let light = material_light[identity.w >> MATERIAL_SHIFT];
        brightest = max(brightest, light.x * incident + light.y);
    }
    if observed { atomicMax(&measure_max[e], bitcast<u32>(brightest) | 0x80000000u); }
}

// Each measured edit's flux: base (the changed voxels' own emission) plus
// the brightest outgoing luminance times two faces per changed voxel.
@compute @workgroup_size(64)
fn finish_edits(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if e >= settings.edits.y { return; }
    let a = measures[e * 3u];
    let base_flux = bitcast<f32>(measures[e * 3u + 1u].w);
    let observation = atomicLoad(&measure_max[e]);
    if (observation & 0x80000000u) == 0u {
        // The cache may be nonempty but entirely outside this edit's scan.
        // Use the same unknown-flux distance rule as a cacheless consumer.
        events[a.x + 1u].w &= 0xfffffff8u;
        return;
    }
    let brightest = bitcast<f32>(observation & 0x7fffffffu);
    events[a.x].w = bitcast<u32>(base_flux + brightest * 2.0 * f32(a.w));
    events[a.x + 1u].w = (events[a.x + 1u].w & 0xfffffff8u) | 3u;
}

// A traced face with a pending measured change: does the change bind (would
// keep fewer samples than it has), or was the face dark relative to it? Then
// its stale cached light must not serve this batch's paths (the high count
// bit makes them continue explicitly) and accumulate applies the change.
// Otherwise the change is consumed without effect.
@compute @workgroup_size(64)
fn mark_changed(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= settings.counts.x || inputs[i].x == 0xffffffffu { return; }
    let slot = inputs[i].x;
    let index = slot * SLOT_RECORDS + SLOT_SCHEDULE;
    let pending = bitcast<f32>(slot_meta[index].x);
    if pending <= 0.0 { return; }
    let base = slot * FACE_RECORDS;
    if binds(slot, pending) {
        state[base + FACE_SAMPLES].y |= CHANGED;
    } else {
        slot_meta[index].x = 0u;
    }
}

// GPU selection of bulk work (scheduling.rs states the CPU rules it
// mirrors). Every live, due face competes in one class: coverage (fewer
// than BOOTSTRAP samples; nearest the focus first), refinement (within two
// pages of the focus; highest error + age priority first) or sweep
// (elsewhere; oldest first). Quotas of the pick budget: 1/4, 1/2, 1/4;
// unused share is lent to refinement, then coverage, then sweep. A histogram
// over each class's 256 key buckets yields exact per-class thresholds.
const BOOTSTRAP: u32 = 8u;
// Classes: 0 coverage, 1 refinement, 2 sweep, 3 urgent (an edit's change
// binds the face's history, or the face was dark relative to it).
const CLASSES: u32 = 4u;
const NO_CLASS: u32 = 4u;
const SEL_THRESHOLD: u32 = 1024u;
const SEL_REMAINDER: u32 = 1028u;
const SEL_TIES: u32 = 1032u;
const SEL_TOTAL: u32 = 1036u;
const SEL_MIRRORS: u32 = 1037u;

struct Candidate { group: u32, bucket: u32 }

fn page_of(p: vec3<i32>) -> vec3<i32> {
    return (p - select(vec3(0), vec3(31), p < vec3(0))) / 32;
}

fn candidate(slot: u32) -> Candidate {
    let none = Candidate(NO_CLASS, 0u);
    let identity = slot_meta[slot * SLOT_RECORDS + SLOT_IDENTITY];
    if (identity.w & LIVE) == 0u { return none; }
    let schedule = slot_meta[slot * SLOT_RECORDS + SLOT_SCHEDULE];
    // A CPU job's face stays the CPU's for its readback window (at most
    // three batches in flight), so its merge is never raced by a pick.
    let last_cpu = schedule.y >> CPU_BATCH_SHIFT;
    if last_cpu != 0u && ((settings.batch.y - last_cpu) & BATCH_ID) < 4u { return none; }
    let rank = slot_meta[slot * SLOT_RECORDS + SLOT_RANK];
    let count = rank.w & RANK_COUNT;
    let fresh = (schedule.y & FRESH) != 0u && schedule.w == settings.schedule.x;
    let since = settings.counts.z - rank.y;
    let age_ms = select(select(since, 0u, since > 0x7fffffffu), 0x7fffffffu, (rank.w & MEASURED) == 0u);
    let required = select(settings.schedule.z, max(settings.schedule.z, 256u), bitcast<f32>(rank.z) < 0.02);
    let due = !fresh || count < required || (schedule.y & STABLE_BATCHES) < STABLE_LIMIT
        || age_ms >= settings.schedule.w || (rank.w & URGENT) != 0u;
    if !due { return none; }
    let p = bitcast<vec3<i32>>(identity.xyz);
    let focus = bitcast<vec3<i32>>(settings.focus.xyz);
    if (rank.w & URGENT) != 0u {
        let d = vec3<f32>(p - focus);
        return Candidate(3u, min(u32(log2(dot(d, d) + 1.0) * 8.0), 255u));
    }
    if count < BOOTSTRAP {
        let d = vec3<f32>(p - focus);
        return Candidate(0u, min(u32(log2(dot(d, d) + 1.0) * 8.0), 255u));
    }
    let pages = abs(page_of(p) - page_of(focus));
    let page_distance = max(pages.x, max(pages.y, pages.z));
    if page_distance <= 2 {
        let age = min(f32(age_ms) * 0.001, 10.0);
        let error = select(min(bitcast<f32>(rank.x) / sqrt(f32(count)), 8.0), 1.0, count < 2u);
        let priority = error + age * 0.1 + select(0.0, 0.25, page_distance <= 1);
        // Log buckets: about 4% relative resolution from 0.004 to 50.
        return Candidate(1u, 255u - min(u32(max(log2(priority) + 8.0, 0.0) * 16.0), 255u));
    }
    return Candidate(2u, 255u - min(u32(log2(f32(age_ms) + 1.0) * 8.0), 255u));
}

// Classification rotates: each batch re-ranks one contiguous quarter of the
// slots (selection is memory-bound; ~1 ms for all ~800k on an M4). Keys
// persist; a picked or CPU-owned face's key is cleared until re-ranked.
var<workgroup> group_mirrors: atomic<u32>;
var<workgroup> group_mirror_base: u32;

@compute @workgroup_size(256)
fn select_classify(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    if local == 0u { atomicStore(&group_mirrors, 0u); }
    workgroupBarrier();
    let slot = settings.batch.z + id.x;
    var stale = false;
    var mirror_index = 0u;
    if slot < settings.batch.w {
        let c = candidate(slot);
        slot_keys[slot] = select(0xffffffffu, (c.group << 8u) | c.bucket, c.group != NO_CLASS);
        stale = (slot_meta[slot * SLOT_RECORDS + SLOT_RANK].w & MIRROR_STALE) != 0u
            && (slot_meta[slot * SLOT_RECORDS + SLOT_IDENTITY].w & LIVE) != 0u;
        if stale { mirror_index = atomicAdd(&group_mirrors, 1u); }
    }
    workgroupBarrier();
    if local == 0u {
        let n = atomicLoad(&group_mirrors);
        group_mirror_base = select(0u, atomicAdd(&selection[SEL_MIRRORS], n), n > 0u);
    }
    workgroupBarrier();
    let record = group_mirror_base + mirror_index;
    if !stale || record >= settings.mirror.x { return; }
    // Emitted: the mirror is current once the CPU merges this record.
    slot_meta[slot * SLOT_RECORDS + SLOT_RANK].w &= ~MIRROR_STALE;
    let base = slot * FACE_RECORDS;
    let out = record * (1u + RESULT_RECORDS);
    mirror_out[out] = vec4(slot, state[base + FACE_STAMPS].x, slot_meta[slot * SLOT_RECORDS + SLOT_SCHEDULE].z, 0u);
    for (var word = 0u; word < RESULT_RECORDS; word += 1u) {
        mirror_out[out + 1u + word] = state[base + word];
    }
    mirror_out[out + 1u + FACE_SAMPLES].y |= settled_flag(slot);
}

// Histograms of all keys build in workgroup memory, then only touched bins
// reach the global ones.
var<workgroup> local_histogram: array<atomic<u32>, 1024>;

@compute @workgroup_size(256)
fn select_histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    for (var b = local; b < 1024u; b += 256u) { atomicStore(&local_histogram[b], 0u); }
    workgroupBarrier();
    if id.x < settings.records.z {
        let key = slot_keys[id.x];
        if key != 0xffffffffu { atomicAdd(&local_histogram[min(key >> 8u, 3u) * 256u + (key & 255u)], 1u); }
    }
    workgroupBarrier();
    for (var b = local; b < 1024u; b += 256u) {
        let n = atomicLoad(&local_histogram[b]);
        if n != 0u { atomicAdd(&selection[b], n); }
    }
}

// One workgroup: the three histograms load into workgroup memory in
// parallel and an inclusive prefix scan per class finds each threshold
// bucket. (A single thread walking them made ~1,500 dependent global loads,
// about 1.5 ms.)
var<workgroup> scan: array<u32, 1024>;
var<workgroup> taken: array<u32, 4>;

@compute @workgroup_size(256)
fn select_threshold(@builtin(local_invocation_index) t: u32) {
    for (var c = 0u; c < CLASSES; c += 1u) {
        scan[c * 256u + t] = atomicLoad(&selection[c * 256u + t]);
    }
    workgroupBarrier();
    for (var step = 1u; step < 256u; step <<= 1u) {
        var add = array<u32, 4>(0u, 0u, 0u, 0u);
        for (var c = 0u; c < CLASSES; c += 1u) {
            if t >= step { add[c] = scan[c * 256u + t - step]; }
        }
        workgroupBarrier();
        for (var c = 0u; c < CLASSES; c += 1u) { scan[c * 256u + t] += add[c]; }
        workgroupBarrier();
    }
    if t == 0u {
        // Urgent faces first, up to three quarters of the budget (the CPU's
        // urgent queue preempted three of every four slots); the rest by
        // quota, unused share lent to refinement, coverage, sweep, urgent.
        let budget = settings.focus.w;
        var take = array<u32, 4>(0u, 0u, 0u, 0u);
        take[3] = min(scan[3u * 256u + 255u], budget - budget / 4u);
        let rest = budget - take[3];
        take[0] = min(rest / 4u, scan[255u]);
        take[1] = min(rest / 2u, scan[256u + 255u]);
        take[2] = min(rest - rest / 4u - rest / 2u, scan[512u + 255u]);
        var spare = budget - take[0] - take[1] - take[2] - take[3];
        let lend = array<u32, 4>(1u, 0u, 2u, 3u);
        for (var o = 0u; o < CLASSES; o += 1u) {
            let c = lend[o];
            let extra = min(spare, scan[c * 256u + 255u] - take[c]);
            take[c] += extra;
            spare -= extra;
        }
        for (var c = 0u; c < CLASSES; c += 1u) {
            taken[c] = take[c];
            atomicStore(&selection[SEL_THRESHOLD + c], 256u);
            atomicStore(&selection[SEL_REMAINDER + c], 0u);
        }
    }
    workgroupBarrier();
    for (var c = 0u; c < CLASSES; c += 1u) {
        let below = select(0u, scan[c * 256u + max(t, 1u) - 1u], t > 0u);
        if taken[c] > 0u && below < taken[c] && scan[c * 256u + t] >= taken[c] {
            atomicStore(&selection[SEL_THRESHOLD + c], t);
            atomicStore(&selection[SEL_REMAINDER + c], taken[c] - below);
        }
    }
}

// Picks append after the CPU's traced faces: a task (voxel, face, current
// sequence) and an input record (slot, revision tag, count before the
// merge, incarnation) the readback returns.
// Ties at a threshold bucket and the pick list are reserved per workgroup:
// one global atomic per workgroup, not per face (most faces can share one
// bucket, and per-face atomics on one counter serialized ~1.5 ms).
var<workgroup> group_ties: array<atomic<u32>, 4>;
var<workgroup> group_tie_base: array<u32, 4>;
var<workgroup> group_picks: atomic<u32>;
var<workgroup> group_pick_base: u32;

@compute @workgroup_size(256)
fn select_emit(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    if local < CLASSES { atomicStore(&group_ties[local], 0u); }
    if local == 0u { atomicStore(&group_picks, 0u); }
    workgroupBarrier();
    let slot = id.x;
    var key = 0xffffffffu;
    if slot < settings.records.z { key = slot_keys[slot]; }
    let group = min(key >> 8u, 3u);
    let bucket = key & 255u;
    let threshold = atomicLoad(&selection[SEL_THRESHOLD + group]);
    let candidate = key != 0xffffffffu && bucket <= threshold;
    let tie = candidate && bucket == threshold;
    var tie_index = 0u;
    if tie { tie_index = atomicAdd(&group_ties[group], 1u); }
    workgroupBarrier();
    if local < CLASSES {
        let n = atomicLoad(&group_ties[local]);
        group_tie_base[local] = select(0u, atomicAdd(&selection[SEL_TIES + local], n), n > 0u);
    }
    workgroupBarrier();
    let accept = candidate
        && (!tie || group_tie_base[group] + tie_index < atomicLoad(&selection[SEL_REMAINDER + group]));
    var pick_index = 0u;
    if accept { pick_index = atomicAdd(&group_picks, 1u); }
    workgroupBarrier();
    if local == 0u {
        let n = atomicLoad(&group_picks);
        group_pick_base = select(0u, atomicAdd(&selection[SEL_TOTAL], n), n > 0u);
    }
    workgroupBarrier();
    let pick = group_pick_base + pick_index;
    if !accept || pick >= settings.focus.w { return; }
    // Re-ranked when its quarter comes round; until then not picked again.
    slot_keys[slot] = 0xffffffffu;
    let identity = slot_meta[slot * SLOT_RECORDS + SLOT_IDENTITY];
    // A stale key of a retired slot: a hole in the pick list (skipped).
    if (identity.w & LIVE) == 0u { return; }
    let task = settings.batch.x + pick;
    let base = slot * FACE_RECORDS;
    tasks[task * 2u] = vec4(identity.xyz, identity.w & IDENTITY_FACE);
    begin_trace(base, task);
    // Read back: the slot's revision tag (stale picks are undone by the
    // probe's next CPU job) and, once `accumulate` replaces it, the merged
    // count. No pass reads y or z of a pick record.
    inputs[task] = vec4(slot, slot_meta[slot * SLOT_RECORDS + SLOT_SCHEDULE].z,
        state[base + FACE_SAMPLES].y & READBACK_COUNT, state[base + FACE_STAMPS].x);
}
