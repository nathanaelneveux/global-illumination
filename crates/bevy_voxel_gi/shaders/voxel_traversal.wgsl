// Voxel traversal shared by world-space transport (voxel_trace.wgsl) and
// the terrain material (voxel_transport.wgsl), included textually so near and
// far lighting traverse the same geometry with the same code. Each includer
// declares `params` (with `counts.z` the directory mask and `minimum`/`maximum`
// the region bounds), `directory`, `regions` and `cells`.

struct RayResult {
    voxel: vec3<i32>,
    material: u32,
    position: vec3<f32>,
    status: u32, // 0 escaped, 1 hit, 2 unknown, 3 cut at the diffuse reach
    normal: vec3<f32>,
}
// `material` of a strict ray that stopped at a region missing from the
// directory or left the declared bounds (undeclared space): `voxel` holds
// that region's coordinates and `status` says whether declared geometry lay
// beyond it (2) or not (0).
const UNDECLARED: u32 = 0xfffffffeu;
// The first missing region a `visible_geometry` ray crossed as air, or the
// first region past the declared bounds it left through, for
// demand (`gap_crossed` says whether there was one). Reset by every trace.
var<private> gap_region: vec3<i32>;
var<private> gap_crossed: bool;

// Exact voxel-axis normals. Quantized prepass normals must first select their
// dominant axis; a miss has no normal and returns the inactive face sentinel.
fn face_index_of(normal: vec3<f32>) -> u32 {
    if normal.x != 0.0 { return select(0u, 1u, normal.x < 0.0); }
    if normal.y != 0.0 { return select(2u, 3u, normal.y < 0.0); }
    if normal.z != 0.0 { return select(4u, 5u, normal.z < 0.0); }
    return 6u;
}

fn pcg(value: u32) -> u32 {
    let state = value * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn hash_voxel(voxel: vec3<i32>) -> u32 {
    return pcg(pcg(pcg(bitcast<u32>(voxel.x)) ^ bitcast<u32>(voxel.y)) ^ bitcast<u32>(voxel.z));
}
// The directory is keyed by page (`gpu_scene.rs`). Every word is a node:
// `(first header << 3) | child mask`. A solid page's mask is 0, so its one
// header (laid out like a solid region's) covers all its regions; any other
// page's is 7, over its eight regions' consecutive headers. A region's header
// is then `page_region`, the same arithmetic for both, after one miss test on
// the word. Headers are regions' types 1-3 either way.
const MISSING: u32 = 0xffffffffu;
fn page_slot(region: vec3<i32>) -> u32 {
    let local = vec3<u32>(region & vec3<i32>(1));
    return local.x + 2u * local.y + 4u * local.z;
}
fn lookup_page(page: vec3<i32>) -> u32 {
    var slot = hash_voxel(page) & params.counts.z;
    for (var attempt = 0u; attempt < 32u; attempt += 1u) {
        let entry = directory[slot];
        if entry.w == -1 { return 0xffffffffu; }
        if all(entry.xyz == page) { return u32(entry.w); }
        slot = (slot + 1u) & params.counts.z;
    }
    return 0xffffffffu;
}
// The word of the page holding a region, or MISSING.
fn region_word(region: vec3<i32>) -> u32 {
    return lookup_page(region >> vec3<u32>(1u));
}
// The header covering a region of a present page: its own or its page's.
fn page_region(node: u32, region: vec3<i32>) -> u32 {
    return (node >> 3u) + (page_slot(region) & node);
}

fn in_bounds(region: vec3<i32>) -> bool {
    return all(region >= params.minimum.xyz) && all(region <= params.maximum.xyz);
}

// Point lookup for raster receiver identity and emission. 256 denotes air or
// absent geometry; transport rays retain their separate unknown-space policy.
fn voxel_material(voxel: vec3<i32>) -> u32 {
    return voxel_cell(voxel).x;
}
// Material and the region's stride log2 (see `voxel_stride`) in one lookup.
fn voxel_cell(voxel: vec3<i32>) -> vec2<u32> {
    let region = vec3<i32>(floor(vec3<f32>(voxel) / 16.0));
    if !in_bounds(region) { return vec2(256u, 0u); }
    let node = region_word(region);
    if node == MISSING { return vec2(256u, 0u); }
    let metadata = regions[page_region(node, region)];
    let stride = (metadata.w >> 28u) & 7u;
    if metadata.x == 1u { return vec2(256u, stride); }
    if metadata.x != 3u { return vec2(metadata.y, stride); }
    let local = vec3<u32>(voxel & vec3<i32>(15));
    let brick = local / 4u;
    let word = cells[metadata.y + (brick.z * 4u + brick.y) * 4u + brick.x];
    if (word & 3u) == 0u { return vec2(256u, stride); }
    if (word & 3u) == 1u { return vec2(word >> 2u, stride); }
    let inner = local & vec3<u32>(3u);
    let cell_index = (inner.z * 4u + inner.y) * 4u + inner.x;
    let cell = (cells[(word >> 2u) + cell_index / 2u] >> ((cell_index & 1u) * 16u)) & 65535u;
    return vec2(select(256u, cell >> 1u, (cell & 1u) != 0u), stride);
}
// A coarse page (`PageSample` stride > 1) is solid or air in aligned blocks
// of its stride; header w bits 28-30 hold its log2. The view tier gives each
// block face one receiver, keyed by the block's minimum voxel.
fn voxel_stride(voxel: vec3<i32>) -> i32 {
    let region = vec3<i32>(floor(vec3<f32>(voxel) / 16.0));
    if !in_bounds(region) { return 1; }
    let node = region_word(region);
    if node == MISSING { return 1; }
    return 1 << ((regions[page_region(node, region)].w >> 28u) & 7u);
}
fn unpack_bytes(value: u32) -> vec3<i32> {
    return vec3<i32>(i32(value & 255u), i32((value >> 8u) & 255u), i32((value >> 16u) & 255u));
}
fn negative_extents(bits: u32) -> vec3<i32> {
    return vec3<i32>(i32(bits & 3u), i32((bits >> 4u) & 3u), i32((bits >> 8u) & 3u));
}
fn positive_extents(bits: u32) -> vec3<i32> {
    return vec3<i32>(i32((bits >> 2u) & 3u), i32((bits >> 6u) & 3u), i32((bits >> 10u) & 3u));
}
fn advance_box(position: vec3<f32>, direction: vec3<f32>, cell: vec3<i32>, negative: vec3<i32>, positive: vec3<i32>, size: f32) -> vec4<f32> {
    let minimum = vec3<f32>(cell - negative) * size;
    let maximum = vec3<f32>(cell + positive + vec3(1)) * size;
    let moving = abs(direction) > vec3(1e-8);
    let plane = select(minimum, maximum, direction > vec3(0.0));
    let raw = (plane - position) / select(vec3(1.0), direction, moving);
    let travel = select(vec3(1e30), raw, moving & (raw >= vec3(-0.001)) & (raw < vec3(1e30)));
    // Match the scalar XYZ ordering, including a tiny negative crossing after
    // roundoff: each accepted crossing is clamped before considering the next.
    let choose_y = travel.y < max(travel.x, 0.0);
    let distance_xy = max(select(travel.x, travel.y, choose_y), 0.0);
    let choose_z = travel.z < distance_xy;
    let distance = max(select(distance_xy, travel.z, choose_z), 0.0);
    let axis_xy = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), choose_y);
    let axis = select(axis_xy, vec3(0.0, 0.0, 1.0), choose_z);
    let normal = select(vec3(0.0), axis * select(vec3(1.0), vec3(-1.0), direction > vec3(0.0)), distance < 1e30);
    return vec4(normal, max(distance + 0.001, 0.001));
}
fn geometry_ahead(start: vec3<f32>, direction: vec3<f32>, max_distance: f32) -> bool {
    var position = start;
    var remaining = max_distance;
    for (var step = 0u; step < 2048u; step += 1u) {
        let region = vec3<i32>(floor(position / 16.0));
        if remaining < 0.0 || !in_bounds(region) { return false; }
        let node = region_word(region);
        if node != MISSING && regions[page_region(node, region)].x != 1u { return true; }
        let travel = advance_box(position, direction, region, vec3(0), vec3(0), 16.0).w;
        position += direction * travel;
        remaining -= travel;
    }
    return true;
}
fn trace_domain(origin: vec3<f32>, direction: vec3<f32>, max_distance: f32, visible_geometry: bool) -> RayResult {
    return trace_domain_limited(origin, direction, max_distance, visible_geometry, 2048u);
}
// As `trace_domain`, stopping after `max_steps` traversal steps with status 2.
fn trace_domain_limited(origin: vec3<f32>, direction: vec3<f32>, max_distance: f32, visible_geometry: bool, max_steps: u32) -> RayResult {
    var result: RayResult;
    gap_crossed = false;
    var near = -1e30;
    var far = 1e30;
    var normal = vec3(0.0);
    let minimum = vec3<f32>(params.minimum.xyz) * 16.0;
    let maximum = vec3<f32>(params.maximum.xyz + vec3(1)) * 16.0;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        if abs(direction[axis]) <= 1e-8 {
            if origin[axis] < minimum[axis] || origin[axis] > maximum[axis] { return result; }
            continue;
        }
        let first = (minimum[axis] - origin[axis]) / direction[axis];
        let second = (maximum[axis] - origin[axis]) / direction[axis];
        if min(first, second) > near {
            near = min(first, second);
            normal = vec3(0.0);
            normal[axis] = select(1.0, -1.0, first < second);
        }
        far = min(far, max(first, second));
    }
    if far < max(near, 0.0) { return result; }
    var distance = max(near, 0.0) + 0.001;
    var position = origin + direction * distance;
    // The ray ends at its reach or where it leaves the declared bounds.
    let limit = min(max_distance, far);
    var last_region = vec3<i32>(0x7fffffff);
    var metadata = vec4<u32>(0u);
    for (var step = 0u; step < max_steps; step += 1u) {
        let voxel = vec3<i32>(floor(position));
        let region = voxel >> vec3<u32>(4u);
        if distance > limit {
            // Leaving everything declared (the bounds' far side, within
            // reach) is still a guess that the space beyond is empty: mark
            // the first page outside for demand, as for a gap inside
            // (status stays escaped). Rounding can leave the position just
            // inside: the first region outside is then the next one.
            if distance <= max_distance {
                var outside = region;
                if in_bounds(region) {
                    let exit = advance_box(position, direction, region, vec3(0), vec3(0), 16.0);
                    outside = vec3<i32>(floor(position + direction * exit.w)) >> vec3<u32>(4u);
                }
                if visible_geometry {
                    if !gap_crossed {
                        gap_crossed = true;
                        gap_region = outside;
                    }
                } else {
                    result.material = UNDECLARED;
                    result.voxel = outside;
                }
            }
            return result;
        }
        // Each level only chooses the box to skip (its cell, extents and
        // size) or the material hit; one step below advances the ray.
        if any(last_region != region) {
            // One lookup per region entered, page then slot; keeping the
            // page's node between its regions measured no faster.
            let node = region_word(region);
            if node == MISSING {
                if !visible_geometry {
                    result.status = select(0u, 2u, geometry_ahead(position, direction, max_distance - distance));
                    result.material = UNDECLARED;
                    result.voxel = region;
                    return result;
                }
                if !gap_crossed {
                    gap_crossed = true;
                    gap_region = region;
                }
                // Crossed as air: an empty region with a bare box.
                metadata = vec4<u32>(1u, 0u, 0u, 0u);
            } else {
                metadata = regions[page_region(node, region)];
            }
            last_region = region;
        }
        // The region: air with its box, or one material throughout.
        var cell = region;
        var size = 16.0;
        var negative = unpack_bytes(metadata.z);
        var positive = unpack_bytes(metadata.w);
        var material = select(metadata.y, 256u, metadata.x == 1u);
        if metadata.x == 3u {
            // Its brick: empty with a box, one material, or cells.
            let local = vec3<u32>(voxel & vec3<i32>(15));
            let brick = local / 4u;
            let brick_data = cells[metadata.y + (brick.z * 4u + brick.y) * 4u + brick.x];
            let brick_state = brick_data & 3u;
            var extents = brick_data >> 2u;
            cell = region * 4 + vec3<i32>(brick);
            size = 4.0;
            material = select(256u, extents, brick_state == 1u);
            if brick_state == 2u {
                // Its voxel: solid, or empty with a box.
                let inner = local & vec3<u32>(3u);
                let index = (inner.z * 4u + inner.y) * 4u + inner.x;
                let word = cells[(brick_data >> 2u) + index / 2u];
                let value = (word >> ((index & 1u) * 16u)) & 65535u;
                extents = value >> 1u;
                cell = voxel;
                size = 1.0;
                material = select(256u, extents, (value & 1u) != 0u);
            }
            negative = negative_extents(extents);
            positive = positive_extents(extents);
        }
        if material != 256u {
            result.voxel = voxel;
            result.material = material;
            result.position = position;
            result.normal = normal;
            result.status = 1u;
            return result;
        }
        let advance = advance_box(position, direction, cell, negative, positive, size);
        distance += advance.w;
        position += direction * advance.w;
        normal = advance.xyz;
    }
    // Out of steps: status 2 like unloaded space, tagged so a step-budgeted
    // caller (`trace` with BUDGETED_RAYS) can count it as a miss.
    result.status = 2u;
    result.material = 0xffffffffu;
    return result;
}
