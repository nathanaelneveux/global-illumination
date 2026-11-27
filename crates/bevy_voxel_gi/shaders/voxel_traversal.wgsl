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
// The directory has two levels (`gpu_scene.rs`): uniform pages are one
// entry tagged PAGE_TAG, under a salted hash; every other page keeps its
// regions' entries.
const PAGE_TAG: i32 = 0x40000000;
const PAGE_SALT: u32 = 0x5bd1e995u;
fn lookup_key(coordinate: vec3<i32>, page: bool) -> u32 {
    var hash = hash_voxel(coordinate);
    if page { hash = pcg(hash ^ PAGE_SALT); }
    var slot = hash & params.counts.z;
    for (var attempt = 0u; attempt < 32u; attempt += 1u) {
        let entry = directory[slot];
        if entry.w == -1 { return 0xffffffffu; }
        if all(entry.xyz == coordinate) && ((entry.w & PAGE_TAG) != 0) == page {
            return u32(entry.w & (PAGE_TAG - 1));
        }
        slot = (slot + 1u) & params.counts.z;
    }
    return 0xffffffffu;
}
fn lookup_region(coordinate: vec3<i32>) -> u32 {
    return lookup_key(coordinate, false);
}
// The header covering a region: its own, else its uniform page's (or none).
// Regions first: most lookups land near surfaces, in mixed pages.
fn lookup_cell(region: vec3<i32>) -> u32 {
    let index = lookup_key(region, false);
    if index != 0xffffffffu { return index; }
    return lookup_key(region >> vec3<u32>(1u), true);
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
    let index = lookup_cell(region);
    if index == 0xffffffffu { return vec2(256u, 0u); }
    let metadata = regions[index];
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
    let index = lookup_cell(region);
    if index == 0xffffffffu { return 1; }
    return 1 << ((regions[index].w >> 28u) & 7u);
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
        let index = lookup_cell(region);
        if index != 0xffffffffu && regions[index].x != 1u { return true; }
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
    var last_region = vec3<i32>(0x7fffffff);
    // The uniform page `metadata` belongs to, if any: its other regions need
    // no lookup.
    var last_page = vec3<i32>(0x7fffffff);
    // The skip box of the current region when empty (negative, positive
    // extents): its header's, or for an air page, its own from the page's
    // boxes in `cells`.
    var box_negative = 0u;
    var box_positive = 0u;
    var metadata = vec4<u32>(0u);
    for (var step = 0u; step < max_steps; step += 1u) {
        if distance > max_distance { return result; }
        let voxel = vec3<i32>(floor(position));
        let region = voxel >> vec3<u32>(4u);
        if !in_bounds(region) {
            // Leaving everything declared is still a guess that the space
            // beyond is empty: mark the first page outside for demand, as
            // for a gap inside (status stays escaped).
            if visible_geometry {
                if !gap_crossed {
                    gap_crossed = true;
                    gap_region = region;
                }
            } else {
                result.material = UNDECLARED;
                result.voxel = region;
            }
            return result;
        }
        if any(last_region != region) {
            if any((region >> vec3<u32>(1u)) != last_page) {
                last_page = vec3<i32>(0x7fffffff);
                var index = lookup_key(region, false);
                var page_entry = false;
                if index == 0xffffffffu {
                    index = lookup_key(region >> vec3<u32>(1u), true);
                    page_entry = true;
                }
                if index == 0xffffffffu {
                    if visible_geometry {
                        if !gap_crossed {
                            gap_crossed = true;
                            gap_region = region;
                        }
                        let advance = advance_box(position, direction, region, vec3(0), vec3(0), 16.0);
                        distance += advance.w;
                        position += direction * advance.w;
                        normal = advance.xyz;
                        continue;
                    }
                    result.status = select(0u, 2u, geometry_ahead(position, direction, max_distance - distance));
                    result.material = UNDECLARED;
                    result.voxel = region;
                    return result;
                }
                metadata = regions[index];
                box_negative = metadata.z;
                box_positive = metadata.w;
                if page_entry { last_page = region >> vec3<u32>(1u); }
            }
            last_region = region;
            // An air page keeps each of its regions' skip boxes in `cells`.
            if all((region >> vec3<u32>(1u)) == last_page) && metadata.x == 1u {
                let local = vec3<u32>(region & vec3<i32>(1));
                let at = metadata.y + 2u * (local.x + 2u * local.y + 4u * local.z);
                box_negative = cells[at];
                box_positive = cells[at + 1u];
            }
        }
        var advance = vec4(0.0);
        if metadata.x == 1u {
            advance = advance_box(position, direction, region, unpack_bytes(box_negative), unpack_bytes(box_positive), 16.0);
        } else {
            var material = metadata.y;
            if metadata.x == 3u {
                let local = vec3<u32>(voxel & vec3<i32>(15));
                let brick = local / 4u;
                let brick_data = cells[metadata.y + (brick.z * 4u + brick.y) * 4u + brick.x];
                let brick_state = brick_data & 3u;
                if brick_state == 0u {
                    let extents = brick_data >> 2u;
                    advance = advance_box(position, direction, region * 4 + vec3<i32>(brick), negative_extents(extents), positive_extents(extents), 4.0);
                    material = 256u;
                } else if brick_state == 1u {
                    material = brick_data >> 2u;
                } else {
                    let inner = local & vec3<u32>(3u);
                    let index = (inner.z * 4u + inner.y) * 4u + inner.x;
                    let word = cells[(brick_data >> 2u) + index / 2u];
                    let cell = (word >> ((index & 1u) * 16u)) & 65535u;
                    material = select(256u, cell >> 1u, (cell & 1u) != 0u);
                    if material == 256u {
                        let extents = cell >> 1u;
                        advance = advance_box(position, direction, voxel, negative_extents(extents), positive_extents(extents), 1.0);
                    }
                }
            }
            if material != 256u {
                result.voxel = voxel;
                result.material = material;
                result.position = position;
                result.normal = normal;
                result.status = 1u;
                return result;
            }
        }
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
