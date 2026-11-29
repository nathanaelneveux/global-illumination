//! Native regressions for geometry shared with extracted rendering frames.
use super::*;
use crate::{
    self as gi,
    naadf::{linear_index, volume_len},
    world::{AIR, PAGE_SIZE},
};

fn shared_visibility(
    context: &GpuTransportDevice,
    geometry: &([Buffer; 3], gi::render::GpuTraversalParams),
) -> u32 {
    let device = &context.device;
    let queue = &context.queue;
    let source = include_traversal(
        r#"
struct Params { counts: vec4<u32>, minimum: vec4<i32>, maximum: vec4<i32> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> directory: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> regions: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;
// #include voxel_traversal.wgsl
@compute @workgroup_size(1)
fn check() { output[0] = trace_domain(vec3(8.5, 5.01, 8.5), vec3(0.0, 1.0, 0.0), 768.0, true).status; }
"#,
    );
    let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
        label: Some("shared geometry lifetime"),
        source: ShaderSource::Wgsl(Cow::Owned(source)),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("shared geometry lifetime"),
        layout: None,
        module: &module,
        entry_point: Some("check"),
        compilation_options: default(),
        cache: None,
    });
    let mut params = UploadBuffer::new(
        device,
        "geometry test params",
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    );
    let mut bytes = Vec::new();
    for word in geometry
        .1
        .counts
        .to_array()
        .into_iter()
        .chain(geometry.1.minimum.to_array().map(|x| x as u32))
        .chain(geometry.1.maximum.to_array().map(|x| x as u32))
    {
        bytes.extend(word.to_le_bytes());
    }
    params.upload(device, queue, &bytes).unwrap();
    let output = UploadBuffer::new(
        device,
        "geometry test output",
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    );
    let readback = UploadBuffer::new(
        device,
        "geometry test result",
        BufferUsages::MAP_READ | BufferUsages::COPY_DST,
    );
    let group = device.create_bind_group(
        "shared geometry lifetime",
        &pipeline.get_bind_group_layout(0).into(),
        &[
            BindGroupEntry {
                binding: 0,
                resource: params.buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: geometry.0[0].as_entire_binding(),
            },
            BindGroupEntry {
                binding: 2,
                resource: geometry.0[1].as_entire_binding(),
            },
            BindGroupEntry {
                binding: 3,
                resource: geometry.0[2].as_entire_binding(),
            },
            BindGroupEntry {
                binding: 4,
                resource: output.buffer.as_entire_binding(),
            },
        ],
    );
    let mut encoder = device.create_command_encoder(&default());
    {
        let mut pass = encoder.begin_compute_pass(&default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &*group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output.buffer, 0, &readback.buffer, 0, 4);
    let submission = queue.submit([encoder.finish()]);
    let (sender, receiver) = mpsc::sync_channel(1);
    readback
        .buffer
        .slice(..4)
        .map_async(wgpu::MapMode::Read, move |r| {
            sender.send(r).unwrap();
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(5)),
        })
        .unwrap();
    receiver
        .recv_timeout(Duration::from_secs(1))
        .unwrap()
        .unwrap();
    let view = readback
        .buffer
        .slice(..4)
        .get_mapped_range()
        .expect("the buffer is mapped once map_async completes");
    let status = u32::from_le_bytes(view[..4].try_into().unwrap());
    drop(view);
    readback.buffer.unmap();
    status
}

#[test]
#[ignore = "native shared-geometry allocation lifetime regression"]
fn cells_growth_preserves_published_geometry_generation() {
    let mut gpu = super::tests::native_tracer();
    let mut before = vec![AIR; volume_len(PAGE_SIZE)];
    before[linear_index(UVec3::new(8, 4, 8), PAGE_SIZE)] = 2;
    for z in 0..32 {
        for y in 16..32 {
            for x in 0..32 {
                before[linear_index(UVec3::new(x, y, z), PAGE_SIZE)] = 2;
            }
        }
    }
    let mut after = vec![AIR; volume_len(PAGE_SIZE)];
    after[linear_index(UVec3::new(8, 4, 8), PAGE_SIZE)] = 2;
    after[linear_index(UVec3::new(8, 20, 8), PAGE_SIZE)] = 2;
    let scene = Arc::new(TransportScene::with_page_delta(
        &default(),
        vec![(IVec3::ZERO, before)],
        &[],
    ));
    let edited = Arc::new(TransportScene::with_page_delta(
        &scene,
        vec![(IVec3::ZERO, after)],
        &[],
    ));
    let emitters = Arc::new(EmissionDistribution::default());
    let mut probes = vec![SurfaceProbe::new(IVec3::new(8, 4, 8), 4)];
    gpu.trace(scene, &default(), &default(), &mut probes, 1, &emitters)
        .unwrap();
    let held = gpu.geometry_display().unwrap();
    let before_status = shared_visibility(&gpu.context, &held);
    gpu.trace(edited, &default(), &default(), &mut probes, 1, &emitters)
        .unwrap();
    let current = gpu.geometry_display().unwrap();
    assert_ne!(held.0[0].id(), current.0[0].id());
    assert_ne!(held.0[1].id(), current.0[1].id());
    assert_ne!(held.0[2].id(), current.0[2].id());
    let held_status = shared_visibility(&gpu.context, &held);
    let current_status = shared_visibility(&gpu.context, &current);
    eprintln!(
        "SHARED_GEOMETRY old_cells={} new_cells={} old_before_status={before_status} held_after_status={held_status} current_status={current_status}",
        held.0[2].size(),
        current.0[2].size()
    );
    assert_eq!(before_status, 1);
    assert_eq!(current_status, 1);
    assert_eq!(held_status, 1, "published old tuple must remain coherent");
}

#[test]
#[ignore = "native shared-geometry bounds and sparse-edit regression"]
fn geometry_bounds_detach_but_ordinary_edits_reuse_allocations() {
    let mut gpu = super::tests::native_tracer();
    let solid = vec![2; volume_len(PAGE_SIZE)];
    let base = Arc::new(TransportScene::with_page_delta(
        &default(),
        vec![(IVec3::ZERO, solid.clone())],
        &[],
    ));
    gpu.synchronize_geometry(&base).unwrap();
    let held = gpu.geometry_display().unwrap();
    assert_eq!(shared_visibility(&gpu.context, &held), 1);
    let moved = Arc::new(TransportScene::with_page_delta(
        &base,
        vec![(IVec3::new(2, 0, 0), solid.clone())],
        &[IVec3::ZERO],
    ));
    gpu.synchronize_geometry(&moved).unwrap();
    let current = gpu.geometry_display().unwrap();
    for i in 0..3 {
        assert_eq!(held.0[i].size(), current.0[i].size(), "no growth needed");
        assert_ne!(
            held.0[i].id(),
            current.0[i].id(),
            "bounds require a new generation"
        );
    }
    assert_eq!(shared_visibility(&gpu.context, &held), 1);
    assert_eq!(shared_visibility(&gpu.context, &current), 0);

    // Uniform material replacement changes headers, not directory or bounds.
    let edited = Arc::new(TransportScene::with_page_delta(
        &moved,
        vec![(IVec3::new(2, 0, 0), vec![3; solid.len()])],
        &[],
    ));
    let uploaded = gpu.uploaded_geometry_bytes;
    gpu.synchronize_geometry(&edited).unwrap();
    let changed = gpu.geometry_display().unwrap();
    for i in 0..3 {
        assert_eq!(current.0[i].id(), changed.0[i].id());
    }
    assert_eq!(gpu.uploaded_geometry_bytes - uploaded, 8 * 16);
    gpu.synchronize_geometry(&edited).unwrap();
    assert_eq!(
        gpu.uploaded_geometry_bytes - uploaded,
        8 * 16,
        "unchanged scenes do not upload"
    );
}

/// Traversal cost on a terrain-like scene: rays from above and from just
/// over the ground in hashed directions, strict and gap-crossing. Prints
/// the fastest of five timed dispatches. Same source in every build it
/// compares (a profiling aid, not a regression).
#[test]
#[ignore = "traversal microbenchmark"]
fn bench_traversal_on_terrain() {
    let mut gpu = super::tests::native_tracer();
    let height = |x: i32, z: i32| {
        20 + (12.0 * (x as f32 / 37.0).sin() + 10.0 * (z as f32 / 53.0).cos()) as i32
    };
    let mut pages = Vec::new();
    for pz in 0..12 {
        for px in 0..12 {
            for py in -1..6 {
                let page = IVec3::new(px, py, pz);
                let mut values = vec![AIR; volume_len(PAGE_SIZE)];
                for z in 0..32 {
                    for x in 0..32 {
                        let top = height(px * 32 + x, pz * 32 + z);
                        for y in 0..32 {
                            if py * 32 + y < top {
                                values[linear_index(
                                    UVec3::new(x as u32, y as u32, z as u32),
                                    PAGE_SIZE,
                                )] = 2;
                            }
                        }
                    }
                }
                pages.push((page, values));
            }
        }
    }
    let scene = Arc::new(TransportScene::with_page_delta(&default(), pages, &[]));
    gpu.synchronize_geometry(&scene).unwrap();
    let geometry = gpu.geometry_display().unwrap();
    let device = &gpu.context.device;
    let queue = &gpu.context.queue;
    for visible in [false, true] {
        let source = include_traversal(&format!(
            r#"
struct Params {{ counts: vec4<u32>, minimum: vec4<i32>, maximum: vec4<i32> }}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> directory: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> regions: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<atomic<u32>>;
// #include voxel_traversal.wgsl
fn ground(x: f32, z: f32) -> f32 {{
    return 20.0 + floor(12.0 * sin(x / 37.0) + 10.0 * cos(z / 53.0));
}}
@compute @workgroup_size(64)
fn bench(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    let h = pcg(i * 3u + 1u);
    let x = 16.5 + f32(h % 352u);
    let z = 16.5 + f32((h >> 9u) % 352u);
    var y = ground(x, z) + 1.5;
    if (i & 1u) == 0u {{ y = 120.5; }}
    let u = f32(pcg(h) & 0xffffu) / 65535.0;
    let v = f32(pcg(h ^ 0x9e3779b9u) & 0xffffu) / 65535.0;
    let phi = 6.2831853 * u;
    let c = 2.0 * v - 1.0;
    let s = sqrt(max(0.0, 1.0 - c * c));
    let direction = vec3(s * cos(phi), c, s * sin(phi));
    let result = trace_domain_limited(vec3(x, y, z), direction, 768.0, {visible}, 2048u);
    atomicAdd(&output[result.status & 3u], 1u);
}}
"#
        ));
        let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
            label: Some("traversal bench"),
            source: ShaderSource::Wgsl(Cow::Owned(source)),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("traversal bench"),
            layout: None,
            module: &module,
            entry_point: Some("bench"),
            compilation_options: default(),
            cache: None,
        });
        let mut params = UploadBuffer::new(
            device,
            "bench params",
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let mut bytes = Vec::new();
        for word in geometry
            .1
            .counts
            .to_array()
            .into_iter()
            .chain(geometry.1.minimum.to_array().map(|x| x as u32))
            .chain(geometry.1.maximum.to_array().map(|x| x as u32))
        {
            bytes.extend(word.to_le_bytes());
        }
        params.upload(device, queue, &bytes).unwrap();
        let mut output = UploadBuffer::new(
            device,
            "bench output",
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        output.ensure(device, 16).unwrap();
        let group = device.create_bind_group(
            "traversal bench",
            &pipeline.get_bind_group_layout(0).into(),
            &[
                BindGroupEntry {
                    binding: 0,
                    resource: params.buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: geometry.0[0].as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: geometry.0[1].as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: geometry.0[2].as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: output.buffer.as_entire_binding(),
                },
            ],
        );
        let rays = 1u32 << 20;
        let mut best = f64::MAX;
        for round in 0..7 {
            let mut encoder = device.create_command_encoder(&default());
            {
                let mut pass = encoder.begin_compute_pass(&default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &*group, &[]);
                pass.dispatch_workgroups(rays / 64, 1, 1);
            }
            let started = std::time::Instant::now();
            let submission = queue.submit([encoder.finish()]);
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(Duration::from_secs(10)),
                })
                .unwrap();
            if round >= 2 {
                best = best.min(started.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let words = super::maintenance_tests::read_words(&gpu.context, &output.buffer, 16);
        eprintln!(
            "BENCH visible={visible} rays={rays} best_ms={best:.3} statuses={:?} directory={} headers={}",
            &words[..4],
            geometry.1.counts.z + 1,
            gpu.packed.headers.len()
        );
    }
}

/// Point-lookup cost (`voxel_cell`), as the material does per pixel, on the
/// same terrain-like scene: voxels just above, at and below the ground.
#[test]
#[ignore = "lookup microbenchmark"]
fn bench_point_lookups_on_terrain() {
    let mut gpu = super::tests::native_tracer();
    let height = |x: i32, z: i32| {
        20 + (12.0 * (x as f32 / 37.0).sin() + 10.0 * (z as f32 / 53.0).cos()) as i32
    };
    let mut pages = Vec::new();
    let side: i32 = std::env::var("BENCH_PAGES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    for pz in 0..side {
        for px in 0..side {
            for py in -1..6 {
                let mut values = vec![AIR; volume_len(PAGE_SIZE)];
                for z in 0..32 {
                    for x in 0..32 {
                        let top = height(px * 32 + x, pz * 32 + z);
                        for y in 0..32 {
                            if py * 32 + y < top {
                                values[linear_index(
                                    UVec3::new(x as u32, y as u32, z as u32),
                                    PAGE_SIZE,
                                )] = 2;
                            }
                        }
                    }
                }
                pages.push((IVec3::new(px, py, pz), values));
            }
        }
    }
    let scene = Arc::new(TransportScene::with_page_delta(&default(), pages, &[]));
    gpu.synchronize_geometry(&scene).unwrap();
    let geometry = gpu.geometry_display().unwrap();
    let device = &gpu.context.device;
    let queue = &gpu.context.queue;
    let source = include_traversal(
        r#"
struct Params { counts: vec4<u32>, minimum: vec4<i32>, maximum: vec4<i32> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> directory: array<vec4<i32>>;
@group(0) @binding(2) var<storage, read> regions: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<atomic<u32>>;
// #include voxel_traversal.wgsl
fn ground(x: f32, z: f32) -> f32 {
    return 20.0 + floor(12.0 * sin(x / 37.0) + 10.0 * cos(z / 53.0));
}
@compute @workgroup_size(64)
fn bench(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    // Neighbouring invocations look up neighbouring voxels, as pixels do.
    let span = f32((params.maximum.x - params.minimum.x + 1) * 16) - 32.0;
    let x = 16 + i32(f32((i % 2048u) / 6u) / 341.0 * span);
    let z = 16 + i32(f32((i / 2048u) % 340u) / 340.0 * span);
    let y = i32(ground(f32(x), f32(z))) - 2 + i32(i % 6u);
    var sum = 0u;
    for (var k = 0; k < 6; k++) {
        let cell = voxel_cell(vec3(x + k, y, z));
        sum += cell.x + u32(voxel_stride(vec3(x, y + k, z)));
    }
    atomicAdd(&output[sum & 3u], 1u);
}
"#,
    );
    let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
        label: Some("lookup bench"),
        source: ShaderSource::Wgsl(Cow::Owned(source)),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lookup bench"),
        layout: None,
        module: &module,
        entry_point: Some("bench"),
        compilation_options: default(),
        cache: None,
    });
    let mut params = UploadBuffer::new(
        device,
        "bench params",
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    );
    let mut bytes = Vec::new();
    for word in geometry
        .1
        .counts
        .to_array()
        .into_iter()
        .chain(geometry.1.minimum.to_array().map(|x| x as u32))
        .chain(geometry.1.maximum.to_array().map(|x| x as u32))
    {
        bytes.extend(word.to_le_bytes());
    }
    params.upload(device, queue, &bytes).unwrap();
    let mut output = UploadBuffer::new(
        device,
        "bench output",
        BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    );
    output.ensure(device, 16).unwrap();
    let group = device.create_bind_group(
        "lookup bench",
        &pipeline.get_bind_group_layout(0).into(),
        &[
            BindGroupEntry {
                binding: 0,
                resource: params.buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: geometry.0[0].as_entire_binding(),
            },
            BindGroupEntry {
                binding: 2,
                resource: geometry.0[1].as_entire_binding(),
            },
            BindGroupEntry {
                binding: 3,
                resource: geometry.0[2].as_entire_binding(),
            },
            BindGroupEntry {
                binding: 4,
                resource: output.buffer.as_entire_binding(),
            },
        ],
    );
    let invocations = 2048u32 * 340 * 6;
    let mut best = f64::MAX;
    for round in 0..9 {
        let mut encoder = device.create_command_encoder(&default());
        {
            let mut pass = encoder.begin_compute_pass(&default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &*group, &[]);
            pass.dispatch_workgroups(invocations / 64, 1, 1);
        }
        let started = std::time::Instant::now();
        let submission = queue.submit([encoder.finish()]);
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(10)),
            })
            .unwrap();
        if round >= 3 {
            best = best.min(started.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let words = super::maintenance_tests::read_words(&gpu.context, &output.buffer, 16);
    eprintln!(
        "LOOKUP invocations={invocations} lookups={} best_ms={best:.3} sums={:?}",
        invocations * 12,
        &words[..4]
    );
}

/// What tallying demand costs the path tracer: the same paths over a
/// terrain-like scene (12 by 12 pages declared, so rays that leave sideways
/// or upward end undeclared and are tallied), with and without a host
/// holding `VoxelGiDemand`. Prints the fastest of 15 batches each,
/// interleaved, timed from submission to readback (both arms upload and
/// read back the same). A profiling aid, not a regression.
#[test]
#[ignore = "path demand microbenchmark"]
fn bench_path_demand_on_terrain() {
    use crate::sources::DirectionalTransportLight;
    let mut gpu = super::tests::native_tracer();
    let height = |x: i32, z: i32| {
        20 + (12.0 * (x as f32 / 37.0).sin() + 10.0 * (z as f32 / 53.0).cos()) as i32
    };
    let mut pages = Vec::new();
    for pz in 0..12 {
        for px in 0..12 {
            for py in -1..6 {
                let mut values = vec![AIR; volume_len(PAGE_SIZE)];
                for z in 0..32 {
                    for x in 0..32 {
                        let top = height(px * 32 + x, pz * 32 + z);
                        for y in 0..32 {
                            if py * 32 + y < top {
                                values[linear_index(
                                    UVec3::new(x as u32, y as u32, z as u32),
                                    PAGE_SIZE,
                                )] = 2;
                            }
                        }
                    }
                }
                pages.push((IVec3::new(px, py, pz), values));
            }
        }
    }
    let scene = Arc::new(TransportScene::with_page_delta(&default(), pages, &[]));
    let sources = TransportSources {
        directional: vec![DirectionalTransportLight {
            direction: Vec3::new(0.4, 0.8, 0.3).normalize(),
            radiance: Vec3::ONE,
            custom_visible: Vec3::ZERO,
        }],
        ..default()
    };
    let materials = VoxelGiMaterials::default();
    let emitters = Arc::new(crate::emission::EmissionDistribution::default());
    // Ground voxels across the whole terrain, lit on their top face.
    let probes: Vec<_> = (0..4096)
        .map(|i| {
            let x = 8 + (i % 64) * 6;
            let z = 8 + (i / 64) * 6;
            SurfaceProbe::new(IVec3::new(x, height(x, z) - 1, z), 1 << 2)
        })
        .collect();
    let mut fastest = [f32::INFINITY; 2];
    for round in 0..16 {
        for demand in [false, true] {
            let mut work = TraceWork::from_probes(&probes);
            work.demand = demand;
            let started = std::time::Instant::now();
            gpu.trace_compact(
                scene.clone(),
                &sources,
                &materials,
                &mut work,
                256,
                &emitters,
            )
            .unwrap();
            let ms = started.elapsed().as_secs_f32() * 1000.0;
            // The first round warms pipelines and uploads geometry.
            if round > 0 {
                fastest[usize::from(demand)] = fastest[usize::from(demand)].min(ms);
            }
        }
    }
    // The tally is never cleared here (the view passes clear it four times
    // a second): it holds every page all rounds reached.
    let words = super::maintenance_tests::read_words(
        &gpu.context,
        &gpu.demand_tally.buffer,
        crate::demand::TALLY_BYTES as u64,
    );
    let slots = words[4..].chunks_exact(8).filter(|slot| slot[0] != 0);
    let weight: u64 = slots.clone().map(|slot| u64::from(slot[1])).sum();
    println!(
        "tally: {} pages, {:.0}% of paths ended undeclared, {} overflowed",
        slots.count(),
        weight as f64 / (f64::from(words[1]) * 64.0 * 64.0) * 100.0,
        words[0]
    );
    println!(
        "4096 faces x 256 paths: demand off {:.3} ms, on {:.3} ms ({:+.1}%)",
        fastest[0],
        fastest[1],
        (fastest[1] / fastest[0] - 1.0) * 100.0
    );
}
