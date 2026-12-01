//! Qualification of the view receiver/path layout before render-graph wiring.
//! Raw matched prefixes: no display filter, temporal blend or borrowed evidence.
use super::*;
use crate::{research, sampling, world::FACE_OFFSETS};

use view::{PATH_BYTES, TAIL_BYTES};

const PATH_WORDS: usize = PATH_BYTES / 4;
const DETAIL_BYTES: usize = 64;
const DETAIL_WORDS: usize = DETAIL_BYTES / 4;
const TAIL_WORDS: usize = TAIL_BYTES / 4;
mod wave;

#[derive(Clone, Copy, Default, ShaderType)]
struct ViewReceiver {
    surface: Vec3,
    face: u32,
    voxel: IVec3,
    sequence: u32,
}

fn shader() -> String {
    compose(include_str!("../../shaders/voxel_view_trace.wgsl"))
}

#[test]
fn view_path_shader_and_receiver_layout_validate() {
    let source = shader();
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(crate::gpu::std430(&vec![ViewReceiver::default()]).len(), 32);
    for (name, bytes) in [
        ("ViewReceiver", 32),
        ("ViewPath", PATH_BYTES),
        ("ViewPathDetail", DETAIL_BYTES),
        ("ViewContinuation", TAIL_BYTES),
        ("ViewWave", 16),
    ] {
        let layout = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(name))
            .unwrap()
            .1;
        let naga::TypeInner::Struct { span, .. } = &layout.inner else {
            panic!("{name} must be a struct")
        };
        assert_eq!(*span as usize, bytes, "{name} layout");
    }
}

/// Runs the actual far consumer with the near tracer's uploaded model and
/// frozen raw-cache bindings. Test readback only; the eventual view owner keeps
/// these records GPU-resident and supplies receivers from its first-hit pass.
/// Returns the `ViewPath` and `ViewPathDetail` words.
fn view_paths(gpu: &GpuTracer, receivers: &[ViewReceiver], samples: u32) -> (Vec<u32>, Vec<u32>) {
    view_paths_with_depth(gpu, receivers, samples, gpu.pipeline_key.0)
}

fn view_paths_with_depth(
    gpu: &GpuTracer,
    receivers: &[ViewReceiver],
    samples: u32,
    depth: u32,
) -> (Vec<u32>, Vec<u32>) {
    let context = &gpu.context;
    let device = &context.device;
    let queue = &context.queue;
    let scope = device
        .wgpu_device()
        .push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
        label: Some("Matched view transport"),
        source: ShaderSource::Wgsl(shader().into()),
    });
    let constants = [
        ("DIFFUSE_HITS", f64::from(depth)),
        ("LIMITED_REACH", f64::from(gpu.pipeline_key.1)),
    ];
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Matched view paths"),
        layout: None,
        module: &module,
        entry_point: Some("trace_view_paths"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..default()
        },
        cache: None,
    });
    let mut inputs = UploadBuffer::new(
        device,
        "View receivers",
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    );
    inputs
        .upload(device, queue, &crate::gpu::std430(&receivers.to_vec()))
        .unwrap();
    let count = receivers.len() * samples as usize;
    // Dirty outputs and trailing guards check inactive lanes and partial workgroups.
    let output = |label, bytes| {
        let mut buffer = UploadBuffer::new(
            device,
            label,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        );
        buffer
            .upload(device, queue, &vec![0xa5; (count + 1) * bytes])
            .unwrap();
        buffer
    };
    let paths = output("View path records", PATH_BYTES);
    let details = output("View path details", DETAIL_BYTES);
    let (state, index) = gpu
        .resident
        .as_ref()
        .map(|r| r.cache_buffers())
        .unwrap_or((&gpu.external_cache.0, &gpu.external_cache.1));
    let bindings = [
        &gpu.params,
        &gpu.directory,
        &gpu.regions,
        &gpu.cells,
        &gpu.materials,
        &gpu.lights,
        &inputs,
        &paths,
        &gpu.emitters,
        state,
        index,
        &gpu.demand_tally,
        &details,
    ];
    let entries: Vec<_> = bindings
        .iter()
        .enumerate()
        .map(|(binding, buffer)| BindGroupEntry {
            binding: binding as u32,
            resource: buffer.buffer.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(
        "View path inputs",
        &pipeline.get_bind_group_layout(0).into(),
        &entries,
    );
    let mut encoder = device.create_command_encoder(&default());
    {
        let mut pass = encoder.begin_compute_pass(&default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
    }
    queue.submit([encoder.finish()]);
    let read = |buffer: &UploadBuffer, stride: usize| {
        let mut words = super::maintenance_tests::read_words(
            context,
            &buffer.buffer,
            ((count + 1) * stride * 4) as u64,
        );
        let guard = words.split_off(count * stride);
        assert!(
            guard.iter().all(|&word| word == 0xa5a5a5a5),
            "partial workgroup overwrote guard"
        );
        words
    };
    let records = (read(&paths, PATH_WORDS), read(&details, DETAIL_WORDS));
    if let Some(error) = bevy::tasks::block_on(scope.pop()) {
        panic!("view transport validation: {error}");
    }
    records
}

fn vector(words: &[u32]) -> Vec3 {
    Vec3::new(
        f32::from_bits(words[0]),
        f32::from_bits(words[1]),
        f32::from_bits(words[2]),
    )
}

fn receivers(work: &TraceWork, first: u32) -> Vec<ViewReceiver> {
    work.faces
        .iter()
        .map(|face| ViewReceiver {
            surface: face.voxel.as_vec3()
                + Vec3::splat(0.5)
                + FACE_OFFSETS[face.face].as_vec3() * 0.5,
            face: face.face as u32,
            voxel: face.voxel,
            sequence: first,
        })
        .collect()
}

fn compare(gpu: &GpuTracer, work: &TraceWork, first: u32, samples: u32) -> (usize, usize) {
    let receivers = receivers(work, first);
    let (paths, details) = view_paths(gpu, &receivers, samples);
    let mut hits = 0;
    let mut unknown = 0;
    for (((receiver, near), paths), details) in receivers
        .iter()
        .zip(&work.faces)
        .zip(paths.chunks_exact(samples as usize * PATH_WORDS))
        .zip(details.chunks_exact(samples as usize * DETAIL_WORDS))
    {
        let mut sum = Vec3::ZERO;
        let mut count = 0;
        for (sample, (path, detail)) in paths
            .chunks_exact(PATH_WORDS)
            .zip(details.chunks_exact(DETAIL_WORDS))
            .enumerate()
        {
            assert_eq!(vector(path), receiver.surface);
            assert_eq!(path[3], first + sample as u32);
            assert_eq!(&path[4..7], &receiver.voxel.to_array().map(|v| v as u32));
            assert_eq!(path[7], receiver.face);
            assert_eq!(
                detail[3],
                sampling::stream_id(receiver.voxel, receiver.face)
            );
            let direction = vector(detail);
            let normal = FACE_OFFSETS[receiver.face as usize].as_vec3();
            assert!((direction.length() - 1.0).abs() < 1e-5);
            assert!(normal.dot(direction) > 0.0);
            assert!(detail[7] <= 3);
            if detail[7] == 1 {
                hits += 1;
                assert!(
                    detail[11] < 6 && detail[15] > 0,
                    "hit geometry/material retained"
                );
                assert!(vector(&detail[4..]).is_finite());
            }
            assert!(path[11] <= 1);
            if path[11] == 0 {
                unknown += 1;
                continue;
            }
            count += 1;
            let energy = vector(&path[8..]) + vector(&path[12..]);
            assert!(energy.is_finite() && energy.min_element() >= 0.0);
            sum += energy;
            assert!((vector(&detail[12..]) - near.direct).abs().max_element() < 2e-5);
        }
        assert_eq!(
            count, near.samples,
            "known black paths still count; unknown paths do not"
        );
        let far = sum / count.max(1) as f32;
        let error = (far - near.radiance).abs().max_element();
        assert!(
            error <= 2e-5 * (1.0 + near.radiance.max_element()),
            "{:?}/{} prefix {first}+{samples}: near={:?} far={far:?}",
            receiver.voxel,
            receiver.face,
            near.radiance
        );
    }
    (hits, unknown)
}

#[test]
#[ignore = "native raw near/view matched-prefix qualification"]
fn view_paths_match_near_prefixes_across_sources_and_reach() {
    let native = super::tests::native_tracer();
    for (name, fixture) in [
        ("hallway", research::hallway()),
        ("skylight", research::skylight_room()),
        ("cave", research::cave()),
    ] {
        let emitters = Arc::new(EmissionDistribution::build(
            &fixture.scene,
            &fixture.materials,
        ));
        let probes: Vec<_> = fixture
            .receivers
            .iter()
            .step_by((fixture.receivers.len() / 12).max(1))
            .take(12)
            .cloned()
            .collect();
        for (first, samples, bounces, reach) in
            [(0, 16, 1, 768.0), (257, 64, 3, 768.0), (2048, 17, 3, 32.0)]
        {
            let mut gpu = GpuTracer::with_kernel(native.context.clone(), false).unwrap();
            let mut work = TraceWork::from_probes(&probes);
            work.transport = super::super::TransportSettings { bounces, reach };
            for face in &mut work.faces {
                face.sequence = first;
            }
            gpu.trace_compact(
                fixture.scene.clone(),
                &fixture.sources,
                &fixture.materials,
                &mut work,
                samples,
                &emitters,
            )
            .unwrap();
            let (hits, unknown) = compare(&gpu, &work, first, samples);
            eprintln!(
                "VIEW_PARITY {name}: {} receivers x {samples}, first={first}, bounces={bounces}, reach={reach}, hits={hits}, unknown={unknown}",
                work.faces.len()
            );
        }
    }
}

#[test]
#[ignore = "native dark, missing geometry and inactive-lane accounting"]
fn view_paths_preserve_dark_unknown_and_inactive_measurements() {
    use crate::{naadf::volume_len, world::PAGE_SIZE};
    let mut gpu = GpuTracer::with_kernel(super::tests::native_tracer().context, false).unwrap();
    let (scene, _, probes) = super::tests::open_floor_fixture();
    let sources = TransportSources {
        environment: Vec3::ZERO,
        directional: vec![],
        points: vec![],
    };
    let emitters = Arc::new(EmissionDistribution::default());
    for gap in [false, true] {
        let scene = if gap {
            Arc::new(TransportScene::with_page_delta(
                &scene,
                vec![(IVec3::new(0, 2, 0), vec![2; volume_len(PAGE_SIZE)])],
                &[],
            ))
        } else {
            scene.clone()
        };
        let mut work = TraceWork::from_probes(&probes[400..405]);
        gpu.trace_compact(scene, &sources, &default(), &mut work, 17, &emitters)
            .unwrap();
        let (_, unknown) = compare(&gpu, &work, 0, 17);
        assert_eq!(unknown > 0, gap);
        assert!(work.faces.iter().all(|face| face.radiance == Vec3::ZERO));
        if !gap {
            assert!(work.faces.iter().all(|face| face.samples == 17));
        }
        let mut inactive = receivers(&work, 0);
        for receiver in &mut inactive {
            receiver.face = u32::MAX;
        }
        // A path record's last word is padding, which a store need not write.
        let (paths, details) = view_paths(&gpu, &inactive, 17);
        assert!(
            paths
                .chunks_exact(PATH_WORDS)
                .all(|path| path[..PATH_WORDS - 1].iter().all(|&word| word == 0))
                && details.iter().all(|&word| word == 0),
            "inactive lanes erase old data"
        );
    }
}

#[test]
#[ignore = "native near/view termination on the same frozen raw cache"]
fn view_paths_match_near_at_the_surface_cache_boundary() {
    let fixture = research::furnace();
    let emitters = Arc::new(EmissionDistribution::build(
        &fixture.scene,
        &fixture.materials,
    ));
    let mut warm = super::tests::native_tracer();
    warm.enable_resident().unwrap();
    let all_faces = super::cache_tests::all_interior_faces(&fixture);
    let mut history = TraceWork::from_probes(&all_faces);
    for _ in 0..4 {
        warm.trace_compact(
            fixture.scene.clone(),
            &fixture.sources,
            &fixture.materials,
            &mut history,
            16,
            &emitters,
        )
        .unwrap();
    }
    // Freeze the raw cache. No resident accumulator runs on the readers.
    let mut gpu = GpuTracer::with_kernel(warm.context.clone(), false).unwrap();
    gpu.share_cache_from(&warm).unwrap();
    let mut work = TraceWork::from_probes(&fixture.receivers);
    for face in &mut work.faces {
        face.sequence = 4096;
    }
    gpu.trace_compact(
        fixture.scene.clone(),
        &fixture.sources,
        &fixture.materials,
        &mut work,
        17,
        &emitters,
    )
    .unwrap();
    let (hits, unknown) = compare(&gpu, &work, 4096, 17);
    assert_eq!(hits, work.faces.len() * 17);
    assert_eq!(unknown, 0);
}

/// Equal finite prefixes alone cannot qualify a far tier: a settled near cache
/// approaches E/(1-r), whereas three explicit hits approach only
/// E*(1+r+r^2+r^3). No amount of temporal averaging removes the missing tail.
#[test]
#[ignore = "native analytic far cache-miss bounce-tail qualification"]
fn view_cache_misses_measure_the_missing_multibounce_tail() {
    let fixture = research::furnace();
    let emitters = Arc::new(EmissionDistribution::build(
        &fixture.scene,
        &fixture.materials,
    ));
    let mut gpu = GpuTracer::with_kernel(super::tests::native_tracer().context, false).unwrap();
    let material = fixture.materials.get(4);
    let reference = material.emission / (Vec3::ONE - material.diffuse);
    for depth in [3, 16, 32] {
        let mut sum = [0.0f64; 3];
        let mut square = [0.0f64; 3];
        let mut count = 0u32;
        let mut unknown = 0u32;
        for batch in 0..32 {
            let mut work = TraceWork::from_probes(&fixture.receivers);
            let first = batch * 1024;
            for face in &mut work.faces {
                face.sequence = first;
            }
            gpu.trace_compact(
                fixture.scene.clone(),
                &fixture.sources,
                &fixture.materials,
                &mut work,
                1024,
                &emitters,
            )
            .unwrap();
            let (paths, _) = view_paths_with_depth(&gpu, &receivers(&work, first), 1024, depth);
            for path in paths.chunks_exact(PATH_WORDS) {
                if path[11] == 0 {
                    unknown += 1;
                    continue;
                }
                let value = vector(&path[8..]) + vector(&path[12..]);
                for band in 0..3 {
                    let v = f64::from(value[band]);
                    sum[band] += v;
                    square[band] += v * v;
                }
                count += 1;
            }
        }
        let mean = Vec3::from_array(sum.map(|v| (v / f64::from(count)) as f32));
        let expected = reference * (Vec3::ONE - material.diffuse.powf((depth + 1) as f32));
        let relative = mean / reference;
        let standard_error = Vec3::from_array(std::array::from_fn(|b| {
            let n = f64::from(count);
            ((square[b] / n - (sum[b] / n).powi(2)).max(0.0) / (n - 1.0)).sqrt() as f32
        }));
        eprintln!(
            "VIEW_TAIL depth={depth} paths={count} unknown={unknown} mean={mean:?} expected={expected:?} infinite={reference:?} fraction={relative:?} se={standard_error:?}"
        );
        assert!(
            unknown <= 32,
            "closed-world traversal should almost always resolve"
        );
        // Correlated low-discrepancy prefixes are not IID confidence intervals;
        // this is an analytic tolerance, not a statistical significance claim.
        assert!(((mean - expected).abs() / expected).max_element() < 0.015);
        if depth >= 16 {
            assert!((relative - Vec3::ONE).abs().max_element() < 0.015);
        } else {
            assert!(
                relative.z < 0.78,
                "three-hit cache misses miss a substantial blue tail"
            );
        }
    }
}
