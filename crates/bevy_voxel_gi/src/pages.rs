//! Page bookkeeping between host input and scene builds: residency of
//! world-cache receivers, exact edit overlays, and the worker scene build that
//! samples changed pages from the host's `VoxelSource`.
use super::input::{PageEvent, PageSample, VoxelGiInput, VoxelGiSource};
use super::telemetry::GiWorkTimings;
use super::world::{
    PAGE_EDGE, PAGE_SIZE, PageVoxels, TransportScene, affected_probe_pages, focus_distance_squared,
    page_distance, pages_within, scan_surface_probe_pages,
};
use super::{SceneBuildResult, VoxelGiRuntime, naadf, page_of};
use bevy::platform::collections::{HashMap, HashSet};
use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;
use std::sync::Arc;
use std::time::Instant;

/// Receivers are kept until a page is this much farther than the radius, so a
/// camera moving back and forth across it does not churn pages.
const RECEIVER_HYSTERESIS: f32 = PAGE_EDGE as f32;

/// The active `VoxelGiCamera`s this frame, read once: residency, scene
/// builds and dispatch all rank by `runtime.cameras`.
pub(super) fn track_cameras(
    mut runtime: ResMut<VoxelGiRuntime>,
    cameras: Query<(&Camera, &GlobalTransform), With<super::VoxelGiCamera>>,
    plain: Query<&Camera, (With<Camera3d>, Without<super::VoxelGiCamera>)>,
) {
    let active = cameras
        .iter()
        .filter(|(camera, _)| camera.is_active)
        .map(|(_, transform)| transform.translation());
    if !runtime.cameras.iter().copied().eq(active.clone()) {
        runtime.cameras.clear();
        runtime.cameras.extend(active);
    }
    if !runtime.loaded_pages.is_empty()
        && runtime.cameras.is_empty()
        && plain.iter().any(|camera| camera.is_active)
    {
        warn_once!(
            "Voxel GI: no active camera has `VoxelGiCamera`, so nothing is lit; \
             add it to the cameras that show your world"
        );
    }
}

/// Which loaded pages have world-cache receivers: those within
/// `cache_radius` of any active camera (distance to the page's nearest point),
/// kept until beyond the radius plus a hysteresis. With no active GI camera
/// no page is in reach, so receivers retire; geometry (sun, emission) is
/// unaffected either way.
pub(super) fn update_receiver_residency(
    mut runtime: ResMut<VoxelGiRuntime>,
    settings: Res<super::VoxelGiSettings>,
) {
    let Some(radius) = settings.cache_radius() else {
        let left = runtime
            .receiver_pages
            .take()
            .unwrap_or_else(|| runtime.loaded_pages.clone());
        runtime.receiver_pages = Some(HashSet::new());
        mark_receivers(&mut runtime, Vec::new(), left.into_iter().collect());
        return;
    };
    let foci = runtime.cameras.clone();
    let first = runtime.receiver_pages.is_none();
    let mut allowed = runtime.receiver_pages.take().unwrap_or_default();
    let (entered, left) = step_residency(&runtime.loaded_pages, &mut allowed, &foci, radius, first);
    runtime.receiver_pages = Some(allowed);
    mark_receivers(&mut runtime, entered, left);
}

/// One residency update: pages enter `allowed` within `radius` of a focus
/// (distance to the page's nearest point) and leave beyond `radius` plus the
/// hysteresis. Unloaded pages drop out silently. Returns the pages that
/// entered and left; on the `first` update, every loaded page outside leaves
/// (it may hold receivers from before residency) and none enter (allowed
/// pages keep the receivers they have).
///
/// The cost follows the radius and the pages already allowed, not the loaded
/// world: entering pages lie in the page box around a focus, so it visits
/// those boxes, or the loaded set when that is smaller (a radius wider than
/// the world).
fn step_residency(
    loaded: &HashSet<IVec3>,
    allowed: &mut HashSet<IVec3>,
    foci: &[Vec3],
    radius: f32,
    first: bool,
) -> (Vec<IVec3>, Vec<IVec3>) {
    let distance = |page: IVec3| {
        foci.iter()
            .map(|&focus| page_distance(page, focus))
            .fold(f32::INFINITY, f32::min)
    };
    allowed.retain(|page| loaded.contains(page));
    let mut left: Vec<_> = allowed
        .iter()
        .copied()
        .filter(|&page| distance(page) > radius + RECEIVER_HYSTERESIS)
        .collect();
    for page in &left {
        allowed.remove(page);
    }
    let mut entered = Vec::new();
    let mut enter = |page: IVec3| {
        if !allowed.contains(&page) && distance(page) <= radius && allowed.insert(page) {
            entered.push(page);
        }
    };
    let box_pages: f64 = foci
        .iter()
        .map(|&focus| {
            let (minimum, maximum) = pages_within(focus, radius);
            (maximum - minimum + IVec3::ONE)
                .as_dvec3()
                .element_product()
        })
        .sum();
    if box_pages < loaded.len() as f64 {
        for &focus in foci {
            let (minimum, maximum) = pages_within(focus, radius);
            for z in minimum.z..=maximum.z {
                for y in minimum.y..=maximum.y {
                    for x in minimum.x..=maximum.x {
                        let page = IVec3::new(x, y, z);
                        if loaded.contains(&page) {
                            enter(page);
                        }
                    }
                }
            }
        }
    } else {
        loaded.iter().copied().for_each(enter);
    }
    if first {
        // Startup: pages outside lose their receivers; pages already allowed
        // keep theirs, so only later changes rescan.
        left.extend(
            loaded
                .iter()
                .copied()
                .filter(|page| !allowed.contains(page)),
        );
        entered.clear();
    }
    (entered, left)
}

fn mark_receivers(runtime: &mut VoxelGiRuntime, entered: Vec<IVec3>, left: Vec<IVec3>) {
    if entered.is_empty() && left.is_empty() {
        return;
    }
    for page in entered {
        runtime.receiver_retired.remove(&page);
        runtime.receiver_dirty.insert(page);
    }
    for page in left {
        runtime.receiver_dirty.remove(&page);
        runtime.receiver_retired.insert(page);
    }
}

/// Sparse authoritative edits, grouped by page. Immutable worker views use
/// copy-on-write only for pages edited again while a task holds a snapshot.
/// Keep edits across unload/reload: a BVW mesh snapshot may lag current writes.
/// Explicit unknown changes discard the affected overlay and resample the host.
#[derive(Default)]
pub(super) struct PageEdits(pub(super) HashMap<IVec3, Arc<HashMap<IVec3, u16>>>);

impl PageEdits {
    pub(super) fn insert(&mut self, voxel: IVec3, material: u16) {
        Arc::make_mut(self.0.entry(page_of(voxel)).or_default()).insert(voxel, material);
    }

    /// Drops one voxel's edit, and the page's entry with its last one.
    fn remove(&mut self, voxel: IVec3) {
        let page = page_of(voxel);
        if let Some(edits) = self.0.get_mut(&page) {
            Arc::make_mut(edits).remove(&voxel);
            if edits.is_empty() {
                self.0.remove(&page);
            }
        }
    }
}

/// The bounding box of the pages that hold the host's geometry: pages
/// declared loaded, and pages declared empty that hold exact edits. View
/// discovery and the far tier only light pixels inside it. Inside, geometry
/// the host has rendered but GI has not yet published keeps a pending
/// receiver; outside (a host rendering beyond its GI interest) there is
/// nothing to wait for. Loads widen it at once; after unloads it is
/// recomputed at most every `RECOMPUTE_FRAMES` frames (a stale box is only
/// larger, never wrong).
#[derive(Default)]
pub(super) struct Interest {
    pages: Option<(IVec3, IVec3)>,
    stale: bool,
    frames: u32,
}

impl Interest {
    const RECOMPUTE_FRAMES: u32 = 30;

    fn load(&mut self, page: IVec3) {
        self.pages = Some(
            self.pages
                .map_or((page, page), |(min, max)| (min.min(page), max.max(page))),
        );
    }

    /// The interest in 16-voxel regions (inclusive), refreshed from `pages`
    /// if due.
    fn regions(&mut self, pages: impl IntoIterator<Item = IVec3>) -> Option<(IVec3, IVec3)> {
        self.frames += 1;
        if self.stale && self.frames >= Self::RECOMPUTE_FRAMES {
            self.pages = None;
            for page in pages {
                self.load(page);
            }
            self.stale = false;
            self.frames = 0;
        }
        let per_page = (PAGE_EDGE / 16) as i32;
        self.pages
            .map(|(min, max)| (min * per_page, max * per_page + IVec3::splat(per_page - 1)))
    }
}

impl super::VoxelGiRuntime {
    /// The display interest in 16-voxel regions (see [`Interest`]).
    pub(super) fn interest_regions(&mut self) -> Option<(IVec3, IVec3)> {
        let empty = &self.empty_pages;
        let edited_empty = self
            .page_edits
            .0
            .keys()
            .filter(|page| empty.contains(*page));
        self.interest
            .regions(self.loaded_pages.iter().chain(edited_empty).copied())
    }
}

pub(super) fn ingest_input(
    mut runtime: ResMut<VoxelGiRuntime>,
    mut explicit_dirty: ResMut<VoxelGiInput>,
    mut timings: ResMut<GiWorkTimings>,
) {
    let _timing = timings.main_scope(super::telemetry::MainStage::Ingestion);
    // Read-only check first: draining an idle input must not flag it changed
    // (hosts rebuild their `VoxelSource` only when input changed).
    if explicit_dirty.is_idle() {
        return;
    }
    let tracked = explicit_dirty.complete_edit_tracking;
    for (page, event) in std::mem::take(&mut explicit_dirty.pages) {
        match event {
            PageEvent::Loaded | PageEvent::Changed => {
                runtime.empty_pages.remove(&page);
                runtime.loaded_pages.insert(page);
                runtime.interest.load(page);
                runtime.removed_pages.remove(&page);
                runtime.dirty_pages.insert(page);
                if event == PageEvent::Changed && !tracked {
                    runtime.full_resample_pages.insert(page);
                    runtime.page_edits.0.remove(&page);
                }
            }
            PageEvent::Resample => {
                runtime.page_edits.0.remove(&page);
                if runtime.empty_pages.contains(&page) {
                    runtime.interest.stale = true;
                }
                if runtime.loaded_pages.contains(&page) || runtime.empty_pages.contains(&page) {
                    runtime.dirty_pages.insert(page);
                    runtime.full_resample_pages.insert(page);
                }
            }
            PageEvent::Unloaded => {
                runtime.loaded_pages.remove(&page);
                runtime.empty_pages.remove(&page);
                runtime.interest.stale = true;
                runtime.dirty_pages.remove(&page);
                runtime.full_resample_pages.remove(&page);
                runtime.removed_pages.insert(page);
            }
        }
    }
    // Declared emptiness becomes air pages, built without sampling the
    // source; withdrawing it makes them unknown again. Pages the host holds
    // as loaded keep their contents.
    for (min, max, empty) in std::mem::take(&mut explicit_dirty.emptiness) {
        for z in min.z..=max.z {
            for y in min.y..=max.y {
                for x in min.x..=max.x {
                    let page = IVec3::new(x, y, z);
                    if empty {
                        if !runtime.loaded_pages.contains(&page) && runtime.empty_pages.insert(page)
                        {
                            runtime.removed_pages.remove(&page);
                            runtime.dirty_pages.insert(page);
                            if runtime.page_edits.0.contains_key(&page) {
                                runtime.interest.load(page);
                            }
                        }
                    } else if runtime.empty_pages.remove(&page) {
                        runtime.dirty_pages.remove(&page);
                        runtime.removed_pages.insert(page);
                        runtime.interest.stale = true;
                    }
                }
            }
        }
    }
    // Dropping a page's edits rebuilds it: from the source, or as air for
    // a page declared empty.
    if explicit_dirty.all_loaded {
        runtime.page_edits.0.clear();
        runtime.interest.stale = true;
        let pages: Vec<_> = runtime
            .loaded_pages
            .iter()
            .chain(runtime.empty_pages.iter())
            .copied()
            .collect();
        runtime.dirty_pages.extend(pages.iter().copied());
        runtime.full_resample_pages.extend(pages.iter().copied());
        explicit_dirty.all_loaded = false;
    }
    for voxel in explicit_dirty.voxels.drain() {
        let page = page_of(voxel);
        let loaded = runtime.loaded_pages.contains(&page);
        let empty = runtime.empty_pages.contains(&page);
        if empty && !loaded {
            // A page declared empty has no source to resample: the voxel goes
            // back to air, and the page's other exact edits stay.
            runtime.page_edits.remove(voxel);
            runtime.interest.stale = true;
        } else {
            runtime.page_edits.0.remove(&page);
        }
        if loaded || empty {
            runtime.dirty_pages.insert(page);
            runtime.full_resample_pages.insert(page);
            runtime.dirty_voxels.insert(voxel);
            runtime.urgent_edit = true;
        }
    }
    for (voxel, material) in explicit_dirty.edits.drain() {
        let page = page_of(voxel);
        runtime.page_edits.insert(voxel, material);
        // A page declared empty is built as air plus its exact edits, and
        // its edits are geometry the view lights.
        if runtime.empty_pages.contains(&page) {
            runtime.interest.load(page);
        }
        if runtime.loaded_pages.contains(&page) || runtime.empty_pages.contains(&page) {
            runtime.dirty_pages.insert(page);
            runtime.dirty_voxels.insert(voxel);
            runtime.urgent_edit = true;
        }
    }
}

/// Dense pages one scene build expands at most (64 KB each, about 48 MB).
/// Uniform pages (all air, all stone) stay one value and don't count.
const MAX_DENSE_PAGES: usize = 768;
/// Pages one scene build samples at most, uniform ones included.
const MAX_SAMPLED_PAGES: usize = 8 * MAX_DENSE_PAGES;
/// Sampling budget, checked between pages. A slow source call may exceed it;
/// region construction, scanning and scene-map updates run after sampling.
/// This bounds sampling work per build without imposing a fixed cost on a
/// host that can return uniform pages cheaply.
pub(super) const SCENE_SAMPLE_BUDGET: std::time::Duration = std::time::Duration::from_millis(100);

pub(super) fn start_scene_task(
    mut runtime: ResMut<VoxelGiRuntime>,
    source: Res<VoxelGiSource>,
    mut timings: ResMut<GiWorkTimings>,
) {
    let _timing = timings.main_scope(super::telemetry::MainStage::SceneDispatch);
    let pending = !runtime.dirty_pages.is_empty()
        || !runtime.removed_pages.is_empty()
        || !runtime.receiver_dirty.is_empty()
        || !runtime.receiver_retired.is_empty();
    // No quiet period: a build in flight already batches whatever arrives
    // meanwhile. Waiting for streaming or an edit to go quiet only kept
    // freshly drawn terrain and edits without GI geometry (pending, black)
    // for up to a second while their meshes were already visible.
    if runtime.scene_task.is_some()
        || (runtime.scene_publication.is_some() && !runtime.urgent_edit)
        || !pending
    {
        return;
    }
    let Some(source) = source.get().cloned() else {
        return;
    };

    let mut dirty_pages: Vec<_> = runtime.dirty_pages.drain().collect();
    // Sample edited pages, then the nearest: the dense budget (a dense page
    // costs 64 KB; streaming a far world queues tens of thousands) and the
    // sampling time budget can each stop a build early, and the worker hands
    // the rest back. Any queue can hit the time budget, so always sort,
    // nearest any active GI camera first (as residency and demand rank),
    // or the origin without one.
    let mut foci: Vec<IVec3> = runtime
        .cameras
        .iter()
        .map(|camera| page_of(camera.floor().as_ivec3()))
        .collect();
    if foci.is_empty() {
        foci.push(IVec3::ZERO);
    }
    let foci: Arc<[IVec3]> = foci.into();
    let edited: HashSet<IVec3> = runtime
        .dirty_voxels
        .iter()
        .map(|voxel| page_of(*voxel))
        .collect();
    dirty_pages.sort_unstable_by_key(|page| {
        (!edited.contains(page), focus_distance_squared(&foci, *page))
    });
    if dirty_pages.len() > MAX_SAMPLED_PAGES {
        let deferred = dirty_pages.split_off(MAX_SAMPLED_PAGES);
        runtime.dirty_pages.extend(deferred);
    }
    let declared_empty: HashSet<IVec3> = dirty_pages
        .iter()
        .copied()
        .filter(|page| runtime.empty_pages.contains(page))
        .collect();
    let full_resample: HashSet<IVec3> = dirty_pages
        .iter()
        .copied()
        .filter(|page| runtime.full_resample_pages.remove(page))
        .collect();
    let edits: HashMap<_, _> = dirty_pages
        .iter()
        .filter_map(|page| {
            runtime
                .page_edits
                .0
                .get(page)
                .map(|edits| (*page, Arc::clone(edits)))
        })
        .collect();
    let exact_edits: Vec<_> = runtime.dirty_voxels.drain().collect();
    let mut removed_pages: Vec<_> = runtime.removed_pages.drain().collect();
    removed_pages.sort_unstable_by_key(|p| (p.z, p.y, p.x));
    runtime.urgent_edit = false;

    // Receiver radius: pages entering it are rescanned and pages leaving it
    // publish no receivers, without a geometry change. Scanning is limited to
    // allowed pages; every other affected page publishes none.
    let mut receiver_pages = std::mem::take(&mut runtime.receiver_dirty);
    receiver_pages.extend(runtime.receiver_retired.drain());
    let receivers_changed = !receiver_pages.is_empty();
    let allowed = runtime.receiver_pages.clone();
    let previous_scene = Arc::clone(&runtime.scene);
    let retention_radius = super::retention::INFLUENCE_RADIUS;
    let materials = Arc::clone(&runtime.materials);
    let sources = runtime.sources.clone();
    let sample_budget = runtime.scene_sample_budget;
    runtime.scene_task = Some(AsyncComputeTaskPool::get().spawn(async move {
        let _span = info_span!("gi_scene_build").entered();
        let started = Instant::now();
        let mut changed_pages = Vec::with_capacity(dirty_pages.len());
        let mut deferred = Vec::new();
        let mut dense_left = MAX_DENSE_PAGES;
        let mut pending = dirty_pages.into_iter();
        while let Some(page) = pending.next() {
            let resample = full_resample.contains(&page);
            if !changed_pages.is_empty() && started.elapsed() >= sample_budget {
                // Out of sampling time: this page and the rest wait.
                deferred.push((page, resample));
                deferred.extend(pending.map(|page| (page, full_resample.contains(&page))));
                break;
            }
            let origin = page * PAGE_EDGE as i32;
            let sample = if declared_empty.contains(&page) {
                PageSample::air()
            } else if resample {
                source.resample_page(page)
            } else {
                source.sample_page(page)
            };
            let mut stride = sample.stride().trailing_zeros() as u8;
            let page_edits = edits.get(&page);
            let voxels = match sample.into_voxels() {
                PageVoxels::Uniform(material) if page_edits.is_none() => {
                    PageVoxels::Uniform(material)
                }
                _ if dense_left == 0 => {
                    // Out of dense budget: this page and the rest wait.
                    deferred.push((page, resample));
                    deferred.extend(pending.map(|page| (page, full_resample.contains(&page))));
                    break;
                }
                voxels => {
                    dense_left -= 1;
                    let mut materials = match voxels {
                        PageVoxels::Uniform(material) => {
                            vec![material; naadf::volume_len(PAGE_SIZE)]
                        }
                        PageVoxels::Dense(materials) => materials,
                    };
                    if let Some(edits) = page_edits {
                        apply_page_edits(&mut materials, origin, edits);
                        stride = edited_stride(&materials, origin, edits, stride);
                    }
                    PageVoxels::Dense(materials)
                }
            };
            changed_pages.push((page, voxels, stride));
        }
        changed_pages.sort_unstable_by_key(|(p, _, _)| (p.z, p.y, p.x));
        let built: Vec<_> = changed_pages.iter().map(|(page, _, _)| *page).collect();
        let mut affected_pages = affected_probe_pages(&built, &removed_pages);
        affected_pages.extend(receiver_pages);
        let scene = Arc::new(TransportScene::with_page_contents(
            &previous_scene,
            changed_pages,
            &removed_pages,
        ));
        let changes = super::geometry::SceneChanges::with_materials(
            &previous_scene,
            &scene,
            retention_radius,
            Some(&materials),
        );
        let descriptors = if changes.changed || receivers_changed {
            let scanned: HashSet<_> = match &allowed {
                Some(allowed) => affected_pages.intersection(allowed).copied().collect(),
                None => affected_pages.clone(),
            };
            scan_surface_probe_pages(&scene, &scanned, &foci)
        } else {
            Vec::new()
        };
        // Publication units are spatial pages, prepared and prioritized on the
        // worker. A turn can discover hundreds of thousands of receivers; never
        // install that entire world-sized delta in a single game frame.
        let mut by_page: HashMap<_, Vec<_>> = affected_pages
            .into_iter()
            .map(|page| (page, Vec::new()))
            .collect();
        for descriptor in descriptors {
            by_page
                .entry(page_of(descriptor.voxel))
                .or_default()
                .push(descriptor);
        }
        let mut pages: Vec<_> = by_page.into_iter().collect();
        pages.sort_unstable_by_key(|(page, _)| {
            (
                !exact_edits.iter().any(|v| page_of(*v) == *page),
                focus_distance_squared(&foci, *page),
            )
        });
        SceneBuildResult {
            scene,
            changed: changes.changed,
            transport_changed: changes.transport.is_some(),
            retention: changes.transport.and_then(|mut change| {
                super::publication::finalize_change_flux(&mut change, &sources);
                super::retention::SpatialHistory::event(change, &exact_edits)
            }),
            pages: pages.into(),
            receivers_changed,
            exact_edits,
            deferred,
            build_time: started.elapsed(),
        }
    }));
}

pub(super) fn apply_page_edits(materials: &mut [u16], origin: IVec3, edits: &HashMap<IVec3, u16>) {
    for (&position, &material) in edits {
        let local = (position - origin).as_uvec3();
        materials[naadf::linear_index(local, PAGE_SIZE)] = material;
    }
}

/// A coarse page's stride after exact edits: kept only while every edited
/// block is still one material, the contract coarse receivers rely on
/// (`block_receiver`, `receiver_exists`). Otherwise the page is traced and
/// keyed at full resolution: removing one voxel from a stride-8 floor
/// exposes a face inside its block that the block face cannot stand for.
fn edited_stride(
    materials: &[u16],
    origin: IVec3,
    edits: &HashMap<IVec3, u16>,
    stride_log2: u8,
) -> u8 {
    if stride_log2 == 0 {
        return 0;
    }
    let size = 1u32 << stride_log2;
    // Each touched block once: an explosion edits many voxels of a block.
    let blocks: HashSet<UVec3> = edits
        .keys()
        .map(|position| (position - origin).as_uvec3() / size * size)
        .collect();
    let uniform = |block: &UVec3| {
        let first = materials[naadf::linear_index(*block, PAGE_SIZE)];
        (0..size).all(|z| {
            (0..size).all(|y| {
                (0..size).all(|x| {
                    materials[naadf::linear_index(block + UVec3::new(x, y, z), PAGE_SIZE)] == first
                })
            })
        })
    };
    if blocks.iter().all(uniform) {
        stride_log2
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::super::GiVoxel;
    use super::super::input::{VoxelGiInput, dense_page};
    use super::super::telemetry::GiWorkTimings;
    use super::super::world::{AIR, PAGE_SIZE};
    use super::super::{VoxelGiRuntime, naadf, page_of};
    use super::*;

    /// The whole-world scan residency replaced: every loaded page, every update.
    fn scan_residency(
        loaded: &HashSet<IVec3>,
        allowed: &mut HashSet<IVec3>,
        foci: &[Vec3],
        radius: f32,
        first: bool,
    ) -> (HashSet<IVec3>, HashSet<IVec3>) {
        let distance = |page: IVec3| {
            let minimum = (page * PAGE_EDGE as i32).as_vec3();
            let maximum = minimum + Vec3::splat(PAGE_EDGE as f32);
            foci.iter()
                .map(|focus| focus.clamp(minimum, maximum).distance(*focus))
                .fold(f32::INFINITY, f32::min)
        };
        allowed.retain(|page| loaded.contains(page));
        let (mut entered, mut left) = (HashSet::new(), HashSet::new());
        for &page in loaded {
            let d = distance(page);
            if allowed.contains(&page) {
                if d > radius + RECEIVER_HYSTERESIS {
                    left.insert(page);
                }
            } else if d <= radius {
                entered.insert(page);
            } else if first {
                left.insert(page);
            }
        }
        allowed.extend(entered.iter().copied());
        allowed.retain(|page| !left.contains(page));
        if first {
            entered.clear();
        }
        (entered, left)
    }

    #[test]
    #[ignore = "residency benchmark; run with --nocapture"]
    fn bench_residency_in_a_far_world() {
        // VOXEL_GI_LAB_FAR=64's shape: about 98,000 pages.
        let loaded: HashSet<IVec3> = (-64..64)
            .flat_map(|z| (-64..64).flat_map(move |x| (0..6).map(move |y| IVec3::new(x, y, z))))
            .collect();
        for (name, local) in [("whole-world scan", false), ("camera-local", true)] {
            let mut allowed = HashSet::new();
            let started = Instant::now();
            let frames = 200;
            for frame in 0..frames {
                let foci = [Vec3::new(frame as f32 * 0.5, 80.0, 16.0)];
                if local {
                    step_residency(&loaded, &mut allowed, &foci, 64.0, frame == 0);
                } else {
                    scan_residency(&loaded, &mut allowed, &foci, 64.0, frame == 0);
                }
            }
            eprintln!(
                "{name}: {:.3} ms a frame over {} pages",
                started.elapsed().as_secs_f64() * 1000.0 / frames as f64,
                loaded.len()
            );
        }
    }

    #[test]
    fn local_residency_matches_a_whole_world_scan() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        // Radii whose page boxes are smaller and larger than the loaded set.
        for radius in [20.0, 64.0, 150.0, 1000.0] {
            let mut loaded = HashSet::new();
            for _ in 0..1500 {
                let page = IVec3::new(next(24) as i32, next(8) as i32, next(24) as i32) - 4;
                loaded.insert(page);
            }
            let (mut local, mut scan) = (HashSet::new(), HashSet::new());
            for step in 0..60 {
                // Streaming: some pages unload, others load.
                for _ in 0..20 {
                    let page = IVec3::new(next(24) as i32, next(8) as i32, next(24) as i32) - 4;
                    if next(2) == 0 {
                        loaded.remove(&page);
                    } else {
                        loaded.insert(page);
                    }
                }
                let foci: Vec<Vec3> = (0..1 + next(3))
                    .map(|_| {
                        Vec3::new(next(800) as f32, next(300) as f32, next(800) as f32) - 128.0
                    })
                    .collect();
                let first = step == 0;
                let (entered, left) = step_residency(&loaded, &mut local, &foci, radius, first);
                let (expected_entered, expected_left) =
                    scan_residency(&loaded, &mut scan, &foci, radius, first);
                assert_eq!(local, scan, "radius {radius}, step {step}");
                assert_eq!(entered.len(), expected_entered.len());
                assert_eq!(
                    entered.into_iter().collect::<HashSet<_>>(),
                    expected_entered
                );
                assert_eq!(left.into_iter().collect::<HashSet<_>>(), expected_left);
            }
        }
    }

    fn app(tracked: bool) -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(if tracked {
                VoxelGiInput::tracked()
            } else {
                VoxelGiInput::default()
            })
            .init_resource::<VoxelGiRuntime>()
            .init_resource::<GiWorkTimings>()
            .add_systems(Update, ingest_input);
        app.update();
        app
    }

    #[test]
    fn exact_edits_are_last_write_wins_and_survive_inflight_snapshots_and_reload() {
        let mut app = app(true);
        let position = IVec3::new(-1, 31, 32);
        let page = page_of(position);
        app.world_mut()
            .resource_mut::<VoxelGiRuntime>()
            .loaded_pages
            .insert(page);
        {
            let mut input = app.world_mut().resource_mut::<VoxelGiInput>();
            input.edit_voxel(position, GiVoxel::solid(1));
            input.edit_voxel(position, GiVoxel::AIR);
            input.edit_voxel(position, GiVoxel::solid(2));
        }
        app.update();
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .page_changed(page);
        app.update();
        let snapshot = app.world().resource::<VoxelGiRuntime>().page_edits.0[&page].clone();
        assert_eq!(snapshot[&position], 2);
        assert!(
            !app.world()
                .resource::<VoxelGiRuntime>()
                .full_resample_pages
                .contains(&page)
        );
        {
            let mut input = app.world_mut().resource_mut::<VoxelGiInput>();
            input.edit_voxel(position, GiVoxel::AIR);
            input.page_unloaded(page);
        }
        app.update();
        assert_eq!(snapshot[&position], 2, "worker view must not change");
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .page_loaded(page);
        app.update();
        let runtime = app.world().resource::<VoxelGiRuntime>();
        assert!(runtime.dirty_pages.contains(&page));
        let mut data = dense_page(page, |_| GiVoxel::solid(1)).into_dense();
        apply_page_edits(&mut data, page * 32, &runtime.page_edits.0[&page]);
        assert_eq!(
            data[naadf::linear_index((position - page * 32).as_uvec3(), PAGE_SIZE)],
            AIR
        );
        assert_eq!(data.iter().filter(|&&m| m == AIR).count(), 1);
    }

    #[test]
    fn interest_widens_on_load_and_shrinks_only_when_recomputed() {
        let mut interest = Interest::default();
        let mut loaded: HashSet<IVec3> = HashSet::new();
        assert_eq!(
            interest.regions(loaded.iter().copied()),
            None,
            "no declared pages: no bounds"
        );
        for page in [IVec3::new(-1, 0, 2), IVec3::new(3, 1, 2)] {
            loaded.insert(page);
            interest.load(page);
        }
        let both = Some((IVec3::new(-2, 0, 4), IVec3::new(7, 3, 5)));
        assert_eq!(
            interest.regions(loaded.iter().copied()),
            both,
            "two 16-voxel regions per page edge"
        );
        loaded.remove(&IVec3::new(3, 1, 2));
        interest.stale = true;
        assert_eq!(
            interest.regions(loaded.iter().copied()),
            both,
            "a stale box is kept until due"
        );
        for _ in 0..Interest::RECOMPUTE_FRAMES {
            interest.regions(loaded.iter().copied());
        }
        assert_eq!(
            interest.regions(loaded.iter().copied()),
            Some((IVec3::new(-2, 0, 4), IVec3::new(-1, 1, 5)))
        );
    }

    #[test]
    fn edits_in_declared_empty_pages_widen_the_display_interest() {
        let mut app = app(true);
        let mut input = app.world_mut().resource_mut::<VoxelGiInput>();
        input.page_loaded(IVec3::ZERO);
        input.pages_empty(IVec3::new(2, 0, 0), IVec3::new(2, 0, 0));
        app.update();
        let interest = |app: &mut App| {
            app.world_mut()
                .resource_mut::<VoxelGiRuntime>()
                .interest_regions()
        };
        let loaded_only = Some((IVec3::ZERO, IVec3::ONE));
        assert_eq!(interest(&mut app), loaded_only, "empty space is not lit");
        // A block placed in the declared page: its region (4, 0, 0) is lit.
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .edit_voxel(IVec3::new(65, 1, 1), GiVoxel::solid(2));
        app.update();
        let both = Some((IVec3::ZERO, IVec3::new(5, 1, 1)));
        assert_eq!(interest(&mut app), both);
        // Withdrawn, the page leaves the interest once it is recomputed.
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .pages_unknown(IVec3::new(2, 0, 0), IVec3::new(2, 0, 0));
        app.update();
        for _ in 0..Interest::RECOMPUTE_FRAMES {
            interest(&mut app);
        }
        assert_eq!(interest(&mut app), loaded_only);
    }

    #[test]
    fn edits_that_break_a_coarse_block_drop_the_page_to_full_resolution() {
        // A stride-8 floor, one block thick (y 0-7).
        let mut page = vec![AIR; naadf::volume_len(PAGE_SIZE)];
        for z in 0..32 {
            for y in 0..8 {
                for x in 0..32 {
                    page[naadf::linear_index(UVec3::new(x, y, z), PAGE_SIZE)] = 3;
                }
            }
        }
        let edited = |edits: &[(IVec3, u16)]| {
            let edits: HashMap<IVec3, u16> = edits.iter().copied().collect();
            let mut materials = page.clone();
            apply_page_edits(&mut materials, IVec3::ZERO, &edits);
            edited_stride(&materials, IVec3::ZERO, &edits, 3)
        };
        assert_eq!(
            edited(&[(IVec3::new(4, 7, 4), AIR)]),
            0,
            "a hole exposes a face inside the block"
        );
        assert_eq!(
            edited(&[(IVec3::new(4, 7, 4), 3)]),
            3,
            "rewriting the same material keeps blocks uniform"
        );
        let whole: Vec<_> = (0..8)
            .flat_map(|z| (0..8).flat_map(move |y| (0..8).map(move |x| (IVec3::new(x, y, z), AIR))))
            .collect();
        assert_eq!(edited(&whole), 3, "removing a whole block keeps the stride");
        assert_eq!(edited_stride(&page, IVec3::ZERO, &HashMap::new(), 0), 0);
    }

    #[test]
    fn scene_builds_spend_their_budget_on_dense_pages_and_hand_back_the_rest() {
        use super::super::input::{PageSample, VoxelSource};
        use bevy::ecs::system::RunSystemOnce;
        // Air above y = 0, a dense floor at y = 0: uniform pages cost no
        // budget; dense ones past it go back to the dirty set with their
        // resample flags, unless unloaded meanwhile.
        struct Source;
        impl VoxelSource for Source {
            fn sample_page(&self, page: IVec3) -> PageSample {
                if page.y > 0 {
                    return PageSample::air();
                }
                dense_page(page, |voxel| {
                    (voxel.y < 3 + (voxel.x & 1)).then_some(GiVoxel::solid(1))
                })
            }
        }
        let dense: Vec<_> = (0..MAX_DENSE_PAGES as i32 + 40)
            .map(|i| IVec3::new(i % 40, 0, i / 40))
            .collect();
        let air: Vec<_> = (0..2000)
            .map(|i| IVec3::new(i % 40, 1 + i / 1000, i / 40 % 25))
            .collect();
        let mut app = app(true);
        app.insert_resource(VoxelGiSource::new(Source));
        {
            let mut runtime = app.world_mut().resource_mut::<VoxelGiRuntime>();
            // The dense budget alone, whatever this machine's sampling speed.
            runtime.scene_sample_budget = std::time::Duration::MAX;
            for &page in dense.iter().chain(&air) {
                runtime.loaded_pages.insert(page);
                runtime.dirty_pages.insert(page);
            }
            runtime.full_resample_pages.extend(dense.iter().copied());
        }
        app.world_mut().run_system_once(start_scene_task).unwrap();
        let task = app
            .world_mut()
            .resource_mut::<VoxelGiRuntime>()
            .scene_task
            .take()
            .unwrap();
        let result = bevy::tasks::block_on(task);
        let deferred: HashSet<_> = result.deferred.iter().map(|(page, _)| *page).collect();
        assert!(
            result
                .deferred
                .iter()
                .all(|(page, resample)| *resample == dense.contains(page)),
            "resample flags travel with deferred pages"
        );
        let built = |page: &IVec3| {
            (0..8).any(|i| {
                result
                    .scene
                    .regions
                    .contains_key(&(*page * 2 + IVec3::new(i & 1, i >> 1 & 1, i >> 2)))
            })
        };
        for page in dense.iter().chain(&air) {
            assert!(
                built(page) != deferred.contains(page),
                "{page} built or deferred"
            );
        }
        let built_dense = dense.iter().filter(|page| built(page)).count();
        assert_eq!(built_dense, MAX_DENSE_PAGES, "the dense budget is spent");
        let built_air: Vec<_> = air.iter().filter(|page| built(page)).collect();
        assert!(
            built_air.len() > 500,
            "uniform pages ride along: {}",
            built_air.len()
        );
        let uniform = result.scene.regions[&(*built_air[0] * 2)].uniform_material();
        assert_eq!(uniform, Some(AIR), "an air page stays one value");

        let unloaded = *deferred.iter().next().unwrap();
        {
            let mut runtime = app.world_mut().resource_mut::<VoxelGiRuntime>();
            runtime.loaded_pages.remove(&unloaded);
            runtime.full_resample_pages.clear();
            runtime.scene_task = Some(AsyncComputeTaskPool::get().spawn(async move { result }));
        }
        app.init_resource::<super::super::field::ReceiverField>()
            .init_resource::<super::super::VoxelGiStats>()
            .init_resource::<super::super::VoxelGiSettings>();
        while app
            .world()
            .resource::<VoxelGiRuntime>()
            .scene_task
            .as_ref()
            .is_some_and(|task| !task.is_finished())
        {
            std::thread::yield_now();
        }
        app.world_mut()
            .run_system_once(super::super::publication::apply_scene_task)
            .unwrap();
        let runtime = app.world().resource::<VoxelGiRuntime>();
        assert_eq!(runtime.dirty_pages.len(), deferred.len() - 1);
        assert!(!runtime.dirty_pages.contains(&unloaded));
        assert!(
            runtime
                .dirty_pages
                .iter()
                .all(|page| runtime.full_resample_pages.contains(page) == dense.contains(page))
        );
    }

    #[test]
    fn a_slow_source_gets_a_small_scene_build_nearest_first() {
        use super::super::input::{PageSample, VoxelSource};
        use bevy::ecs::system::RunSystemOnce;
        struct Slow;
        impl VoxelSource for Slow {
            fn sample_page(&self, _: IVec3) -> PageSample {
                std::thread::sleep(std::time::Duration::from_millis(2));
                PageSample::air()
            }
        }
        let pages: Vec<_> = (0..MAX_DENSE_PAGES as i32 * 2)
            .map(|i| IVec3::new(i, 0, 0))
            .collect();
        let mut app = app(true);
        app.insert_resource(VoxelGiSource::new(Slow));
        {
            let mut runtime = app.world_mut().resource_mut::<VoxelGiRuntime>();
            runtime.scene_sample_budget = std::time::Duration::from_millis(20);
            for &page in &pages {
                runtime.loaded_pages.insert(page);
                runtime.dirty_pages.insert(page);
            }
        }
        app.world_mut().run_system_once(start_scene_task).unwrap();
        let task = app
            .world_mut()
            .resource_mut::<VoxelGiRuntime>()
            .scene_task
            .take()
            .unwrap();
        let result = bevy::tasks::block_on(task);
        let built: Vec<_> = pages
            .iter()
            .filter(|page| result.scene.regions.contains_key(&(**page * 2)))
            .collect();
        assert!(
            !built.is_empty() && built.len() < 100,
            "{} pages built",
            built.len()
        );
        assert_eq!(built.len() + result.deferred.len(), pages.len());
        // The camera-less focus is the origin: the nearest pages went first.
        assert!(built.iter().all(|page| page.x < built.len() as i32));
    }

    #[test]
    fn an_edit_in_a_small_queue_is_sampled_before_the_time_budget_runs_out() {
        use super::super::input::{PageSample, VoxelSource};
        use bevy::ecs::system::RunSystemOnce;
        // 40 pages, well under the dense budget, but a slow source runs out
        // of sampling time after a few. The edited page is the farthest from
        // the focus, so only edit-first ordering gets it into this build.
        struct Slow;
        impl VoxelSource for Slow {
            fn sample_page(&self, _: IVec3) -> PageSample {
                std::thread::sleep(std::time::Duration::from_millis(2));
                PageSample::air()
            }
        }
        let pages: Vec<_> = (0..40).map(|i| IVec3::new(i, 0, 0)).collect();
        let edited = IVec3::new(39, 0, 0);
        let mut app = app(true);
        app.insert_resource(VoxelGiSource::new(Slow));
        {
            let mut runtime = app.world_mut().resource_mut::<VoxelGiRuntime>();
            runtime.scene_sample_budget = std::time::Duration::from_millis(10);
            for &page in &pages {
                runtime.loaded_pages.insert(page);
                runtime.dirty_pages.insert(page);
            }
            runtime.dirty_voxels.insert(edited * PAGE_EDGE as i32);
        }
        app.world_mut().run_system_once(start_scene_task).unwrap();
        let task = app
            .world_mut()
            .resource_mut::<VoxelGiRuntime>()
            .scene_task
            .take()
            .unwrap();
        let result = bevy::tasks::block_on(task);
        assert!(
            !result.deferred.is_empty(),
            "the time budget deferred pages"
        );
        assert!(
            result.scene.regions.contains_key(&(edited * 2)),
            "the edited page was built, not deferred"
        );
    }

    #[test]
    fn coarse_unknown_changes_resample_and_discard_stale_overrides() {
        for tracked in [false, true] {
            let mut app = app(tracked);
            {
                let mut runtime = app.world_mut().resource_mut::<VoxelGiRuntime>();
                runtime.loaded_pages.insert(IVec3::ZERO);
                runtime.page_edits.insert(IVec3::ONE, 7);
            }
            let mut input = app.world_mut().resource_mut::<VoxelGiInput>();
            if tracked {
                input.mark_voxel(IVec3::ONE);
            } else {
                input.page_changed(IVec3::ZERO);
            }
            app.update();
            let runtime = app.world().resource::<VoxelGiRuntime>();
            assert!(runtime.full_resample_pages.contains(&IVec3::ZERO));
            assert!(!runtime.page_edits.0.contains_key(&IVec3::ZERO));
        }
    }

    #[test]
    fn declared_empty_pages_are_built_as_air_without_sampling() {
        use super::super::input::VoxelSource;
        use bevy::ecs::system::RunSystemOnce;
        // Every page holds stone, so an air region can only come from the
        // declaration; sampling a declared page would be a bug.
        struct Stone;
        impl VoxelSource for Stone {
            fn sample_page(&self, page: IVec3) -> PageSample {
                assert!(page.x >= 2, "sampled declared-empty page {page}");
                PageSample::uniform(GiVoxel::solid(1))
            }
        }
        let built = |app: &mut App| {
            app.world_mut().run_system_once(start_scene_task).unwrap();
            let task = app
                .world_mut()
                .resource_mut::<VoxelGiRuntime>()
                .scene_task
                .take()
                .unwrap();
            let result = bevy::tasks::block_on(task);
            app.world_mut().resource_mut::<VoxelGiRuntime>().scene = Arc::clone(&result.scene);
            result.scene
        };
        let mut app = app(true);
        app.insert_resource(VoxelGiSource::new(Stone));
        let mut input = app.world_mut().resource_mut::<VoxelGiInput>();
        input.pages_empty(IVec3::ZERO, IVec3::new(1, 0, 0));
        input.page_loaded(IVec3::new(2, 0, 0));
        // A loaded page keeps its contents when a box covers it.
        input.pages_empty(IVec3::new(2, 0, 0), IVec3::new(2, 0, 0));
        app.update();
        let scene = built(&mut app);
        for x in 0..2 {
            for region in 0..8 {
                let key =
                    IVec3::new(x, 0, 0) * 2 + IVec3::new(region & 1, region >> 1 & 1, region >> 2);
                assert_eq!(scene.regions[&key].uniform_material(), Some(AIR), "{key}");
            }
        }
        assert_ne!(
            scene.regions[&IVec3::new(4, 0, 0)].uniform_material(),
            Some(AIR)
        );
        // An exact edit inside a declared page shows over its air.
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .edit_voxel(IVec3::new(33, 1, 1), GiVoxel::solid(2));
        app.update();
        let scene = built(&mut app);
        assert_ne!(
            scene.regions[&IVec3::new(2, 0, 0)].uniform_material(),
            Some(AIR)
        );
        assert!(
            app.world()
                .resource::<VoxelGiRuntime>()
                .empty_pages
                .contains(&IVec3::X)
        );
        // Marking a voxel of a declared page drops only its edit, since the
        // page has no source: other edits stay.
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .edit_voxel(IVec3::new(50, 1, 1), GiVoxel::solid(2));
        app.update();
        built(&mut app);
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .mark_voxel(IVec3::new(50, 1, 1));
        app.update();
        let scene = built(&mut app);
        assert_eq!(
            scene.regions[&IVec3::new(3, 0, 0)].uniform_material(),
            Some(AIR)
        );
        assert_ne!(
            scene.regions[&IVec3::new(2, 0, 0)].uniform_material(),
            Some(AIR)
        );
        // Dropping a declared page's edits builds it as air again.
        let edited = IVec3::new(2, 0, 0);
        let drops: [fn(&mut VoxelGiInput); 3] = [
            |input| input.mark_voxel(IVec3::new(33, 1, 1)),
            |input| input.resample_page(IVec3::X),
            |input| input.mark_all_loaded(),
        ];
        for drop in drops {
            drop(&mut app.world_mut().resource_mut::<VoxelGiInput>());
            app.update();
            let scene = built(&mut app);
            assert_eq!(scene.regions[&edited].uniform_material(), Some(AIR));
            app.world_mut()
                .resource_mut::<VoxelGiInput>()
                .edit_voxel(IVec3::new(33, 1, 1), GiVoxel::solid(2));
            app.update();
            let scene = built(&mut app);
            assert_ne!(scene.regions[&edited].uniform_material(), Some(AIR));
        }
        // Withdrawn: unknown again, so its regions leave the scene.
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .pages_unknown(IVec3::ZERO, IVec3::ZERO);
        app.update();
        let scene = built(&mut app);
        assert!(!scene.regions.contains_key(&IVec3::ZERO));
        assert!(scene.regions.contains_key(&IVec3::new(2, 0, 0)));
        // Loading a declared page replaces the air with its contents.
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .page_loaded(IVec3::new(1, 0, 0));
        app.update();
        let runtime = app.world().resource::<VoxelGiRuntime>();
        assert!(!runtime.empty_pages.contains(&IVec3::new(1, 0, 0)));
        assert!(runtime.loaded_pages.contains(&IVec3::new(1, 0, 0)));
    }

    #[test]
    fn unloading_hands_a_loaded_page_to_a_box_in_either_order() {
        let mut app = app(true);
        let page = IVec3::new(3, 0, 0);
        let state = |app: &App| {
            let runtime = app.world().resource::<VoxelGiRuntime>();
            (
                runtime.loaded_pages.contains(&page),
                runtime.empty_pages.contains(&page),
            )
        };
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .page_loaded(page);
        app.update();
        assert_eq!(state(&app), (true, false));
        // Box first, unload second: GI applies the unload first.
        let mut input = app.world_mut().resource_mut::<VoxelGiInput>();
        input.pages_empty(page, page);
        input.page_unloaded(page);
        app.update();
        assert_eq!(state(&app), (false, true));
        // Unloading an empty page makes it unknown.
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .page_unloaded(page);
        app.update();
        assert_eq!(state(&app), (false, false));
        // Unload first, box second.
        app.world_mut()
            .resource_mut::<VoxelGiInput>()
            .page_loaded(page);
        app.update();
        assert_eq!(state(&app), (true, false));
        let mut input = app.world_mut().resource_mut::<VoxelGiInput>();
        input.page_unloaded(page);
        input.pages_empty(page, page);
        app.update();
        assert_eq!(state(&app), (false, true));
    }

    #[test]
    fn a_reloaded_page_resamples_without_an_edit() {
        let mut app = app(true);
        // An overlay kept from before the page was unloaded.
        app.world_mut()
            .resource_mut::<VoxelGiRuntime>()
            .page_edits
            .insert(IVec3::ONE, 7);
        let mut input = app.world_mut().resource_mut::<VoxelGiInput>();
        input.page_loaded(IVec3::ZERO);
        input.resample_page(IVec3::ZERO);
        // Not loaded: dropped without marking anything.
        input.resample_page(IVec3::X);
        app.update();
        let runtime = app.world().resource::<VoxelGiRuntime>();
        assert!(runtime.dirty_pages.contains(&IVec3::ZERO));
        assert!(runtime.full_resample_pages.contains(&IVec3::ZERO));
        assert!(!runtime.page_edits.0.contains_key(&IVec3::ZERO));
        assert!(runtime.dirty_voxels.is_empty() && !runtime.urgent_edit);
        assert!(!runtime.dirty_pages.contains(&IVec3::X));
    }
}
