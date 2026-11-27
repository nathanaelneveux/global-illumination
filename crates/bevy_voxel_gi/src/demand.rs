//! Where GI needs geometry: the undeclared pages its light would use, for
//! hosts that choose what to load.
//!
//! GI's rays are the evidence. When a strict ray stops at undeclared space
//! (unknown, or sky assumed because nothing declared lies beyond), the path
//! estimator adds the light that sample carries to that page; the display
//! sun does the same for the first undeclared page it lit through
//! (`voxel_path.wgsl`, binding 11). The view passes read that tally back and
//! clear it a few times a second (`gpu::view::evidence`). Here it decays into
//! a running share of all traced light per page, and the undeclared pages
//! with the largest shares become the requests.
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use std::sync::Arc;

use super::world::PAGE_EDGE;

/// Slots in the GPU tally (`DEMAND_SLOTS` in `voxel_path.wgsl`).
pub(crate) const TALLY_SLOTS: usize = 4096;
/// The tally's size: four header words, then eight words per slot.
pub(crate) const TALLY_BYTES: usize = 16 + TALLY_SLOTS * 32;
/// Fixed-point scale of tallied weights (`DEMAND_SCALE`).
const SCALE: f32 = 64.0;
/// One path in this many is counted (`voxel_path.wgsl`, `advance_path`).
const PATH_SAMPLING: f32 = 64.0;
/// The share of traced light a page needs to be requested: about 150
/// sampled paths a second behind it. A leak spread over many pages (light
/// through a cavern's rock) hides below a higher floor (2e-4 left the
/// cavern at 0.026 FLIP against its reference, 2e-5 at 0.015).
const FLOOR: f32 = 2e-5;

/// Diagnostics (experimental): `VOXEL_GI_DEMAND_FLOOR` overrides the floor,
/// and `VOXEL_GI_DEMAND_TRACE=<file>` appends how the tally's weight spreads
/// over pages every eight readbacks.
fn floor() -> f32 {
    static FLOOR_OVERRIDE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *FLOOR_OVERRIDE.get_or_init(|| {
        std::env::var("VOXEL_GI_DEMAND_FLOOR")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(FLOOR)
    })
}
fn trace(line: std::fmt::Arguments) {
    use std::io::Write;
    static TRACE: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    let file = TRACE.get_or_init(|| {
        let path = std::env::var_os("VOXEL_GI_DEMAND_TRACE")?;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path);
        file.ok().map(std::sync::Mutex::new)
    });
    if let Some(file) = file {
        let _ = writeln!(file.lock().unwrap(), "{line}");
    }
}
/// Requests published at most.
const MAX_REQUESTS: usize = 1024;
/// What one readback's estimate keeps of the last (about a 1 s half-life at
/// four readbacks a second).
const DECAY: f32 = 0.84;

/// One readback of the GPU tally: header counters and occupied slots (key,
/// path weight, sun weight).
#[derive(Clone, Debug, Default)]
pub(crate) struct Evidence {
    pub overflow: u32,
    pub paths: u32,
    pub corners: u32,
    /// Key, path weight, sun weight, weighted direction sum.
    pub pages: Vec<(u32, u32, u32, IVec3)>,
}

/// The page a tally key names: its coordinates are stored modulo 2048
/// (x) and 1024 (y, z), so take the one nearest `near`.
pub(crate) fn unwrap_key(key: u32, near: IVec3) -> IVec3 {
    let wrap = |stored: u32, bits: u32, near: i32| {
        let modulus = 1i32 << bits;
        let delta = (stored as i32 - near).rem_euclid(modulus);
        near + if delta >= modulus / 2 {
            delta - modulus
        } else {
            delta
        }
    };
    IVec3::new(
        wrap(key & 2047, 11, near.x),
        wrap(key >> 11 & 1023, 10, near.y),
        wrap(key >> 21 & 1023, 10, near.z),
    )
}

/// A page's decayed evidence: path weight, sun weight (tally units) and the
/// weighted sum of the rays' directions.
#[derive(Clone, Copy, Default)]
struct Tally {
    path: f32,
    sun: f32,
    heading: Vec3,
}

/// The running estimate the requests come from.
#[derive(Default)]
pub(crate) struct Estimate {
    /// Per page: decayed path weight and sun weight (tally units).
    pages: HashMap<IVec3, Tally>,
    /// Decayed counted paths and sun corners.
    paths: f32,
    corners: f32,
    /// Tallies that found no slot, decayed (diagnostics).
    overflow: f32,
    /// Rankings so far, for `VOXEL_GI_DEMAND_TRACE`.
    traces: u64,
}

impl Estimate {
    fn add(&mut self, evidence: &Evidence, near: IVec3) {
        for value in self.pages.values_mut() {
            value.path *= DECAY;
            value.sun *= DECAY;
            value.heading *= DECAY;
        }
        self.paths = self.paths * DECAY + evidence.paths as f32;
        self.corners = self.corners * DECAY + evidence.corners as f32;
        self.overflow = self.overflow * DECAY + evidence.overflow as f32;
        for &(key, path, sun, heading) in &evidence.pages {
            let value = self.pages.entry(unwrap_key(key, near)).or_default();
            value.path += path as f32;
            value.sun += sun as f32;
            value.heading += heading.as_vec3();
        }
    }

    /// Undeclared pages above the floor, most needed first. Forgets pages
    /// far below it. A page's need is its share of the traced light: of all
    /// paths, and of all sun corners, the fraction that depended on it.
    fn requests(&mut self, declared: impl Fn(IVec3) -> bool) -> Vec<PageRequest> {
        let mut requests = Vec::new();
        let paths = self.paths.max(1.0) * PATH_SAMPLING * SCALE;
        let corners = self.corners.max(1.0) * SCALE;
        let floor = floor();
        let mut spread = [(0usize, 0f32); 4];
        self.pages
            .retain(|&page, &mut Tally { path, sun, heading }| {
                let need = path / paths + sun / corners;
                if !declared(page) {
                    for (band, limit) in [floor, floor * 0.1, floor * 0.01, 0.0].iter().enumerate()
                    {
                        if need >= *limit {
                            spread[band].0 += 1;
                            spread[band].1 += need;
                            break;
                        }
                    }
                    if need >= floor {
                        requests.push(PageRequest {
                            page,
                            need,
                            direction: heading.normalize_or_zero(),
                        });
                    }
                }
                need >= floor * 0.01
            });
        self.traces += 1;
        if self.traces.is_multiple_of(8) {
            trace(format_args!(
                "GI demand: undeclared pages (count, total share) at or above the floor {:?}, \
                     a tenth of it {:?}, a hundredth {:?}, below {:?}; paths {:.0}, corners {:.0}, \
                     overflow {:.0}",
                spread[0], spread[1], spread[2], spread[3], self.paths, self.corners, self.overflow
            ));
        }
        requests.sort_unstable_by(|a, b| {
            b.need
                .total_cmp(&a.need)
                .then(a.page.to_array().cmp(&b.page.to_array()))
        });
        requests.truncate(MAX_REQUESTS);
        if self.traces.is_multiple_of(8) {
            let top: Vec<_> = requests
                .iter()
                .take(12)
                .map(|r| (r.page.to_array(), r.need))
                .collect();
            trace(format_args!("  top requests {top:?}"));
        }
        requests
    }
}

/// Folds new evidence into the estimate and republishes the requests.
pub(super) fn update(
    runtime: Res<super::VoxelGiRuntime>,
    view: Option<Res<super::gpu::view::ViewTransport>>,
    demand: Option<ResMut<VoxelGiDemand>>,
    mut estimate: Local<Estimate>,
) {
    let (Some(view), Some(mut demand)) = (view, demand) else {
        return;
    };
    let evidence = std::mem::take(&mut *view.2.lock().unwrap());
    let Some(camera) = runtime.cameras.first() else {
        return;
    };
    if evidence.is_empty() {
        return;
    }
    let near = camera.div_euclid(Vec3::splat(PAGE_EDGE as f32)).as_ivec3();
    for evidence in &evidence {
        estimate.add(evidence, near);
    }
    let requests = estimate.requests(|page| {
        runtime.loaded_pages.contains(&page) || runtime.empty_pages.contains(&page)
    });
    if requests != demand.0.requests {
        let generation = demand.0.generation + 1;
        *demand = VoxelGiDemand(Arc::new(Ranking {
            generation,
            requests,
        }));
    }
}

/// The undeclared pages GI's light would use, most needed first.
///
/// GI lights the pages a host declares. A host that loads only what its
/// cameras see leaves out geometry that still shapes the visible light:
/// walls behind the camera bounce it, and terrain toward the sun shadows
/// it. This resource names those pages, so a host with a loading or memory
/// budget spends it where a load changes the picture.
///
/// To follow it:
/// - load [`requests`](Self::requests) in order, as far as your budget
///   allows, re-reading them when [`generation`](Self::generation) changes;
/// - declare what you hold through [`VoxelGiInput`](crate::VoxelGiInput):
///   `page_loaded` for pages with anything in them, `pages_empty` for space
///   you know is empty, including pages GI asked for that turned out empty.
///
/// Hosts that keep everything nearby loaded can ignore it.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct VoxelGiDemand(Arc<Ranking>);

#[derive(Debug, Default, PartialEq)]
struct Ranking {
    generation: u64,
    requests: Vec<PageRequest>,
}

/// An undeclared page GI would use, and its need.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageRequest {
    /// Page coordinates (world voxels divided by 32, rounded down).
    pub page: IVec3,
    /// The share of GI's traced light that depends on it (0 to 1),
    /// comparable only with other requests' needs.
    pub need: f32,
    /// The way GI's rays were heading when they reached it (unit length,
    /// or zero). If the page turns out empty, the next requests will likely
    /// lie further along it: a host can load ahead in this direction.
    pub direction: Vec3,
}

impl VoxelGiDemand {
    /// Demand with these requests, for hosts' tests.
    pub fn from_requests(generation: u64, requests: impl IntoIterator<Item = PageRequest>) -> Self {
        Self(Arc::new(Ranking {
            generation,
            requests: requests.into_iter().collect(),
        }))
    }

    /// Changes whenever [`requests`](Self::requests) change.
    pub fn generation(&self) -> u64 {
        self.0.generation
    }

    /// Undeclared pages worth loading, most needed first (at most 1,024).
    pub fn requests(&self) -> &[PageRequest] {
        &self.0.requests
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(page: IVec3) -> u32 {
        let page = page.as_uvec3();
        0x8000_0000 | (page.x & 2047) | ((page.y & 1023) << 11) | ((page.z & 1023) << 21)
    }

    #[test]
    fn tally_keys_unwrap_to_the_page_nearest_the_camera() {
        for page in [
            IVec3::ZERO,
            IVec3::new(-3, -1, -700),
            IVec3::new(5000, 40, -9000),
        ] {
            for offset in [IVec3::ZERO, IVec3::new(-200, 100, 300), IVec3::splat(400)] {
                assert_eq!(
                    unwrap_key(key(page), page + offset),
                    page,
                    "{page} {offset}"
                );
            }
        }
    }

    #[test]
    fn requests_rank_undeclared_shares_above_the_floor_and_decay() {
        let mut estimate = Estimate::default();
        // 64 counted paths stand for 4,096; a weight of 64 is one sample.
        let sample = SCALE as u32;
        let evidence = Evidence {
            paths: 64,
            corners: 100,
            pages: vec![
                // 1% of paths, heading mostly +x
                (key(IVec3::X), 40 * sample, 0, IVec3::new(300, 0, 100)),
                // under the floor (a 64th of one sample in 4,096)
                (key(IVec3::Y), 1, 0, IVec3::ZERO),
                // 10% of sun corners, heading up
                (key(IVec3::Z), 0, 10 * sample, IVec3::new(0, 640, 0)),
                // declared since
                (key(IVec3::NEG_X), 80 * sample, 0, IVec3::ZERO),
            ],
            ..default()
        };
        estimate.add(&evidence, IVec3::ZERO);
        let requests = estimate.requests(|page| page == IVec3::NEG_X);
        let pages: Vec<_> = requests.iter().map(|r| r.page).collect();
        assert_eq!(pages, [IVec3::Z, IVec3::X]);
        assert!((requests[0].need - 0.1).abs() < 1e-4, "{requests:?}");
        assert!(
            (requests[1].need - 40.0 / 4096.0).abs() < 1e-4,
            "{requests:?}"
        );
        assert_eq!(requests[0].direction, Vec3::Y);
        let heading = Vec3::new(3.0, 0.0, 1.0).normalize();
        assert!((requests[1].direction - heading).length() < 1e-5);
        // With no new evidence for a page, its share holds while the counts
        // decay with it; a page seen once among fresh paths fades.
        for _ in 0..40 {
            estimate.add(
                &Evidence {
                    paths: 64,
                    corners: 100,
                    ..default()
                },
                IVec3::ZERO,
            );
        }
        assert!(estimate.requests(|_| false).is_empty());
    }
}
