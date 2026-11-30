//! Where GI needs geometry: the undeclared pages its light would use, for
//! hosts that choose what to load. It runs only while a host holds
//! [`VoxelGiDemand`].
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
/// cavern at 0.026 FLIP against its reference, 2e-5 at 0.015; both measured
/// on the sum of the path and sun shares, which is twice `need`).
const FLOOR: f32 = 1e-5;
/// Requests published at most.
const MAX_REQUESTS: usize = 1024;
/// What one readback's estimate keeps of the last (about a 1 s half-life at
/// four readbacks a second).
const DECAY: f32 = 0.84;

/// One readback of the GPU tally: its header counters and occupied slots.
/// Tallies that found no slot (header word 0) are left out.
#[derive(Clone, Debug, Default)]
pub(crate) struct Evidence {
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

/// The page a tally key names, unwrapped near each camera page and taken
/// from the camera it lies nearest. The GPU tallies every camera's rays
/// into one table, so a page near a second camera far from the first
/// decodes correctly. Cameras a whole wrap apart (65,536 voxels in x,
/// 32,768 in y or z) still share keys: a page near one decodes near
/// whichever camera is nearer its alias.
fn unwrap_near(key: u32, cameras: &[IVec3]) -> IVec3 {
    cameras
        .iter()
        .map(|&camera| {
            let page = unwrap_key(key, camera);
            (page, (page - camera).abs().max_element())
        })
        .min_by_key(|&(_, distance)| distance)
        .map_or_else(|| unwrap_key(key, IVec3::ZERO), |(page, _)| page)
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
    /// Each page's decayed evidence.
    pages: HashMap<IVec3, Tally>,
    /// Decayed counted paths and sun corners.
    paths: f32,
    corners: f32,
}

impl Estimate {
    /// Folds in a readback, naming each tallied page by the camera it is
    /// nearest (pages, see [`unwrap_near`]).
    fn add(&mut self, evidence: &Evidence, cameras: &[IVec3]) {
        for value in self.pages.values_mut() {
            value.path *= DECAY;
            value.sun *= DECAY;
            value.heading *= DECAY;
        }
        self.paths = self.paths * DECAY + evidence.paths as f32;
        self.corners = self.corners * DECAY + evidence.corners as f32;
        for &(key, path, sun, heading) in &evidence.pages {
            let value = self.pages.entry(unwrap_near(key, cameras)).or_default();
            value.path += path as f32;
            value.sun += sun as f32;
            value.heading += heading.as_vec3();
        }
    }

    /// Undeclared pages above the floor, most needed first. Forgets pages
    /// far below it. A page's need is its share of the traced light: the
    /// mean of the fraction of all paths and the fraction of all sun
    /// corners that depended on it.
    fn requests(&mut self, declared: impl Fn(IVec3) -> bool) -> Vec<PageRequest> {
        let mut requests = Vec::new();
        let paths = self.paths.max(1.0) * PATH_SAMPLING * SCALE * 2.0;
        let corners = self.corners.max(1.0) * SCALE * 2.0;
        self.pages
            .retain(|&page, &mut Tally { path, sun, heading }| {
                let need = path / paths + sun / corners;
                if need >= FLOOR && !declared(page) {
                    requests.push(PageRequest {
                        page,
                        need,
                        direction: heading.normalize_or_zero(),
                    });
                }
                need >= FLOOR * 0.01
            });
        requests.sort_unstable_by(|a, b| {
            b.need
                .total_cmp(&a.need)
                .then(a.page.to_array().cmp(&b.page.to_array()))
        });
        requests.truncate(MAX_REQUESTS);
        requests
    }
}

/// Folds new evidence into the estimate and republishes the requests, while
/// a host holds [`VoxelGiDemand`]; otherwise turns the evidence off.
pub(super) fn update(
    runtime: Res<super::VoxelGiRuntime>,
    view: Option<ResMut<super::gpu::view::ViewTransport>>,
    demand: Option<ResMut<VoxelGiDemand>>,
    mut estimate: Local<Estimate>,
) {
    let Some(mut view) = view else {
        return;
    };
    if view.3 != demand.is_some() {
        view.3 = demand.is_some();
        // Starting or stopping: begin again from fresh evidence.
        *estimate = Estimate::default();
        view.2.lock().unwrap().clear();
    }
    let Some(mut demand) = demand else {
        return;
    };
    let evidence = std::mem::take(&mut *view.2.lock().unwrap());
    let cameras: Vec<IVec3> = runtime
        .cameras
        .iter()
        .map(|camera| camera.div_euclid(Vec3::splat(PAGE_EDGE as f32)).as_ivec3())
        .collect();
    if cameras.is_empty() || evidence.is_empty() {
        return;
    }
    for evidence in &evidence {
        estimate.add(evidence, &cameras);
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

/// GI's hint for where loading geometry would change its light: the
/// undeclared pages its rays reached, most needed first.
///
/// GI lights the pages a host declares. A host that loads only what its
/// cameras see leaves out geometry that still shapes the visible light:
/// walls behind the camera bounce it, and terrain toward the sun shadows
/// it. GI's rays find those gaps; this resource names them, so a host with
/// a loading or memory budget can spend what is left of it where a load
/// changes the picture.
///
/// It is a hint, and following it is the host's choice. GI does not pace
/// it: what to load, how much and when stays with the host. We recommend
/// following it once what the cameras see has loaded. Until then most
/// requests name pages the view is about to load anyway, and loading
/// visible geometry first matters more.
///
/// Demand is opt-in. Insert this resource (`app.init_resource::<VoxelGiDemand>()`)
/// to have GI tally and rank it; remove it to stop. Without it GI's rays
/// record nothing and nothing is read back. A ranking needs about a second
/// of fresh rays after insertion or a large camera move.
///
/// To follow it:
/// - read [`requests`](Self::requests) when [`generation`](Self::generation)
///   changes; each ranking replaces the last, and pages declared since are
///   left out of the next one;
/// - load them in order, as far as your budget allows: each names a page
///   ([`VOXEL_GI_PAGE_EDGE`](crate::VOXEL_GI_PAGE_EDGE) voxels on a side),
///   which your own chunks may cover in part or several times over;
/// - declare what you load through [`VoxelGiInput`](crate::VoxelGiInput):
///   `page_loaded` for pages with anything in them, and `pages_empty` for
///   space you know is empty, including requested pages that turned out
///   empty, or GI will ask for them again;
/// - while [`VoxelGiStats::geometry_pending`](crate::VoxelGiStats::geometry_pending)
///   is set, GI has not yet taken in what you declared, so a ranking may
///   still name pages you just loaded.
///
/// Looking ahead is the host's job too. Light that reaches an empty page
/// carries on to the next, so the next requests will likely lie further
/// along each request's [`direction`](PageRequest::direction).
/// [`PageRequest::pages_ahead`] walks those pages, and a host checks them
/// with whatever its own world offers (cheap emptiness checks, coarse
/// levels, generator bounds). Hosts that keep everything nearby loaded can
/// ignore demand.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct VoxelGiDemand(Arc<Ranking>);

#[derive(Debug, Default, PartialEq)]
struct Ranking {
    generation: u64,
    requests: Vec<PageRequest>,
}

/// An undeclared page GI would use, and its need.
///
/// GI may add fields in a minor release. Build one with
/// [`PageRequest::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct PageRequest {
    /// Page coordinates (world voxels divided by 32, rounded down).
    pub page: IVec3,
    /// Its share of GI's traced light: the mean of the share of GI's paths
    /// and the share of its sun visibility that reached the page and could
    /// go no further. Paths are the view and world-cache tiers'. The far
    /// tier crosses unloaded space as air, so it neither asks for pages nor
    /// counts. A path can stop at several pages (its own ray and each
    /// shadow ray), so needs can sum to more than 1. They are sampled
    /// estimates for comparing pages, and a host can budget by a
    /// cumulative share as well as by a count. Shares are recent (about a
    /// one second half-life), and say how much light depends on the page,
    /// not how much loading it would change.
    pub need: f32,
    /// The way GI's rays were heading when they reached it, weighted by
    /// the light they carried (unit length, or zero if they disagree
    /// completely). For looking ahead: if the page turns out empty, the
    /// next requests will likely lie further along it.
    pub direction: Vec3,
}

impl PageRequest {
    /// A request, for hosts' tests (see [`VoxelGiDemand::from_requests`]).
    pub fn new(page: IVec3, need: f32, direction: Vec3) -> Self {
        Self {
            page,
            need,
            direction,
        }
    }

    /// The pages past [`page`](Self::page) along
    /// [`direction`](Self::direction), nearest first: each page a ray from
    /// the centre of `page` passes through, in the order it enters them.
    /// Empty when `direction` is zero or cannot be normalized (not
    /// finite, or too small or large to square). Otherwise it never
    /// ends, so take as many as your lookahead can afford.
    pub fn pages_ahead(&self) -> impl Iterator<Item = IVec3> + use<> {
        // Normalized, some axis steps a finite distance. A direction that
        // cannot be normalized walks nowhere.
        let direction = self.direction.normalize_or_zero();
        let step = IVec3::from_array(
            direction
                .to_array()
                .map(|d| (d > 0.0) as i32 - (d < 0.0) as i32),
        );
        // Distance along the ray to the next page boundary on each axis,
        // and between boundaries; infinite on an axis the ray never steps.
        let delta = direction.abs().recip();
        let mut boundary = delta * 0.5;
        let mut page = self.page;
        std::iter::from_fn(move || {
            if step == IVec3::ZERO {
                return None;
            }
            let axis = boundary.min_position();
            page[axis] += step[axis];
            boundary[axis] += delta[axis];
            Some(page)
        })
    }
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

    /// Undeclared pages worth loading, most needed first (at most 1,024,
    /// none needing under 1e-5).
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
    fn pages_ahead_are_the_pages_a_ray_crosses_past_the_request() {
        let ahead = |page, direction| {
            PageRequest::new(page, 0.01, direction)
                .pages_ahead()
                .take(4)
                .collect::<Vec<_>>()
        };
        assert_eq!(ahead(IVec3::ZERO, Vec3::ZERO), []);
        assert_eq!(ahead(IVec3::ZERO, Vec3::NAN), []);
        assert_eq!(ahead(IVec3::ZERO, Vec3::new(0.0, 1e-39, 0.0)), []);
        // Any length: a host's direction need not be unit length.
        assert_eq!(
            ahead(IVec3::ZERO, Vec3::new(0.0, 0.0, 3.0)),
            (1..5).map(|z| IVec3::new(0, 0, z)).collect::<Vec<_>>()
        );
        assert_eq!(
            ahead(IVec3::new(5, 0, -2), Vec3::NEG_Y),
            (1..5).map(|y| IVec3::new(5, -y, -2)).collect::<Vec<_>>()
        );
        // Slope one half: two pages along x for each along y.
        assert_eq!(
            ahead(IVec3::ZERO, Vec3::new(1.0, 0.5, 0.0).normalize()),
            [
                IVec3::X,
                IVec3::new(1, 1, 0),
                IVec3::new(2, 1, 0),
                IVec3::new(3, 1, 0)
            ]
        );
        // Each step crosses one face, so no page is skipped.
        let walk: Vec<_> = PageRequest::new(IVec3::ZERO, 0.01, Vec3::new(-0.3, 0.8, 0.52))
            .pages_ahead()
            .take(64)
            .collect();
        for pair in std::iter::once(IVec3::ZERO)
            .chain(walk.iter().copied())
            .collect::<Vec<_>>()
            .windows(2)
        {
            assert_eq!((pair[1] - pair[0]).abs().element_sum(), 1, "{pair:?}");
        }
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
    fn tally_keys_decode_near_the_camera_they_lie_nearest() {
        // Two cameras 600 pages apart along z: past half of z's wrap, so
        // decoding near the first camera alone misplaces the second's pages.
        let cameras = [IVec3::ZERO, IVec3::new(0, 0, 600)];
        for page in [
            IVec3::new(3, -2, 5),
            IVec3::new(-4, 1, 590),
            IVec3::new(0, 0, 611),
        ] {
            assert_eq!(unwrap_near(key(page), &cameras), page, "{page}");
        }
        assert_eq!(
            unwrap_key(key(IVec3::new(0, 0, 611)), IVec3::ZERO).z,
            611 - 1024
        );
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
        };
        estimate.add(&evidence, &[IVec3::ZERO]);
        let requests = estimate.requests(|page| page == IVec3::NEG_X);
        let pages: Vec<_> = requests.iter().map(|r| r.page).collect();
        assert_eq!(pages, [IVec3::Z, IVec3::X]);
        // Path and sun shares count half each.
        assert!((requests[0].need - 0.05).abs() < 1e-4, "{requests:?}");
        assert!(
            (requests[1].need - 20.0 / 4096.0).abs() < 1e-4,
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
                &[IVec3::ZERO],
            );
        }
        assert!(estimate.requests(|_| false).is_empty());
    }
}
