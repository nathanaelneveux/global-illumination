//! Where GI needs geometry: the undeclared pages its light would use, for
//! hosts that choose what to load.
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::tasks::{AsyncComputeTaskPool, Task, block_on, poll_once};
use std::sync::Arc;

use super::world::{PAGE_EDGE, PageKnowledge};

mod rank;
pub(crate) use rank::CameraView;
use rank::{Basis, Ranked};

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
///   you know is empty, including pages GI asked for that turned out empty;
/// - evict the pages with the lowest [`need`](Self::need) first.
///
/// A page is requested when GI expects geometry in it (a declared surface
/// continues into it) and light from what the cameras see reaches it, or,
/// last and at low need, when it is open space on a sun's shadow column or
/// beside a camera that no declaration covers. Declared rock and declared
/// empty space are never requested. Need is a share of the visible light a
/// page can change, comparable only with other needs.
///
/// GI ranks on a worker when its cameras cross into another page or turn,
/// a sun moves, or a declaration changes what it knows. Hosts that keep
/// everything nearby loaded can ignore it.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct VoxelGiDemand(Arc<Ranking>);

#[derive(Debug, Default, PartialEq)]
struct Ranking {
    generation: u64,
    requests: Vec<PageRequest>,
    need: HashMap<IVec3, f32>,
}

/// An undeclared page GI would use, and its need.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageRequest {
    /// Page coordinates (world voxels divided by 32, rounded down).
    pub page: IVec3,
    /// The share of the visible light it may change (0 to 1).
    pub need: f32,
}

impl VoxelGiDemand {
    /// Demand with these requests, for hosts' tests.
    pub fn from_requests(generation: u64, requests: impl IntoIterator<Item = PageRequest>) -> Self {
        Self(Arc::new(Ranking {
            generation,
            requests: requests.into_iter().collect(),
            need: HashMap::default(),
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

    /// A declared page's share of the visible light; 0 when GI's light
    /// does not use it. Evict the lowest first.
    pub fn need(&self, page: IVec3) -> f32 {
        self.0.need.get(&page).copied().unwrap_or(0.0)
    }
}

/// What a ranking was made for, quantized so that small camera motion does
/// not re-rank: the camera's page, its view direction to about 7 degrees,
/// sun directions to about a degree, the settings and GI's knowledge.
#[derive(Clone, Debug, PartialEq)]
struct BasisKey {
    cameras: Vec<(IVec3, IVec3, u32)>,
    suns: Vec<IVec3>,
    near: u32,
    reach: u32,
    knowledge: u64,
}

impl BasisKey {
    fn of(basis: &Basis, knowledge: &PageKnowledge) -> Self {
        Self {
            cameras: basis
                .cameras
                .iter()
                .map(|camera| {
                    (
                        camera
                            .position
                            .div_euclid(Vec3::splat(PAGE_EDGE as f32))
                            .as_ivec3(),
                        (camera.forward * 8.0).round().as_ivec3(),
                        camera.tan_half_fov.to_bits() ^ camera.aspect.to_bits(),
                    )
                })
                .collect(),
            suns: basis
                .suns
                .iter()
                .map(|sun| (*sun * 64.0).round().as_ivec3())
                .collect(),
            near: basis.near.to_bits(),
            reach: basis.reach.to_bits(),
            knowledge: knowledge.version(),
        }
    }
}

/// The ranking in flight and what the published one was made for.
#[derive(Default)]
pub(crate) struct Ranker {
    ranked: Option<BasisKey>,
    task: Option<(BasisKey, Task<Ranked>)>,
}

/// Publishes a finished ranking and starts the next when its basis
/// changed. Called when GI reads its cameras (`pages::track_cameras`); the
/// suns are the previous frame's until this frame's sources synchronize.
pub(super) fn update(
    demand: &mut ResMut<VoxelGiDemand>,
    runtime: &mut super::VoxelGiRuntime,
    settings: &super::VoxelGiSettings,
    views: Vec<CameraView>,
) {
    if let Some((key, task)) = &mut runtime.ranker.task
        && let Some(ranked) = block_on(poll_once(task))
    {
        let key = key.clone();
        runtime.ranker.task = None;
        runtime.ranker.ranked = Some(key);
        let requests: Vec<_> = ranked
            .requests
            .into_iter()
            .map(|(page, need)| PageRequest { page, need })
            .collect();
        if requests != demand.0.requests || ranked.need != demand.0.need {
            let generation = demand.0.generation + u64::from(requests != demand.0.requests);
            **demand = VoxelGiDemand(Arc::new(Ranking {
                generation,
                requests,
                need: ranked.need,
            }));
        }
    }
    let cache_radius = settings.cache_radius().unwrap_or(0.0);
    let basis = Basis {
        cameras: views,
        suns: super::sky::sky_light_iter(&runtime.sources)
            .map(|light| light.direction)
            .collect(),
        near: cache_radius + PAGE_EDGE as f32,
        reach: runtime.transport.reach,
        sun_horizon: super::tracer::MAX_PATH_DISTANCE,
    };
    let key = BasisKey::of(&basis, &runtime.knowledge);
    if runtime.ranker.task.is_some() || runtime.ranker.ranked.as_ref() == Some(&key) {
        return;
    }
    let knowledge = Arc::clone(&runtime.knowledge);
    let task = AsyncComputeTaskPool::get().spawn(async move {
        let _span = info_span!("gi_demand_rank").entered();
        rank::rank(&knowledge, &basis)
    });
    runtime.ranker.task = Some((key, task));
}
