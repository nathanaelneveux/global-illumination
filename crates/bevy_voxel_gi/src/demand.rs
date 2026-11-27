//! Where GI needs geometry: the undeclared pages its light would use, for
//! hosts that choose what to load.
use bevy::prelude::*;
use std::sync::Arc;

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
