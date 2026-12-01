//! Coherent, zero-readback publication of the transport scene to view passes.
//! Geometry and raw-cache pairs preserve their allocation generations; optical
//! tables are immutable per generation. A view owns its uniforms, never the
//! worker's mutable dispatch parameters.
use super::*;
use bevy::render::extract_resource::ExtractResource;
use std::sync::Mutex;
mod evidence;
mod runtime;
mod timing;
pub use runtime::ViewReceipts;
pub(crate) use runtime::install;

/// Most visible-face receivers one camera can hold (`view_receivers` cap).
pub(crate) const MAX_VIEW_RECEIVERS: u32 = 131_072;
/// FarOutput's fixed header, optical table, published face hash (2x
/// receivers), tile heads (receivers / 4) and links.
pub(crate) const OUTPUT_PREFIX_BYTES: u64 = 32 + 16384 + (262144 + 65536 + 131072) * 4;
/// FarOutput with a 48-byte FarPixel per receiver.
pub(crate) const DISPLAY_BYTES: u64 = OUTPUT_PREFIX_BYTES + MAX_VIEW_RECEIVERS as u64 * 48;
/// Bytes per receiver of a path record and its unfinished tail (`ViewPath`,
/// `ViewContinuation`).
pub(crate) const PATH_BYTES: usize = 64;
pub(crate) const TAIL_BYTES: usize = 96;
/// Far tier output (`far_pixels`): camera, axis, grid, origin header.
pub(crate) const PIXEL_HEADER_BYTES: u64 = 64;
/// The far tier's output for a viewport: the header and 16 bytes per cell.
pub(crate) fn pixel_output_bytes(viewport: UVec2, cell: u32) -> u64 {
    PIXEL_HEADER_BYTES + u64::from(viewport.x.div_ceil(cell) * viewport.y.div_ceil(cell)) * 16
}

#[derive(Resource, Clone, Default, ExtractResource)]
#[extract_app(bevy::render::RenderApp)]
pub(crate) struct ViewTransport(
    pub Option<SceneBindings>,
    pub Arc<Mutex<Vec<ViewChange>>>,
    /// Demand evidence read back by the view passes, for `crate::demand`.
    pub Arc<Mutex<Vec<crate::demand::Evidence>>>,
    /// A host holds `VoxelGiDemand`: the passes tally evidence and read it
    /// back. Otherwise they write and read nothing.
    pub bool,
);

#[derive(Clone)]
pub(crate) struct ViewChange {
    pub(super) events: Buffer,
    pub(super) control: Buffer,
}

#[derive(Clone)]
pub(crate) struct SceneBindings {
    pub(super) params: GpuParams,
    /// Directory, regions, cells, materials, lights, emitters, cache, index,
    /// demand evidence.
    pub(super) buffers: [Buffer; 9],
    pub(super) cache: Option<CacheBinding>,
}

#[derive(Clone)]
pub(super) struct CacheBinding {
    pub meta: Buffer,
    pub guard: Buffer,
    pub epoch: u32,
    pub enabled: bool,
    pub origin: Instant,
}

impl GpuTracer {
    pub(crate) fn take_view_changes(&mut self) -> Vec<ViewChange> {
        self.resident.as_mut().map_or_else(Vec::new, |resident| {
            std::mem::take(&mut resident.view_changes)
        })
    }
    pub(crate) fn needs_model(
        &self,
        sources: &TransportSources,
        materials: &VoxelGiMaterials,
        transport: super::super::TransportSettings,
    ) -> bool {
        self.sources.as_ref() != Some(sources)
            || self.material_table.as_ref() != Some(materials)
            || self.view_transport != transport.normalized()
    }

    pub(crate) fn view_scene(&self) -> Option<SceneBindings> {
        let scene = self.scene.as_ref()?;
        let sources = self.sources.as_ref()?;
        let emitters = self.emission.as_ref()?;
        self.material_table.as_ref()?;
        let (cache, index) = self.resident.as_ref().map_or(
            (&self.external_cache.0, &self.external_cache.1),
            |resident| resident.cache_buffers(),
        );
        Some(SceneBindings {
            cache: self.resident.as_ref().map(|resident| resident.view_cache()),
            params: GpuParams {
                counts: UVec4::new(
                    0,
                    1,
                    self.packed.directory.len() as u32 - 1,
                    (sources.directional.len() + sources.points.len()) as u32,
                ),
                minimum: scene.top_level.minimum.extend(0),
                maximum: scene
                    .top_level
                    .maximum
                    .extend(sources.directional.len() as i32),
                environment: sources.environment.extend(0.0),
                extra: Vec4::new(
                    0.0,
                    super::super::tracer::MAX_PATH_DISTANCE,
                    emitters.total_weight,
                    emitters.faces.len() as f32,
                ),
                // Bevy renders its own direct RGB. Standalone VoxelGiEmitter
                // RGB is instead supplied by the transport presentation.
                transport: Vec4::new(
                    self.view_transport.reach,
                    f32::from(
                        sources
                            .directional
                            .iter()
                            .any(|light| light.custom_visible != Vec3::ZERO)
                            || sources
                                .points
                                .iter()
                                .any(|light| light.custom_visible != Vec3::ZERO),
                    ),
                    0.0,
                    0.0,
                ),
            },
            buffers: [
                &self.directory,
                &self.regions,
                &self.cells,
                &self.materials,
                &self.lights,
                &self.emitters,
                cache,
                index,
                &self.demand_tally,
            ]
            .map(|buffer| buffer.buffer.clone()),
        })
    }
}
