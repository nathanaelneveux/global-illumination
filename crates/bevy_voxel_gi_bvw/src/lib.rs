#![doc = include_str!("../README.md")]
#![warn(missing_docs)]
mod material;

pub use material::{
    VoxelTransportExtension, VoxelTransportMaterial, material_template, prepare_texture_array,
    texture_array_ready,
};

use bevy::platform::collections::{HashMap, HashSet};
use bevy::prelude::*;
use bevy_voxel_gi::{
    GiVoxel, PageRequest, PageSample, VoxelGiDemand, VoxelGiInput, VoxelGiSource, VoxelGiStats,
    VoxelGiSystems, VoxelSource, coarse_page, dense_page,
};
use bevy_voxel_world::prelude::*;
use std::marker::PhantomData;
use std::sync::Arc;

/// The coarsest BVW level GI traces: a level-5 chunk spans 32³ GI pages,
/// one voxel sample each. Coarser chunks are left out of GI's world.
pub const MAX_GI_LOD: LodLevel = 5;

/// Connects the `VoxelWorld<C>` to voxel GI.
pub struct VoxelGiBvwPlugin<C> {
    demand: bool,
    _world: PhantomData<C>,
}

impl<C> Default for VoxelGiBvwPlugin<C> {
    fn default() -> Self {
        Self {
            demand: false,
            _world: PhantomData,
        }
    }
}

impl<C> VoxelGiBvwPlugin<C> {
    /// Also load the geometry GI's light reaches beyond what BVW keeps: the
    /// connector turns on [`VoxelGiDemand`] and follows it.
    ///
    /// Once BVW has loaded its view (no spawned chunk is pending or
    /// generating) and GI has taken in what was declared
    /// ([`VoxelGiStats::geometry_pending`]), each new ranking is followed:
    /// every requested page within `spawning_distance` of a
    /// `VoxelWorldCamera` that no spawned chunk covers is generated as BVW
    /// would generate it there (`voxel_lookup_delegate`, at the level
    /// `chunk_lod` gives it). Along each request's direction, pages that
    /// `chunk_fill_hint` says are empty are declared empty first, so a world
    /// that hints its open space resolves it in one round. Pages followed
    /// this way stay in GI's world, under BVW's chunks or not, until they
    /// are beyond the spawning distance of every camera. A page keeps the
    /// level it was generated at until a chunk covers it or it leaves.
    ///
    /// Write voxels with [`BvwVoxelEdits::set_voxel`]: GI may hold a page
    /// that BVW has no chunk for, and BVW's own `set_voxel` reaches GI only
    /// through a chunk.
    ///
    /// The world's own settings steer it: `spawning_distance` bounds it,
    /// `chunk_fill_hint` looks ahead and `chunk_lod` sets how finely far
    /// pages are generated. Demand costs about 3% of GI's path tracing and
    /// some CPU four times a second, so leave it off when BVW keeps
    /// everything GI needs (`ChunkDespawnStrategy::FarAway`).
    pub fn with_demand(mut self) -> Self {
        self.demand = true;
        self
    }
}

impl<C> Plugin for VoxelGiBvwPlugin<C>
where
    C: VoxelWorldConfig<MaterialIndex = u8> + Resource + Clone,
{
    fn build(&self, app: &mut App) {
        assert_eq!(
            bevy_voxel_world::custom_meshing::CHUNK_SIZE_U,
            bevy_voxel_gi::VOXEL_GI_PAGE_EDGE,
            "a level-0 BVW chunk must be one GI page"
        );
        material::install(app);
        app.init_resource::<PageCoverage<C>>();
        if self.demand {
            app.init_resource::<VoxelGiDemand>().add_systems(
                Update,
                (
                    forward_chunk_events::<C>,
                    follow_demand::<C>,
                    refresh_source::<C>,
                )
                    .chain()
                    .before(VoxelGiSystems),
            );
        } else {
            app.add_systems(
                Update,
                (forward_chunk_events::<C>, refresh_source::<C>)
                    .chain()
                    .before(VoxelGiSystems),
            );
        }
    }
}

/// Edits through BVW that GI must see: the same value goes to both.
pub trait BvwVoxelEdits {
    /// Sets the voxel in BVW and reports the same edit to GI.
    fn set_voxel<C: VoxelWorldConfig<MaterialIndex = u8>>(
        &mut self,
        world: &mut VoxelWorld<C>,
        position: IVec3,
        voxel: WorldVoxel<u8>,
    );
}

impl BvwVoxelEdits for VoxelGiInput {
    fn set_voxel<C: VoxelWorldConfig<MaterialIndex = u8>>(
        &mut self,
        world: &mut VoxelWorld<C>,
        position: IVec3,
        voxel: WorldVoxel<u8>,
    ) {
        world.set_voxel(position, voxel);
        match voxel {
            WorldVoxel::Solid(material) => self.edit_voxel(position, GiVoxel::solid(material)),
            WorldVoxel::Air => self.edit_voxel(position, GiVoxel::AIR),
            WorldVoxel::Unset => self.mark_voxel(position),
        }
    }
}

/// What the connector needs from a published chunk.
trait ChunkView {
    fn key(&self) -> ChunkKey;
    fn entity(&self) -> Entity;
    fn is_empty(&self) -> bool;
    /// The padded shape BVW meshes the chunk at.
    fn mesh_shape(&self) -> UVec3;
    /// The voxel covering `position`, as the chunk's mesh shows it.
    fn voxel(&self, position: IVec3) -> Option<WorldVoxel<u8>>;
}

/// A published BVW chunk (BVW's `ChunkData` cannot be named outside it).
#[derive(Clone)]
struct Published {
    key: ChunkKey,
    entity: Entity,
    empty: bool,
    shape: UVec3,
    /// As drawn: at the mesh shape.
    voxels: Arc<dyn Fn(IVec3) -> Option<WorldVoxel<u8>> + Send + Sync>,
}

type ChunkLookup = dyn Fn(ChunkKey) -> Option<Published> + Send + Sync;

/// The world's published chunks as `Published` views.
fn published_chunks<C: VoxelWorldConfig<MaterialIndex = u8>>(
    world: &VoxelWorld<C>,
) -> Arc<ChunkLookup> {
    let chunks = world.get_chunk_data_fn();
    Arc::new(move |key| {
        chunks(key).map(|data| Published {
            key: data.key(),
            entity: data.get_entity(),
            empty: data.is_empty(),
            shape: data.mesh_shape(),
            voxels: Arc::new(move |position| {
                let (data_shape, mesh_shape) = (data.data_shape(), data.mesh_shape());
                let offset = position - data.key().min_voxel();
                let extent = data.key().voxel_extent();
                let axis =
                    |i: usize| drawn_coordinate(offset[i], extent, mesh_shape[i], data_shape[i]);
                Some(data.get_voxel(UVec3::new(axis(0)?, axis(1)?, axis(2)?)))
            }),
        })
    })
}

impl ChunkView for Published {
    fn key(&self) -> ChunkKey {
        self.key
    }
    fn entity(&self) -> Entity {
        self.entity
    }
    fn is_empty(&self) -> bool {
        self.empty
    }
    fn mesh_shape(&self) -> UVec3 {
        self.shape
    }
    fn voxel(&self, position: IVec3) -> Option<WorldVoxel<u8>> {
        (self.voxels)(position)
    }
}

/// The GI pages (level-0 chunk positions) a chunk spans; none above
/// `MAX_GI_LOD`.
fn chunk_pages(key: ChunkKey) -> impl Iterator<Item = IVec3> {
    let extent = if key.lod_level <= MAX_GI_LOD {
        key.extent()
    } else {
        0
    };
    (0..extent).flat_map(move |z| {
        (0..extent).flat_map(move |y| (0..extent).map(move |x| key.position + IVec3::new(x, y, z)))
    })
}

/// The finest published chunk covering `page`, as BVW's own voxel lookup
/// picks it. While a LoD change overlaps two levels, that is the finer.
fn finest_published<V>(page: IVec3, chunk: impl Fn(ChunkKey) -> Option<V>) -> Option<V> {
    (0..=MAX_GI_LOD).find_map(|lod| chunk(ChunkKey::containing_chunk(page, lod)))
}

/// Which chunk each GI page was last sampled from. GI hears that a page
/// loaded, changed or unloaded only when that changes (or the chunk's data
/// does), not for every chunk that comes and goes over it.
#[derive(Resource)]
struct PageCoverage<C> {
    pages: HashMap<IVec3, ChunkKey>,
    /// Chunks announced as despawning whose data BVW still publishes. Their
    /// pages update once it is gone, so GI never traces geometry no chunk
    /// shows, nor drops a page a finer chunk still covers.
    retiring: Vec<(ChunkKey, Entity)>,
    /// Spawned chunks' keys, for chunks a game system despawns without
    /// BVW announcing it.
    entities: HashMap<Entity, ChunkKey>,
    /// Pages declared for GI's demand. They outlast the chunks BVW
    /// publishes over them, until BVW's cameras leave them behind.
    held: HashMap<IVec3, Held>,
    /// BVW's cameras' level-0 chunks when held pages were last checked.
    cameras: Vec<IVec3>,
    /// The demand ranking last followed.
    followed: Option<u64>,
    _world: PhantomData<C>,
}

/// How a page declared for demand is held.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Held {
    /// Loaded: generated where no chunk covers it.
    Loaded,
    /// Declared empty from its fill hint.
    Empty,
}

impl<C> Default for PageCoverage<C> {
    fn default() -> Self {
        Self {
            pages: HashMap::default(),
            retiring: Vec::new(),
            entities: HashMap::default(),
            held: HashMap::default(),
            cameras: Vec::new(),
            followed: None,
            _world: PhantomData,
        }
    }
}

impl<C> PageCoverage<C> {
    /// Updates GI's pages for the chunks that spawned, published new data
    /// (`content`) or despawned (`retired`) this frame. Whether GI heard of
    /// any page.
    fn update<V: ChunkView>(
        &mut self,
        input: &mut VoxelGiInput,
        spawned: impl IntoIterator<Item = ChunkKey>,
        content: impl IntoIterator<Item = ChunkKey>,
        retired: impl IntoIterator<Item = (ChunkKey, Entity)>,
        chunk: impl Fn(ChunkKey) -> Option<V>,
    ) -> bool {
        let mut told = false;
        let mut dirty: HashSet<IVec3> = spawned.into_iter().flat_map(chunk_pages).collect();
        let content: HashSet<ChunkKey> = content.into_iter().collect();
        dirty.extend(content.iter().copied().flat_map(chunk_pages));
        self.retiring.extend(retired);
        self.retiring.retain(|&(key, entity)| {
            let gone = chunk(key).is_none_or(|data| data.entity() != entity);
            if gone {
                dirty.extend(chunk_pages(key));
            }
            !gone
        });
        // In a fixed order, so GI's input does not depend on hashing.
        let mut dirty: Vec<IVec3> = dirty.into_iter().collect();
        dirty.sort_unstable_by_key(|page| (page.z, page.y, page.x));
        for page in dirty {
            let now = finest_published(page, &chunk).map(|data| data.key());
            match (self.pages.get(&page).copied(), now) {
                // A chunk published, republished or replacing another is
                // what BVW draws: GI samples it at its stride and keeps the
                // exact edits `BvwVoxelEdits` reported over it. With default
                // tracking `page_changed` would drop those edits.
                (None, Some(key)) => {
                    input.page_loaded(page);
                    self.pages.insert(page, key);
                }
                (Some(before), Some(key)) if before != key || content.contains(&key) => {
                    input.page_loaded(page);
                    self.pages.insert(page, key);
                }
                // A page demand holds goes back to the generator instead of
                // leaving GI. One held empty does too: the world's lookup
                // keeps edits made while BVW kept a chunk there.
                (Some(_), None) => {
                    self.pages.remove(&page);
                    match self.held.get_mut(&page) {
                        Some(held) => {
                            *held = Held::Loaded;
                            input.page_loaded(page);
                        }
                        None => input.page_unloaded(page),
                    }
                }
                _ => continue,
            }
            told = true;
        }
        told
    }
}

/// What a demand round needs to know about BVW's world, per page.
struct Reach<'a> {
    /// Within BVW's spawning distance of a camera.
    within: &'a dyn Fn(IVec3) -> bool,
    /// A spawned chunk covers the page: BVW publishes it.
    spawned: &'a dyn Fn(IVec3) -> bool,
    /// The page's fill hint says it is empty, and no edit reached it.
    hinted_empty: &'a dyn Fn(IVec3) -> bool,
}

impl<C> PageCoverage<C> {
    /// Declares what GI's requests ask for within reach. From each requested
    /// page along its direction, pages hinted empty are declared empty and
    /// the first page that is not is loaded. Whether GI heard of any page.
    fn follow(
        &mut self,
        input: &mut VoxelGiInput,
        requests: &[PageRequest],
        reach: &Reach,
    ) -> bool {
        let mut told = false;
        for request in requests {
            for page in std::iter::once(request.page).chain(request.pages_ahead()) {
                if !(reach.within)(page) || self.pages.contains_key(&page) || (reach.spawned)(page)
                {
                    break;
                }
                match self.held.get(&page) {
                    // Open space already declared: the light went on.
                    Some(Held::Empty) => continue,
                    Some(Held::Loaded) => break,
                    None => {}
                }
                told = true;
                if (reach.hinted_empty)(page) {
                    input.pages_empty(page, page);
                    self.held.insert(page, Held::Empty);
                } else {
                    input.page_loaded(page);
                    self.held.insert(page, Held::Loaded);
                    break;
                }
            }
        }
        told
    }

    /// Withdraws the held pages out of reach; a chunk still over one keeps
    /// it until BVW retires the chunk. Whether GI heard of any page.
    fn release(&mut self, input: &mut VoxelGiInput, within: impl Fn(IVec3) -> bool) -> bool {
        let mut told = false;
        let mut gone: Vec<_> = self
            .held
            .iter()
            .filter(|(page, _)| !within(**page))
            .map(|(&page, &held)| (page, held))
            .collect();
        gone.sort_unstable_by_key(|(page, _)| (page.z, page.y, page.x));
        for (page, held) in gone {
            self.held.remove(&page);
            if self.pages.contains_key(&page) {
                continue;
            }
            told = true;
            match held {
                Held::Loaded => input.page_unloaded(page),
                Held::Empty => input.pages_unknown(page, page),
            }
        }
        told
    }
}

/// The squared distance in chunks from the level-0 chunk at `page` to the
/// nearest camera's, as BVW measures it. `None` without cameras.
fn chunk_distance_squared(page: IVec3, cameras: &[IVec3]) -> Option<i32> {
    cameras
        .iter()
        .map(|camera| page.distance_squared(*camera))
        .min()
}

/// BVW retires chunks this much beyond the spawning distance (squared
/// chunks, `RETIRE_MARGIN_SQUARED` in BVW's streaming policy).
const RETIRE_MARGIN_SQUARED: i32 = 1;

/// Follows GI's demand once BVW has loaded its view and GI has taken in the
/// last round, and withdraws held pages BVW's cameras left behind.
#[allow(clippy::too_many_arguments)]
fn follow_demand<C>(
    mut input: ResMut<VoxelGiInput>,
    mut coverage: ResMut<PageCoverage<C>>,
    demand: Option<Res<VoxelGiDemand>>,
    stats: Res<VoxelGiStats>,
    world: VoxelWorld<C>,
    config: Res<C>,
    chunks: Query<&Chunk<C>>,
    cameras: Query<&GlobalTransform, With<VoxelWorldCamera<C>>>,
) where
    C: VoxelWorldConfig<MaterialIndex = u8> + Resource,
{
    let cameras: Vec<IVec3> = cameras
        .iter()
        .map(|camera| {
            camera
                .translation()
                .floor()
                .as_ivec3()
                .div_euclid(IVec3::splat(CHUNK as i32))
        })
        .collect();
    let spawning = (config.spawning_distance() as i32).pow(2);
    let mut told = false;
    if cameras != coverage.cameras {
        let retire = spawning + RETIRE_MARGIN_SQUARED;
        told |= coverage.release(input.bypass_change_detection(), |page| {
            chunk_distance_squared(page, &cameras).is_some_and(|d| d <= retire)
        });
        coverage.cameras = cameras.clone();
    }
    let round = demand.filter(|demand| Some(demand.generation()) != coverage.followed);
    if let Some(demand) = round
        && !stats.geometry_pending
        && !chunks.iter().any(|chunk| {
            matches!(
                world.chunk_state(chunk.key()),
                Some(ChunkStatus::Pending | ChunkStatus::Generating)
            )
        })
    {
        coverage.followed = Some(demand.generation());
        let edited: HashSet<IVec3> = world
            .edited_chunks()
            .into_iter()
            .map(|(chunk, _)| chunk)
            .collect();
        let reach = Reach {
            within: &|page| chunk_distance_squared(page, &cameras).is_some_and(|d| d <= spawning),
            spawned: &|page| world.chunk_at(page * CHUNK as i32).is_some(),
            hinted_empty: &|page| {
                !edited.contains(&page)
                    && matches!(
                        config.chunk_fill_hint(ChunkKey::new(page, 0)),
                        FillHint::Uniform(WorldVoxel::Air | WorldVoxel::Unset)
                    )
            },
        };
        told |= coverage.follow(input.bypass_change_detection(), demand.requests(), &reach);
    }
    if told {
        input.set_changed();
    }
}

fn forward_chunk_events<C>(
    mut input: ResMut<VoxelGiInput>,
    mut coverage: ResMut<PageCoverage<C>>,
    world: VoxelWorld<C>,
    mut spawned: MessageReader<ChunkWillSpawn<C>>,
    mut published: MessageReader<ChunkPublished<C>>,
    mut updated: MessageReader<ChunkWillUpdate<C>>,
    mut despawned: MessageReader<ChunkWillDespawn<C>>,
    mut removed: RemovedComponents<Chunk<C>>,
) where
    C: VoxelWorldConfig<MaterialIndex = u8> + Resource,
{
    let spawned: Vec<_> = spawned
        .read()
        .map(|event| {
            coverage.entities.insert(event.entity, event.chunk_key);
            event.chunk_key
        })
        .collect();
    let mut content: Vec<_> = published.read().map(|event| event.chunk_key).collect();
    content.extend(updated.read().map(|event| event.chunk_key));
    let mut retired: Vec<_> = despawned
        .read()
        .map(|event| (event.chunk_key, event.entity))
        .collect();
    // Chunks despawned by a game system rather than BVW's lifecycle.
    for entity in removed.read() {
        if let Some(key) = coverage.entities.remove(&entity) {
            retired.push((key, entity));
        }
    }
    // Only frames that change a page refresh GI's source snapshot.
    if coverage.update(
        input.bypass_change_detection(),
        spawned,
        content,
        retired,
        &*published_chunks(&world),
    ) {
        input.set_changed();
    }
}

struct BvwSource<C: VoxelWorldConfig<MaterialIndex = u8>> {
    chunks: Arc<ChunkLookup>,
    voxels: Arc<dyn Fn(IVec3) -> WorldVoxel<u8> + Send + Sync>,
    /// BVW's generator (`voxel_lookup_delegate`).
    generator: Arc<VoxelLookupDelegate<u8>>,
    /// BVW's cameras, for the level of detail of pages no chunk covers.
    cameras: Arc<[Vec3]>,
    config: C,
}

/// BVW's material indices are GI's transport materials, unchanged.
fn solid(voxel: WorldVoxel<u8>) -> GiVoxel {
    match voxel {
        WorldVoxel::Solid(material) => GiVoxel::solid(material),
        WorldVoxel::Air | WorldVoxel::Unset => GiVoxel::AIR,
    }
}

impl<C> VoxelSource for BvwSource<C>
where
    C: VoxelWorldConfig<MaterialIndex = u8> + Send + Sync + 'static,
{
    /// What BVW draws is authoritative: a page a published chunk covers is
    /// that chunk as drawn, sampled or resampled alike. BVW's writes reach GI
    /// when it republishes the chunk (as `page_loaded`), and the exact edits
    /// `BvwVoxelEdits::set_voxel` reports apply at once over it. A page no
    /// chunk covers is generated as BVW would generate it there.
    fn sample_page(&self, page: IVec3) -> PageSample {
        match finest_published(page, &*self.chunks) {
            Some(chunk) => sample_chunk(page, &chunk),
            None => {
                let level = generation_level(&self.config, page, &self.cameras);
                generated_page(
                    ChunkKey::containing_chunk(page, level),
                    page,
                    Shapes {
                        mesh: self.config.chunk_meshing_shape(level),
                        data: self.config.chunk_data_shape(level),
                    },
                    &*self.voxels,
                    &self.generator,
                )
            }
        }
    }
}

/// The level of detail BVW would give a chunk at `page` for its nearest
/// camera, at most `MAX_GI_LOD`.
fn generation_level<C: VoxelWorldConfig>(config: &C, page: IVec3, cameras: &[Vec3]) -> LodLevel {
    cameras
        .iter()
        .map(|&camera| config.chunk_lod(page, None, camera))
        .min()
        .unwrap_or(0)
        .min(MAX_GI_LOD)
}

/// A chunk's mesh and data shapes at its level of detail.
#[derive(Clone, Copy)]
struct Shapes {
    mesh: UVec3,
    data: UVec3,
}

/// A page no published chunk covers, as BVW would generate the chunk `key`
/// over it and draw it: each voxel is the data voxel BVW's mesher draws
/// there, from the world's lookup (BVW's writes and fill hints) first, then
/// the generator, which BVW makes per chunk.
fn generated_page(
    key: ChunkKey,
    page: IVec3,
    shapes: Shapes,
    voxels: &dyn Fn(IVec3) -> WorldVoxel<u8>,
    generator: &VoxelLookupDelegate<u8>,
) -> PageSample {
    let lookup = std::cell::RefCell::new(generator(key.position, key.lod_level, None));
    let at = |position| {
        let Some(position) = drawn_position(key, position, shapes) else {
            return GiVoxel::AIR;
        };
        solid(match voxels(position) {
            WorldVoxel::Unset => lookup.borrow_mut()(position, None),
            voxel => voxel,
        })
    };
    match sample_spacing(key, shapes.mesh) {
        Some(spacing) => coarse_page(page, spacing.min(CHUNK), at),
        None => dense_page(page, at),
    }
}

/// Where BVW generates the data voxel its mesher draws at `position` in the
/// chunk `key`: data voxel `c` along an axis sits `floor((c - 1) * spacing)`
/// voxels from the chunk's origin, as BVW's chunk generation places it.
/// `None` outside the chunk's padded data.
fn drawn_position(key: ChunkKey, position: IVec3, shapes: Shapes) -> Option<IVec3> {
    let origin = key.min_voxel();
    let extent = key.voxel_extent();
    let mut drawn = origin;
    for axis in 0..3 {
        let (mesh, data) = (shapes.mesh[axis], shapes.data[axis]);
        let index = drawn_coordinate(position[axis] - origin[axis], extent, mesh, data)?;
        let spacing = extent as f32 / data.saturating_sub(2).max(1) as f32;
        drawn[axis] += ((index as f32 - 1.0) * spacing).floor() as i32;
    }
    Some(drawn)
}

const CHUNK: u32 = bevy_voxel_gi::VOXEL_GI_PAGE_EDGE;

/// Along one axis, the data voxel BVW's mesher draws `offset` voxels into a
/// chunk `extent` voxels wide, or `None` outside its padded data. The mesh
/// cell covering the voxel is the last one starting at or before it, as
/// BVW's `get_voxel_at_world_position` finds data voxels; a mesh shape that
/// differs from the data shape takes each cell's nearest data voxel, as
/// BVW's mesher resamples. With equal shapes this is BVW's own lookup.
fn drawn_coordinate(offset: i32, extent: i32, mesh_dim: u32, data_dim: u32) -> Option<u32> {
    let inner = |dim: u32| dim.saturating_sub(2).max(1);
    let spacing = extent as f32 / inner(mesh_dim) as f32;
    let cell = ((offset as f32 + 1.0) / spacing).ceil();
    if mesh_dim == 0 || data_dim == 0 || cell < 0.0 || cell >= mesh_dim as f32 {
        return None;
    }
    let cell = cell as u32;
    if inner(mesh_dim) == inner(data_dim) {
        return Some(cell);
    }
    // Padding stays aligned with the data's padding.
    if cell == 0 {
        return Some(0);
    }
    if cell >= mesh_dim - 1 {
        return Some(data_dim - 1);
    }
    let ratio = (inner(data_dim) - 1).max(1) as f32 / (inner(mesh_dim) - 1).max(1) as f32;
    Some((((cell - 1) as f32 * ratio).round() as u32 + 1).min(data_dim - 1))
}

/// The voxels between the samples a chunk is drawn with (its mesh shape),
/// when they are the same power of two on every axis (BVW's default
/// shapes: `1 << lod`).
fn sample_spacing(key: ChunkKey, shape: UVec3) -> Option<u32> {
    let samples = shape.x.checked_sub(2).filter(|samples| *samples > 0)?;
    let extent = key.voxel_extent() as u32;
    (shape == UVec3::splat(samples + 2) && extent.is_multiple_of(samples))
        .then_some(extent / samples)
        .filter(|spacing| spacing.is_power_of_two())
}

/// GI's page from a published chunk: what BVW draws. A level-L chunk's
/// sample covers a block `1 << L` voxels wide (with the default shapes), so
/// the page is strided by that, up to one cell per page.
fn sample_chunk(page: IVec3, chunk: &impl ChunkView) -> PageSample {
    if chunk.is_empty() {
        return PageSample::air();
    }
    // Every voxel inside the chunk has a drawn one.
    let at = |position| chunk.voxel(position).map_or(GiVoxel::AIR, solid);
    match sample_spacing(chunk.key(), chunk.mesh_shape()) {
        Some(spacing) => coarse_page(page, spacing.min(CHUNK), at),
        None => dense_page(page, at),
    }
}

/// A new source snapshot whenever GI input changed (chunk events, edits).
fn refresh_source<C>(
    input: Res<VoxelGiInput>,
    world: VoxelWorld<C>,
    config: Res<C>,
    cameras: Query<&GlobalTransform, With<VoxelWorldCamera<C>>>,
    mut source: ResMut<VoxelGiSource>,
    mut generator: Local<Option<Arc<VoxelLookupDelegate<u8>>>>,
) where
    C: VoxelWorldConfig<MaterialIndex = u8> + Resource + Clone,
{
    if source.get().is_some() && !input.is_changed() && !config.is_changed() {
        return;
    }
    if config.is_changed() {
        *generator = None;
    }
    let generator = generator.get_or_insert_with(|| Arc::new(config.voxel_lookup_delegate()));
    source.set(BvwSource {
        chunks: published_chunks(&world),
        voxels: world.get_voxel_fn(),
        generator: Arc::clone(generator),
        cameras: cameras.iter().map(GlobalTransform::translation).collect(),
        config: config.clone(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;
    use std::cell::RefCell;

    #[derive(Resource, Clone, Default)]
    struct TestWorld;
    impl VoxelWorldConfig for TestWorld {
        type MaterialIndex = u8;
        type ChunkUserBundle = ();
    }

    /// A published chunk whose voxel at a position is `voxel(position)`,
    /// sampled like BVW's: one value per block of its sample spacing.
    #[derive(Clone)]
    struct FakeChunk {
        key: ChunkKey,
        shape: UVec3,
        voxel: fn(IVec3) -> WorldVoxel<u8>,
    }

    impl FakeChunk {
        fn new(position: IVec3, lod: LodLevel) -> Self {
            Self {
                key: ChunkKey::new(position, lod),
                shape: UVec3::splat(34),
                voxel: |p| WorldVoxel::Solid((p.x.rem_euclid(200)) as u8),
            }
        }
    }

    impl ChunkView for FakeChunk {
        fn key(&self) -> ChunkKey {
            self.key
        }
        fn entity(&self) -> Entity {
            Entity::PLACEHOLDER
        }
        fn is_empty(&self) -> bool {
            false
        }
        fn mesh_shape(&self) -> UVec3 {
            self.shape
        }
        fn voxel(&self, position: IVec3) -> Option<WorldVoxel<u8>> {
            let spacing = self.key.voxel_extent() / (self.shape.x as i32 - 2);
            let offset = position - self.key.min_voxel();
            self.key
                .contains_voxel(position)
                .then(|| (self.voxel)(self.key.min_voxel() + offset / spacing * spacing))
        }
    }

    /// A chunk map and the GI input its coverage produced.
    #[derive(Default)]
    struct Coverage {
        map: RefCell<HashMap<ChunkKey, FakeChunk>>,
        coverage: PageCoverage<TestWorld>,
        input: VoxelGiInput,
    }

    impl Coverage {
        fn new() -> Self {
            Self {
                input: VoxelGiInput::tracked(),
                ..default()
            }
        }
        fn publish(&mut self, chunk: FakeChunk) {
            self.map.borrow_mut().insert(chunk.key, chunk);
        }
        fn remove(&mut self, key: ChunkKey) {
            self.map.borrow_mut().remove(&key);
        }
        fn step(
            &mut self,
            spawned: &[ChunkKey],
            content: &[ChunkKey],
            retired: &[ChunkKey],
        ) -> VoxelGiInput {
            self.input = VoxelGiInput::tracked();
            let map = &self.map;
            self.coverage.update(
                &mut self.input,
                spawned.iter().copied(),
                content.iter().copied(),
                retired.iter().map(|&key| (key, Entity::PLACEHOLDER)),
                |key| map.borrow().get(&key).cloned(),
            );
            std::mem::take(&mut self.input)
        }
    }

    fn expect(f: impl FnOnce(&mut VoxelGiInput)) -> VoxelGiInput {
        let mut input = VoxelGiInput::tracked();
        f(&mut input);
        input
    }

    fn pages(min: IVec3, extent: i32) -> Vec<IVec3> {
        chunk_pages(ChunkKey::new(min, extent.trailing_zeros() as LodLevel)).collect()
    }

    #[test]
    fn a_lod_split_moves_pages_to_the_finer_chunk_and_keeps_them_loaded() {
        let mut gi = Coverage::new();
        let coarse = FakeChunk::new(IVec3::ZERO, 1);
        gi.publish(coarse.clone());
        assert_eq!(
            gi.step(&[coarse.key], &[coarse.key], &[]),
            expect(|i| pages(IVec3::ZERO, 2)
                .into_iter()
                .for_each(|p| i.page_loaded(p))),
            "a level-1 chunk loads its eight pages"
        );
        // BVW spawns the finer chunk first, then retires the coarse one.
        let fine = FakeChunk::new(IVec3::X, 0);
        gi.publish(fine.clone());
        assert_eq!(
            gi.step(&[fine.key], &[fine.key], &[]),
            expect(|i| i.page_loaded(IVec3::X)),
            "only the page the finer chunk covers is resampled"
        );
        assert_eq!(
            gi.step(&[], &[], &[coarse.key]),
            VoxelGiInput::tracked(),
            "nothing changes while the retiring chunk's data is published"
        );
        gi.remove(coarse.key);
        assert_eq!(
            gi.step(&[], &[], &[]),
            expect(|i| pages(IVec3::ZERO, 2)
                .into_iter()
                .filter(|p| *p != IVec3::X)
                .for_each(|p| i.page_unloaded(p))),
            "its other pages unload once BVW drops it; the finer page stays"
        );
    }

    #[test]
    fn a_lod_merge_keeps_tracing_the_fine_chunks_until_they_are_gone() {
        let mut gi = Coverage::new();
        let fine: Vec<_> = pages(IVec3::ZERO, 2)
            .into_iter()
            .map(|p| FakeChunk::new(p, 0))
            .collect();
        for chunk in &fine {
            gi.publish(chunk.clone());
        }
        let keys: Vec<_> = fine.iter().map(|chunk| chunk.key).collect();
        gi.step(&keys, &keys, &[]);
        let coarse = FakeChunk::new(IVec3::ZERO, 1);
        gi.publish(coarse.clone());
        assert_eq!(
            gi.step(&[coarse.key], &[coarse.key], &keys),
            VoxelGiInput::tracked(),
            "the fine chunks still show"
        );
        for key in &keys {
            gi.remove(*key);
        }
        assert_eq!(
            gi.step(&[], &[], &[]),
            expect(|i| pages(IVec3::ZERO, 2)
                .into_iter()
                .for_each(|p| i.page_loaded(p))),
            "every page moves to the coarse chunk once the fine ones are gone"
        );
    }

    #[test]
    fn republished_data_resamples_the_pages_it_shows_on() {
        let mut gi = Coverage::new();
        let coarse = FakeChunk::new(IVec3::ZERO, 1);
        let fine = FakeChunk::new(IVec3::ZERO, 0);
        gi.publish(coarse.clone());
        gi.publish(fine.clone());
        gi.step(&[coarse.key, fine.key], &[coarse.key, fine.key], &[]);
        assert_eq!(
            gi.step(&[], &[fine.key], &[]),
            expect(|i| i.page_loaded(IVec3::ZERO))
        );
        assert_eq!(
            gi.step(&[], &[coarse.key], &[]),
            expect(|i| pages(IVec3::ZERO, 2)
                .into_iter()
                .filter(|p| *p != IVec3::ZERO)
                .for_each(|p| i.page_loaded(p))),
            "a coarse remesh leaves the page a finer chunk covers alone"
        );
    }

    #[test]
    fn gi_draws_each_data_voxel_where_bvws_mesher_does() {
        use bevy::mesh::VertexAttributeValues;
        use bevy_voxel_world::custom_meshing::generate_chunk_mesh_for_shape;
        // (data, mesh) padded sizes of a level-0 chunk: equal (BVW's default),
        // meshed coarser than stored (the review's 34 -> 18), a finer store.
        for (data, mesh) in [(34, 34), (34, 18), (34, 10), (66, 34), (22, 10)] {
            for i in 1..data - 1 {
                // BVW's (ndshape's) order: x fastest.
                let mut voxels = vec![WorldVoxel::<u8>::Air; (data * data * data) as usize];
                let middle = data / 2;
                voxels[(i + middle * data + middle * data * data) as usize] = WorldVoxel::Solid(1);
                let drawn = |axis_index: u32| {
                    (0..32).filter(move |&offset| {
                        drawn_coordinate(offset, 32, mesh, data) == Some(axis_index)
                    })
                };
                let gi = |index| drawn(index).min().zip(drawn(index).max());
                let rendered = generate_chunk_mesh_for_shape(
                    Arc::from(voxels),
                    IVec3::ZERO,
                    UVec3::splat(data),
                    UVec3::splat(mesh),
                    Arc::new(|_| [0, 0, 0]),
                );
                let bounds = match rendered.attribute(Mesh::ATTRIBUTE_POSITION) {
                    Some(VertexAttributeValues::Float32x3(positions)) if !positions.is_empty() => {
                        let (lo, hi) = positions
                            .iter()
                            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| {
                                (lo.min(Vec3::from(*p)), hi.max(Vec3::from(*p)))
                            });
                        // Mesh positions include the one-voxel padding.
                        Some((lo - 1.0, hi - 1.0))
                    }
                    _ => None,
                };
                let expected = bounds.map(|(lo, hi)| {
                    (
                        (lo.x.round() as i32, hi.x.round() as i32 - 1),
                        (lo.y.round() as i32, hi.y.round() as i32 - 1),
                    )
                });
                let ours = gi(i).zip(gi(data / 2));
                assert_eq!(ours, expected, "data {data}, mesh {mesh}, data voxel {i}");
            }
        }
    }

    #[test]
    fn default_tracking_samples_republished_chunks_at_their_stride() {
        // Republishing reports `page_loaded` with any tracking: the page is
        // sampled again at the chunk's stride, with no authoritative resample.
        let mut input = VoxelGiInput::default();
        let mut coverage = PageCoverage::<TestWorld>::default();
        let coarse = FakeChunk::new(IVec3::ZERO, 2);
        let lookup = |key: ChunkKey| (key == coarse.key).then(|| coarse.clone());
        coverage.update(&mut input, [coarse.key], [coarse.key], [], lookup);
        coverage.update(&mut input, [], [coarse.key], [], lookup);
        let mut expected = VoxelGiInput::default();
        for _ in 0..2 {
            pages(IVec3::ZERO, 4)
                .into_iter()
                .for_each(|p| expected.page_loaded(p));
        }
        assert_eq!(input, expected);
        let sample = sample_chunk(IVec3::ONE, &coarse);
        assert_eq!(sample.stride(), 4, "a level-2 chunk samples every 4 voxels");
    }

    #[test]
    fn chunks_above_the_gi_lod_limit_are_left_out() {
        assert_eq!(chunk_pages(ChunkKey::new(IVec3::ZERO, 0)).count(), 1);
        assert_eq!(
            chunk_pages(ChunkKey::new(IVec3::ZERO, MAX_GI_LOD)).count(),
            32 * 32 * 32
        );
        assert_eq!(
            chunk_pages(ChunkKey::new(IVec3::ZERO, MAX_GI_LOD + 1)).count(),
            0
        );
    }

    #[test]
    fn a_level_l_chunk_is_traced_at_its_sample_spacing() {
        // Material = the voxel's x, so each cell shows which block it took.
        for (lod, stride) in [(0, 1), (1, 2), (2, 4), (5, 32)] {
            let chunk = FakeChunk::new(IVec3::new(-32, 0, 0), lod);
            let page = IVec3::new(-32, 0, 0) + IVec3::X * (chunk.key.extent() - 1);
            let sample = sample_chunk(page, &chunk);
            assert_eq!(sample.stride(), stride, "level {lod}");
            let origin = page * 32;
            for x in [0, 5, 31] {
                let block = (origin.x + x as i32).div_euclid(stride as i32) * stride as i32;
                assert_eq!(
                    sample.voxel(UVec3::new(x, 7, 3)),
                    GiVoxel::solid(block.rem_euclid(200) as u8),
                    "level {lod}, x {x}"
                );
            }
        }
        // Spacing that is not a power of two samples every voxel.
        let odd = FakeChunk {
            shape: UVec3::splat(14),
            ..FakeChunk::new(IVec3::ZERO, 0)
        };
        assert_eq!(sample_spacing(odd.key, odd.shape), None);
        assert_eq!(sample_chunk(IVec3::ZERO, &odd).stride(), 1);
    }

    #[test]
    fn edits_reach_both_bvw_and_gi() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, VoxelWorldPlugin::<TestWorld>::minimal()));
        app.update();
        let position = IVec3::new(-1, 31, 32);
        let input = app
            .world_mut()
            .run_system_once(move |mut world: VoxelWorld<TestWorld>| {
                let mut input = VoxelGiInput::tracked();
                input.set_voxel(&mut world, position, WorldVoxel::Solid(1));
                input.set_voxel(&mut world, position, WorldVoxel::Air);
                input.set_voxel(&mut world, position, WorldVoxel::Solid(2));
                input.set_voxel(&mut world, IVec3::ZERO, WorldVoxel::Unset);
                assert_eq!(world.get_voxel(position), WorldVoxel::Solid(2));
                input
            })
            .unwrap();
        let mut expected = VoxelGiInput::tracked();
        expected.edit_voxel(position, GiVoxel::solid(2));
        expected.mark_voxel(IVec3::ZERO);
        assert_eq!(input, expected);
    }

    fn stored_voxel(page: &PageSample, local: UVec3) -> WorldVoxel<u8> {
        page.voxel(local)
            .material()
            .map_or(WorldVoxel::Air, WorldVoxel::Solid)
    }

    #[test]
    fn a_covered_page_is_what_bvw_draws_before_and_after_it_publishes_an_edit() {
        // A level-0 chunk meshed coarser than stored: `detail` is stored but
        // omitted from the mesh. Writes: `detail` 1 -> 2 (still omitted),
        // `drawn_edit` air -> 4 (drawn once published). BVW's world lookup
        // returns both writes before and after publication.
        let (detail, drawn_edit) = (IVec3::new(5, 6, 7), IVec3::new(8, 8, 8));
        let source = |published: bool| BvwSource::<TestWorld> {
            chunks: Arc::new(move |key: ChunkKey| {
                (key == ChunkKey::new(IVec3::ZERO, 0)).then(|| Published {
                    key,
                    entity: Entity::PLACEHOLDER,
                    empty: false,
                    shape: UVec3::splat(34),
                    voxels: Arc::new(move |p| {
                        Some(if published && p == drawn_edit {
                            WorldVoxel::Solid(4)
                        } else {
                            WorldVoxel::Air
                        })
                    }),
                })
            }),
            voxels: Arc::new(move |p| match p {
                p if p == detail => WorldVoxel::Solid(2),
                p if p == drawn_edit => WorldVoxel::Solid(4),
                _ => WorldVoxel::Air,
            }),
            generator: Arc::new(Box::new(|_, _, _| unreachable!())),
            cameras: Arc::new([]),
            config: TestWorld,
        };
        for published in [false, true] {
            let source = source(published);
            let sample = source.sample_page(IVec3::ZERO);
            assert_eq!(
                source.resample_page(IVec3::ZERO),
                sample,
                "published={published}"
            );
            assert_eq!(sample.voxel(detail.as_uvec3()), GiVoxel::AIR, "never drawn");
            let shown = if published {
                GiVoxel::solid(4)
            } else {
                GiVoxel::AIR
            };
            assert_eq!(
                sample.voxel(drawn_edit.as_uvec3()),
                shown,
                "drawn once published"
            );
        }
    }

    #[test]
    fn uncovered_pages_use_the_world_lookup_then_bvws_generator() {
        let voxels = |p: IVec3| {
            if p == IVec3::ONE {
                WorldVoxel::Air
            } else {
                WorldVoxel::Unset
            }
        };
        let made = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = Arc::clone(&made);
        let generator: VoxelLookupDelegate<u8> = Box::new(move |position, lod, previous| {
            log.lock()
                .unwrap()
                .push((position, lod, previous.is_none()));
            Box::new(|p, _| WorldVoxel::Solid(p.x.rem_euclid(200) as u8))
        });
        let shapes = Shapes {
            mesh: UVec3::splat(34),
            data: UVec3::splat(34),
        };
        let page = generated_page(
            ChunkKey::new(IVec3::ZERO, 0),
            IVec3::ZERO,
            shapes,
            &voxels,
            &generator,
        );
        assert_eq!(page.stride(), 1);
        assert_eq!(
            stored_voxel(&page, UVec3::ONE),
            WorldVoxel::Air,
            "the world's lookup first"
        );
        assert_eq!(
            stored_voxel(&page, UVec3::new(5, 0, 0)),
            WorldVoxel::Solid(5)
        );
        // A page inside a level-2 chunk is generated for that chunk, at its
        // spacing: one voxel every 4.
        let page = generated_page(
            ChunkKey::containing_chunk(IVec3::new(5, 1, 2), 2),
            IVec3::new(5, 1, 2),
            shapes,
            &voxels,
            &generator,
        );
        assert_eq!(page.stride(), 4);
        assert_eq!(
            stored_voxel(&page, UVec3::new(4, 0, 0)),
            WorldVoxel::Solid(164)
        );
        assert_eq!(
            *made.lock().unwrap(),
            [(IVec3::ZERO, 0, true), (IVec3::new(4, 0, 0), 2, true)],
            "one generator per page, for the chunk BVW would make there"
        );
    }

    #[test]
    fn generated_pages_draw_the_data_voxel_bvws_mesher_draws() {
        // Full-resolution data (34³) drawn by a half-resolution mesh (18³):
        // the mesher draws each cell's nearest data voxel, which is not
        // always the voxel at the cell's corner.
        let shapes = Shapes {
            mesh: UVec3::splat(18),
            data: UVec3::splat(34),
        };
        let key = ChunkKey::new(IVec3::ZERO, 0);
        let column = |p: IVec3| {
            if p.x == 31 {
                WorldVoxel::Solid(1)
            } else {
                WorldVoxel::Air
            }
        };
        let generator: VoxelLookupDelegate<u8> =
            Box::new(move |_, _, _| Box::new(move |p, _| column(p)));
        let page = generated_page(key, IVec3::ZERO, shapes, &|_| WorldVoxel::Unset, &generator);
        // What a published chunk of the same data draws.
        let drawn = |p: IVec3| {
            let axis = |i: usize| drawn_coordinate(p[i], 32, 18, 34);
            let index = UVec3::new(axis(0).unwrap(), axis(1).unwrap(), axis(2).unwrap());
            column(index.as_ivec3() - IVec3::ONE)
        };
        for x in 0..32 {
            let p = IVec3::new(x, 3, 5);
            assert_eq!(stored_voxel(&page, p.as_uvec3()), drawn(p), "{p}");
        }
        assert_eq!(
            stored_voxel(&page, UVec3::new(30, 3, 5)),
            WorldVoxel::Solid(1)
        );
    }

    #[derive(Resource, Clone, Default)]
    struct LodWorld;
    impl VoxelWorldConfig for LodWorld {
        type MaterialIndex = u8;
        type ChunkUserBundle = ();
        fn chunk_lod(&self, chunk: IVec3, _: Option<LodLevel>, camera: Vec3) -> LodLevel {
            (chunk.as_vec3().distance(camera / 32.0) / 4.0) as LodLevel
        }
    }

    #[test]
    fn generated_pages_take_the_nearest_cameras_level_up_to_the_gi_limit() {
        let page = IVec3::new(12, 0, 0);
        assert_eq!(generation_level(&LodWorld, page, &[]), 0);
        assert_eq!(generation_level(&LodWorld, page, &[Vec3::ZERO]), 3);
        assert_eq!(
            generation_level(&LodWorld, page, &[Vec3::ZERO, Vec3::new(320.0, 0.0, 0.0)]),
            0
        );
        assert_eq!(
            generation_level(&LodWorld, page * 10, &[Vec3::ZERO]),
            MAX_GI_LOD
        );
    }

    fn request(page: IVec3, direction: Vec3) -> PageRequest {
        PageRequest::new(page, 0.01, direction)
    }

    #[test]
    fn a_round_loads_requests_after_the_hinted_open_space_along_them() {
        let mut gi = Coverage::new();
        // Reach: 5 chunks of the camera at the origin; open above y = 0; a
        // spawned chunk at (0, 0, -2).
        let reach = Reach {
            within: &|page| page.length_squared() <= 25,
            spawned: &|page| page == IVec3::new(0, 0, -2),
            hinted_empty: &|page| page.y >= 1,
        };
        let requests = [
            request(IVec3::Y, Vec3::Y),
            request(IVec3::new(3, 0, 0), Vec3::X),
            request(IVec3::new(9, 0, 0), Vec3::ZERO),
            request(IVec3::new(0, 0, -2), Vec3::ZERO),
            request(IVec3::new(2, 0, 0), Vec3::NEG_X),
        ];
        assert!(gi.coverage.follow(&mut gi.input, &requests, &reach));
        let expected = expect(|i| {
            (1..=5).for_each(|y| i.pages_empty(IVec3::new(0, y, 0), IVec3::new(0, y, 0)));
            // Not hinted: loaded, and the walk stops there.
            i.page_loaded(IVec3::new(3, 0, 0));
            i.page_loaded(IVec3::new(2, 0, 0));
        });
        assert_eq!(
            std::mem::take(&mut gi.input),
            expected,
            "out of reach and BVW's own chunks are left alone"
        );
        // Again: everything is held, and held open space is walked through.
        gi.input = VoxelGiInput::tracked();
        assert!(!gi.coverage.follow(&mut gi.input, &requests, &reach));
        assert_eq!(gi.input, VoxelGiInput::tracked());
    }

    #[test]
    fn held_pages_outlive_bvws_chunks_over_them_and_leave_out_of_reach() {
        let mut gi = Coverage::new();
        let (solid, open) = (IVec3::X, IVec3::Y);
        let reach = Reach {
            within: &|_| true,
            spawned: &|_| false,
            hinted_empty: &|page| page == open,
        };
        let requests = [request(solid, Vec3::ZERO), request(open, Vec3::ZERO)];
        gi.coverage.follow(&mut gi.input, &requests, &reach);
        let chunks = [FakeChunk::new(solid, 0), FakeChunk::new(open, 0)];
        let keys = chunks.clone().map(|chunk| chunk.key);
        for chunk in chunks {
            gi.publish(chunk);
        }
        assert_eq!(
            gi.step(&keys, &keys, &[]),
            expect(|i| {
                i.page_loaded(solid);
                i.page_loaded(open);
            }),
            "BVW's chunks take over"
        );
        for key in keys {
            gi.remove(key);
        }
        assert_eq!(
            gi.step(&[], &[], &keys),
            expect(|i| {
                i.page_loaded(solid);
                i.page_loaded(open);
            }),
            "back to the generator, with any edit BVW made there, not out of GI"
        );
        // A chunk over a held page keeps it when it leaves reach.
        gi.publish(FakeChunk::new(solid, 0));
        gi.step(&[keys[0]], &[keys[0]], &[]);
        gi.input = VoxelGiInput::tracked();
        assert!(gi.coverage.release(&mut gi.input, |_| false));
        assert_eq!(gi.input, expect(|i| i.page_unloaded(open)));
        gi.remove(keys[0]);
        assert_eq!(
            gi.step(&[], &[], &[keys[0]]),
            expect(|i| i.page_unloaded(solid)),
            "released: it leaves with its chunk"
        );
        assert!(gi.coverage.held.is_empty());
    }

    #[test]
    fn demand_is_followed_once_bvw_has_loaded_and_gi_has_taken_it_in() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, VoxelWorldPlugin::<TestWorld>::minimal()))
            .insert_resource(VoxelGiInput::tracked())
            .insert_resource(VoxelGiStats {
                geometry_pending: true,
                ..default()
            })
            .init_resource::<PageCoverage<TestWorld>>()
            .insert_resource(VoxelGiDemand::from_requests(
                1,
                [request(IVec3::new(0, 0, 5), Vec3::Z)],
            ))
            .add_systems(
                Update,
                (
                    forward_chunk_events::<TestWorld>,
                    follow_demand::<TestWorld>,
                )
                    .chain(),
            );
        app.world_mut().spawn((
            Camera3d::default(),
            VoxelWorldCamera::<TestWorld>::default(),
        ));
        let loading = |app: &mut App| {
            app.world_mut()
                .run_system_once(
                    |world: VoxelWorld<TestWorld>, chunks: Query<&Chunk<TestWorld>>| {
                        chunks.is_empty()
                            || chunks.iter().any(|chunk| {
                                matches!(
                                    world.chunk_state(chunk.key()),
                                    Some(ChunkStatus::Pending | ChunkStatus::Generating)
                                )
                            })
                    },
                )
                .unwrap()
        };
        let held = |app: &App| {
            app.world()
                .resource::<PageCoverage<TestWorld>>()
                .held
                .clone()
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        app.update();
        assert!(loading(&mut app), "BVW starts loading its view");
        while loading(&mut app) {
            assert!(held(&app).is_empty(), "nothing is followed while BVW loads");
            assert!(std::time::Instant::now() < deadline, "BVW never loaded");
            app.update();
        }
        app.update();
        assert!(held(&app).is_empty(), "nor while GI has geometry pending");
        app.world_mut()
            .resource_mut::<VoxelGiStats>()
            .geometry_pending = false;
        app.update();
        assert_eq!(
            held(&app),
            HashMap::from_iter([(IVec3::new(0, 0, 5), Held::Loaded)])
        );
        assert_eq!(
            app.world().resource::<PageCoverage<TestWorld>>().followed,
            Some(1)
        );
    }
}
