//! Scenes where geometry the camera does not see decides its light, for
//! judging GI's geometry demand (`docs/demand-design.md`). Ported from a
//! private host's harness, where GI 0.3's demand was first measured, so
//! those results can be rerun here. Each is a deterministic generator with
//! its camera, sun and fill hints. `VOXEL_GI_SCENE=<key>` selects one; the
//! `demand` validation profile holds its camera (`docs/validation.md`).
//!
//! - `gi-canyon`: a deep, winding canyon; the camera on its floor.
//! - `gi-cliff`: open ground with a sheer cliff behind the camera, beyond the
//!   chunks BVW keeps around it, and a low sun behind the cliff: its
//!   shadow's edge crosses the ground in view.
//! - `gi-cavern`: a large cavern under the surface, lit through shafts in
//!   front of and behind the camera.
//! - `gi-caves`: sealed spaghetti caves with lamps set evenly in their
//!   floors.
//! - `gi-torus`: a sealed ring tunnel 24 voxels across, in rock around a
//!   hole 512 voxels in radius, lamps set evenly in its floor; the camera
//!   looks along it, so the tunnel beyond the bend is out of view. Its light
//!   is local: a waste control, where demand should load almost nothing.
use bevy::prelude::*;
use bevy_voxel_gi::{MaterialTransport, VoxelGiMaterials};
use bevy_voxel_world::prelude::{ChunkKey, FillHint, WorldVoxel};
use noiz::prelude::{Noise, SampleableFor, ScalableNoise, SeedableNoise, common_noise};
use std::sync::OnceLock;

use crate::terrain::TerrainMaterial;

/// One scene.
pub struct Fixture {
    pub key: &'static str,
    /// The voxel at a world position.
    voxel: fn(IVec3) -> WorldVoxel<u8>,
    /// The single value of every voxel in rows `[low, high]`, when the
    /// scene makes them uniform by construction.
    uniform_rows: fn(i32, i32) -> Option<WorldVoxel<u8>>,
    /// Camera position and the point it looks at.
    pub camera: (Vec3, Vec3),
    /// The direction sunlight travels.
    sun: Vec3,
}

const STONE: WorldVoxel<u8> = WorldVoxel::Solid(TerrainMaterial::CaveRock.index());
const GRASS: WorldVoxel<u8> = WorldVoxel::Solid(TerrainMaterial::Grass.index());
const BRICK: WorldVoxel<u8> = WorldVoxel::Solid(TerrainMaterial::Brick.index());
const LAMP: WorldVoxel<u8> = WorldVoxel::Solid(TerrainMaterial::Emissive.index());

pub static FIXTURES: [Fixture; 5] = [
    Fixture {
        key: "gi-canyon",
        voxel: canyon,
        uniform_rows: |low, high| rows_outside(low, high, 0, 127),
        camera: (Vec3::new(0.5, 6.0, 0.5), Vec3::new(0.0, 30.0, -200.0)),
        sun: Vec3::new(0.55, -0.75, 0.35),
    },
    Fixture {
        key: "gi-cliff",
        voxel: cliff,
        uniform_rows: |low, high| rows_outside(low, high, 0, 223),
        camera: (Vec3::new(0.5, 10.0, 0.5), Vec3::new(0.0, 0.0, -120.0)),
        sun: Vec3::new(0.15, -0.42, -0.9),
    },
    Fixture {
        key: "gi-cavern",
        voxel: cavern,
        uniform_rows: |low, high| rows_outside(low, high, 0, 127),
        camera: (Vec3::new(0.5, 40.0, 0.5), Vec3::new(0.0, 36.0, -200.0)),
        // Steep enough to reach the floor down the shafts.
        sun: Vec3::new(0.08, -0.99, 0.1),
    },
    Fixture {
        key: "gi-caves",
        voxel: caves,
        uniform_rows: |low, high| (high < -CAVE_BAND || low > CAVE_BAND).then_some(STONE),
        camera: (Vec3::new(0.5, 0.5, 0.5), Vec3::new(0.0, -4.0, -100.0)),
        sun: Vec3::new(0.35, -0.8, 0.25),
    },
    Fixture {
        key: "gi-torus",
        voxel: torus,
        uniform_rows: |low, high| (high < -TORUS_TUBE - 1 || low > TORUS_TUBE).then_some(STONE),
        // On the ring's centre line, looking along it.
        camera: (Vec3::new(0.5, 0.5, 0.5), Vec3::new(0.0, -4.0, -100.0)),
        sun: Vec3::new(0.35, -0.8, 0.25),
    },
];

/// The index in [`FIXTURES`] of the fixture `VOXEL_GI_SCENE` names, if it
/// names one.
pub fn selected() -> Option<usize> {
    static SELECTED: OnceLock<Option<usize>> = OnceLock::new();
    *SELECTED.get_or_init(|| {
        let key = std::env::var("VOXEL_GI_SCENE").ok()?;
        FIXTURES.iter().position(|f| f.key == key)
    })
}

impl Fixture {
    pub fn voxel(&self, p: IVec3) -> WorldVoxel<u8> {
        (self.voxel)(p)
    }

    /// BVW's fill hint for a chunk at any level: uniform rows only.
    pub fn fill_hint(&self, key: ChunkKey) -> FillHint<u8> {
        let size = (bevy_voxel_world::custom_meshing::CHUNK_SIZE_I) << key.lod_level;
        let low = key.position.y * bevy_voxel_world::custom_meshing::CHUNK_SIZE_I;
        (self.uniform_rows)(low, low + size - 1).map_or(FillHint::Unknown, FillHint::Uniform)
    }

    /// The direction toward the sun, as the lab's light uses it.
    pub fn sun_direction(&self) -> Vec3 {
        -self.sun.normalize()
    }
}

/// Daylight sky, as the canyon's.
pub const ENVIRONMENT: Vec3 = Vec3::new(0.25, 0.4, 0.7);

/// Neutral stone and grass, the lab's brick, and its emissive block as the
/// lamps.
pub fn materials() -> VoxelGiMaterials {
    let mut table = VoxelGiMaterials::default();
    for (material, diffuse) in [
        (TerrainMaterial::CaveRock, Vec3::new(0.45, 0.43, 0.40)),
        (TerrainMaterial::Grass, Vec3::new(0.30, 0.45, 0.15)),
        (TerrainMaterial::Brick, Vec3::new(0.55, 0.20, 0.09)),
    ] {
        table.set(
            material.index(),
            MaterialTransport {
                diffuse,
                emission: Vec3::ZERO,
            },
        );
    }
    table.set(
        TerrainMaterial::Emissive.index(),
        crate::terrain::emissive_block_transport(),
    );
    table
}

/// Stone entirely below `floor`, air entirely above `top`.
fn rows_outside(low: i32, high: i32, floor: i32, top: i32) -> Option<WorldVoxel<u8>> {
    if high < floor {
        Some(STONE)
    } else if low > top {
        Some(WorldVoxel::Air)
    } else {
        None
    }
}

/// Ground up to `surface`: grass on top, stone below.
fn ground(y: i32, surface: i32) -> WorldVoxel<u8> {
    if y > surface {
        WorldVoxel::Air
    } else if y == surface {
        GRASS
    } else {
        STONE
    }
}

/// A canyon 24 to 36 voxels wide along z, winding, between plateaus 95
/// voxels up; its walls rise four voxels a step.
fn canyon(p: IVec3) -> WorldVoxel<u8> {
    let center = 18.0 * (p.z as f32 / 70.0).sin();
    let half_width = 12.0 + 6.0 * (p.z as f32 / 45.0).cos();
    let out = ((p.x as f32 - center).abs() - half_width).max(0.0);
    let surface = ((out * 4.0) as i32).min(95);
    ground(p.y, surface)
}

/// Flat ground with a cliff 224 voxels high from z = 200 back: beyond the
/// two chunks BVW keeps loaded around the camera out of view, so only demand
/// loads it. Its shadow reaches about z = -280.
fn cliff(p: IVec3) -> WorldVoxel<u8> {
    ground(p.y, if p.z >= 200 { 223 } else { 0 })
}

/// Rock to y = 127 over a cavern 64 voxels high and 440 across, with shafts
/// 24 voxels wide to the surface every 64 voxels.
fn cavern(p: IVec3) -> WorldVoxel<u8> {
    let surface = 127;
    if p.y > surface {
        return WorldVoxel::Air;
    }
    let f = p.as_vec3();
    let hollow = (f.x * f.x + f.z * f.z) / (220.0 * 220.0) + ((f.y - 48.0) / 32.0).powi(2) < 1.0;
    let shaft = {
        let cell = |v: f32| (v - 32.0).rem_euclid(64.0) - 32.0;
        let (dx, dz) = (cell(f.x), cell(f.z));
        f.y > 48.0 && dx * dx + dz * dz < 144.0 && f.x.abs() < 200.0 && f.z.abs() < 200.0
    };
    if hollow || shaft {
        WorldVoxel::Air
    } else {
        ground(p.y, surface)
    }
}

/// Spaghetti caves lie within this distance of y = 0.
const CAVE_BAND: i32 = 64;

fn cave_noise() -> &'static (Noise<common_noise::Perlin>, Noise<common_noise::Perlin>) {
    static NOISE: OnceLock<(Noise<common_noise::Perlin>, Noise<common_noise::Perlin>)> =
        OnceLock::new();
    NOISE.get_or_init(|| {
        let mut a = Noise::<common_noise::Perlin>::default();
        a.set_seed(0x5EED_CA7E);
        a.set_period(56.0);
        let mut b = Noise::<common_noise::Perlin>::default();
        b.set_seed(0x0BAD_F00D);
        b.set_period(56.0);
        (a, b)
    })
}

/// Air in the caves: where two noise fields are both near zero (tunnels), a
/// chamber around the camera, and straight tunnels from it along z.
fn cave_air(p: IVec3) -> bool {
    if p.y.abs() >= CAVE_BAND - 8 {
        return false;
    }
    let f = p.as_vec3();
    if f.length_squared() < 49.0 {
        return true;
    }
    if f.z.abs() < 140.0 && f.x * f.x + f.y * f.y < 12.0 {
        return true;
    }
    let (a, b) = cave_noise();
    let (u, v): (f32, f32) = (a.sample(f), b.sample(f));
    u * u + v * v < 0.006
}

/// Rock with spaghetti caves; a lamp in the floor every 12 voxels in x and z
/// where a cave floor crosses.
fn caves(p: IVec3) -> WorldVoxel<u8> {
    if cave_air(p) {
        WorldVoxel::Air
    } else if p.x.rem_euclid(12) == 0 && p.z.rem_euclid(12) == 0 && cave_air(p + IVec3::Y) {
        LAMP
    } else if cave_air(p + IVec3::Y) {
        BRICK
    } else {
        STONE
    }
}

/// The hole inside the ring tunnel: its inner wall is this far from the
/// ring's axis, so the ring runs far beyond the chunks kept around the
/// camera.
const TORUS_HOLE: i32 = 512;
/// The ring tunnel's radius. At 12 the light the camera sees comes from
/// walls a few tube widths away, all inside the view cone or the kept
/// radius: a waste control.
const TORUS_TUBE: i32 = 12;

/// Air in the ring tunnel: a torus about the vertical axis through
/// x = -(hole + tube), z = 0, whose centre line passes through the origin.
fn torus_air(p: IVec3) -> bool {
    let ring = (TORUS_HOLE + TORUS_TUBE) as f32;
    let f = p.as_vec3() + Vec3::new(ring, 0.0, 0.0);
    let from_line = (f.x.hypot(f.z) - ring).hypot(f.y);
    from_line < TORUS_TUBE as f32
}

/// Rock around a ring tunnel; a lamp in the floor every 12 voxels in x and z,
/// as in `caves`.
fn torus(p: IVec3) -> WorldVoxel<u8> {
    if torus_air(p) {
        WorldVoxel::Air
    } else if p.x.rem_euclid(12) == 0 && p.z.rem_euclid(12) == 0 && torus_air(p + IVec3::Y) {
        LAMP
    } else if torus_air(p + IVec3::Y) {
        BRICK
    } else {
        STONE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_fixture_has_air_at_its_camera_and_ground_below_it() {
        for fixture in &FIXTURES {
            let eye = fixture.camera.0.floor().as_ivec3();
            assert_eq!(fixture.voxel(eye), WorldVoxel::Air, "{}", fixture.key);
            let below = (1..64)
                .map(|d| fixture.voxel(eye - IVec3::Y * d))
                .any(|v| v != WorldVoxel::Air);
            assert!(below, "{}", fixture.key);
        }
    }

    #[test]
    fn fill_hints_match_their_voxels_at_every_level() {
        for fixture in &FIXTURES {
            for lod in 0..3 {
                for y in -8..10 {
                    let key = ChunkKey::new(IVec3::new(1, y, -1) * (1 << lod), lod);
                    let FillHint::Uniform(value) = fixture.fill_hint(key) else {
                        continue;
                    };
                    let size = 32 << lod;
                    let origin = key.position * 32;
                    for p in [
                        IVec3::ZERO,
                        IVec3::splat(size - 1),
                        IVec3::new(5, size / 2, 29),
                    ] {
                        assert_eq!(
                            fixture.voxel(origin + p),
                            value,
                            "{} {y} {lod}",
                            fixture.key
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_cliff_stands_behind_the_camera_and_the_caves_hold_lamps() {
        assert_ne!(cliff(IVec3::new(0, 100, 220)), WorldVoxel::Air);
        assert_eq!(cliff(IVec3::new(0, 100, 160)), WorldVoxel::Air);
        assert_eq!(cliff(IVec3::new(0, 100, 0)), WorldVoxel::Air);
        let lamps = (-60..60)
            .flat_map(|x| (-40..40).flat_map(move |y| (-60..60).map(move |z| IVec3::new(x, y, z))))
            .filter(|&p| caves(p) == LAMP)
            .count();
        assert!(lamps > 20, "{lamps}");
    }

    #[test]
    fn the_cavern_is_lit_through_shafts_in_front_of_and_behind_the_camera() {
        // Floor under the camera; rock roof between the shafts.
        assert_eq!(cavern(IVec3::new(0, 15, 0)), STONE);
        assert_eq!(cavern(IVec3::new(32, 90, 32)), STONE);
        assert_eq!(cavern(IVec3::new(32, 127, 32)), GRASS);
        for z in [-128, 0, 128] {
            for y in [60, 100, 127] {
                assert_eq!(cavern(IVec3::new(0, y, z)), WorldVoxel::Air, "{y} {z}");
            }
        }
    }

    #[test]
    fn the_torus_is_a_sealed_ring_whose_far_side_is_beyond_the_bend() {
        let ring = TORUS_HOLE + TORUS_TUBE;
        // Air along the centre line all the way round, rock in the hole and
        // outside the ring.
        for step in 0..64 {
            let angle = step as f32 / 64.0 * std::f32::consts::TAU;
            let p = Vec3::new(angle.cos() - 1.0, 0.0, angle.sin()) * ring as f32;
            assert_eq!(torus(p.round().as_ivec3()), WorldVoxel::Air, "{p}");
        }
        assert_ne!(torus(IVec3::new(-ring, 0, 0)), WorldVoxel::Air);
        assert_ne!(torus(IVec3::new(TORUS_TUBE + 1, 0, 0)), WorldVoxel::Air);
        assert_ne!(torus(IVec3::new(0, TORUS_TUBE + 1, 0)), WorldVoxel::Air);
        // The camera's straight line along the tunnel meets rock before the
        // ring turns a quarter: the far side is out of view.
        let blocked = (0..ring).find(|&d| torus(IVec3::new(0, 0, -d)) != WorldVoxel::Air);
        assert!(blocked.is_some_and(|d| d < ring), "{blocked:?}");
        let lamps = (-2 * ring - 16..16)
            .flat_map(|x| (-ring - 16..ring + 16).map(move |z| IVec3::new(x, -TORUS_TUBE, z)))
            .flat_map(|p| (0..6).map(move |dy| p + IVec3::Y * dy))
            .filter(|&p| torus(p) == LAMP)
            .count();
        assert!(lamps > 20, "{lamps}");
    }
}
