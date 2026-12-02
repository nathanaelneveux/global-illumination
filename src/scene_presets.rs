//! Host-only experiment selection. Transport code never branches on a scene.
use bevy::prelude::*;
use bevy_voxel_gi::VoxelGiMaterials;
use bevy_voxel_world::prelude::WorldVoxel;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ScenePreset {
    Terrain,
    Cave,
    Canyon,
    Lod,
    /// A demand fixture, by its index in `demand_fixtures::FIXTURES`.
    Fixture(usize),
}

impl ScenePreset {
    pub fn current() -> Self {
        if let Some(index) = crate::demand_fixtures::selected() {
            Self::Fixture(index)
        } else if std::env::var("VOXEL_GI_SCENE").is_ok_and(|v| v == "canyon")
            || (cfg!(debug_assertions)
                && std::env::var_os("VOXEL_GI_VALIDATE").is_some()
                && std::env::var("VOXEL_GI_VALIDATE_PROFILE")
                    .is_ok_and(|v| v == "canyon" || v == "day-cycle"))
        {
            Self::Canyon
        } else if std::env::var("VOXEL_GI_SCENE").is_ok_and(|v| v == "lod")
            || (cfg!(debug_assertions)
                && std::env::var_os("VOXEL_GI_VALIDATE").is_some()
                && std::env::var("VOXEL_GI_VALIDATE_PROFILE").is_ok_and(|v| v == "lod"))
        {
            Self::Lod
        } else if crate::cave_scene::enabled() {
            Self::Cave
        } else {
            Self::Terrain
        }
    }
    pub fn voxel(self, p: IVec3) -> Option<WorldVoxel<u8>> {
        match self {
            Self::Terrain => None,
            Self::Cave => Some(crate::cave_scene::voxel(p)),
            Self::Canyon => Some(crate::canyon_scene::voxel(p)),
            Self::Lod => Some(crate::lod_scene::voxel(p)),
            Self::Fixture(index) => Some(crate::demand_fixtures::FIXTURES[index].voxel(p)),
        }
    }
    pub fn materials(self) -> Option<VoxelGiMaterials> {
        match self {
            Self::Terrain => None,
            Self::Cave => Some(crate::cave_scene::materials()),
            Self::Canyon => Some(crate::canyon_scene::materials()),
            Self::Lod => None,
            Self::Fixture(_) => Some(crate::demand_fixtures::materials()),
        }
    }
    pub fn spawn(self) -> Option<Vec3> {
        match self {
            Self::Terrain => None,
            Self::Cave => Some(crate::cave_scene::SPAWN),
            Self::Canyon => Some(crate::canyon_scene::SPAWN),
            Self::Lod => Some(crate::lod_scene::EYE),
            Self::Fixture(index) => Some(crate::demand_fixtures::FIXTURES[index].camera.0),
        }
    }
    /// The demand fixture this scene is, if it is one.
    pub fn fixture(self) -> Option<&'static crate::demand_fixtures::Fixture> {
        match self {
            Self::Fixture(index) => Some(&crate::demand_fixtures::FIXTURES[index]),
            _ => None,
        }
    }
}
