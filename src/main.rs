mod ambient_occlusion;
mod app_controls;
mod assets;
mod canyon_scene;
mod cave_scene;
mod chunk_colliders;
mod gi_lab;
mod lod_scene;
mod player;
mod scene_presets;
mod structures;
mod terrain;
mod terrain_meshing;
mod terrain_noise;
#[cfg(debug_assertions)]
mod validation;
mod world_environment;

use app_controls::AppControlsPlugin;
use assets::AssetSupportPlugin;
use avian3d::prelude::*;
use bevy::app::ScheduleRunnerPlugin;
use bevy::asset::AssetMetaCheck;
use bevy::diagnostic::FrameTimeDiagnosticsPlugin;
use bevy::prelude::*;
use bevy::render::{RenderPlugin, render_resource::WgpuFeatures, settings::WgpuSettings};
use bevy::window::{ExitCondition, WindowPlugin};
use bevy::winit::WinitPlugin;
use bevy_ahoy::prelude::AhoyPlugins;
use bevy_enhanced_input::prelude::EnhancedInputPlugin;

use bevy_voxel_gi::VoxelGiPlugin;
use chunk_colliders::ChunkColliderPlugin;
use player::PlayerPlugin;
use terrain::TerrainPlugin;
use world_environment::WorldEnvironmentPlugin;

// Keep launch provenance available in release builds too; validation-only
// metadata cannot diagnose a stale executable loading another checkout's assets.
const BUILD_MANIFEST_DIR: &str = env!("CARGO_MANIFEST_DIR");

fn main() -> AppExit {
    let headless = headless_validation();
    if headless && (!cfg!(debug_assertions) || std::env::var_os("VOXEL_GI_VALIDATE").is_none()) {
        eprintln!(
            "VOXEL_GI_VALIDATE_HEADLESS=1 requires a development build and VOXEL_GI_VALIDATE=1."
        );
        return AppExit::error();
    }
    let mut plugins = DefaultPlugins
        .set(WindowPlugin {
            primary_window: (!headless).then(|| Window {
                title: "Voxel GI Lab | Sun: voxel corners (F7)".into(),
                // Validation frame-headroom runs: vsync caps every option at
                // the display rate and hides its cost.
                present_mode: if uncapped_validation() {
                    bevy::window::PresentMode::AutoNoVsync
                } else {
                    default()
                },
                desired_maximum_frame_latency: uncapped_validation()
                    .then(|| std::num::NonZero::new(3).unwrap()),
                ..default()
            }),
            exit_condition: if headless {
                ExitCondition::DontExit
            } else {
                ExitCondition::OnAllClosed
            },
            ..default()
        })
        .set(AssetPlugin {
            meta_check: AssetMetaCheck::Never,
            watch_for_changes_override: Some(true),
            ..default()
        })
        .set(RenderPlugin {
            render_creation: WgpuSettings {
                features: WgpuFeatures::POLYGON_MODE_LINE,
                ..default()
            }
            .into(),
            ..default()
        });
    if headless {
        plugins = plugins.disable::<WinitPlugin>();
    }
    let mut app = App::new();
    app.add_plugins(plugins);
    info!(
        compiled_manifest_dir = BUILD_MANIFEST_DIR,
        debug_assertions = cfg!(debug_assertions),
        "GI executable identity"
    );
    if headless {
        // No OS window, swapchain, focus events, cursor capture or display-server
        // runner. Keep the regular real-time workload cadence, not a fast-forward
        // offline simulation; report these timings separately from desktop FPS.
        app.add_plugins(ScheduleRunnerPlugin::run_loop(
            std::time::Duration::from_secs_f64(1.0 / 60.0),
        ));
    }
    app.add_plugins((
        PhysicsPlugins::default(),
        FrameTimeDiagnosticsPlugin::default(),
        EnhancedInputPlugin,
        AhoyPlugins::default(),
        AssetSupportPlugin,
        WorldEnvironmentPlugin,
    ));
    if !headless {
        app.add_plugins(AppControlsPlugin);
    }
    // All prototype writes use BvwVoxelEdits::set_voxel; coarse external changes
    // explicitly request resampling. BVW remains the terrain/mesh host.
    app.insert_resource(bevy_voxel_gi::VoxelGiInput::tracked());
    app.add_plugins(gi_lab::GiLabPlugin);
    if gi_lab::gi_enabled() {
        app.add_plugins((
            VoxelGiPlugin,
            if terrain::lab_demand() == Some(true) {
                bevy_voxel_gi_bvw::VoxelGiBvwPlugin::<terrain::PrototypeWorld>::default()
                    .with_demand()
            } else {
                bevy_voxel_gi_bvw::VoxelGiBvwPlugin::<terrain::PrototypeWorld>::default()
            },
        ));
    } else {
        gi_lab::init_gi_off_resources(&mut app);
    }
    app.add_plugins((TerrainPlugin, ChunkColliderPlugin, PlayerPlugin));
    app.run()
}

fn uncapped_validation() -> bool {
    std::env::var_os("VOXEL_GI_VALIDATE").is_some()
        && std::env::var("VOXEL_GI_VALIDATE_NO_VSYNC").is_ok_and(|value| value == "1")
}

pub(crate) fn headless_validation() -> bool {
    std::env::var("VOXEL_GI_VALIDATE_HEADLESS").is_ok_and(|value| value == "1")
}
