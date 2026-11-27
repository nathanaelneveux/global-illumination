//! The ranking behind `VoxelGiDemand`: a pure function of GI's page
//! knowledge and where its cameras and suns are.
//!
//! need = relevance x belief. Relevance floods outward from the declared
//! surfaces the cameras see (and the world cache's surroundings), through
//! faces light can cross, weighted by the solid angle a page subtends.
//! Belief decides what the flood does at each page: declared geometry gains
//! need, empty space passes light, an `Expected` page (a declared surface
//! continues into it) is requested, and `Open` space (no evidence) passes
//! light at a small discount. Sun columns from the same surfaces request
//! the expected casters of their shadows and probe open space last.
use crate::world::{Belief, FACE_OFFSETS, PAGE_EDGE, PageKnowledge, page_distance};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Requests and declared pages below this need are dropped: the page can
/// change at most this share of the visible light.
pub(super) const FLOOR: f32 = 1e-4;
/// Declared pages keep their need down to this (hysteresis for eviction).
const KEEP_FLOOR: f32 = FLOOR / 4.0;
/// Most requests one ranking returns.
pub(super) const MAX_REQUESTS: usize = 1024;
/// Relevance kept per page of open (undeclared, no evidence) space crossed.
const OPEN_DECAY: f32 = 0.9;
/// Weight of a probe: open space on a sun column or beside a camera.
const PROBE: f32 = 0.05;
/// Most pages one flood settles, whatever the floor allows.
const MAX_SETTLED: usize = 400_000;
/// Weight of a surface near a camera but out of its view: it reaches the
/// picture only through bounced light.
const BOUNCE: f32 = 0.25;
/// Seeds are summed in clusters of this many pages per axis.
const CLUSTER: i32 = 4;
/// Half a page's diagonal.
const HALF_DIAGONAL: f32 = PAGE_EDGE as f32 * 0.866_025_4;

/// An active camera as demand sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraView {
    pub position: Vec3,
    pub forward: Vec3,
    /// Tangent of half the vertical field of view.
    pub tan_half_fov: f32,
    /// Width over height.
    pub aspect: f32,
}

/// What a ranking is made from, besides knowledge.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Basis {
    pub cameras: Vec<CameraView>,
    /// Unit directions toward each sun.
    pub suns: Vec<Vec3>,
    /// Pages within this of a camera are receivers in every direction (the
    /// world cache's radius plus a page).
    pub near: f32,
    /// How far light travels from a receiver.
    pub reach: f32,
    /// How far toward each sun its shadows are traced.
    pub sun_horizon: f32,
}

/// A ranking's result.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Ranked {
    /// Undeclared pages, expected geometry first, then probes; each by need.
    pub requests: Vec<(IVec3, f32)>,
    /// Declared pages' need.
    pub need: HashMap<IVec3, f32>,
}

fn center(page: IVec3) -> Vec3 {
    (page * PAGE_EDGE as i32).as_vec3() + Vec3::splat(PAGE_EDGE as f32 * 0.5)
}

/// The share of a receiver's hemisphere a page at distance `d` can cover.
fn solid_angle(d: f32) -> f32 {
    let edge = PAGE_EDGE as f32;
    (edge * edge / (std::f32::consts::PI * d * d)).min(1.0)
}

/// How much of `camera`'s image the page covers, or a [`BOUNCE`] share of
/// that for a page out of view but within `near` (a world-cache receiver);
/// 0 otherwise.
fn view_weight(camera: &CameraView, page: IVec3, near: f32, reach: f32) -> f32 {
    let distance = page_distance(page, camera.position);
    if distance > reach.max(near) {
        return 0.0;
    }
    let edge = PAGE_EDGE as f32;
    let frustum = 4.0 * camera.tan_half_fov * camera.tan_half_fov * camera.aspect;
    let share = (edge * edge / (distance * distance * frustum)).min(1.0);
    let to_page = center(page) - camera.position;
    let length = to_page.length();
    let half_diagonal_fov =
        (camera.tan_half_fov * (1.0 + camera.aspect * camera.aspect).sqrt()).atan();
    let page_radius = (HALF_DIAGONAL / length.max(HALF_DIAGONAL)).asin();
    let in_view =
        distance == 0.0 || to_page.angle_between(camera.forward) <= half_diagonal_fov + page_radius;
    if in_view {
        share
    } else if distance <= near {
        share * BOUNCE
    } else {
        0.0
    }
}

#[derive(Clone, Copy)]
struct Front {
    value: f32,
    page: IVec3,
    source: Vec3,
    weight: f32,
    open_layers: i32,
    /// The face (of `page`) the flood entered through.
    entered: Option<usize>,
}

impl PartialEq for Front {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}
impl Eq for Front {}
impl PartialOrd for Front {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Front {
    fn cmp(&self, other: &Self) -> Ordering {
        self.value.total_cmp(&other.value)
    }
}

/// What the flood found at a page.
enum Reached {
    Geometry,
    Expected,
    Probe,
}

#[derive(Default)]
struct Requests {
    expected: HashMap<IVec3, f32>,
    probes: HashMap<IVec3, f32>,
}

impl Requests {
    fn expect(&mut self, page: IVec3, need: f32) {
        let entry = self.expected.entry(page).or_default();
        *entry = entry.max(need);
    }
    fn probe(&mut self, page: IVec3, need: f32) {
        let entry = self.probes.entry(page).or_default();
        *entry = entry.max(need);
    }
}

fn add_need(need: &mut HashMap<IVec3, f32>, page: IVec3, value: f32) {
    let entry = need.entry(page).or_default();
    *entry = entry.max(value);
}

/// Ranks undeclared pages by GI's need for them.
pub(crate) fn rank(knowledge: &PageKnowledge, basis: &Basis) -> Ranked {
    if basis.cameras.is_empty() {
        return Ranked::default();
    }
    let camera_share = 1.0 / basis.cameras.len() as f32;
    let mut heap = BinaryHeap::new();
    let mut seeds = Vec::new();
    // Declared surfaces the cameras see, or near enough to be world-cache
    // receivers: light leaves them through their open faces.
    for (page, faces) in knowledge.declared() {
        if !faces.any_solid() || !faces.any_open() {
            continue;
        }
        let weight = basis
            .cameras
            .iter()
            .map(|camera| view_weight(camera, page, basis.near, basis.reach))
            .fold(0.0, f32::max)
            * camera_share;
        if weight >= KEEP_FLOOR {
            seeds.push((page, weight));
            heap.push(Front {
                value: weight,
                page,
                source: center(page),
                weight,
                open_layers: 0,
                entered: None,
            });
        }
    }
    // Each camera's own page, at a probe's weight: the cold start before
    // anything is declared.
    for camera in &basis.cameras {
        let page = camera
            .position
            .div_euclid(Vec3::splat(PAGE_EDGE as f32))
            .as_ivec3();
        heap.push(Front {
            value: camera_share * PROBE,
            page,
            source: camera.position,
            weight: camera_share * PROBE,
            open_layers: 0,
            entered: None,
        });
    }

    // The flood finds what the seeds' light reaches; each front carries the
    // seed it left so that it only moves away from it (a line-of-sight
    // bound) and stops where that seed's light falls below the floor. A
    // page is settled once, so its need is summed afterwards over every
    // seed cluster, not taken from the front that reached it.
    let mut reached = Vec::new();
    let mut settled = HashMap::<IVec3, ()>::default();
    while let Some(front) = heap.pop() {
        if settled.len() >= MAX_SETTLED {
            break;
        }
        if settled.insert(front.page, ()).is_some() {
            continue;
        }
        let belief = knowledge.belief(front.page);
        let (exits, open_layers): ([bool; 6], i32) = match belief {
            Belief::Geometry(faces) => {
                reached.push((front.page, front.open_layers, Reached::Geometry));
                // Light that meets a closed face stops at this surface.
                let passes = front.entered.is_none_or(|face| faces.open(face));
                let mut exits = [false; 6];
                if passes && !faces.all_solid() {
                    for (face, exit) in exits.iter_mut().enumerate() {
                        *exit = faces.open(face);
                    }
                }
                (exits, front.open_layers)
            }
            Belief::Empty => ([true; 6], front.open_layers),
            Belief::Expected => {
                reached.push((front.page, front.open_layers, Reached::Expected));
                continue;
            }
            Belief::Open => {
                // Open space light reaches beside a camera: a probe, so a
                // world with nothing declared yet loads around its cameras.
                if basis
                    .cameras
                    .iter()
                    .any(|camera| page_distance(front.page, camera.position) <= basis.near)
                {
                    reached.push((front.page, front.open_layers, Reached::Probe));
                }
                ([true; 6], front.open_layers + 1)
            }
        };
        let here = center(front.page).distance(front.source);
        for (face, &offset) in FACE_OFFSETS.iter().enumerate() {
            if !exits[face] {
                continue;
            }
            let next = front.page + offset;
            if settled.contains_key(&next) {
                continue;
            }
            let distance = center(next).distance(front.source);
            // Outward only: a cheap bound on line of sight from the source.
            if distance <= here || distance - HALF_DIAGONAL > basis.reach {
                continue;
            }
            let value = front.weight * solid_angle(distance) * OPEN_DECAY.powi(open_layers);
            if value < KEEP_FLOOR {
                continue;
            }
            heap.push(Front {
                value,
                page: next,
                source: front.source,
                weight: front.weight,
                open_layers,
                entered: Some(face ^ 1),
            });
        }
    }

    // Need: every seed cluster's light at the page, discounted for the open
    // space crossed to reach it.
    let mut clusters = HashMap::<IVec3, (f32, Vec3)>::default();
    for &(page, weight) in &seeds {
        let cluster = clusters
            .entry(page.div_euclid(IVec3::splat(CLUSTER)))
            .or_default();
        cluster.0 += weight;
        cluster.1 += center(page) * weight;
    }
    let mut clusters: Vec<(Vec3, f32)> = clusters
        .into_values()
        .map(|(weight, sum)| (sum / weight, weight))
        .collect();
    clusters.extend(
        basis
            .cameras
            .iter()
            .map(|camera| (camera.position, camera_share * PROBE)),
    );
    let mut ranked = Ranked::default();
    let mut requests = Requests::default();
    for (page, open_layers, kind) in reached {
        let at = center(page);
        let light: f32 = clusters
            .iter()
            .map(|&(source, weight)| weight * solid_angle(source.distance(at)))
            .sum();
        let need = (light * OPEN_DECAY.powi(open_layers)).min(1.0);
        match kind {
            Reached::Geometry => add_need(&mut ranked.need, page, need),
            Reached::Expected => requests.expect(page, need),
            Reached::Probe => requests.probe(page, need),
        }
    }

    // Sun columns: what lies toward each sun shadows the surfaces it lights.
    if !basis.suns.is_empty() {
        let sun_share = 1.0 / basis.suns.len() as f32;
        for &(seed, weight) in &seeds {
            for &sun in &basis.suns {
                let weight = weight * sun_share;
                walk_pages(center(seed), sun, basis.sun_horizon, |page| {
                    if page == seed {
                        return true;
                    }
                    match knowledge.belief(page) {
                        Belief::Geometry(faces) if faces.all_solid() => false,
                        Belief::Geometry(_) => {
                            add_need(&mut ranked.need, page, weight);
                            true
                        }
                        Belief::Empty => true,
                        Belief::Expected => {
                            requests.expect(page, weight * OPEN_DECAY);
                            false
                        }
                        Belief::Open => {
                            requests.probe(page, weight * PROBE);
                            true
                        }
                    }
                });
            }
        }
    }

    ranked.need.retain(|_, need| *need >= KEEP_FLOOR);
    let order = |list: HashMap<IVec3, f32>| {
        let mut list: Vec<_> = list
            .into_iter()
            .filter(|(_, need)| *need >= FLOOR)
            .collect();
        list.sort_unstable_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.to_array().cmp(&b.0.to_array()))
        });
        list
    };
    let mut expected = order(requests.expected);
    for (page, _) in &expected {
        requests.probes.remove(page);
    }
    expected.extend(order(requests.probes));
    expected.truncate(MAX_REQUESTS);
    ranked.requests = expected;
    ranked
}

/// Visits the pages a ray from `start` along `direction` crosses within
/// `length`, in order, until `visit` returns false.
fn walk_pages(start: Vec3, direction: Vec3, length: f32, mut visit: impl FnMut(IVec3) -> bool) {
    let edge = PAGE_EDGE as f32;
    let direction = direction.normalize_or_zero();
    if direction == Vec3::ZERO {
        return;
    }
    let mut page = start.div_euclid(Vec3::splat(edge)).as_ivec3();
    let step = direction.signum().as_ivec3();
    let next_boundary = |axis: usize| {
        let p = page[axis] as f32 * edge;
        if direction[axis] > 0.0 { p + edge } else { p }
    };
    let mut t_max = Vec3::ZERO;
    let mut t_delta = Vec3::ZERO;
    for axis in 0..3 {
        if direction[axis] == 0.0 {
            t_max[axis] = f32::INFINITY;
            t_delta[axis] = f32::INFINITY;
        } else {
            t_max[axis] = (next_boundary(axis) - start[axis]) / direction[axis];
            t_delta[axis] = edge / direction[axis].abs();
        }
    }
    loop {
        if !visit(page) {
            return;
        }
        let axis = if t_max.x <= t_max.y && t_max.x <= t_max.z {
            0
        } else if t_max.y <= t_max.z {
            1
        } else {
            2
        };
        if t_max[axis] > length {
            return;
        }
        page[axis] += step[axis];
        t_max[axis] += t_delta[axis];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{AIR, PAGE_SIZE, PageFaces, PageVoxels};

    fn ground_faces(height: usize) -> PageFaces {
        let edge = PAGE_EDGE as usize;
        let mut materials = vec![AIR; PAGE_SIZE.element_product() as usize];
        for z in 0..edge {
            for y in 0..height {
                for x in 0..edge {
                    materials[x + edge * (y + edge * z)] = 0;
                }
            }
        }
        PageFaces::of(&PageVoxels::Dense(materials))
    }

    fn camera(position: Vec3, forward: Vec3) -> CameraView {
        CameraView {
            position,
            forward: forward.normalize(),
            tan_half_fov: 0.577,
            aspect: 16.0 / 9.0,
        }
    }

    fn basis(cameras: Vec<CameraView>, suns: Vec<Vec3>) -> Basis {
        Basis {
            cameras,
            suns: suns.into_iter().map(Vec3::normalize).collect(),
            near: 96.0,
            reach: 768.0,
            sun_horizon: 768.0,
        }
    }

    /// Flat ground in page row 0 over `radius` pages around the origin, the
    /// rock below it declared solid, the air above it declared empty.
    fn plain(radius: i32, empty_above: bool) -> PageKnowledge {
        let mut knowledge = PageKnowledge::default();
        let ground = ground_faces(10);
        for z in -radius..=radius {
            for x in -radius..=radius {
                knowledge.set_faces(IVec3::new(x, 0, z), ground);
                knowledge.set_faces(IVec3::new(x, -1, z), PageFaces::SOLID);
            }
        }
        if empty_above {
            knowledge.set_empty(
                IVec3::new(-radius, 1, -radius),
                IVec3::new(radius, 1, radius),
                true,
            );
        }
        knowledge
    }

    fn requested(ranked: &Ranked) -> HashMap<IVec3, f32> {
        ranked.requests.iter().copied().collect()
    }

    #[test]
    fn a_plain_requests_its_surface_beyond_the_declared_edge_not_rock_or_sky() {
        let knowledge = plain(4, true);
        let eye = Vec3::new(16.0, 48.0, 16.0);
        let ranked = rank(
            &knowledge,
            &basis(vec![camera(eye, Vec3::new(1.0, -0.3, 0.0))], vec![]),
        );
        let requests = requested(&ranked);
        // The surface continues past the declared edge: expected, requested.
        assert!(requests.contains_key(&IVec3::new(5, 0, 0)), "{requests:?}");
        // Nothing below the ground or inside it is requested, nor declared
        // space.
        for (page, _) in &ranked.requests {
            assert!(page.y >= 0, "{page}");
            assert_ne!(knowledge.belief(*page), Belief::Empty);
            assert!(!matches!(knowledge.belief(*page), Belief::Geometry(_)));
        }
        // The page in view ranks above the same distance behind the camera.
        let ahead = requests[&IVec3::new(5, 0, 0)];
        let behind = requests.get(&IVec3::new(-5, 0, 0)).copied().unwrap_or(0.0);
        assert!(ahead > behind, "{ahead} {behind}");
        // Declared surfaces the flood reaches have need; buried rock none.
        assert!(ranked.need.get(&IVec3::new(2, 0, 0)).is_some());
        assert!(ranked.need.get(&IVec3::new(2, -1, 0)).is_none());
        assert!(ranked.requests.windows(2).all(|w| {
            let tier = |page| knowledge.belief(page) == Belief::Expected;
            tier(w[0].0) >= tier(w[1].0)
        }));
    }

    #[test]
    fn a_low_sun_requests_its_casters_and_stops_at_rock() {
        // A distant ridge whose surface reaches (9, 0, 0): too far for the
        // flood to rank it, but on the sun's shadow column along the row.
        // A valley the host proved empty lies between.
        let mut knowledge = plain(2, true);
        knowledge.set_empty(IVec3::new(3, 0, 0), IVec3::new(8, 0, 0), true);
        knowledge.set_faces(IVec3::new(10, 0, 0), ground_faces(10));
        let eye = Vec3::new(16.0, 48.0, 16.0);
        let view = vec![camera(eye, Vec3::new(-1.0, -0.5, 0.0))];
        let ridge = IVec3::new(9, 0, 0);
        let lit = requested(&rank(
            &knowledge,
            &basis(view.clone(), vec![Vec3::new(1.0, 0.02, 0.0)]),
        ));
        let unlit = requested(&rank(&knowledge, &basis(view, vec![])));
        assert!(
            lit.get(&ridge).copied().unwrap_or(0.0) > unlit.get(&ridge).copied().unwrap_or(0.0),
            "{lit:?}"
        );
        // A column into solid rock ends there; without the rock it crosses
        // the proven-empty row and probes the open space beyond.
        let mut rock = PageKnowledge::default();
        rock.set_faces(IVec3::ZERO, ground_faces(10));
        rock.set_empty(IVec3::X, IVec3::new(8, 0, 0), true);
        let view = vec![camera(Vec3::new(16.0, 20.0, 16.0), Vec3::NEG_X)];
        let far = |ranked: &Ranked| {
            ranked
                .requests
                .iter()
                .any(|(page, _)| page.x >= 4 && page.y == 0)
        };
        assert!(far(&rank(&rock, &basis(view.clone(), vec![Vec3::X]))));
        rock.set_faces(IVec3::new(2, 0, 0), PageFaces::SOLID);
        assert!(!far(&rank(&rock, &basis(view, vec![Vec3::X]))));
    }

    #[test]
    fn open_sky_toward_the_sun_is_probed_after_expected_pages() {
        let knowledge = plain(2, false);
        let eye = Vec3::new(16.0, 48.0, 16.0);
        let ranked = rank(
            &knowledge,
            &basis(vec![camera(eye, Vec3::X)], vec![Vec3::new(0.2, 1.0, 0.0)]),
        );
        let first_probe = ranked
            .requests
            .iter()
            .position(|(page, _)| knowledge.belief(*page) == Belief::Open)
            .expect("open sky is probed");
        assert!(
            ranked.requests[first_probe..]
                .iter()
                .all(|(page, _)| knowledge.belief(*page) == Belief::Open)
        );
        assert!(first_probe > 0, "expected pages come first");
        // Declaring the sky empty removes every probe above the plain.
        let ranked = rank(
            &plain(2, true),
            &basis(vec![camera(eye, Vec3::X)], vec![Vec3::new(0.2, 1.0, 0.0)]),
        );
        assert!(
            ranked
                .requests
                .iter()
                .all(|(page, _)| page.y != 1 || page.x.abs() > 2 || page.z.abs() > 2)
        );
    }

    #[test]
    fn nothing_declared_probes_around_the_camera_and_two_cameras_unite() {
        let knowledge = PageKnowledge::default();
        let a = Vec3::splat(16.0);
        let b = Vec3::new(2016.0, 16.0, 16.0);
        let ranked = rank(&knowledge, &basis(vec![camera(a, Vec3::X)], vec![]));
        let requests = requested(&ranked);
        assert!(requests.contains_key(&IVec3::ZERO) || requests.contains_key(&IVec3::X));
        assert!(requests.keys().all(|page| page_distance(*page, a) <= 96.0));
        let both = rank(
            &knowledge,
            &basis(vec![camera(a, Vec3::X), camera(b, Vec3::X)], vec![]),
        );
        let requests = requested(&both);
        assert!(requests.keys().any(|page| page_distance(*page, a) <= 96.0));
        assert!(requests.keys().any(|page| page_distance(*page, b) <= 96.0));
        assert!(
            rank(&knowledge, &basis(vec![], vec![Vec3::Y]))
                .requests
                .is_empty()
        );
    }

    #[test]
    fn a_floor_requests_where_it_continues_and_never_the_rock_below() {
        // A sealed room: declared walls, solid rock around, the far wall's
        // page undeclared but continuing a declared wall's surface.
        let mut knowledge = PageKnowledge::default();
        let wall = ground_faces(16); // solid below, air above: a floor.
        knowledge.set_faces(IVec3::ZERO, wall);
        knowledge.set_faces(IVec3::NEG_Y, PageFaces::SOLID);
        let eye = Vec3::new(16.0, 24.0, 16.0);
        let ranked = rank(&knowledge, &basis(vec![camera(eye, Vec3::X)], vec![]));
        let requests = requested(&ranked);
        // The floor continues on every side: all four are expected.
        for side in [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z] {
            assert!(requests.contains_key(&side), "{side}");
        }
        // Rock below is never requested.
        assert!(!requests.contains_key(&IVec3::new(0, -2, 0)));
    }

    /// Ranking cost on a world the size of the engine's terrain window:
    /// `cargo test -p bevy_voxel_gi --lib rank_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn rank_cost_on_a_terrain_window() {
        for empty_above in [false, true] {
            let knowledge = plain(32, empty_above);
            let eye = Vec3::new(16.0, 48.0, 16.0);
            let basis = basis(
                vec![camera(eye, Vec3::new(1.0, -0.2, 0.3))],
                vec![Vec3::new(0.4, 0.5, 0.2)],
            );
            let started = std::time::Instant::now();
            let ranked = rank(&knowledge, &basis);
            let expected = ranked
                .requests
                .iter()
                .filter(|(page, _)| knowledge.belief(*page) == Belief::Expected)
                .count();
            println!(
                "empty above {empty_above}: {:?}, {} requests ({expected} expected), {} needed",
                started.elapsed(),
                ranked.requests.len(),
                ranked.need.len()
            );
        }
    }

    #[test]
    fn walking_pages_follows_the_ray_in_order() {
        let mut visited = Vec::new();
        walk_pages(Vec3::splat(16.0), Vec3::X, 100.0, |page| {
            visited.push(page);
            true
        });
        assert_eq!(
            visited,
            (0..=3).map(|x| IVec3::new(x, 0, 0)).collect::<Vec<_>>()
        );
        let mut visited = Vec::new();
        walk_pages(
            Vec3::new(31.0, 31.0, 16.0),
            Vec3::new(1.0, 1.0, 0.0),
            10.0,
            |page| {
                visited.push(page);
                true
            },
        );
        assert_eq!(visited.first(), Some(&IVec3::ZERO));
        assert!(visited.contains(&IVec3::new(1, 1, 0)));
        // Negative directions step down.
        let mut visited = Vec::new();
        walk_pages(Vec3::splat(16.0), Vec3::NEG_Y, 40.0, |page| {
            visited.push(page);
            visited.len() < 2
        });
        assert_eq!(visited, vec![IVec3::ZERO, IVec3::NEG_Y]);
    }
}
