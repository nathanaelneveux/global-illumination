# Geometry demand from GI's own rays (design, exploration)

Branch `explore/demand-rays`, from `explore/demand-selectivity` (`a6ce5df`).
The belief design it replaces, with its results, is
`docs/history/demand-belief.md`. Written 2026-11-27; nothing here is measured
yet.

## What the belief prototype taught us

Three investigations on the engine fixtures (notes in each worktree's
`target/`: `cavern-accuracy.md`, `cliff-minimum.md`, `caves-demand.md`):

- **Undeclared is not empty, and held air never reached the tracer.** The
  engine declares held air with `pages_empty`, but GI kept that on the CPU
  for demand. Strict rays read every missing region as unknown when geometry
  lies beyond it. In the sealed cavern almost every bounce and sun-at-bounce
  ray was dropped: near-black, noisy, about 6× too dark on the floor. The
  0.2 README promised hosts the opposite ("treats the rest as empty").
- **A reference with the same defect scores the defect as correct.** Window,
  candidate and 0.2 rendered the same cavern image, so FLIP said "match".
- **A page-level model of transport keeps running out of model.** Each fix to
  the CPU flood added another approximation: openness products for tunnels,
  bounce on lost sight, occluded seeds. It still over-attenuated straight
  shafts and grazing terrain, regressed the cavern, and doubled the ranking
  cost (16–18 → 33–56 ms). The cliff's coplanar plain needs orientation, and
  the plain behind the camera matters only through a second bounce.
- **Most waste is open space only the host can prove empty.** On the cliff,
  725 of 1,568 loads were empty sky toward the sun, and 218 were solid rock
  behind a sealed face.

## First principles

1. **The tracer is the only owner of transport.** It already knows, ray by
   ray, which missing page decided a sample and how much that sample
   weighed. Demand should read that, not re-model it.
2. **Every page is geometry, known empty, or unknown, and the tracer treats
   each as what it is.** Known empty is air. Unknown is the only thing worth
   loading.
3. **The host owns proofs.** Only it can say open space is empty without
   loading it. GI can't, and shouldn't guess.
4. **Verify against a reference without the defect,** with a physical sanity
   check and GI's known-sample coverage next to every image score.

## Remove

| What | Why it goes |
|---|---|
| `demand/rank.rs`: seeds, portal flood, sun columns, probes, clusters | a CPU model of transport the tracer already performs |
| `Belief` (`Expected`/`Open`), `PageFaces`, `PageKnowledge`, faces in `SceneBuildResult` | inputs only the model needed |
| `Ranker`, `BasisKey`, the `CameraView` list in `track_cameras` | re-rank scheduling for the model |
| `VoxelGiDemand::need(page)` for declared pages | no host uses it (the engine adapter reads only `generation` and `requests`) |
| "treats the rest as empty" in the README | false: undeclared space is unknown |

## Add

1. **Declared emptiness reaches the tracer.** `pages_empty` makes each
   page in the box a known uniform-air page, built without calling the
   source, so it enters the scene as empty regions. `pages_unknown` and a
   later `page_loaded` replace it. A strict ray crosses it as air.
2. **Ray evidence.** The shared path estimator (`voxel_path.wgsl`, used by
   the world cache and the view's receivers) tallies, per page, how much
   sample weight ended at unknown space:
   - a strict ray that stops at a missing region (`unknown`, or sky assumed
     because nothing declared lies ahead) adds the path throughput to that
     region's page;
   - the display sun (`sky_corner_visibility`), which crosses gaps as air,
     adds its weight to the first gap it crossed, on a sparse subset of
     corners.

   The tally is a small GPU hash (page → fixed-point weight), read back a few
   times a second and cleared. The CPU decays it into a running estimate.
   Requests are the undeclared pages with the largest share of all traced
   weight, above a floor, capped at 1,024. Pages that become declared drop
   out on their own: rays stop reaching them as unknown.
3. **Measurement.** References are windows with held air declared, settled
   30 s. Fixture scores carry GI's known-sample coverage (`interactive_coverage`)
   and, for the cavern, its floor- and ceiling-to-pool ratios.

What this gives for free, where the belief model needed a mechanism each:
occlusion (spaghetti tunnels and frustum pages deep in rock trace nothing
far), orientation (coplanar ground is never hit), second bounce (the plain
that lights the cliff face is reached by paths through the face), sealed
faces (rays stop at rock), straight shafts and grazing terrain (rays go
where the geometry lets them).

## Contract

```rust
// VoxelGiInput: unchanged from the belief branch
pub fn pages_empty(&mut self, min: IVec3, max: IVec3);   // known to hold nothing
pub fn pages_unknown(&mut self, min: IVec3, max: IVec3); // no longer vouched for

// VoxelGiDemand: need() is gone
pub fn generation(&self) -> u64;
pub fn requests(&self) -> &[PageRequest]; // most needed first
pub fn from_requests(generation, requests) -> Self; // for hosts' tests
```

A host still loads requests in order, declares what it holds (emptiness
included) and evicts by its own policy.

## Risks

- **Discovery takes rounds through unproven open space.** A ray records the
  first missing page it meets. If that page loads empty, the next round
  finds the page behind it. Host proofs of open space remove the rounds;
  without them, discovery is as slow as the belief model's probes.
- **Readback latency.** Requests trail the view by a readback and a decay
  window, so a sharp turn waits for GI to trace before it asks.
- **The world cache is local.** Receivers beyond `cache_radius` are traced
  by the view only, so offscreen pages that only feed far views are asked
  for through those rays alone.
- **The far tier and per-pixel fallback sun are not tallied** in the first
  cut.

## Verification

- GI tests: a declared-empty page is crossed as air by the CPU and GPU
  traversals; the tally records the page a strict ray stopped at, and
  requests follow the largest shares.
- Engine fixtures, same GI build, demand variants `window` (reference),
  `off` and `gi`: cliff, cavern, canyon, caves, torus (narrow tube, wide
  hole), plus `terrain-gi`. Report lane loads, packed MB, FLIP to the
  reference with its repeat, and coverage.
- Material improvement: on cliff, cavern and torus, `gi` closes at least 90%
  of `off`'s gap to the reference, with fewer loads than the belief
  prototype on every fixture.
