# Geometry demand from GI's own rays (design, exploration)

Branch `explore/demand-rays`, from `explore/demand-selectivity` (`a6ce5df`).
The belief design it replaces, with its results, is
`docs/history/demand-belief.md`. Written 2026-11-27; results at the end.

The fixture results here (cliff, cavern, canyon, caves, torus and
`terrain-gi`, including the terrain timings) come from a private host's
harness. Its five fixture scenes run in the lab as the `demand` profile
(`src/demand_fixtures.rs`), so their claims can be rerun here: see
"Lab fixtures" at the end. `terrain-gi` and the host's own timings can't.

## What the belief prototype taught us

Three investigations on a private host's fixtures:

- **Undeclared is not empty, and held air never reached the tracer.** The
  host declares held air with `pages_empty`, but GI kept that on the CPU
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
| `VoxelGiDemand::need(page)` for declared pages | no host uses it (a private host's adapter reads only `generation` and `requests`) |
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

// VoxelGiDemand: need() is gone; opt-in since 2026-11-29 (insert it)
pub fn generation(&self) -> u64;
pub fn requests(&self) -> &[PageRequest]; // most needed first
pub fn from_requests(generation, requests) -> Self; // for hosts' tests
// PageRequest { page, need, direction }
```

A host still loads requests in order, declares what it holds (emptiness
included) and evicts by its own policy. Pacing and lookahead are the
host's (see "Demand is the connector's", below).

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
- A private host's fixtures, same GI build, demand variants `window`
  (reference), `off` and `gi`: cliff, cavern, canyon, caves, torus (narrow
  tube, wide hole), plus `terrain-gi`. Report loads, packed MB, FLIP to the
  reference with its repeat, and coverage.
- Material improvement: on cliff, cavern and torus, `gi` closes at least 90%
  of `off`'s gap to the reference, with fewer loads than the belief
  prototype on every fixture.

## Results on a private host (2026-11-27)

GI `2365929`, with the host's adapter unchanged from the belief results.
Radius 16 (`terrain-gi` 32), 1440p offscreen, single runs, Apple M4. FLIP
mean is against `window` (the whole view window loaded) on the same GI, so
the reference now gets held air as air; its repeat sets the noise. Loads
are chunks the host loaded for demand.

| Scene | Loads: belief / rays (window) | FLIP: no demand / rays / reference repeat |
|---|---|---|
| cliff, sun behind | 1,568 / 2,196 (6,381) | 0.54 / 0.0068 / 0.0002 |
| cavern lit through shafts | 137 / 48 (3,953) | 0.105 / 0.026 / 0.0071 |
| canyon | 142 / 56 (4,233) | 0.013 / 0.0066 / 0.0045 |
| spaghetti caves, lamps | 1,573 / 0 (5,735) | 0.0099 / 0.0097 / 0.0093 |
| narrow torus (tube 12, hole 512) | — / 0 (3,515) | 0.0057 / 0.0056 / 0.0023 |
| `terrain-gi` | 1,578 / 178 (9,507) | 0.0070 / 0.0068 / not run |

- **Declared air reaches the tracer.** The cavern reference now matches
  physics: unlit floor at 2.3% and ceiling at 4.0% of a sunlit pool,
  neutral grey, local noise 0.10 (it was 0.45, near-black). `interactive_coverage`
  at 5 s is not a usable gauge here: it was about 0.45 before and after.
- **Waste is gone where nothing is needed:** caves and the narrow torus load
  nothing, `terrain-gi` 178 instead of 1,578, with captures unchanged.
- **The cliff's shadow is found** (98.8% of the gap closed), but most of its
  2,196 loads are empty sky: declared empties rose from 1,668 to 3,614.
  Only the host can prove that space empty without loading it.
- **The cavern and canyon close 80% and 76% of the gap,** short of the 90%
  target. Single runs at 5 s; not yet repeated or settled longer.
- **Costs found.** Declared emptiness is eight empty regions per page:
  the cliff's packed geometry is 3.27 MB with demand against 1.69 without.
  Rays leaving the host's window produce requests it never loads (22,479
  published over the cliff run), and samples that cross undeclared space
  toward declared geometry are dropped: the cliff's coverage fell to 0.78.

Raw runs: `target/demand-rays/` (`run.sh`, `stats.py`, `flip.sh`).

## Belief against rays on the same tracer (2026-11-27)

Belief with the caves fix (`claude/caves-demand-aa4068` `b0b766a`) plus the
air fix, branch `explore/demand-belief-air` `a945949`, against rays
(`2365929`). Both ran on the same build of a private host, two interleaved
rounds each, FLIP against the same window reference. Repeats agree to
0.0001–0.001. Reference noise is a second window run (and the belief
build's window).

| Scene | Loads: belief / rays | FLIP: belief / rays | Reference noise |
|---|---|---|---|
| cliff | 1,264 / 2,195 | 0.0149 / 0.0067 | 0.0002–0.0007 |
| cavern | 114 / 48 | 0.0112–0.0119 / 0.0254–0.0263 | 0.0071–0.0113 |
| canyon | 105 / 56 | 0.0071 / 0.0066 | 0.0045–0.0055 |
| caves | 0 / 0 | 0.0097–0.0102 / 0.0094–0.0098 | 0.0093–0.0100 |
| narrow torus | 0 / 0 | 0.0059 / 0.0057 | 0.0023–0.0025 |
| `terrain-gi` | 171 / 178 | 0.0069–0.0073 / 0.0069–0.0070 | 0.0064 |

- **Neither wins everywhere.** They tie on canyon, caves, torus and
  `terrain-gi`. Belief matches the cavern within the reference's noise;
  rays fall 2–3× outside it. Rays get the cliff closer (0.0067 against
  0.0149), with 1.7× the loads, mostly empty sky.
- **Neither matches the cliff.** Now that the reference bounces light
  through declared air, the plain and face that light the visible ground
  matter more than the earlier belief scores (0.0007, against a reference
  without that bounce) showed.

## Why rays fell short on the cavern (2026-11-27)

Traced with `VOXEL_GI_DEMAND_TRACE` (GI `explore/demand-rays` on a private
host, single runs):
- **The cavern's leftover error is a small, even brightening:** rays' mean
  |ΔL| against the reference is 0.00052, belief's 0.00019, the reference's
  repeat 0.00010. The pages behind it each carry less than the 2e-4 floor:
  85 pages hold 0.8% of the traced light between a tenth of the floor and
  the floor.
- **Its top requests are sky,** chunk row 4 above the shafts (9.6% of the
  light), outside the host's rows. They are never loaded and need not be:
  rays out through a shaft do see sky.
- **The narrow torus's error is not demand's.** Almost nothing reaches
  undeclared space there (0.02%), and no demand, rays and belief all
  differ from the reference in the same few tiles at the tunnel's end.

Lowering the floor tenfold, to 2e-5 (a page still needs about 150 sampled
paths behind it):

| Scene | Loads, FLIP at 2e-4 | Loads, FLIP at 2e-5 | Reference noise |
|---|---|---|---|
| cliff | 2,195, 0.0067 | 3,105, 0.0020 | 0.0002–0.0007 |
| cavern | 48, 0.026 | 90, 0.015 | 0.007–0.011 |
| canyon | 56, 0.0066 | 243, 0.0033 | 0.0045–0.0055 |
| caves | 0, 0.0096 | 0, 0.0093 | 0.0095 |
| narrow torus | 0, 0.0057 | 11, 0.0050 | 0.0024 |
| `terrain-gi` | 178, 0.0070 | 1,067, 0.0067 | 0.0064 |

The lower floor reaches every scene's reference noise or near it, but
`terrain-gi` loads six times as much for nothing visible, and the cliff
more empty sky. Most of the added loads are empty space found a page at a
time. Loading more also expands the declared bounds, so more rays meet
undeclared space with geometry beyond it and are dropped:
`terrain-gi`'s known-sample coverage falls from 1.00 to 0.82.

## Direction hints (2026-11-27)

Requests carry the rays' direction (GI `b9c243e`). A private host's adapter
offers, behind each requested chunk, the next six unknown chunks along it,
stopping at held geometry, like the lookahead in the host's own view
discovery. Single runs; FLIP against the same window references as above.

| Scene | No hints, floor 2e-4 | Hints, floor 2e-4 | Hints, floor 2e-5 | Reference noise |
|---|---|---|---|---|
| cliff | 2,195, 0.0067 | 3,317, 0.0036 | 3,699, 0.0008 | 0.0002–0.0007 |
| cavern | 48, 0.026 | 247, 0.022 | 325, 0.0147 | 0.007–0.011 |
| canyon | 56, 0.0066 | 125, 0.0061 | 478, 0.0054 | 0.0045–0.0055 |
| caves | 0, 0.0096 | 0, 0.0090 | 0, 0.0092 | 0.0095 |
| narrow torus | 0, 0.0057 | 0, 0.0058 | 48, 0.0045 | 0.0024 |
| `terrain-gi` | 178, 0.0070 | 333, 0.0069 | 1,806, 0.0068 | 0.0064 |

(Loads, FLIP mean.)

- **Hints buy speed, not fewer loads.** Within the 5 s capture the cliff
  gets twice as close (0.0067 to 0.0036), and with the lower floor it
  reaches the reference's own noise. Prefetching along the rays loads
  chunks the round trips would have reached later, or never.
- **The loads cost memory, not time.** The host's whole demand loading
  stays at or under 0.16 s, with no frame over 16.7 ms while it loads,
  except in the cavern (whose frames are that slow without demand too).
  The host's memory rises: the cliff holds 37.5–45.0 MB against 28.8,
  `terrain-gi` 86–110 MB against 83, for nothing visible there.
- Hints with the lower floor are the first variant at or near the
  reference on every scene where demand matters.

## Empty space and the page level (2026-11-27)

Declared emptiness is a uniform air page, the same as an air page a host
loads. GPU geometry got a page level instead of a separate structure for it
(`gpu_scene.rs`): the directory is keyed by page; a uniform page has one
header (an air page keeps its regions' skip boxes), and a mixed page points
at its eight regions' headers in one block.

Tried and replaced on the way, all measured on a private host's fixtures:
- **A bitmask table of declared-empty pages** beside the regions (`122f76b`,
  reverted): memory fell, but the regions' distance field could not see the
  declared pages, and view tracing slowed 0.3-0.6 ms.
- **Page entries beside region entries** (`804efac`): one lookup of each
  kind per region entered; terrain +0.9 ms a frame.
- **A page header with an 8-word table of region indices**: four dependent
  reads per region; every scene +0.4-0.8 ms.

Now, in interleaved pairs against the region-only build (full window):

| Scene | GI packed geometry | Frame p50 |
|---|---|---|
| `terrain-gi` | 12.65 -> 8.32 MB | +0.5-0.7 ms |
| canyon | 4.25 -> 2.02 MB | +0.37 ms |
| cliff | 6.64 -> 2.42 MB | +0.2-0.25 ms |

Single runs: torus 3.27 -> 0.97 MB, cavern 4.83 -> 2.56, caves 13.91 ->
11.77. GI's view tracing accounts for 0.1-0.2 ms of terrain's cost; the rest
is outside GI's view passes and not yet attributed.

## Profiling the page directory (2026-11-27)

Metal System Trace (traces and temporary files on the external disk, raw
kernel traces removed), on a private host's `terrain-gi` full window,
1440p, per frame:
- **Not traversal or lookups.** Microbenchmarks with identical results on
  both builds: a million rays through a terrain-like scene (4.09-4.11 ms),
  50 million point lookups at the window's scale (4.95-5.00 ms). A fresh
  region-only binary matches the old one, and GI's compute matches too.
- **The material's per-pixel lookups.** Ablating pieces of the material in
  both builds: without its point lookups the gap closes (+0.288 to +0.007
  ms main pass); without its sun rays it does not (+0.106 ms).
- **One lookup per fragment.** Indirect light, sunlight and emission each
  looked up the same voxel (eight lookups). Remembering it per fragment
  makes the main pass 0.75-0.8 ms cheaper on both builds:

| Build | Main pass | Frame p50 | GI packed geometry |
|---|---|---|---|
| region-only, before | 7.23-7.29 ms | 13.62 ms | 12.65 MB |
| region-only, memo | 6.46-6.48 ms | 12.84-12.88 ms | 12.65 MB |
| page directory, memo | 6.55-6.66 ms | 12.96-13.06 ms | 8.52 MB |

Three interleaved rounds (2026-11-28) put the remaining gap at **+0.06 ms
main pass** (6.47 region-only, 6.53-6.54 pages); frame p50 was
indistinguishable. It is not two levels: both builds make the same
dependent reads (hash probe, entry, header, payload).

## The traversal loop's shape (2026-11-28)

The loop's shape costs far more than the level does. Measured per encoder (a main pass
the GPU splits into several intervals counts once; `mainpass.py` beside
the traces), one shader repeats within 0.005 ms, with an occasional launch
about 0.1 ms slower in the main pass alone; variants of the material alone
were swapped at launch without a rebuild. What the main pass costs follows
the loop's control flow, not its arithmetic:

| Material's traversal | Main pass |
|---|---|
| region-only build | 6.47 ms |
| region-only + the page lookup's arithmetic (results unchanged) | 6.54 |
| pages, tag test and `select` | 6.543 |
| pages, node words (`(first header << 3) \| child mask`) | 6.531 |
| + page node kept between its regions | 6.541 |
| + the material's unused gap bookkeeping removed | 6.63 |
| + far-tier and corner sun rays through one call | +0.20 (both builds) |
| + one loop exit, result built after it | 6.559 |
| **+ one step for every level** | **6.432** |
| **+ bounds folded into the ray's distance limit** | **6.335** |
| **+ a missing region crossed is an air region** | **6.313** |
| **+ level dispatch flattened** | **6.175-6.183** |

Arithmetic is nearly free (node words: 0.012 ms). Branches and exits in
the loop body are not: fragments run in groups that share an instruction
stream, so a group pays for every path any of its rays takes. The loop
now has one shape for every level:
- each level (region, brick, voxel) only chooses the box to skip (its
  cell, extents and size) or the material hit, and one `advance_box`
  steps the ray; there were four inlined copies;
- the declared bounds are part of the ray's distance limit (the entry
  test already finds where it leaves them), so there is no bounds test
  or exit per step; rounding at the boundary is settled in the exit path;
- a missing region a `visible_geometry` ray crosses is cached as an air
  region with a bare box, like any other;
- the dispatch is two nested branches, not four with else chains.

Ray results are identical (the traversal microbenchmark's statuses match;
it runs 3.4-3.8 ms against 4.06-4.14). Whole build, `terrain-gi` full
window, 1440p, M4, three interleaved rounds:

| Build | Main pass | Far view GI | Frame p50 |
|---|---|---|---|
| region-only, memo | 6.48 ms | 3.70 ms | 13.03-13.05 ms |
| pages, node words | 6.53 ms | 3.70 ms | 13.05-13.16 ms |
| pages, one-step loop | 6.19 ms | 3.46-3.48 ms | 12.51 ms |
| region-only, one-step loop | 6.13 ms | 3.59 ms | 12.38-12.43 ms |

The same loop in the region-only build (three interleaved rounds against
pages at 6.187-6.190 ms, frame p50 12.49-12.53) shows **the page level does
cost 0.06 ms of main pass, about 0.1 ms of frame p50**, steadily under both
loop shapes, as the page lookup's arithmetic alone cost region-only (+0.07).
Far view GI is the same for both (265 ms/s). That buys 4.1 MB of GPU
geometry (12.65 to 8.52 MB on this scene).

Not explained: why removing the material's unused gap bookkeeping, or a
single loop exit, costs 0.1 ms. Instruments records compiler spills only
for GI's compute kernels and none for the main pass; its counters and
shader profiler need a counter set configured in the app, and Apple's
offline `metal` compiler is a separate download that is not installed.

## Back to regions (2026-11-28)

The user chose speed over 4.1 MB: the directory is keyed by region again
(as at 021d9b6), keeping the per-fragment lookup memo and the one-step
loop. Main pass 6.129-6.131 ms on `terrain-gi` (matching the scratch port),
against 6.19 with pages; frame p50 about 0.1 ms lower.

Why the page level cost speed, and what a coarser level would need:
- It added work to every lookup and removed no steps. A ray still enters
  every region (an air page kept its eight region headers and their skip
  boxes), and the region skip boxes already span up to 255 regions each
  way, so empty space was crossed in the same jumps with or without pages.
  A solid page ends the ray there either way. A coarser level built the
  same way would add its arithmetic to every lookup again.
- A level pays for speed only if it removes steps or lookups. Skip boxes
  already give most of that in empty space; near surfaces, rays enter
  regions one at a time whatever groups them.
- A level for memory can stay off the hot path: keep the region-keyed
  lookup as it is and consult a coarser uniform entry only when the region
  is not found, inside the miss branch the loop already has. Rays then pay
  only on entering collapsed space (where a solid one ends them anyway) and
  at real gaps (a second probe). Untested; the loop's shape is sensitive to
  any branch (above), so it needs the same measurement. Not worth building
  while GI's geometry is a few MB.

## Pacing from used-up evidence (2026-11-29, dropped)

A private host paces GI's demand for free. It loads chunks for demand only
once its view discovery proves the view complete. A host that loads its
view continuously has no such gate, so branch
`experiment/demand-resolved-share` (GI `bd3173f`, `5e8baf6`, notes
`e37164f`, with the host's own gate deleted) tried pacing inside GI.
Evidence ending at a page the host declared before GI's GPU took it in is
used up; GI published `ceil(ranked × (1 − used-up share))` requests.

On the host's fixtures (1440p offscreen, M4) the per-readback share rose to
0.5–1.0 while the view loaded and fell under 0.1 about 0.2 s after it
settled on cliff, cavern, torus and caves. On open terrain and the canyon
it never rose above 0.04–0.07: sun corners end in sky above the window the
host never loads, which dilutes it. Measured over the decayed estimate
instead, it lagged by the estimate's one second half-life. On the host it
changed nothing visible (it already waits for its view), and cost the cavern
15% of its loads at the edge of the reference's noise. Frame times matched
on every scene. A total-light threshold was considered and rejected: the
undeclared share spans 0.00002 (torus) to 1.75 (terrain) across scenes
and rises while terrain loads.

Dropped for this release: the host decides when to follow demand, so GI
does not pace it. Raw runs: `target/demand-rays/runs/rs*`.

## Demand is the connector's (2026-11-29)

- **A hint, followed by the host.** GI names the pages its rays found
  missing; what to load, how much, when and how far ahead is the
  connector's. The docs recommend following it once the cameras' view has
  loaded. Before that most requests name pages the view is about to load.
- **Lookahead is the host's.** Each request keeps its `direction` (rays'
  heading weighted by their light) so a connector can look ahead with what
  its engine offers (a private host's adapter walks unknown chunks; another
  host could query generator bounds or coarse levels). GI does no
  lookahead of its own.
- **`need` is a share in 0–1.** The mean of a page's path share and sun
  share, so a connector can stop at a cumulative share as well as at a
  count. The floor halves with it (1e-5, the same pages). Requests stay
  capped at 1,024. (Corrected in the 0.3.0 release review: a path can stop
  at several pages, its own ray and each shadow ray, so needs can sum to
  more than 1.)
- **Backpressure is documented, not built:** `VoxelGiStats::geometry_pending`
  says GI has not taken in what was declared, so a ranking may still name
  pages just loaded.
- **Opt-in.** GI tallies and reads back evidence only while a host holds
  `VoxelGiDemand`. Without it the rays write nothing (`params.extra.x`,
  the path estimator's reserved lane), the 131 KB readback is skipped and
  the CPU estimate is dropped. The diagnostic `VOXEL_GI_DEMAND_FLOOR` and
  `VOXEL_GI_DEMAND_TRACE` variables are gone.

What demand costs when on (M4):

| Part | Measured | Notes |
|---|---|---|
| Path tracer | +2.6, +3.2, +2.8% (12.17–12.37 → 12.48–12.72 ms) | `bench_path_demand_on_terrain`: 4,096 faces × 256 paths, fastest of 15 interleaved batches, three runs. 94% of paths end undeclared there (open sky above 12 × 12 pages), so this is near the worst case. View tracing is budgeted, so in play it shows as about 3% fewer paths per frame, not time. |
| CPU estimate | 0.36 ms mean, 0.48 ms worst per readback | Scratch timing (not kept): a full 4,096-slot tally each readback over 21,568 tracked pages, four times a second. Typical tallies hold far fewer pages. |
| Readback | 5.5 µs decode, a 131 KB copy and clear | Four times a second. |

Worth not running when no one follows it, so it is off by default.


## The bevy_voxel_world connector follows demand (design, 2026-11-29)

BVW has no call to load a chunk: it spawns what its cameras' rays reach
within `spawning_distance`, and (by default) unloads what leaves view
beyond `min_despawn_distance`. The connector therefore cannot ask BVW for a
requested page. It can declare the page to GI itself and sample it from
the same generator BVW would use, so GI traces offscreen geometry BVW
does not keep. Every policy choice comes from the world's own
`VoxelWorldConfig`, so a game tunes demand with knobs it already has.

### Remove

- **`GiFallbackVoxel`.** It asked each game to repeat its generator as a
  per-voxel lookup for positions no chunk covers. BVW's
  `voxel_lookup_delegate` is that generator, scoped per chunk the way games
  write it (the asteroids report, blind spot 3, found one game that could
  not implement the trait). The connector calls the delegate for the chunk
  BVW would generate at the page, as BVW's chunk task does. With demand off
  the connector declares only covered pages, so nothing changes for
  existing worlds; the lab's `impl GiFallbackVoxel` (a copy of its
  generator) goes.
- **`sample_chunk`'s fallback.** Every position inside a published chunk
  has a drawn voxel (`drawn_coordinate` is `Some` across the chunk's
  extent), so it was never called.
- **The README's "FarAway to keep the lighting" as the only answer.** It
  stays as the simplest choice; following demand is the other.

### Add

- **Opt-in:** `VoxelGiBvwPlugin::<C>::default().with_demand()` inserts
  `VoxelGiDemand` and follows it. A host that wants its own policy inserts
  `VoxelGiDemand` without it and declares pages itself.
- **When:** a round follows the latest ranking once BVW has no spawned
  chunk pending or generating (its view has loaded) and GI reports no
  `geometry_pending` (it has taken in the last round). This is the
  recommendation in `VoxelGiDemand`'s docs, made concrete, and it
  self-clocks on GI's ingest: no count or rate to tune. GI samples nearest
  pages first within its time budget, so a round never delays view pages
  that arrive meanwhile.
- **What:** every request within BVW's `spawning_distance` (level-0 chunk
  distance from a `VoxelWorldCamera`, as BVW measures) that no spawned
  chunk covers. Pages a pending chunk covers are left to BVW.
- **Lookahead with fill hints:** BVW's cheap emptiness check is
  `chunk_fill_hint`, and its spawning rays already pass through chunks
  hinted empty. From each request the connector walks the pages along its
  `direction`: pages hinted empty (and not edited) are declared with
  `pages_empty`; the first page that is not is declared loaded. A world
  that hints its sky resolves a column of open space in one round instead
  of one page a round. Without hints it loads the requested page only.
- **How it is sampled:** at the level of detail `chunk_lod` gives the page
  from the nearest BVW camera (at most `MAX_GI_LOD`), at that level's mesh
  spacing, so far demanded pages cost what BVW's own chunks there would.
  BVW's world lookup (edits, fill hints) answers first, the generator for
  the rest, as for any position no chunk covers.
- **Held pages:** pages the connector declared for demand stay declared
  until they are beyond `spawning_distance` plus BVW's retire margin of
  every camera. A chunk BVW publishes over one takes over its sampling;
  when that chunk retires, the page returns to the generator (or to
  declared empty) instead of unloading. Pages BVW alone loaded unload as
  before. The held set is bounded by the spawning sphere, as `FarAway` is,
  but holds only what GI's light reached.

### Risks

- **Out-of-range requests stay ranked.** Requests beyond the spawning
  distance are never followed, and GI keeps asking for them; on open
  terrain sky rays dominate. If they fill the 1,024 cap, in-range pages
  could be pushed out. Check the share of out-of-range requests on terrain.
- **Edits inside pages declared empty.** GI stores an exact edit to a page
  it holds as empty but does not rebuild the page (pages.rs applies edits
  only to loaded pages), so a `BvwVoxelEdits` write into hinted sky out of
  BVW's reach would not show. Fix in GI: rebuild declared-empty pages that
  receive edits, as air plus the edits.
- **Discovery without hints is a page a round** through open space.
- **Moving starves demand.** While BVW streams the view, rounds wait. That
  is the intended order (visible geometry first); held pages persist, so
  only newly reached space waits.

### Verification

- Connector unit tests: generated pages use the delegate at the page's
  level; a round declares the requested page, a hinted-empty run along its
  direction, nothing while BVW is loading, nothing out of range; held
  pages survive a covering chunk's retirement and leave beyond range.
- Lab `house` (BVW-driven, FarAway today): `FarAwayOrOutOfView` with demand
  off and on against the FarAway baseline, reveal/return with
  `tools/view_cache_quality.py`, plus frame-time tails. Success: demand
  closes most of the out-of-view relight that the default despawn opens,
  with fewer GI pages than FarAway.

### Results (lab `house`, 2026-11-29)

Commit `0ae210d` (follower `f3da49e`, BVW 0.19.3), 2560×1440 offscreen
headless, M4, default settings, two runs per arm. `base` is the lab's
`FarAway`; `view` unloads out of view as BVW does by default
(`VOXEL_GI_LAB_DEMAND=view`); `demand` unloads out of view and follows
demand (`VOXEL_GI_LAB_DEMAND=1`). FLIP from `tools/view_cache_quality.py`
(ceiling crop); self change is how much the image still changes after the
capture, not accuracy.

| Arm | GI pages (max) | Return, 400 ms (self change) | Turned, 400 ms | Settled vs `base` | Cadence p99 |
|---|---:|---:|---:|---:|---:|
| base | 847 | 0.0034, 0.0035 | 0.0099, 0.0107 | 0.0017–0.0023 (repeat) | 27.7, 26.9 ms |
| view | 410 | 0.0284, 0.0372 | 0.0116, 0.0123 | 0.0060–0.0079 | 27.5, 27.9 ms |
| demand | 2,312 | 0.0115, 0.0105 | 0.0133, 0.0136 | 0.0101–0.0135 | 27.1, 27.2 ms |

- **Return:** demand removes about three quarters of the relight that
  out-of-view unloading causes (0.011 against 0.033; `FarAway` 0.0035).
- **Turn:** slightly more change while settling (0.0135 against 0.010):
  demanded pages arrive after BVW has loaded the new view.
- **Settled image:** differs from `FarAway`'s by 0.010–0.013 FLIP, about
  0.6% brighter, against 0.002 between `FarAway` repeats. GI's world now
  holds pages BVW never spawned: the lab has no fill hints, so GI asked for
  the open sky above the house page by page (most of the 2,312 pages; GI
  geometry 2.45 MB against 1.01 MB) plus terrain BVW's spawning rays never
  reached. Which image is closer to a fully loaded reference is not
  measured.
- **Cost:** no change in offscreen cadence; peak memory 1,029 MB against
  1,010.

Rerun after the 0.3.0 release review's fixes (`24de5ea`, tally fixes
`f30b291`: far-tier paths no longer count toward need, a receiver's own
shadow rays tally at weight 1, a page held empty returns to the generator),
demand arm only, two runs, same machine and settings. GI geometry was
identical (2,454,784 bytes in all four demand runs, before and after).
Return self change 0.0120 and 0.0127 (0.0115 and 0.0105 before), turned
0.0129 and 0.0138 (0.0133, 0.0136), settled against `base` 0.0095–0.0133,
cadence p99 27.7 ms both, peak 1,034 and 1,021 MB. Against `view`'s
0.028–0.037 return, demand still removes about 70% of the relight above
`FarAway`'s 0.0035. On `house`, which has little far tier, the fixes do not
change what is loaded. Runs: `target/bvw-demand/review.list`.

Rerun at `ba8205c`, after the second external review's fixes (rays from
a face on the declared edge tally the page beyond, `6d77380`; `mark_voxel`
in a declared-empty page, `5be58ee`; a cleared tally when demand
restarts, `736f08a`), demand arm only, two runs: GI geometry 2,456,320
bytes (1.5 KB more: pages past the declared edge are now requested),
return 0.0125 and 0.0109, turned 0.0137 and 0.0138, settled against
`base` 0.0123–0.0140, cadence p99 27.6 and 27.8 ms. The settled image is
0.6–1.0% brighter than `base` (display luminance ratio 1.006–1.010; the
first rerun's was 1.006–1.009). Runs: `target/bvw-demand/review2.list`.

Open: fill hints for the lab's sky would declare that open space empty in
one round (and also change how BVW spawns there); a `FarAway` plus demand
arm would separate the extra pages' effect on the settled image from the
unloading.

## Lab fixtures (2026-12-01)

The private host's five fixture scenes, ported to the lab with their cameras,
suns and fill hints, run as the `demand` profile (`docs/validation.md`). GI
`51d4ffe` with the lab's BVW connector, 2560x1440 offscreen, Apple M4,
defaults, one run per arm. The window arm loads every chunk within the
lab's ten-chunk spawning distance; a second window run gives its noise.
Pages are the most GI held. FLIP is against the window at the same time.

| Fixture | Pages: off / demand / window | FLIP at 5 s: off / demand / window repeat | At 30 s: demand / repeat |
| --- | --- | --- | --- |
| cliff, sun behind | 347 / 1,803 / 4,169 | 0.464 / 0.0058 / 0.0009 | 0.0015 / 0.0004 |
| cavern lit through shafts | 332 / 770 / 4,169 | 0.266 / 0.021 / 0.013 | 0.014 / 0.009 |
| canyon | 200 / 564 / 4,169 | 0.173 / 0.013 / 0.005 | 0.0049 / 0.0031 |
| spaghetti caves, lamps | 396 / 500 / 4,169 | 0.027 / 0.036 / 0.025 | 0.011 / 0.010 |
| narrow torus | 86 / 220 / 4,169 | 0.023 / 0.010 / 0.005 | 0.0046 / 0.0020 |

- **Demand closes nearly the whole gap where unseen geometry decides the
  light.** At 5 s it closes 99% of the off arm's gap to the reference on
  the cliff, 97% on the cavern and 95% on the canyon. That's more than on the
  private host at 5 s (98.8%, 80% and 76%). By 30 s the cavern and canyon
  are within 1.6 times the reference's own noise, and the cliff is at FLIP
  0.0015.
- **Without demand the cliff's shadow is missing,** so the ground in view is
  36% too bright. The cavern's floor reads 22% too bright: missing rock
  reads as sky.
- **It loads 14 to 43% of the window's pages** on those three, and 1.0 to
  1.9 MB of packed geometry against 3.0 to 3.9 MB.
- **The sealed fixtures differ from the private host's.** The lab's off arm
  keeps only chunks in view and two around the camera, not a 16-chunk window,
  so the torus reads 2% too bright without demand. Demand fixes that, with
  134 more pages. In the caves, demand's 104 extra pages leave the 5 s capture
  2% brighter and further from the reference than off. By 30 s both are
  within 1.4 times the reference's noise.

Raw runs: `target/gi-validation/demand-*` (untracked).
