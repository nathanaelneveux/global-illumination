# Geometry demand: belief about undeclared space (design, exploration)

Combines three parallel designs from 2026-11-26 (kept under
`target/demand-design/`):
- `feedback.md`: evidence from GI's rays.
- `knowledge.md`: a reach flood over known pages.
- `open.md`: belief about undeclared pages, by Fable 5.2.

It is written against GI `e3b4d1f` and a private host. Nothing here is
measured yet.

The fixture results here (cliff, cavern, canyon, caves, `terrain-gi`) come
from that host's harness. They can't be rerun from this repository. The
lab's results, such as `house` in the [demand design](../demand-design.md),
can.

## Why 0.2's demand loads without changing the picture

`VoxelGiDemand` ranks pages by distance from the cameras and along each
sun's shadow column, whatever the pages hold. On a private host's
`terrain-gi` fixture, the host loaded 4,841 chunks from that ranking and
GI's packed geometry doubled (3.4 to 7.4 MB), with no visible change in a
still view. The host's terrain classifier leaves only chunk rows −1..1
unproven, and those rows split about evenly:
- buried stone, which no light reaches;
- air, which no light hits;
- surface, mostly seen at grazing angles.

A load changes the light only if the page holds a surface that light
meets. The ranking should be:

> need = relevance (how much visible light passes the page)
>      × belief (how likely the page holds a surface)

Today GI has no state for belief, and it guesses about undeclared space
in four different places:

| Where | An undeclared page counts as |
|---|---|
| `demand.rs` | wanted if near a camera or a sun column |
| strict rays (`trace_domain_limited`) | unknown if `geometry_ahead`, else sky |
| display sun, far tier | air |
| the host's declarations | held air is never declared, so it looks unknown too |

The last row has a visible cost of its own. A strict ray that crosses held
but undeclared air, with geometry beyond it, is dropped as unknown. This
affects bounce across valleys and rooms, and sun at bounce points.

## Ownership (all three designs agree)

- **The host owns residency and proofs.** It loads what GI requests, in
  order. It declares what it holds, emptiness included. It evicts the
  lowest `need` first.
- **The scene owns knowledge and belief,** derived only from
  declarations.
- **Demand owns the ranking,** computed by a pure function on a worker.
- **The tracer only reads.**

The host never sees cameras, suns, radii or units. A `need` value is only
compared with other needs.

## Contract

```rust
// VoxelGiInput, additions
pub fn pages_empty(&mut self, min: IVec3, max: IVec3);   // known to hold nothing
pub fn pages_unknown(&mut self, min: IVec3, max: IVec3); // no longer vouched for

// VoxelGiDemand replaces 0.2's new/priority/pages/limit/cameras/suns
#[derive(Resource, Clone, Default)]
pub struct VoxelGiDemand(Arc<Ranking>);
impl VoxelGiDemand {
    pub fn generation(&self) -> u64;         // changes when requests change
    pub fn requests(&self) -> &[PageRequest]; // undeclared pages, most needed first
    pub fn need(&self, page: IVec3) -> f32;  // a declared page's share; 0 = unused
}
pub struct PageRequest { pub page: IVec3, pub need: f32 }
```

A host answers a request through ordinary declaration:
- `page_loaded` if the page holds anything;
- `pages_empty` if it doesn't, eagerly and by the box. A private host
  proves air for an 8³-chunk cell at a time.

Known-empty costs GI one bit per page, with no regions and no source
samples. That matters because GI publishes its whole scene on every
change. A and B instead declared air through `page_loaded`, which costs 8
regions per page.

## State: `PageKnowledge` (`world/knowledge.rs`)

GI's runtime owns it, and it changes only where declarations land:
- each scene build returns the faces of the pages it sampled, computed
  from the `PageVoxels` its worker already holds, and publication records
  them for pages still loaded;
- ingestion applies emptiness boxes and unloads.

Keeping it out of `TransportScene` means a knowledge-only change, such as
a box of empty space, needs no scene publication.
- **Per declared page:** two bits per face, recording whether the face's
  boundary slab holds air and whether it holds solid. A face is *open*
  (light crosses it), *crossed* (a surface leaves the page there) or
  *closed*.
- **Empty pages:** a bit mask, one per 8³-page cell.
- **`belief(page)`** returns one of:
  - `Geometry(faces)`: declared;
  - `Empty`: known empty, or declared as uniform air;
  - `Expected`: undeclared, with a declared neighbour whose shared face is
    crossed;
  - `Open`: anything else undeclared.

Belief follows from declarations alone, never from the camera, so it
cannot oscillate with the view.

## Ranking: `demand/rank.rs`

`fn rank(knowledge, basis) -> Ranking`. The basis holds:
- the cameras: position, forward, field of view, viewport share;
- the suns: direction and share;
- `cache_radius` and `reach`.

1. **Seeds.** Declared pages with an open face, weighted by their
   projected screen share inside a camera's view cone within `reach`, or
   a quarter of it (`BOUNCE`) within `cache_radius + 32` but out of view:
   those reach the picture only through bounce. Each camera's own page
   also seeds, at a probe's weight (the cold start).
2. **Portal flood.** Best-first from all seeds at once. The flood leaves a
   page only through an open face, and only radially away from the seed
   its front came from (a line-of-sight bound). It ends at `reach`, or
   where that seed's light falls below the floor. Buried pages are never
   entered. A page is settled once, so the flood only decides *what* light
   reaches. Need is summed afterwards over seed clusters (4³ pages), as
   `W · Ω` with `Ω = min(1, 32² / (π d²))`.

   | Belief | What the flood does |
   |---|---|
   | `Geometry` | adds to the page's `need`, continues |
   | `Empty` | continues |
   | `Expected` | requests it and stops |
   | `Open` | continues at ×0.9 per page; probed within `cache_radius + 32` of a camera |

3. **Sun columns.** For each seed page and sun, walk pages toward the sun
   up to 768 voxels. The walk ends at a uniform solid page. An `Expected`
   page is requested and ends the walk. An `Open` page becomes a *probe*
   request at a 0.05 weight, ranked last. Probes find casters that have no
   surface connection to anything declared.
4. **Requests** are undeclared pages with `need ≥ 1e-4`, sorted and capped
   at 1,024. Declared pages keep their need down to a quarter of that, for
   hysteresis.

**Cadence.** `track_cameras` compares a quantized basis (camera page,
forward to about 10°, sun to about 1°) and the knowledge stamp. On a
change, with no ranking already in flight, it spawns one. It publishes the
result only when it differs. There is no GPU work and no per-frame page
work.

## Staging

1. **Prototype on this branch:** belief, ranking and contract. The tracer
   is unchanged, so light changes only through geometry that gets loaded.
2. **Unknown rule, measured separately.** `Expected` pages become sentinel
   directory entries, and strict rays that reach one are excluded. Every
   other missing region is crossed as air, and `geometry_ahead` is deleted.
   This fixes the held-air exclusion and the sky leaking through expected
   rock. It must not ship before hosts declare emptiness.
3. **Ray evidence (design A),** if the seeds waste loads. A GPU tally of
   rays per page replaces the solid-angle seed weights, behind the same
   contract.

## Risks

- **The prior only follows surfaces.** Asteroid and ship shadows have no
  surface path to anything declared. Only probes, or coarse declarations
  the host makes (`PageSample::coarse`), find them.
- **Seeds ignore occlusion.** A frustum page behind a hill seeds requests
  behind that hill, bounded only by reach and the need floor.
- **Flat `terrain-gi` may not discriminate.** Verification needs fixtures
  where offscreen geometry decides the picture.

## Verification

- **GI unit tests:**
  - buried pages are never requested;
  - above flat ground the page is `Open`, beside it `Expected`;
  - a cave requests its unseen walls;
  - a sun column stops at rock and probes open air last;
  - a dig requests what lies behind the wall;
  - two cameras form a union;
  - a teleport bumps the generation.
- **Private host:** GI on a path patch, with the host's adapter on a
  branch. Pair `sphere` (the host with GI 0.2) against `belief` on:
  - `terrain-gi`: chunks generated, packed geometry, accounted MB, p99,
    FLIP;
  - `terrain-gi-turn`: `recovery_s` and a turn-back.

  Then compare on fixtures that put geometry offscreen: a low sun behind
  the camera, a valley, tunnels.
- **Material improvement:** `belief` keeps at least 90% of `sphere`'s gain
  with at most 25% of its generated chunks, and p99 stays within paired
  noise. A fixture where `sphere` gains nothing over no demand doesn't
  discriminate between them and is replaced.

## Results on a private host (2026-11-27)

An experimental branch of the host follows these requests and declares
held air empty. It was run against GI 0.2's demand on four scenes where
geometry the camera does not see decides its light. The reference loads
the whole view window. Each capture is scored by FLIP mean against that
reference, and a repeat of the reference sets the noise. Loads are chunks
the host loaded for demand.

| Scene | Loads, 0.2 / new | FLIP mean to reference: none / 0.2 / new |
|---|---|---|
| cliff behind the camera, sun behind it | 6,381 / 1,568 | 0.51 / 0.0006 / 0.0007 |
| cavern lit through shafts | 3,953 / 137 | 0.31 / 0.005 / 0.006 |
| canyon | 4,233 / 142 | 0.009 / 0.005 / 0.005 |
| spaghetti caves with lamps | 5,735 / 1,580 | 0.010 / 0.009 / 0.010 |

- **What demand fixes.** Without it, the cliff's shadow is missing and sky
  leaks into the sealed cavern. The new demand matches the reference there
  with a quarter and a thirtieth of 0.2's loads.
- **Where it changes nothing.** The canyon and the caves look the same with
  no demand. Their light depends on what is already in view or kept loaded
  near the player.
- **Cost.** On `terrain-gi` the host loads 1,578 chunks for demand instead
  of 4,841, with captures unchanged. The host's memory roughly halves on
  every scene, and frame times are unchanged.
