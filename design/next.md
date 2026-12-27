# State and what's next (2026-12-27)

Where rwarp stands as 0.5.5 is prepared, and what to pick up. The
long-term framing is in #52 and on the roadmap board
(<https://github.com/orgs/hypertidy/projects/1>). The open decisions,
with options and figures, are in [decisions.md](decisions.md).
This file is a snapshot, so replace it rather than append to it.

## Released

| crate | version | date | what |
|---|---|---|---|
| rwarp | 0.5.5 | prepared 2026-12-27, not yet published | `CartesianPair` and `CartesianTurn`, vectors over a pole |
| rwarp | 0.5.4 | 2026-12-24 | `warp_pair_par` and `TurnField::approx_par`, vectors on threads |
| rwarp | 0.5.3 | 2026-12-24 | `TurnField::approx`, the turn interpolated to a given error |
| rwarp | 0.5.2 | 2026-12-23 | `warp_pair` at a destination offset fixed; `TurnField::window` |
| rwarp | 0.5.1 | 2026-12-23 | vector fields, view plans, polygon meshes, second order, adaptive footprints (see the changelog) |
| rwarp | 0.5.0 | 2026-11-18 | `MeshSet` and NEMO's halos, world-coordinate measure for curvilinear sources, threads (#99; see the changelog) |
| rwarp | 0.4.1 | 2026-11-16 | `QuadMesh::burn_par`, `Rectilinear::burn_par` (#59, #63) |
| rwarp | 0.4.0 | 2026-11-12 | controlledburn 0.3.1 (breaking for rwarp: its types are in rwarp's API); N6 recorded |
| rwarp | 0.3.3 | 2026-11-12 | antimeridian split reads two edge windows, not the whole width; `merge_tile` |
| controlledburn | 0.3.3 | 2026-11-19 | `CoverageWindow::set_moments` (first moments, for second order); burns the same as 0.3.2 |
| controlledburn | 0.3.2 | 2026-11-12 | `burn_wkb_par`; burns the same as 0.3.1 |
| controlledburn | 0.3.1 | 2026-11-12 | `relate_cells` (0.3.0: `burn_par`, `burn_window`, `merge_parts`, `f32` edges kept) |
| bigcurve (crate) | 0.3.0 | 2026-11-04 | |

`v0.4.0` (on `6a4c337`) and `v0.4.1` (on `e4c3e49`) were tagged on
2026-11-16, each on the commit its crate was published from; `v0.5.0`
(on `67eb7c4`, #99's merge) on 2026-11-18; `v0.5.1` (on
`bffe266`, #122's merge) and `v0.5.2` (on `696f2c1`,
#126's merge) on 2026-12-23; `v0.5.3` (on `9935015`, #129's merge)
and `v0.5.4` (on `b66f917`, #133's merge) on 2026-12-24. `v0.5.5` goes on the
commit 0.5.5 is published from.

## Since 0.5.0

By the changelog's 0.5.1 to 0.5.5 sections:

- **Curvilinear stage 5 (#38, closed 2026-11-18)**, 5a and 5b in
  `curvilinear-frontend.md`: `Footprint::Adaptive` and
  `WeightOptions::refine_tolerance`, the exact footprint's edges refined
  by bigcurve (#103), and `burn_from` on a `QuadMesh` or `Rectilinear`
  for polygons in another CRS (#104).
- **Conservative stage 5 (#39, closed 2026-11-18)**, section 7 of
  `conservative.md`: `mesh::PolyMesh`, a mesh of polygons (ICON, MPAS,
  UGRID, ESMF meshes), and conservative weights between it and a grid
  both ways, `weights_onto` and `weights_to` (#106); great-circle edges,
  `with_great_circles`, edges cut at the equator and nodes on the poles
  taken along their meridians (#107); grids with world cells on the other
  side, geolocation arrays, a `QuadMesh` or a `MeshSet`, through the
  exact footprint's world-cell measure factored out as `WorldCells`
  (#108); and threads, `weights_onto_par` and `weights_to_par`, bit for
  bit (#109). Checked against ESMF (Cartesian to 6e-14; spherical, the
  faces' areas to 8e-8) and against closed forms, clipping and burns.
- **Conservative stage 6 (#40)**, section 8 of `conservative.md`: second
  order from grids (#113), world-cell grids and onto meshes (#114), and a
  `PolyMesh`'s faces (#115); a limiter and ESMF's spherical fixtures
  (#116); the grid's period, so a global grid's seam is as good as
  elsewhere (#118).
- **Decisions** N2, N5 and C1 to C4 recorded (#111), and N5's snapping
  built (#112).
- **View plans**: `rwarp::view` (#117), which chunks at which level a view
  needs.
- **Vector fields**: `rwarp::turn` (#119), `TurnField` and `warp_pair`,
  with pixels on the longitude seam and nodata per band fixed (#120),
  `TurnField::window` for a destination offset (#125, in 0.5.2),
  `TurnField::approx` (#128, in 0.5.3), and both steps on threads (#132,
  in 0.5.4). `CartesianPair` and `CartesianTurn` resample the arrows as
  three-dimensional vectors, for a lon/lat source up to and over a pole
  (#135, in 0.5.5).
- **rwarp-r**: `plan_windows()`, and `antimeridian.md` (#121). It moved
  to rwarp 0.5.1 on 2026-12-23, which brings #76's fix (#123), then to
  0.5.2, 0.5.3 and 0.5.4. Vector fields: `warp_pair()` for one window (#124),
  `warp_exec(frame = )` for a plan (#127), and `turn_error` for both,
  the interpolated turn: 0.01 degrees by default, 0 for exact (#130).
  `threads` for `warp_exec()` and `warp_buffer()` (#131): R reads on the calling
  thread while the others warp (`rwarp-r/src/rust/src/chunks.rs`). Then
  for `warp_pair()`, and for the vectors of one chunk in
  `warp_exec(frame = )`, in strips of 64 rows so the values don't depend
  on the threads.
- **#76** fixed (#101): with `split_antimeridian`, a full-width window
  with no jump takes GDAL's fill ratio split again.

## Open

- **Left out of stage 4** (#37's closing comment), each an issue if
  wanted: TempestRemap on the tripolar grid (ESMF was run there;
  TempestRemap is an oracle only for regular grids), and cheaper libproj
  copies for the threads (`proj_clone`, which the `proj` crate doesn't
  expose).
- **Left out of stage 5** (#38's closing comment), each an issue if
  wanted: great-circle polygon edges for `burn_from` (close to #41), a
  tolerance in cells rather than world units, and bilinear cells
  through bigcurve.
- **Left out of conservative stage 5** (#39): mesh to mesh (polygon
  overlay, out of scope as the issue says); and a grid's own cells as
  great circles, ESMF's lon/lat cells (rwarp's are bounded by parallels,
  so the spherical maps against ESMF differ by those cells, `S` to
  3.8e-3 at 5 degrees; see #41). Reading UGRID, MPAS and ICON files is
  wxylib's.

## Next, in order

1. **Vectors over a pole in rwarp-r**: `CartesianPair` for `warp_pair()`
   and `warp_exec(frame = "world")` from a lon/lat source, once 0.5.5 is
   published.
2. **`Weights::apply`'s `FracArea` running mean** with a folded table's
   negative weights: off by up to 0.14 in a few cells
   (`conservative.md` section 8). `apply_second_order` and `DestArea`
   aren't affected.
3. **Second order near the poles**, where ESMF's three-dimensional method
   is 1.6 times closer from a geodesic mesh.
4. **Decisions**: none waiting. N2, N5 and C1 to C4 were decided on
   2026-11-19 (#111). N5 (#47) is built, and adaptive predicates weren't
   needed (see N5 in decisions.md).
5. **The rest of controlledburn 0.3**: `burn_window` could replace
   `Cutline::burn_window` (check the records are identical first) and
   split one large geometry into tiles for `burn_par`; `relate_cells`
   finds cells a polygon only touches.

## Parked

- **Speed against GDAL** ([speed.md](speed.md), measured 2026-11-06): with
  the data in memory the kernels were 1.5 to 3 times slower than GDAL's
  with the same output, lanczos up to 5.4. Profile first.
- **CRAN for rwarp-r** (#42): not being targeted for now (2026-11-12).
  The build layout is ready (#32): vendored crates, an offline build,
  and a PROJ >= 9.6.2 configure check. The Windows result from
  win-builder was never reviewed.
- **Upstreaming the GDAL findings** (#34): parked until the PSC business
  settles.
- **Great-circle cell edges** (#41): a `PolyMesh`'s faces can be great
  circles (#107). A grid's own cells as great circles (ESMF's) would need
  curved source cells, a separate engine from controlledburn's
  (`conservative.md` 5.2).
- **garry** (Hugh Graham's belian-earth/garry): the MUR demo is merged
  in wxylib/refharvest (`demo/garry-mur`, PR #6). Running the garry
  steps needs garry 0.2.0. The issue for garry is drafted and not
  posted. One finding belongs to refharvest's COG stage (its issue #5):
  MUR rewrites recent days, so a refs table goes stale unless it
  records each object's ETag or size.

## Gotchas

- proj-sys 0.27 needs a system PROJ >= 9.6.2. Below that it silently
  builds a bundled static PROJ, which leaves sqlite3 symbols undefined.
  rwarp-r's CI runs in `ghcr.io/hypertidy/gdal-r-python-extras-rust`
  for that reason.
- R-CMD-check only runs for changes under `rwarp-r/`. A crate release
  that rwarp-r depends on doesn't trigger it, so rerun it by hand.
- Moving rwarp-r to a new rwarp: change `rwarp-r/src/rust/Cargo.toml`,
  run `cargo update -p rwarp` there, and commit the lock with it (the
  lock and the manifest must move together, or `vendor.sh` fails). To
  install it locally, run `tools/vendor.sh` first, and remove a stale
  `src/vendor` left by a failed build: the build uses that directory
  before the tarball.
- Main's version leads the release. After publishing, the next
  unreleased version and its changelog section go in with the next PR.
