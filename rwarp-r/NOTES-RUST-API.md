# Notes on rwarp Rust API compatibility

`src/rust/src/lib.rs` builds against rwarp 0.5.4. It uses
`transform::GenImgProjTransformer`, `transform::transform_grid`,
`approx::ApproxTransformer`, `plan::ChunkPlanner`, `plan::ChunkOptions`,
`plan::merge_tile`, `crs::ProjBackend`, `crs::is_geographic_degrees`,
`warp::warp` (for `warp_exec()`), `warp::warp_par` (for `warp_buffer()`),
`warp::warp_to` and the
deprecated `warp::warp_resample` (for the deprecated R `warp_resample()`). None of
these changed in rwarp 0.4 or 0.5. 0.4's changes are in the mesh and weights API
(controlledburn's types); 0.5's are in the mesh module, the exact footprint and
new functions on several threads, with `warp()`'s rows reorganised for the
threads and its values the same bit for bit. Of these the package uses only
`warp_par`. `warp_exec()` has its own threads (`src/rust/src/chunks.rs`), as
`plan::warp_chunks_par` needs every chunk's source read first: the calling thread
reads through R while the others warp. An R error in `read_fn` is returned, not
jumped, past the threads.
`warp_pair()` uses `turn::warp_pair_par` and `turn::TurnField::approx_par`, new in
0.5.4: the turn for `dst_off`, interpolated to `turn_error` degrees (0 is exact).
`warp_exec(frame = )` uses `turn::warp_pair` and `turn::TurnField::approx` in its
own threads. An interpolated turn depends on the window it is made for, so each
chunk is turned in strips of 64 rows from its first, on one thread too, and the
values don't depend on `threads`. They can differ from `warp_pair()`'s for the
same window, within `turn_error`.
0.5.1 changes plans with `split_antimeridian` and a fill ratio, for a source
the target covers whole with no jump in it (#76); its other changes are new
modules and functions. The package's earlier tests pass unchanged on 0.5.1.

## proj-sys version

`crs_describe()` calls `proj-sys` directly, for `proj_as_wkt`,
`proj_as_proj_string` and `proj_as_projjson`.  Only one `proj-sys` can be in the
dependency graph, so its version must be the one rwarp uses (0.27).  rwarp turns
on `proj`'s `pkg_config` feature, so rwarp links the system PROJ that
`pkg-config` finds, the same one GDAL should be using.
