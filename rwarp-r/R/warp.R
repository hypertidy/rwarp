#' Map destination pixel centres to fractional source pixel coordinates
#'
#' Implements GDAL's `GenImgProjTransform`: for every cell centre of the
#' destination grid, compute the corresponding fractional (sub-pixel) position
#' in the source raster via the three-step pipeline
#' `dst pixel -> dst geo -> PROJ -> src geo -> src pixel`.
#'
#' This is the low-level building block used by [warp_plan()] and
#' [warp_resample()].  It is exposed here so you can inspect the coordinate
#' mapping directly — useful for debugging CRS strings, checking extent
#' coverage, and understanding fill ratios.
#'
#' @param src_crs CRS of the source raster (WKT, EPSG code, PROJ string with
#'   `+type=crs`, ...).
#' @param src_gt Geotransform of the source raster: a 6-element numeric vector
#'   `c(xmin, xres, 0, ymax, 0, -yres)` (north-up convention, as returned by
#'   `GDALRaster$getGeoTransform()` or `vaster::extent_dim_to_gt()`).
#' @param dst_crs CRS of the destination raster.
#' @param dst_gt Geotransform of the destination raster.
#' @param dst_dim `c(ncol, nrow)` of the destination grid: whole numbers,
#'   integer or double.
#'
#' @return A list with numeric vectors `src_x` and `src_y` of length
#'   `prod(dst_dim)`, in row-major order.  `NA` where the destination point
#'   transforms to outside the PROJ domain or behind the horizon.
#'
#' @seealso [warp_plan()], [warp_resample()]
#' @export
#' @examples
#' ## a global 0.1 degree source and a 256 x 256 Web Mercator grid
#' src_gt <- c(-180, 0.1, 0, 90, 0, -0.1)
#' w      <- 20037508.34
#' dst_gt <- c(-w, 2 * w / 256, 0, w, 0, -2 * w / 256)
#'
#' coords <- pixel_transform(
#'   src_crs = "EPSG:4326", src_gt = src_gt,
#'   dst_crs = "EPSG:3857", dst_gt = dst_gt,
#'   dst_dim = c(256L, 256L)
#' )
#' # Proportion of destination pixels with valid source coordinates
#' mean(!is.na(coords$src_x))
#' # the source row each destination row samples: Mercator stretches the
#' # poles, so rows near the top and bottom sample far apart in latitude
#' plot(coords$src_y[seq(1, by = 256, length.out = 256)], type = "l",
#'      xlab = "destination row", ylab = "source row")
pixel_transform <- function(src_crs, src_gt, dst_crs, dst_gt, dst_dim) {
  stopifnot(
    is.character(src_crs), length(src_crs) == 1L,
    is.numeric(src_gt),    length(src_gt)  == 6L,
    is.character(dst_crs), length(dst_crs) == 1L,
    is.numeric(dst_gt),    length(dst_gt)  == 6L
  )
  dst_dim <- whole2(dst_dim, "dst_dim")
  .Call(wrap__pixel_transform, src_crs, src_gt, dst_crs, dst_gt, dst_dim)
}

## two whole numbers (a size or an offset), as integer: GDAL bindings give
## raster sizes as doubles
whole2 <- function(x, name) {
  if (!is.numeric(x) || length(x) != 2L || anyNA(x) || any(x < 0) ||
      any(x != round(x)) || any(x > .Machine$integer.max)) {
    stop("`", name, "` must be two whole numbers, not negative", call. = FALSE)
  }
  as.integer(x)
}

## does a nodata argument mean a mask: FALSE/NULL no, TRUE or any value yes
has_nodata <- function(x) !is.null(x) && !isFALSE(x)

#' Plan the source windows needed for a destination raster window
#'
#' Computes all source windows required to fill a destination grid window,
#' accounting for antimeridian splits and minimum fill ratios.  The returned
#' plan can be inspected before any I/O is performed, and the execution step
#' [warp_exec()] accepts any read function — GDAL, byte-ref COG tiles, Zarr,
#' etc.
#'
#' @param src_crs,src_gt,src_dim CRS, geotransform, and `c(ncol, nrow)` of the
#'   source raster.
#' @param dst_crs,dst_gt CRS and geotransform of the destination raster.
#' @param dst_off `c(col_off, row_off)` origin of the destination window
#'   (0-based).  Default `c(0L, 0L)`.
#' @param dst_size `c(ncol, nrow)` of the destination window.  Sizes and
#'   offsets are whole numbers, integer or double (as
#'   `GDALRaster$getRasterXSize()` gives them).
#' @param resample_padding Extra source pixels added to every side of each
#'   source window (gdalwarp's `-wo SOURCE_EXTRA`).  `NULL` (the default) is
#'   gdalwarp's rule: none, or 10 when a sample point fails to transform.
#'   The kernel's own radius is always added, from `resample`.
#' @param min_fill_ratio Split a chunk with fill above 0 and below this
#'   fraction.  Default `0` (never split on fill).
#' @param min_dst_size Only split a chunk with a side longer than this, in
#'   pixels.  Default `1L`.
#' @param resample Resampling method the plan is for: one of `"near"`,
#'   `"bilinear"`, `"cubic"`, `"cubicspline"`, `"lanczos"`, `"average"`,
#'   `"mode"`, `"min"`, `"max"`, `"med"`, `"rms"` (gdalwarp's `-r` names).
#'   Source windows are padded by the kernel's radius, times the kernel
#'   scale when downsampling.  [warp_exec()] uses it by default.
#' @param scaling How the kernel is widened when downsampling:
#'   `"widen"` (gdalwarp's default: by the destination/source scale,
#'   estimated per chunk), `"point"` (never: gdalwarp
#'   `-wo XSCALE=1 -wo YSCALE=1`) or `"fixed"` (by `scale`, as gdalwarp
#'   `-wo XSCALE= -wo YSCALE=`).
#' @param scale With `scaling = "fixed"`, `c(x, y)`: destination pixels per
#'   source pixel (below 1 is downsampling).
#' @param split_antimeridian When a chunk's source window spans the whole
#'   source width (gdalwarp's 90% rule, as when the destination crosses the
#'   antimeridian of a global longitude/latitude source), split the chunk
#'   where source x jumps, into compact windows either side. That reads the
#'   two edges of the source instead of a full-width strip (the few columns
#'   at the jump read a small window at each edge). gdalwarp does not split.
#'   Default `TRUE`; `FALSE` is gdalwarp's plan.
#' @param nbands,working_type The number of bands and the data type the warp
#'   works in (gdalwarp's `-wt`; by default GDAL takes the widest of the
#'   source and destination types): one of `"Byte"`, `"Int8"`, `"UInt16"`,
#'   `"Int16"`, `"UInt32"`, `"Int32"`, `"UInt64"`, `"Int64"`, `"Float16"`,
#'   `"Float32"`, `"Float64"`.  With `src_nodata`, `dst_nodata` and
#'   `memory_limit` they set how much working memory a chunk takes, as
#'   gdalwarp counts it, and so where the destination splits.  Default `1L`
#'   and `"Byte"`.  [warp_exec()] takes `nbands` from the plan by default.
#' @param src_nodata,dst_nodata Whether the source and destination have
#'   nodata, which gives each band a validity mask in the working memory:
#'   `TRUE` or `FALSE`, or the value given to [warp_exec()] (`NULL` is none,
#'   any value is nodata).  `dst_nodata` defaults to `src_nodata`, as gdalwarp
#'   gives the destination the source's nodata.  Default `FALSE`.
#' @param memory_limit Working memory a chunk may take before it is split,
#'   in MB (gdalwarp's `-wm`).  Default `64`.
#' @param scale_origin Where each chunk's kernel scale is estimated:
#'   `"chunk"` (the default) over the chunk itself, `"output"` as gdalwarp
#'   does, over a window of the chunk's size at the destination's top-left
#'   corner.  It matters only when the destination splits.
#'
#' @section Planning as gdalwarp does:
#' The chunks matter to the output, not only to memory: with `scaling =
#' "widen"` each chunk widens the kernel by its own estimate.  To get
#' gdalwarp's chunks, and so its values, describe the warp as gdalwarp sees
#' it and use its rules: `nbands`, `working_type`, `src_nodata` and
#' `memory_limit` as for the gdalwarp call, `min_fill_ratio = 0.5`,
#' `min_dst_size = 100L`, `scale_origin = "output"` and
#' `split_antimeridian = FALSE`.  The defaults instead plan for one byte per
#' pixel, never split on fill ratio and estimate each chunk's scale over the
#' chunk.
#'
#' @return A list holding one chunk list, itself a list of chunk objects with
#'   fields:
#'   `dst_xoff`, `dst_yoff`, `dst_xsize`, `dst_ysize`,
#'   `src_xoff`, `src_yoff`, `src_xsize`, `src_ysize`,
#'   `fill_ratio`, `scale_x`, `scale_y` (the kernel scale for the chunk).
#'   Attributes `src_dim`, `dst_off`, `dst_size`, `nbands`, `resample` and
#'   `scaling` record what it was planned for.
#'
#'   `fill_ratio` is GDAL's: the area of the source window (whole pixels,
#'   clamped to the source) over the area of the unrounded extent the
#'   destination needs, both padded for the kernel. A low value means much of
#'   that extent lies outside the source. It can be a little above 1, because
#'   the window is rounded out to whole pixels, and further above 1 when GDAL's
#'   rule takes the whole source width or height for a window that needs more
#'   than 90% of it (1.06 for a whole-world Mercator destination from a global
#'   longitude/latitude source, which needs 170 of 180 degrees of latitude).
#'   Returns `NULL` when no valid chunks are found (source does not overlap
#'   the destination window).
#'
#' @seealso [warp_exec()], [warp_resample()]
#' @export
#' @examples
#' ## a global 0.01 degree source onto one 512 x 512 Web Mercator tile:
#' ## geometry only, nothing is read
#' src_gt <- c(-180, 0.01, 0, 90, 0, -0.01)
#' w      <- 20037508.34
#' dst_gt <- c(-w, 2 * w / 512, 0, w, 0, -2 * w / 512)
#'
#' plan <- warp_plan(
#'   src_crs  = "EPSG:4326",
#'   src_gt   = src_gt,
#'   src_dim  = c(36000L, 18000L),
#'   dst_crs  = "EPSG:3857",
#'   dst_gt   = dst_gt,
#'   dst_size = c(512L, 512L)
#' )
#' length(plan[[1]])          # chunks
#' str(plan[[1]][[1]])        # source window, fill ratio, kernel scale
#'
#' ## as gdalwarp would plan it for three Float32 bands with nodata
#' plan_g <- warp_plan("EPSG:4326", src_gt, c(36000L, 18000L), "EPSG:3857",
#'                     dst_gt, dst_size = c(512L, 512L), nbands = 3L,
#'                     working_type = "Float32", src_nodata = TRUE,
#'                     min_fill_ratio = 0.5, min_dst_size = 100L,
#'                     scale_origin = "output", split_antimeridian = FALSE)
#' length(plan_g[[1]])
warp_plan <- function(
    src_crs, src_gt, src_dim,
    dst_crs, dst_gt,
    dst_off  = c(0L, 0L),
    dst_size,
    resample_padding = NULL,
    min_fill_ratio   = 0,
    min_dst_size     = 1L,
    resample         = "near",
    scaling          = c("widen", "point", "fixed"),
    scale            = NULL,
    split_antimeridian = TRUE,
    nbands           = 1L,
    working_type     = "Byte",
    src_nodata       = FALSE,
    dst_nodata       = src_nodata,
    memory_limit     = 64,
    scale_origin     = c("chunk", "output")) {
  resample <- match.arg(resample, c("near", "bilinear", "cubic", "cubicspline", "lanczos", "average", "mode", "min", "max", "med", "rms"))
  scaling  <- match.arg(scaling)
  working_type <- match.arg(working_type, c("Byte", "UInt8", "Int8", "UInt16", "Int16",
                                            "UInt32", "Int32", "UInt64", "Int64",
                                            "Float16", "Float32", "Float64"))
  scale_origin <- match.arg(scale_origin)
  src_dim  <- whole2(src_dim, "src_dim")
  dst_off  <- whole2(dst_off, "dst_off")
  dst_size <- whole2(dst_size, "dst_size")
  if (!is.numeric(nbands) || length(nbands) != 1L || is.na(nbands) ||
      nbands < 1 || nbands != round(nbands)) {
    stop("`nbands` must be a whole number, 1 or more", call. = FALSE)
  }
  nbands <- as.integer(nbands)
  if (!is.numeric(memory_limit) || length(memory_limit) != 1L ||
      !is.finite(memory_limit) || memory_limit <= 0) {
    stop("`memory_limit` must be a positive number of MB", call. = FALSE)
  }
  if (scaling == "fixed" && (is.null(scale) || length(scale) != 2L)) {
    stop("scaling = \"fixed\" needs scale = c(x, y)")
  }
  stopifnot(
    is.character(src_crs), length(src_crs) == 1L,
    is.numeric(src_gt),    length(src_gt)  == 6L,
    is.character(dst_crs), length(dst_crs) == 1L,
    is.numeric(dst_gt),    length(dst_gt)  == 6L
  )
  plan <- .Call(wrap__warp_plan,
    src_crs, src_gt, src_dim,
    dst_crs, dst_gt,
    dst_off, dst_size,
    if (is.null(resample_padding)) -1L else as.integer(resample_padding),
    as.double(min_fill_ratio),
    as.integer(min_dst_size),
    resample, scaling, as.double(if (is.null(scale)) numeric(0) else scale),
    isTRUE(split_antimeridian),
    nbands, working_type, has_nodata(src_nodata), has_nodata(dst_nodata),
    as.double(memory_limit) * 1024 * 1024, scale_origin
  )
  ## NULL (no chunk reads source) stays NULL, as before
  if (is.null(plan)) return(NULL)
  attr(plan, "src_dim")  <- src_dim
  attr(plan, "dst_off")  <- dst_off
  attr(plan, "dst_size") <- dst_size
  attr(plan, "nbands")   <- nbands
  attr(plan, "resample") <- resample
  attr(plan, "scaling")  <- scaling
  plan
}

#' Execute a warp plan using a user-supplied read function
#'
#' Runs the chunk plan returned by [warp_plan()]: reads each chunk's source
#' window with `read_fn`, warps it with rwarp's kernels, and places it in the
#' output.  The loop runs in Rust and calls `read_fn` once per chunk.
#'
#' The data type follows what `read_fn` returns: an integer vector warps as
#' 32-bit integers, a double vector as 64-bit floats, a raw vector as bytes.
#' The output is the same type.
#'
#' With `threads` above 1, chunks are warped while the next ones are read, and
#' a large chunk is warped by several threads at once.  `read_fn` is still
#' called for one chunk at a time, in the plan's order, as R runs on one
#' thread, and up to `threads` source windows are held in memory.  Each thread
#' sets up its own coordinate transformation, so a small warp gains nothing.
#' With `frame`, a chunk's vectors are warped by one thread unless
#' `turn_error = 0`, so threads help a plan of many chunks.
#'
#' @param plan Chunk plan as returned by [warp_plan()].  A chunk without
#'   `scale_x`/`scale_y` (a plan made by hand) uses a kernel scale of 1.
#' @param read_fn A function `f(xoff, yoff, xsize, ysize)` returning the
#'   source window as one vector of length `xsize * ysize * nbands`: each band
#'   row-major (as `GDALRaster$read()` gives it), bands one after another.
#'   Integer, double or raw.  Can call GDAL, a byte-ref tile reader, a Zarr
#'   chunk fetcher, or anything else.  It is called once per chunk, in turn;
#'   for a remote source, fetch every chunk's window at once first (see
#'   [plan_windows()]) and answer `read_fn` from what was fetched, so the
#'   requests overlap instead of queueing.
#' @param src_crs,src_gt Source CRS and geotransform (as passed to
#'   [warp_plan()]).
#' @param dst_crs,dst_gt Destination CRS and geotransform of the full grid
#'   (as passed to [warp_plan()]).
#' @param dst_size Integer `c(ncol, nrow)` of the planned window.  Default:
#'   the plan's.
#' @param nbands Number of bands `read_fn` returns.  Default: the plan's
#'   `nbands` (see [warp_plan()]), or `1L`.
#' @param resample Resampling method (see [warp_plan()]).  Default: the
#'   method the plan was made for.  Planning for one method and warping with
#'   a wider one can clip kernels at window edges.
#' @param src_nodata Source nodata, one value or one per band.  `NA` (the
#'   default) means R's `NA` for integer data; NaN is always nodata in double
#'   data; raw has none.  `NULL` for none.
#' @param dst_nodata Value written where no source contributes, one value or
#'   one per band.  `NA` (the default) writes `NA` for integer data, `NaN`
#'   for double (`is.na()` is `TRUE` for both) and 0 for raw.  `NULL` writes
#'   0.
#' @param band_nodata How nodata works across bands (gdalwarp
#'   `UNIFIED_SRC_NODATA`): `"partial"` (gdalwarp's default), `"unified"`, or
#'   `"per_band"`.
#' @param mask_band A band (1-based) whose zeros mark source pixels invalid,
#'   such as an alpha band.  `NULL` for none.
#' @param mode_ties For `resample = "mode"`, how ties break: `"first"`,
#'   `"min"` or `"max"` (gdalwarp `-wo MODE_TIES=`).
#' @param max_error Approx-transformer pixel error bound.  Default `0.125`
#'   (gdalwarp's `-et`).
#' @param output `"array"` (default): a matrix `c(nrow, ncol)` for one band,
#'   an array `c(nrow, ncol, nbands)` for more.  `"nara"`: a `nativeRaster`
#'   for raw data of 1 (grey), 3 (RGB) or 4 (RGBA) bands, ready for
#'   `plot()`, `grid::grid.raster()` or `png::writePNG()`.  Without an alpha
#'   band, pixels whose bands all equal `dst_nodata` are transparent.
#' @param verbose Print a line per chunk.  Default `FALSE`.
#' @param nodata Deprecated: sets both `src_nodata` and `dst_nodata`.
#' @param frame For a vector field (currents, wind): what its two bands, `u`
#'   then `v`, are along on the source, `"world"` or `"index"` as for
#'   [warp_pair()].  Each arrow is then turned into the destination's frame, as
#'   `warp_pair()` does, chunk by chunk.  `nbands` is 2, `band_nodata` isn't
#'   used (a vector missing either component is missing in both), and
#'   `resample` must be one `warp_pair()` takes.  `NULL` (the default) warps
#'   the bands as scalars.
#' @param turn_error With `frame`: about how far each arrow's direction may be
#'   from exact, in degrees, as for [warp_pair()].  Default `0.01`; `0` is
#'   exact, and slower.
#' @param threads How many threads warp, `1` by default; `0` is every one
#'   available.  The result is the same whatever it is.
#'
#' @return See `output`.  The matrix/array is in standard R orientation
#'   (row 1 at the top).
#'
#' @seealso [warp_plan()], [warp_buffer()], [warp_pair()]
#' @export
#' @examples
#' ## a smooth global field held in memory, warped to south polar
#' ## stereographic: read_fn returns any window of it, row-major
#' src_gt <- c(-180, 1, 0, 90, 0, -1)
#' lon <- seq(-179.5, 179.5)
#' lat <- seq(89.5, -89.5)
#' z <- outer(lat, lon, function(la, lo)
#'   cos(la * pi / 180) * (1 + 0.3 * sin(3 * lo * pi / 180)))
#' read_fn <- function(xoff, yoff, xsize, ysize) {
#'   as.vector(t(z[yoff + seq_len(ysize), xoff + seq_len(xsize), drop = FALSE]))
#' }
#'
#' dst_gt <- c(-5e6, 50000, 0, 5e6, 0, -50000)
#' plan <- warp_plan("EPSG:4326", src_gt, c(360L, 180L), "EPSG:3031", dst_gt,
#'                   dst_size = c(200L, 200L), resample = "bilinear")
#' x <- warp_exec(plan, read_fn, "EPSG:4326", src_gt, "EPSG:3031", dst_gt)
#' image(t(x[nrow(x):1, ]), asp = 1, axes = FALSE, col = hcl.colors(64))
#'
#' \dontrun{
#' ## a remote COG, read with gdalraster
#' library(gdalraster)
#' library(vaster)
#'
#' ## Sentinel-2 Band 4 COG
#' url <- paste0(
#'   "/vsicurl/https://e84-earth-search-sentinel-data.s3.us-west-2.",
#'   "amazonaws.com/sentinel-2-c1-l2a/55/G/CM/2026/2/",
#'   "S2C_T55GCM_20260227T000650_L2A/B04.tif"
#' )
#' ds <- new(GDALRaster, url, read_only = TRUE)
#'
#' src_crs <- ds$getProjectionRef()
#' src_gt  <- ds$getGeoTransform()
#' src_dim <- c(ds$getRasterXSize(), ds$getRasterYSize())
#'
#' dst_crs  <- "EPSG:4326"
#' dst_ext  <- reproj::reproj_extent(ds$bbox()[c(1,3,2,4)], "EPSG:4326", source = src_crs)
#' dst_dim  <- c(512L, 512L)
#' dst_gt   <- extent_dim_to_gt(dst_ext, dst_dim)
#'
#' read_fn <- function(xoff, yoff, xsize, ysize) {
#'   as.integer(ds$read(1L, xoff, yoff, xsize, ysize, xsize, ysize))
#' }
#'
#' plan   <- warp_plan(src_crs, src_gt, src_dim, dst_crs, dst_gt,
#'                     dst_size = dst_dim, resample = "cubic")
#' result <- warp_exec(plan, read_fn, src_crs, src_gt, dst_crs, dst_gt)
#'
#' ximage::ximage(result, dst_ext, col = grey.colors(256))
#' ds$close()
#' }
warp_exec <- function(
    plan, read_fn,
    src_crs, src_gt,
    dst_crs, dst_gt,
    dst_size    = attr(plan, "dst_size"),
    nbands      = attr(plan, "nbands"),
    resample    = attr(plan, "resample"),
    src_nodata  = NA,
    dst_nodata  = NA,
    band_nodata = c("partial", "unified", "per_band"),
    mask_band   = NULL,
    mode_ties   = c("first", "min", "max"),
    max_error   = 0.125,
    output      = c("array", "nara"),
    verbose     = FALSE,
    nodata      = NULL,
    frame       = NULL,
    turn_error  = 0.01,
    threads     = 1L) {
  if (!is.null(nodata)) {
    .Deprecated(msg = "warp_exec(nodata = ) is deprecated; use src_nodata and dst_nodata")
    src_nodata <- dst_nodata <- nodata
  }
  band_nodata <- match.arg(band_nodata)
  mode_ties   <- match.arg(mode_ties)
  output      <- match.arg(output)
  if (is.null(resample)) resample <- "near"
  if (is.null(nbands)) nbands <- 1L
  resample <- match.arg(resample, c("near", "bilinear", "cubic", "cubicspline",
                                    "lanczos", "average", "mode", "min", "max",
                                    "med", "rms"))
  if (!is.null(frame)) {
    frame <- match.arg(frame, c("world", "index"))
    resample <- match.arg(resample, pair_kernels)
    if (missing(nbands)) nbands <- 2L
    if (nbands != 2) stop("a vector field (frame = ) has two bands, u then v, not ", nbands)
    if (!is.null(mask_band)) stop("mask_band can't be used with frame: the two bands are u and v")
    if (output == "nara") stop("output = \"nara\" can't be used with frame")
  }
  check_turn_error(turn_error)
  if (is.null(dst_size)) stop("dst_size is needed (the plan has no dst_size attribute)")
  dst_off <- attr(plan, "dst_off")
  if (is.null(dst_off)) dst_off <- c(0L, 0L)
  stopifnot(is.function(read_fn), length(dst_size) == 2L)

  chunks <- unlist(plan, recursive = FALSE)
  geom <- vapply(chunks, function(ch) as.integer(c(
    ch$dst_xoff, ch$dst_yoff, ch$dst_xsize, ch$dst_ysize,
    ch$src_xoff, ch$src_yoff, ch$src_xsize, ch$src_ysize)), integer(8L))
  ## a chunk without a kernel scale (a plan made by hand) uses 1: no widening
  scales <- vapply(chunks, function(ch) c(
    if (is.null(ch$scale_x)) 1 else ch$scale_x,
    if (is.null(ch$scale_y)) 1 else ch$scale_y), numeric(2L))

  nd <- function(x) if (is.null(x)) numeric(0) else as.double(x)
  .Call(wrap__warp_exec_rs,
    as.integer(geom), as.double(scales),
    read_fn,
    src_crs, as.double(src_gt),
    if (is.null(attr(plan, "src_dim"))) integer(0) else as.integer(attr(plan, "src_dim")),
    dst_crs, as.double(dst_gt),
    as.integer(dst_off), as.integer(dst_size),
    as.integer(nbands),
    as.double(max_error),
    resample, mode_ties,
    nd(src_nodata), nd(dst_nodata),
    band_nodata,
    if (is.null(mask_band)) 0L else as.integer(mask_band),
    output == "nara",
    if (is.null(frame)) "" else frame,
    as.double(turn_error),
    thread_count(threads),
    isTRUE(verbose)
  )
}

#' Warp a source buffer you already have
#'
#' Warps one pre-fetched source window into a destination window with rwarp's
#' kernels: the step [warp_exec()] runs for each chunk of a plan, for a buffer
#' read some other way (a byte-reference fetch, a cache, an array in memory).
#' Read the window [warp_plan()] gives for the destination, with the plan's
#' `resample`, so the kernels have the pixels they need at its edges.
#'
#' `src` is laid out as `read_fn` returns it to [warp_exec()]: one vector,
#' each band row-major (as `GDALRaster$read()` gives it), bands one after
#' another, with `src_size` giving the window's `c(ncol, nrow)`.  A matrix
#' `c(nrow, ncol)` or array `c(nrow, ncol, nbands)` in R orientation, as
#' [warp_exec()] and `warp_buffer()` return, also works; its `dim` gives the
#' size.  The data type follows `src`: integer warps as 32-bit integers,
#' double as 64-bit floats, raw as bytes, and the output is the same type.
#'
#' @param src The source window: integer, double or raw; a vector (with
#'   `src_size`), a matrix or an array.  See Details.
#' @param src_crs,src_gt CRS and geotransform of the full source raster.
#' @param dst_crs,dst_gt CRS and geotransform of the full destination grid.
#' @param dst_size Integer `c(ncol, nrow)` of the destination window.
#' @param src_off Integer `c(col_off, row_off)` of the window in the full
#'   source raster (0-based), as `src_xoff`, `src_yoff` in a plan's chunk.
#'   Default `c(0L, 0L)`.
#' @param src_size Integer `c(ncol, nrow)` of the window, for a vector `src`.
#'   Taken from `dim(src)` for a matrix or array.
#' @param src_dim Integer `c(ncol, nrow)` of the full source raster.  With it,
#'   source longitudes wrap as gdalwarp wraps them (`CENTER_LONG`), which a
#'   source across 180 degrees needs.  `NULL` (the default) skips that.
#' @param dst_off Integer `c(col_off, row_off)` of the destination window in
#'   the full destination grid (0-based).  Default `c(0L, 0L)`.
#' @param resample Resampling method, gdalwarp's `-r` names (see
#'   [warp_plan()]).  Default `"near"`.
#' @param scaling,scale How the kernel widens when downsampling (see
#'   [warp_plan()]).  `"widen"` (the default) estimates the scale over the
#'   destination window, as gdalwarp does per chunk, so two windows of one
#'   grid can widen differently.  For a chunk of a plan that is its
#'   `scale_x`, `scale_y`; `scaling = "fixed", scale = c(ch$scale_x,
#'   ch$scale_y)` uses them as given.
#' @param threads How many threads warp, `1` by default; `0` is every one
#'   available.  The result is the same whatever it is.  Each sets up its own
#'   coordinate transformation, so a small warp gains nothing.
#' @inheritParams warp_exec
#'
#' @return As [warp_exec()]: a matrix `c(nrow, ncol)` for one band, an array
#'   `c(nrow, ncol, nbands)` for more (row 1 at the top), or a `nativeRaster`
#'   with `output = "nara"`.
#'
#' @seealso [warp_plan()] for the window to read, [warp_exec()] to run a whole
#'   plan with a read function.
#' @export
#' @examples
#' ## a 4 x 4 longitude/latitude source warped onto a 2 x 2 grid
#' gt  <- c(0, 1, 0, 4, 0, -1)
#' src <- as.double(1:16)              # row-major, as GDAL reads it
#' warp_buffer(src, "EPSG:4326", gt, "EPSG:4326", c(0, 2, 0, 4, 0, -2),
#'             dst_size = c(2L, 2L), src_size = c(4L, 4L), resample = "average")
#'
#' \dontrun{
#' ## the window a plan asks for, read with gdalraster
#' library(gdalraster)
#' ds   <- new(GDALRaster, "/vsicurl/https://example.com/my.tif")
#' plan <- warp_plan(src_crs, src_gt, src_dim, dst_crs, dst_gt,
#'                   dst_size = dst_dim, resample = "cubic")
#' ch   <- plan[[1]][[1]]
#' v    <- ds$read(1L, ch$src_xoff, ch$src_yoff, ch$src_xsize, ch$src_ysize,
#'                 ch$src_xsize, ch$src_ysize)
#' warp_buffer(v, src_crs, src_gt, dst_crs, dst_gt, dst_size = dst_dim,
#'             src_off = c(ch$src_xoff, ch$src_yoff),
#'             src_size = c(ch$src_xsize, ch$src_ysize),
#'             src_dim = src_dim, resample = "cubic")
#' }
warp_buffer <- function(
    src,
    src_crs, src_gt,
    dst_crs, dst_gt, dst_size,
    src_off     = c(0L, 0L),
    src_size    = NULL,
    src_dim     = NULL,
    dst_off     = c(0L, 0L),
    resample    = "near",
    scaling     = c("widen", "point", "fixed"),
    scale       = NULL,
    src_nodata  = NA,
    dst_nodata  = NA,
    band_nodata = c("partial", "unified", "per_band"),
    mask_band   = NULL,
    mode_ties   = c("first", "min", "max"),
    max_error   = 0.125,
    output      = c("array", "nara"),
    threads     = 1L) {
  resample <- match.arg(resample, c("near", "bilinear", "cubic", "cubicspline",
                                    "lanczos", "average", "mode", "min", "max",
                                    "med", "rms"))
  scaling     <- match.arg(scaling)
  band_nodata <- match.arg(band_nodata)
  mode_ties   <- match.arg(mode_ties)
  output      <- match.arg(output)
  if (!(is.integer(src) || is.double(src) || is.raw(src))) {
    stop("src must be an integer, double or raw vector, matrix or array")
  }
  b <- band_sequential(src, src_size)
  src <- b$src; src_size <- b$size; nbands <- b$nbands
  if (scaling == "fixed" && (is.null(scale) || length(scale) != 2L)) {
    stop("scaling = \"fixed\" needs scale = c(x, y)")
  }
  stopifnot(length(dst_size) == 2L, length(src_off) == 2L, length(dst_off) == 2L)

  nd <- function(x) if (is.null(x)) numeric(0) else as.double(x)
  .Call(wrap__warp_buffer_rs,
    src, as.integer(src_size), as.integer(src_off), as.integer(nbands),
    src_crs, as.double(src_gt),
    if (is.null(src_dim)) integer(0) else as.integer(src_dim),
    dst_crs, as.double(dst_gt),
    as.integer(dst_off), as.integer(dst_size),
    as.double(max_error),
    resample, scaling, if (is.null(scale)) numeric(0) else as.double(scale),
    mode_ties,
    nd(src_nodata), nd(dst_nodata),
    band_nodata,
    if (is.null(mask_band)) 0L else as.integer(mask_band),
    output == "nara",
    thread_count(threads)
  )
}

## A source window as warp_buffer() and warp_pair() take it (a row-major,
## band-sequential vector with its size, or a matrix or array in R
## orientation), as the vector, its c(ncol, nrow) and its number of bands.
band_sequential <- function(src, src_size) {
  d <- dim(src)
  if (!is.null(d)) {
    if (!length(d) %in% 2:3) stop("src must be a vector, a matrix or a 3-dimensional array")
    size <- c(d[2L], d[1L])
    if (!is.null(src_size) && !all(as.integer(src_size) == size)) {
      stop("src_size is c(", paste(src_size, collapse = ", "), ") but dim(src) gives c(",
           paste(size, collapse = ", "), ")")
    }
    src_size <- size
    nbands   <- if (length(d) == 3L) d[3L] else 1L
    ## R orientation (column-major, row 1 at the top) to band-sequential row-major
    src <- if (length(d) == 3L) as.vector(aperm(src, c(2L, 1L, 3L))) else as.vector(t(src))
  } else {
    if (is.null(src_size)) stop("src_size = c(ncol, nrow) is needed for a vector src")
    npix   <- prod(src_size)
    nbands <- if (npix > 0) length(src) / npix else 1L
    if (npix > 0 && (nbands < 1 || nbands != round(nbands))) {
      stop("src has ", length(src), " values, which is not a whole number of ",
           src_size[1L], "x", src_size[2L], " bands")
    }
  }
  list(src = src, size = src_size, nbands = nbands)
}

## The kernels that average whole vectors; the others pick each component's
## value on its own.
pair_kernels <- c("near", "bilinear", "cubic", "cubicspline", "lanczos", "average")

thread_count <- function(threads) {
  if (!is.numeric(threads) || length(threads) != 1L || !is.finite(threads) ||
      threads < 0 || threads != round(threads)) {
    stop("threads must be one whole number, 1 or more, or 0 for all available")
  }
  as.integer(threads)
}

check_turn_error <- function(x) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x < 0) {
    stop("turn_error must be one number of degrees, 0 (exact) or more")
  }
}

#' Warp a vector field: currents, wind
#'
#' Warps the two components of a vector field and turns each arrow into the
#' destination's frame.  Warped as two scalar bands (by [warp_buffer()],
#' [warp_exec()] or gdalwarp), an arrow lands in the right place but still
#' points along the source's axes: on a polar map eastward flow then points
#' right everywhere, up to 180 degrees wrong.
#'
#' `src` is one window of the source with two bands, `u` then `v`, laid out as
#' for [warp_buffer()]: an array `c(nrow, ncol, 2)`, or a vector `c(u, v)` of
#' two row-major bands with `src_size`.  From two matrices,
#' `array(c(u, v), c(dim(u), 2))`.
#'
#' Each arrow gets the direction of its image on the destination map, and
#' keeps its length.  Both components are resampled with the same kernel
#' weights, before the turn.  Half a vector can't be turned, so a source pixel
#' missing either component is left out of both, and a destination pixel is
#' missing in both or neither.
#'
#' Within a cell or two of a pole, east and north on a longitude/latitude
#' source turn quickly from cell to cell, and a kernel there averages
#' components measured along different axes, so directions there are
#' unreliable.
#'
#' The turn is worked out from the exact transformer, whatever `max_error` is,
#' and by default interpolated between pixels to within about `turn_error`
#' degrees.  That is checked at sample points, not at every pixel, so with a
#' loose bound (0.1) a few pixels beside a pole can be up to twice as far out.
#' `turn_error = 0` computes it at every pixel, which takes most of the warp's
#' time: 2 seconds or so for a million pixels.
#'
#' Integer data is turned as it is, so a scale factor may be applied after,
#' but not an offset: with one, unpack to double first.
#'
#' @param src The source window: integer or double, two bands.  See Details.
#' @param frame What `u` and `v` are along on the source.  `"world"` (the
#'   default): the axes of `src_crs`, which are east and north for a
#'   longitude/latitude source (CF `eastward_*`, `northward_*`) and x and y for
#'   a projected one (CF `*_x_*`, `*_y_*`).  `"index"`: the grid's own columns
#'   and rows, `u` toward increasing column and `v` toward increasing row.
#' @param resample `"near"` (the default), `"bilinear"`, `"cubic"`,
#'   `"cubicspline"`, `"lanczos"` or `"average"`.  The other methods of
#'   [warp_plan()] pick each component's value on its own, which mixes
#'   different vectors.
#' @param src_nodata Source nodata, one value or one per component, as for
#'   [warp_exec()].
#' @param dst_nodata Value written for a missing vector, one value or one per
#'   component.  `NA` (the default) writes `NA` for integer data and `NaN` for
#'   double.  With `NULL`, integer data gets 0, which reads as no flow, and
#'   double still gets `NaN`.
#' @param turn_error About how far each arrow's direction may be from exact,
#'   in degrees.  Default `0.01`; `0` is exact, and slower.  See Details.
#' @inheritParams warp_buffer
#'
#' @return An array `c(nrow, ncol, 2)` of the same type as `src`, row 1 at the
#'   top: the components along the destination's x and y, or east and north for
#'   a longitude/latitude destination.
#'
#' @seealso [warp_exec()] with `frame` for a whole plan read chunk by chunk,
#'   [warp_plan()] for the window to read, [warp_buffer()] for scalars.
#' @export
#' @examples
#' ## eastward flow at 0.2 m/s south of 40S, warped to south polar
#' ## stereographic, where it goes round the pole
#' u <- matrix(0.2, 40, 360)
#' v <- matrix(0, 40, 360)
#' dst_gt <- c(-5e6, 5e5, 0, 5e6, 0, -5e5)
#' uv <- warp_pair(array(c(u, v), c(40, 360, 2)),
#'                 "EPSG:4326", c(-180, 1, 0, -40, 0, -1),
#'                 "EPSG:3031", dst_gt, dst_size = c(20L, 20L),
#'                 src_dim = c(360L, 40L), resample = "bilinear")
#' range(sqrt(uv[, , 1]^2 + uv[, , 2]^2), na.rm = TRUE)
#'
#' x <- dst_gt[1] + (col(uv[, , 1]) - 0.5) * dst_gt[2]
#' y <- dst_gt[4] + (row(uv[, , 1]) - 0.5) * dst_gt[6]
#' ok <- !is.na(uv[, , 1])
#' plot(x[ok], y[ok], asp = 1, pch = ".", xlab = "x", ylab = "y")
#' arrows(x[ok], y[ok], x[ok] + 2e6 * uv[, , 1][ok], y[ok] + 2e6 * uv[, , 2][ok],
#'        length = 0.04)
warp_pair <- function(
    src,
    src_crs, src_gt,
    dst_crs, dst_gt, dst_size,
    frame       = c("world", "index"),
    src_off     = c(0L, 0L),
    src_size    = NULL,
    src_dim     = NULL,
    dst_off     = c(0L, 0L),
    resample    = "near",
    scaling     = c("widen", "point", "fixed"),
    scale       = NULL,
    src_nodata  = NA,
    dst_nodata  = NA,
    max_error   = 0.125,
    turn_error  = 0.01) {
  frame    <- match.arg(frame)
  resample <- match.arg(resample, pair_kernels)
  scaling  <- match.arg(scaling)
  if (!(is.integer(src) || is.double(src))) {
    stop("src must be an integer or double vector or array")
  }
  check_turn_error(turn_error)
  b <- band_sequential(src, src_size)
  if (b$nbands != 2) stop("src must have two bands, u then v; it has ", b$nbands)
  if (scaling == "fixed" && (is.null(scale) || length(scale) != 2L)) {
    stop("scaling = \"fixed\" needs scale = c(x, y)")
  }

  nd <- function(x) if (is.null(x)) numeric(0) else as.double(x)
  .Call(wrap__warp_pair_rs,
    b$src, as.integer(b$size), as.integer(src_off),
    src_crs, as.double(src_gt),
    if (is.null(src_dim)) integer(0) else as.integer(src_dim),
    dst_crs, as.double(dst_gt),
    as.integer(dst_off), as.integer(dst_size),
    frame,
    as.double(max_error), as.double(turn_error),
    resample, scaling, if (is.null(scale)) numeric(0) else as.double(scale),
    nd(src_nodata), nd(dst_nodata)
  )
}

#' Warp and resample a source pixel buffer into a destination grid (deprecated)
#'
#' Deprecated: use [warp_buffer()], which takes every kernel, integer, double
#' and raw data, several bands and nodata, and returns a matrix as
#' [warp_exec()] does.  `warp_resample()` calls the rwarp crate's deprecated
#' `warp_resample` shim: integer data, one band, `"near"` or `"bilinear"`.
#'
#' The source buffer must be a **row-major integer vector**.
#' Use `as.integer(as.vector(t(m)))` to convert from an R matrix `m`.
#'
#' @param src_crs,src_gt Source CRS and geotransform.
#' @param dst_crs,dst_gt Destination CRS and geotransform.
#' @param dst_dim Integer `c(ncol, nrow)` of the destination window.
#' @param src_pixels Integer vector (row-major) of source values.
#' @param src_ncol,src_nrow Dimensions of the source buffer.
#' @param src_col_off,src_row_off 0-based offset of the source buffer within
#'   the full source raster.
#' @param nodata No-data integer.  Default `-32768L`.
#' @param max_error Approx-transformer pixel error bound.  Default `0.125`.
#' @param resample `"near"` (default) or `"bilinear"`.
#'
#' @return Integer vector of length `prod(dst_dim)`, row-major.
#'   Convert to a matrix with
#'   `matrix(result, nrow = dst_dim[2], ncol = dst_dim[1], byrow = TRUE)`.
#'
#' @seealso [warp_buffer()], which replaces it.
#' @keywords internal
#' @export
warp_resample <- function(
    src_crs, src_gt,
    dst_crs, dst_gt, dst_dim,
    src_pixels,
    src_ncol, src_nrow,
    src_col_off, src_row_off,
    nodata    = -32768L,
    max_error = 0.125,
    resample  = "near") {

  .Deprecated("warp_buffer", package = "rwarp",
              msg = "warp_resample() is deprecated; use warp_buffer(), which returns a matrix as warp_exec() does")
  stopifnot(
    is.integer(src_pixels),
    is.integer(dst_dim), length(dst_dim) == 2L
  )
  .Call(wrap__warp_resample,
    src_crs, as.double(src_gt),
    dst_crs, as.double(dst_gt), as.integer(dst_dim),
    src_pixels,
    as.integer(src_ncol), as.integer(src_nrow),
    as.integer(src_col_off), as.integer(src_row_off),
    as.integer(nodata), as.double(max_error),
    as.character(resample)
  )
}

#' The source windows of a warp plan
#'
#' Every chunk's source window, one row per chunk, in the order [warp_exec()]
#' calls `read_fn`.  For fetching them all at once before the warp: over HTTP
#' the requests then overlap, where `warp_exec()` alone would make them one
#' after another.  Windows can repeat (the two chunks of an antimeridian gap
#' share a target window, and windows can overlap), so match on all four
#' values.
#'
#' @param plan A plan from [warp_plan()].
#' @return An integer matrix with columns `xoff`, `yoff`, `xsize`, `ysize`
#'   (0-based offsets, in pixels of the full source), one row per chunk that
#'   reads something; zero rows for `NULL`.
#' @export
#' @examples
#' plan <- warp_plan("EPSG:4326", c(-180, 1, 0, 90, 0, -1), c(360L, 180L),
#'                   "+proj=laea +lat_0=-17 +lon_0=180",
#'                   c(-1.5e6, 7812.5, 0, 1.5e6, 0, -7812.5), dst_size = c(384L, 384L))
#' w <- plan_windows(plan)
#' w
#' \dontrun{
#' ## fetch every window (concurrently, however the reader can), then warp
#' got <- my_fetch_all(w)          # a list, one vector per row of w
#' key <- apply(w, 1, paste, collapse = ",")
#' read_fn <- function(xoff, yoff, xsize, ysize) got[[match(paste(xoff, yoff, xsize, ysize, sep = ","), key)]]
#' warp_exec(plan, read_fn, ...)
#' }
plan_windows <- function(plan) {
  cols <- c("xoff", "yoff", "xsize", "ysize")
  if (is.null(plan)) return(matrix(integer(), 0L, 4L, dimnames = list(NULL, cols)))
  ch <- Filter(function(c) c$src_xsize > 0L && c$src_ysize > 0L, plan[[1]])
  m <- matrix(vapply(ch, function(c) as.integer(c(c$src_xoff, c$src_yoff, c$src_xsize, c$src_ysize)), integer(4)),
              ncol = 4L, byrow = TRUE)
  colnames(m) <- cols
  m
}
