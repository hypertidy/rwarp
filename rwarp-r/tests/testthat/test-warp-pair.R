## warp_pair(): checked against closed forms on polar stereographic grids,
## and against warp_buffer() for what the turn must not change.

src_gt  <- c(-180, 1, 0, -40, 0, -1)
src_dim <- c(360L, 40L)
dst_gt  <- c(-4e6, 1e5, 0, 4e6, 0, -1e5)
dst_dim <- c(80L, 80L)
ll <- "EPSG:4326"
sp <- "EPSG:3031"

pair <- function(u, v, dim = src_dim) {
  array(c(rep_len(u, prod(dim)), rep_len(v, prod(dim))), c(dim[2], dim[1], 2L))
}
east <- pair(1, 0)
wp <- function(src, ...) {
  args <- utils::modifyList(list(src = src, src_crs = ll, src_gt = src_gt, dst_crs = sp,
    dst_gt = dst_gt, dst_size = dst_dim, src_dim = src_dim, resample = "bilinear"), list(...))
  do.call(warp_pair, args)
}
## pixel centres of the target, and angles in degrees
px <- function(gt, dim) {
  list(x = matrix(gt[1] + (seq_len(dim[1]) - 0.5) * gt[2], dim[2], dim[1], byrow = TRUE),
       y = matrix(gt[4] + (seq_len(dim[2]) - 0.5) * gt[6], dim[2], dim[1]))
}
angle <- function(a) atan2(a[, , 2], a[, , 1]) * 180 / pi
dang  <- function(a, b) abs((a - b + 540) %% 360 - 180)

test_that("eastward flow goes round the pole, its speed kept", {
  uv <- wp(east)
  expect_equal(dim(uv), c(80L, 80L, 2L))
  p <- px(dst_gt, dst_dim)
  ok <- !is.na(uv[, , 1])
  expect_gt(sum(ok), 4000)
  expect_equal(range(sqrt(uv[, , 1]^2 + uv[, , 2]^2)[ok]), c(1, 1))
  ## east at longitude L points at map angle -L on EPSG:3031
  want <- -atan2(p$x, p$y) * 180 / pi
  expect_lt(max(dang(angle(uv), want)[ok]), 1e-3)
  ## as two scalars it points right everywhere
  s <- warp_buffer(east, ll, src_gt, sp, dst_gt, dst_size = dst_dim,
                   src_dim = src_dim, resample = "bilinear")
  expect_gt(max(dang(angle(s), want)[ok]), 170)
  expect_identical(is.na(uv), is.na(s))
})

test_that("a pair on its own grid comes back as it went in", {
  set.seed(1)
  src <- pair(stats::rnorm(prod(src_dim)), stats::rnorm(prod(src_dim)))
  uv <- warp_pair(src, ll, src_gt, ll, src_gt, dst_size = src_dim, src_dim = src_dim)
  expect_equal(uv, src, tolerance = 1e-6)
})

test_that("components along a polar grid's axes become east and north", {
  ## EPSG:3413 (45W down): the grid's +y has bearing L + 45 at longitude L
  gt <- c(-4e6, 5e4, 0, 4e6, 0, -5e4)
  dm <- c(160L, 160L)
  out_gt <- c(-182.5, 5, 0, 82.5, 0, -5)
  lon <- matrix(-180 + 5 * (0:71), 4, 72, byrow = TRUE)
  bearing <- function(a) atan2(a[, , 1], a[, , 2]) * 180 / pi
  w <- warp_pair(pair(0, 1, dm), "EPSG:3413", gt, ll, out_gt, dst_size = c(72L, 4L))
  expect_false(anyNA(w))
  expect_lt(max(dang(bearing(w), lon + 45)), 1e-3)
  ## rows go down, so +y is -row in the index frame
  i <- warp_pair(pair(0, -1, dm), "EPSG:3413", gt, ll, out_gt, dst_size = c(72L, 4L),
                 frame = "index")
  expect_equal(i, w, tolerance = 1e-6)
})

test_that("a destination window at dst_off is that part of the whole", {
  set.seed(2)
  src <- pair(stats::rnorm(prod(src_dim)), stats::rnorm(prod(src_dim)))
  ## the exact transformer: the approximate one interpolates along each
  ## window's own rows, so source positions differ within max_error
  whole <- wp(src, scaling = "point", max_error = 0)
  part <- wp(src, scaling = "point", max_error = 0, dst_off = c(10L, 45L), dst_size = c(20L, 15L))
  expect_equal(part, whole[45 + 1:15, 10 + 1:20, ], tolerance = 1e-9)
  ## and on a longitude/latitude destination, whose turn depends on latitude
  gt <- c(-4e6, 5e4, 0, 4e6, 0, -5e4)
  f <- function(...) warp_pair(pair(1, 0.5, c(160L, 160L)), sp, gt, ll, c(-180, 5, 0, -60, 0, -2.5), ...)
  expect_equal(f(dst_size = c(20L, 4L), dst_off = c(30L, 5L)),
               f(dst_size = c(72L, 10L))[5 + 1:4, 30 + 1:20, ], tolerance = 1e-6)
})

test_that("a window of the source, as an array or a vector, warps as the whole", {
  whole <- wp(east)
  plan <- warp_plan(ll, src_gt, src_dim, sp, dst_gt, dst_size = c(30L, 20L), resample = "bilinear")
  ch <- plan[[1]][[1]]
  r <- ch$src_yoff + seq_len(ch$src_ysize); c <- ch$src_xoff + seq_len(ch$src_xsize)
  w <- east[r, c, , drop = FALSE]
  off <- c(ch$src_xoff, ch$src_yoff)
  a <- wp(w, src_off = off, dst_size = c(30L, 20L))
  expect_equal(a, whole[1:20, 1:30, ], tolerance = 1e-6)
  v <- c(t(w[, , 1]), t(w[, , 2]))
  expect_identical(wp(v, src_off = off, src_size = c(ch$src_xsize, ch$src_ysize),
                      dst_size = c(30L, 20L)), a)
})

test_that("a vector missing one component is missing in both", {
  half <- east
  half[, 1:180, 2] <- NA
  uv <- wp(half)
  expect_identical(is.na(uv[, , 1]), is.na(uv[, , 2]))
  expect_gt(sum(is.na(uv[, , 1])), sum(is.na(wp(east)[, , 1])) + 1000)

  ## integers: NA in and out, and nodata per component
  int <- pair(1000L, 0L)
  int[, 1:180, 2] <- NA
  ui <- wp(int, resample = "near")
  expect_type(ui, "integer")
  expect_identical(is.na(ui[, , 1]), is.na(ui[, , 2]))
  expect_lt(max(abs(sqrt(ui[, , 1]^2 + ui[, , 2]^2) - 1000), na.rm = TRUE), 1)
  int[is.na(int)] <- -888L
  un <- wp(int, resample = "near", src_nodata = c(-999, -888), dst_nodata = c(-999, -888))
  expect_identical(un[, , 1] == -999L, is.na(ui[, , 1]))
  expect_identical(un[, , 2] == -888L, is.na(ui[, , 1]))

  ## no dst_nodata: NaN for double, never calm water
  expect_identical(is.na(wp(half, dst_nodata = NULL)), is.na(uv))
})

test_that("errors are clear", {
  expect_error(wp(east[, , 1]), "two bands")
  expect_error(wp(array(0, c(40, 360, 3))), "two bands")
  expect_error(wp(as.raw(1:2)), "integer or double")
  expect_error(wp(c(east)), "src_size")
  expect_error(wp(east, resample = "rms"), "should be one of")
  expect_error(wp(east, scaling = "fixed"), "scale")
  expect_error(wp(east, dst_off = c(-1L, 0L)), "dst_off")
})
