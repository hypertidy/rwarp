## threads = : the same values as on one thread, bit for bit, and R's errors
## with threads running.

ll <- "EPSG:4326"
sp <- "EPSG:3031"
src_gt  <- c(-180, 1, 0, 90, 0, -1)
src_dim <- c(360L, 180L)
dst_gt  <- c(-4e6, 8e4, 0, 4e6, 0, -8e4)
dst_dim <- c(100L, 100L)

field <- local({
  set.seed(3)
  a <- array(round(100 * stats::runif(180 * 360 * 3)), c(180, 360, 3))
  a[sample(length(a), 5000)] <- NA
  a
})
as_type <- function(a, type) {
  if (type == "raw") { a[is.na(a)] <- 0; return(array(as.raw(a), dim(a))) }
  storage.mode(a) <- type
  a
}
reader <- function(src) {
  nb <- dim(src)[3]
  function(xoff, yoff, xsize, ysize) {
    w <- src[yoff + seq_len(ysize), xoff + seq_len(xsize), , drop = FALSE]
    as.vector(aperm(w, c(2, 1, 3)))
  }
}
one <- function(resample, off = c(0L, 0L), size = dst_dim, nbands = 1L) {
  warp_plan(ll, src_gt, src_dim, sp, dst_gt, dst_off = off, dst_size = size,
            resample = resample, nbands = nbands)
}
## the target in 20 tiles, of two sizes
tiled <- function(resample, nbands = 1L) {
  plan <- one(resample, nbands = nbands)
  offs <- expand.grid(x = c(0L, 25L, 50L, 75L), y = c(0L, 20L, 40L, 60L, 80L))
  plan[[1]] <- unlist(Map(function(x, y) one(resample, c(x, y), c(25L, 20L))[[1]], offs$x, offs$y),
                      recursive = FALSE)
  plan
}
run <- function(plan, src, ..., read = reader(src)) {
  warp_exec(plan, read, ll, src_gt, sp, dst_gt, ...)
}

test_that("every method gives the same on any number of threads", {
  src <- field[, , 1, drop = FALSE]
  for (resample in c("near", "bilinear", "cubic", "cubicspline", "lanczos", "average",
                     "mode", "min", "max", "med", "rms")) {
    for (plan in list(one(resample), tiled(resample))) {
      a <- run(plan, src)
      expect_false(all(is.na(a)))
      for (n in c(2, 5)) expect_identical(run(plan, src, threads = n), a, label = paste(resample, n))
    }
    b <- function(...) warp_buffer(src, ll, src_gt, sp, dst_gt, dst_size = dst_dim,
                                   src_dim = src_dim, resample = resample, ...)
    expect_identical(b(threads = 3), b(), label = resample)
  }
})

test_that("types, bands, masks and all threads", {
  for (type in c("integer", "double", "raw")) {
    src <- as_type(field, type)
    plan <- tiled("bilinear", nbands = 3L)
    a <- run(plan, src)
    expect_equal(dim(a), c(100L, 100L, 3L))
    expect_identical(run(plan, src, threads = 0), a)
    expect_identical(run(plan, src, mask_band = 3, threads = 4), run(plan, src, mask_band = 3))
  }
  expect_identical(run(plan, src, output = "nara", threads = 3), run(plan, src, output = "nara"))
})

test_that("the two chunks of an antimeridian gap go in in the plan's order", {
  dst <- "+proj=laea +lat_0=-17 +lon_0=180"
  gt <- c(-1.5e6, 62500, 0, 1.5e6, 0, -62500)
  plan <- warp_plan(ll, src_gt, src_dim, dst, gt, dst_size = c(48L, 48L),
                    resample = "bilinear", split_antimeridian = TRUE)
  target <- vapply(plan[[1]], function(ch) c(ch$dst_xoff, ch$dst_yoff), integer(2))
  expect_equal(sum(duplicated(t(target))), 1L)
  f <- function(n) warp_exec(plan, reader(field[, , 1, drop = FALSE]), ll, src_gt, dst, gt, threads = n)
  a <- f(1)
  for (i in 1:10) expect_identical(f(6), a)
})

test_that("vectors are the same on threads, turned to a bound or exactly", {
  src <- field[, , 1:2] - 50
  for (plan in list(one("bilinear"), tiled("bilinear"))) for (e in c(0, 0.01)) {
    f <- function(n) run(plan, src, frame = "world", turn_error = e, threads = n)
    expect_identical(f(4), f(1))
  }
})

test_that("a chunk's vectors are the same however its rows are shared out", {
  ## 300 rows over the pole: several strips of the interpolated turn, the
  ## last one short, at an offset that isn't a multiple of a strip
  src <- field[, , 1:2] - 50
  gt <- c(-4e6, 2.5e4, 0, 4e6, 0, -2.5e4)
  off <- c(13L, 7L)
  size <- c(150L, 300L)
  plan <- warp_plan(ll, src_gt, src_dim, sp, gt, dst_off = off, dst_size = size,
                    resample = "bilinear", nbands = 2L)
  expect_length(plan[[1]], 1L)
  ch <- plan[[1]][[1]]
  w <- src[ch$src_yoff + seq_len(ch$src_ysize), ch$src_xoff + seq_len(ch$src_xsize), ]
  for (e in c(0, 0.01)) {
    f <- function(n) warp_exec(plan, reader(src), ll, src_gt, sp, gt, frame = "world",
                               turn_error = e, threads = n)
    a <- f(1)
    for (n in c(2, 3, 8, 0)) expect_identical(f(n), a, label = paste(e, n))
    ## and as warp_pair() has it, within the bound
    p <- warp_pair(w, ll, src_gt, sp, gt, dst_size = size, dst_off = off, src_dim = src_dim,
                   src_off = c(ch$src_xoff, ch$src_yoff), resample = "bilinear",
                   scaling = "fixed", scale = c(ch$scale_x, ch$scale_y), turn_error = e)
    expect_identical(is.na(a), is.na(p))
    angle <- atan2(a[, , 1] * p[, , 2] - a[, , 2] * p[, , 1], a[, , 1] * p[, , 1] + a[, , 2] * p[, , 2])
    expect_lt(max(abs(angle), na.rm = TRUE) * 180 / pi, if (e == 0) 1e-9 else 0.03)
  }
})

test_that("warp_pair() gives the same on any number of threads", {
  for (type in c("integer", "double")) for (e in c(0, 0.01)) for (frame in c("world", "index")) {
    f <- function(n) warp_pair(as_type(field[, , 1:2] - 50, type), ll, src_gt, sp, dst_gt,
                               dst_size = dst_dim, src_dim = src_dim, frame = frame,
                               resample = "cubic", turn_error = e, threads = n)
    a <- f(1)
    expect_false(all(is.na(a)))
    for (n in c(2, 5, 0)) expect_identical(f(n), a, label = paste(type, e, frame, n))
  }
  expect_error(warp_pair(field[, , 1:2], ll, src_gt, sp, dst_gt, dst_size = dst_dim, threads = -1), "threads")
  expect_error(warp_pair(field[, , 1:2], "EPSG:nope", src_gt, sp, dst_gt, dst_size = dst_dim, threads = 4))
})

test_that("read_fn is called once a chunk, in the plan's order", {
  src <- field[, , 1, drop = FALSE]
  plan <- tiled("bilinear")
  seen <- list()
  read <- reader(src)
  run(plan, src, threads = 4, read = function(...) {
    seen[[length(seen) + 1L]] <<- c(...)
    read(...)
  })
  want <- lapply(plan[[1]], function(ch) c(ch$src_xoff, ch$src_yoff, ch$src_xsize, ch$src_ysize))
  expect_identical(seen, want)
})

test_that("an error in read_fn comes back with threads running", {
  src <- field[, , 1, drop = FALSE]
  plan <- tiled("bilinear")
  read <- reader(src)
  fails <- function(how) {
    i <- 0L
    function(...) {
      i <<- i + 1L
      if (i == 9L) how() else read(...)
    }
  }
  for (n in c(1, 4)) {
    expect_error(run(plan, src, threads = n, read = fails(function() stop("no such tile"))), "read_fn failed")
    expect_error(run(plan, src, threads = n, read = fails(function() 1)), "expected")
    expect_error(run(plan, src, threads = n, read = fails(function() 1L)), "same type")
  }
  ## and the next warp is fine
  expect_identical(run(plan, src, threads = 4), run(plan, src))
})

test_that("verbose prints a line a chunk, and threads is checked", {
  src <- field[, , 1, drop = FALSE]
  out <- utils::capture.output(run(tiled("near"), src, verbose = TRUE, threads = 3))
  expect_length(grep("^chunk ", out), 20L)
  for (n in list(-1, 1.5, NA, 1:2, "2")) {
    expect_error(run(one("near"), src, threads = n), "threads")
    expect_error(warp_buffer(src, ll, src_gt, sp, dst_gt, dst_size = dst_dim, threads = n), "threads")
  }
})
