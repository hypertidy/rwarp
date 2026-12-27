//! Vector components across a warp: the turn.
//!
//! A vector field such as ocean currents or wind is stored as two scalar
//! bands `(u, v)` whose meaning depends on a frame. Warping them as two
//! scalars moves each arrow to the right place but leaves it pointing along
//! the source's axes: on a polar target, uniform eastward flow from a
//! lon/lat source comes out pointing at +x everywhere, up to 180 degrees
//! wrong. GDAL's warper does exactly that.
//!
//! [`TurnField`] holds, for each destination pixel, the 2x2 map from source
//! frame components to destination frame components, and applies it as
//! `|(u, v)| * M(u, v) / |M(u, v)|`: the direction of the vector's image on
//! the destination map, with its length kept. For conformal source and
//! destination that is a pure rotation by the local angle between the two
//! frames. [`warp_pair`] warps both components as one two-band warp, so they
//! share kernel weights and validity ([`BandNodata::AnyBand`]), then turns.
//!
//! The matrix comes from [`Transformer::jacobian`] alone, target to source,
//! inverted: its columns are the images on the destination grid of one
//! source pixel step along each source axis. Nothing here needs a CRS, so
//! it works for any transformer, including geolocation arrays and meshes,
//! where the target-to-source direction is the cheap one. What it does need
//! to know is the frame of the components ([`PairFrame`]) and whether each
//! side is lon/lat, so steps in degrees can be measured on the ground.
//!
//! Turning after the resampling is right while the source frame turns
//! little across a kernel's footprint. Within a cell or two of a pole, east
//! and north on a lon/lat source turn quickly, and a kernel there averages
//! components pointing different ways. [`CartesianPair`] is for that case:
//! it resamples the arrows as three-dimensional vectors, for a lon/lat
//! source, and [`CartesianTurn`] brings them onto the map.
//!
//! ```
//! use rwarp::transform::GenImgProjTransformer;
//! use rwarp::turn::{warp_pair, TurnField};
//! use rwarp::warp::{ResampleAlg, SourceBuffer, WarpOptions};
//!
//! // eastward and northward currents, 1 degree, south of 40S, interleaved
//! let uv = [0.2f32, 0.0].repeat(360 * 40);
//! let src = SourceBuffer { data: &uv[..], ncol: 360, nrow: 40, nbands: 2, col_off: 0, row_off: 0 };
//! let src_gt = [0.0, 1.0, 0.0, -40.0, 0.0, -1.0];
//! let dst_gt = [-4e6, 1e5, 0.0, 4e6, 0.0, -1e5];
//! let t = GenImgProjTransformer::new("EPSG:4326", src_gt, "EPSG:3031", dst_gt)?
//!     .with_source_size([360, 40]);
//! let turn = TurnField::for_gen_img(&t, [80, 80]).expect("CRS kinds are known");
//! let out = warp_pair(&t, &src, 80, 80, &turn, &WarpOptions::new(ResampleAlg::Bilinear));
//! assert_eq!(out.len(), 80 * 80 * 2);
//! # Ok::<(), String>(())
//! ```
//!
//! Design: wxylib design m39 (the turn, checked against Copernicus Marine
//! products) and m40 (why it lives here, value kinds, 3D currents).

use crate::mesh::in_parallel_with;
use crate::transform::{GenImgProjTransformer, Transformer};
use crate::warp::{warp, warp_par, warp_to, warp_to_par, BandNodata, DstNodata, Nodata, ResampleAlg, Sample, SourceBuffer, WarpOptions};

/// WGS84, for metres per degree on a lon/lat side. Another ellipsoid
/// changes the east/north ratio by less than 1e-3; conformal targets do not
/// use the ratio at all.
const A: f64 = 6_378_137.0;
const E2: f64 = 6.694_379_990_141_316e-3;

/// Metres per degree east (`N cos lat`) and north (`M`) at `lat` degrees.
fn metres_per_degree(lat: f64) -> (f64, f64) {
    let (s, c) = lat.to_radians().sin_cos();
    let w = 1.0 - E2 * s * s;
    let k = std::f64::consts::PI / 180.0;
    (A / w.sqrt() * c * k, A * (1.0 - E2) / (w * w.sqrt()) * k)
}

/// What the two component bands mean on the source.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PairFrame {
    /// Along the source's world axes: `u` along +x, `v` along +y of the
    /// source geotransform. For a lon/lat source that is east and north
    /// (CF `eastward_*`, `northward_*`); for a projected one, the CRS's own
    /// axes (CF `*_x_*`, `*_y_*` on a polar stereographic model grid, say),
    /// taken as having the same scale, as for a conformal projection.
    World {
        /// The source geotransform.
        src_gt: [f64; 6],
        /// Whether the source CRS is lon/lat in degrees.
        src_geographic: bool,
    },
    /// Along the source's index axes: `u` toward increasing column, `v`
    /// toward increasing row. Grid-relative components on a model grid
    /// read through geolocation arrays (ROMS, NEMO, MOM tripolar), whose
    /// rows usually run south to north. The two index axes are taken as
    /// orthogonal on the ground, as model grids are built; no angle
    /// variable is needed, since the geolocation gives the grid's bearing.
    Index,
}

/// Per destination pixel, the map from source frame components to
/// components along the destination's world axes (east and north for a
/// lon/lat destination). See the module docs.
#[derive(Debug, Clone)]
pub struct TurnField {
    /// Row-major 2x2 matrices `[a, b, c, d]` (`x' = a u + b v`,
    /// `y' = c u + d v`), one per destination pixel, rows from the top;
    /// NaN where the pixel has no source position.
    m: Vec<[f64; 4]>,
    /// The first pixel's column and row in the transformer's grid.
    off: [usize; 2],
    size: [usize; 2],
}

impl TurnField {
    /// The turn for destination pixels `(0..ncol, 0..nrow)` of `t`, whose
    /// destination grid is `dst_gt`, lon/lat in degrees if
    /// `dst_geographic`. For part of that grid, see [`Self::window`].
    pub fn new(
        t: &impl Transformer,
        frame: PairFrame,
        dst_gt: [f64; 6],
        dst_geographic: bool,
        size: [usize; 2],
    ) -> Self {
        Self::window(t, frame, dst_gt, dst_geographic, [0, 0], size)
    }

    /// The turn for a window of the destination, `size` pixels
    /// (`[ncol, nrow]`) from column and row `off` of `t`'s grid, for a warp
    /// with [`WarpOptions::with_dst_offset`]. `dst_gt` is still the whole
    /// grid's.
    pub fn window(
        t: &impl Transformer,
        frame: PairFrame,
        dst_gt: [f64; 6],
        dst_geographic: bool,
        off: [usize; 2],
        size: [usize; 2],
    ) -> Self {
        Self::approx(t, frame, dst_gt, dst_geographic, off, size, 0.0)
    }

    /// [`Self::window`], exact at some pixels and interpolated between them,
    /// to about `max_error` degrees of direction: for the turn what
    /// [`ApproxTransformer`](crate::approx::ApproxTransformer) is for
    /// positions. The exact turn transforms five points per pixel, most of a
    /// vector warp's time; at 0.01 degrees this takes a small part of that,
    /// more of it over a pole.
    ///
    /// Blocks of up to 64 pixels are interpolated from their corners where
    /// that is within `max_error` at nine points (the middles of the block,
    /// of its edges and of its quarters). Where it isn't, as near a pole, or
    /// where one of the points has no source position, the block is split in
    /// four, down to single pixels. So the error is checked at those points,
    /// not everywhere. It can reach twice a loose bound (0.1 degrees) in a
    /// few pixels beside a pole, and a map that is rough between pixels, such
    /// as noisy geolocation arrays, needs the exact turn. A `max_error` of 0
    /// is [`Self::window`].
    pub fn approx(
        t: &impl Transformer,
        frame: PairFrame,
        dst_gt: [f64; 6],
        dst_geographic: bool,
        off: [usize; 2],
        size: [usize; 2],
        max_error: f64,
    ) -> Self {
        let exact = |col: usize, row: usize| {
            cell(t, frame, &dst_gt, dst_geographic, (off[0] + col) as f64 + 0.5, (off[1] + row) as f64 + 0.5)
        };
        Self { m: interpolate(exact, direction_error, size, max_error), off, size }
    }

    /// [`Self::approx`] on up to `threads` threads (0 for all available),
    /// with the same values, bit for bit; a `max_error` of 0 is the exact
    /// [`Self::window`].
    ///
    /// `transformer()` builds a transformer on each thread, as for
    /// [`warp_to_par`]: one over libproj isn't
    /// `Sync`. The threads take the exact turn's rows, or the interpolated
    /// one's blocks, in turn. It is worth it for an exact turn, or over a
    /// pole; elsewhere an interpolated turn takes about as long as building
    /// the threads' transformers.
    ///
    /// Errors with a `transformer()` error, or if a thread panicked.
    #[allow(clippy::too_many_arguments)]
    pub fn approx_par<X: Transformer>(
        transformer: impl Fn() -> Result<X, String> + Sync,
        frame: PairFrame,
        dst_gt: [f64; 6],
        dst_geographic: bool,
        off: [usize; 2],
        size: [usize; 2],
        max_error: f64,
        threads: usize,
    ) -> Result<Self, String> {
        let exact = |t: &X, col: usize, row: usize| {
            cell(t, frame, &dst_gt, dst_geographic, (off[0] + col) as f64 + 0.5, (off[1] + row) as f64 + 0.5)
        };
        let m = interpolate_par(transformer, exact, direction_error, size, max_error, threads)?;
        Ok(Self { m, off, size })
    }

    /// The turn for world-axis components through a
    /// [`GenImgProjTransformer`], whose geotransforms and CRS kinds it
    /// knows. `None` if it was built with
    /// [`GenImgProjTransformer::with_backend`], which does not say whether
    /// either side is lon/lat: use [`TurnField::new`] then.
    pub fn for_gen_img(t: &GenImgProjTransformer, size: [usize; 2]) -> Option<Self> {
        Self::for_gen_img_window(t, [0, 0], size)
    }

    /// [`Self::for_gen_img`] for a window of the destination, as
    /// [`Self::window`].
    pub fn for_gen_img_window(t: &GenImgProjTransformer, off: [usize; 2], size: [usize; 2]) -> Option<Self> {
        Self::for_gen_img_approx(t, off, size, 0.0)
    }

    /// [`Self::for_gen_img_window`], interpolated to about `max_error`
    /// degrees, as [`Self::approx`].
    pub fn for_gen_img_approx(
        t: &GenImgProjTransformer,
        off: [usize; 2],
        size: [usize; 2],
        max_error: f64,
    ) -> Option<Self> {
        let (src_gt, dst_gt) = t.geotransforms();
        let (Some(src_geographic), Some(dst_geographic)) = t.geographic() else {
            return None;
        };
        let frame = PairFrame::World { src_gt, src_geographic };
        Some(Self::approx(t, frame, dst_gt, dst_geographic, off, size, max_error))
    }

    /// Destination size, `[ncol, nrow]`.
    pub fn size(&self) -> [usize; 2] {
        self.size
    }

    /// The first pixel's `[column, row]` in the transformer's destination
    /// grid: `[0, 0]` unless made with [`Self::window`].
    pub fn offset(&self) -> [usize; 2] {
        self.off
    }

    /// The matrix at a pixel of the turn's window (see the field docs); NaN where
    /// the pixel has no source position.
    pub fn matrix(&self, col: usize, row: usize) -> [f64; 4] {
        self.m[row * self.size[0] + col]
    }

    /// The angle, in degrees counterclockwise, from the destination's +x
    /// axis to the image of the source frame's +u axis at a pixel.
    pub fn angle(&self, col: usize, row: usize) -> f64 {
        let m = self.matrix(col, row);
        m[2].atan2(m[0]).to_degrees()
    }

    /// Turn one destination slice in place: `u` and `v` row-major over the
    /// destination. A pixel where either component is `nodata` (or NaN)
    /// is missing in both afterwards, since half a vector cannot be
    /// turned: both become `nodata`, or NaN without one (zero for an
    /// integer type without one). Pixels with no source position are left
    /// as they are.
    pub fn apply_planar<T: Sample>(&self, u: &mut [T], v: &mut [T], nodata: Option<f64>) {
        assert!(u.len() == self.m.len() && v.len() == self.m.len(), "slices must match the turn's size");
        for ((a, b), m) in u.iter_mut().zip(v.iter_mut()).zip(&self.m) {
            (*a, *b) = turn_one(m, *a, *b, [nodata; 2]);
        }
    }

    /// As [`Self::apply_planar`], for pixel-interleaved `(u, v)` pairs,
    /// as [`warp`] returns them for a two-band source.
    pub fn apply_interleaved<T: Sample>(&self, uv: &mut [T], nodata: Option<f64>) {
        self.apply_pairs(uv, [nodata; 2]);
    }

    /// [`Self::apply_interleaved`] with a nodata value for each component.
    fn apply_pairs<T: Sample>(&self, uv: &mut [T], nodata: [Option<f64>; 2]) {
        assert!(uv.len() == 2 * self.m.len(), "pairs must match the turn's size");
        turn_all(&self.m, uv, nodata);
    }
}

/// The largest block [`TurnField::approx`] interpolates across, in pixels.
const BLOCK: usize = 64;

/// The blocks of a turn, each by two opposite corner pixels, both included,
/// row by row. Neighbours share their edge pixels.
fn blocks([ncol, nrow]: [usize; 2]) -> impl Iterator<Item = ([usize; 2], [usize; 2])> {
    let starts = |n: usize| (0..if n == 0 { 0 } else { (n - 1).max(1) }).step_by(BLOCK);
    starts(nrow).flat_map(move |r| {
        starts(ncol).map(move |c| ([c, r], [(c + BLOCK).min(ncol - 1), (r + BLOCK).min(nrow - 1)]))
    })
}

fn thread_count(threads: usize) -> usize {
    match threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    }
}

/// The matrix at each pixel, row by row: `exact` at every one if `max_error`
/// (degrees) is 0, else as [`TurnField::approx`], `error` giving the angle in
/// radians between an interpolated matrix and the exact one.
fn interpolate<const N: usize>(
    exact: impl Fn(usize, usize) -> [f64; N],
    error: impl Fn(&[f64; N], &[f64; N]) -> f64,
    size: [usize; 2],
    max_error: f64,
) -> Vec<[f64; N]> {
    let [ncol, nrow] = size;
    if max_error.is_nan() || max_error <= 0.0 {
        return (0..ncol * nrow).map(|i| exact(i % ncol, i / ncol)).collect();
    }
    let mut b = Blocks::new(exact, error, size, max_error);
    for (from, to) in blocks(size) {
        b.fill(from, to);
    }
    b.m
}

/// [`interpolate`] on up to `threads` threads, with the same values.
fn interpolate_par<const N: usize, X: Transformer>(
    transformer: impl Fn() -> Result<X, String> + Sync,
    exact: impl Fn(&X, usize, usize) -> [f64; N] + Sync,
    error: impl Fn(&[f64; N], &[f64; N]) -> f64 + Sync,
    size: [usize; 2],
    max_error: f64,
    threads: usize,
) -> Result<Vec<[f64; N]>, String> {
    let threads = thread_count(threads);
    let [ncol, nrow] = size;
    if threads == 1 || ncol == 0 || nrow == 0 {
        let t = transformer()?;
        return Ok(interpolate(|c, r| exact(&t, c, r), error, size, max_error));
    }
    if max_error.is_nan() || max_error <= 0.0 {
        let per = nrow.div_ceil(threads * 4);
        let n = nrow.div_ceil(per);
        let order: Vec<usize> = (0..n).collect();
        let bands = in_parallel_with(n, &order, threads, &transformer, |t: &mut X, i| {
            let r0 = i * per;
            interpolate(|c, r| exact(t, c, r0 + r), &error, [ncol, per.min(nrow - r0)], 0.0)
        })?;
        return Ok(bands.concat());
    }
    let bs: Vec<_> = blocks(size).collect();
    let order: Vec<usize> = (0..bs.len()).collect();
    let filled = in_parallel_with(bs.len(), &order, threads, &transformer, |t: &mut X, i| {
        let ([c0, r0], [c1, r1]) = bs[i];
        let (w, h) = (c1 - c0 + 1, r1 - r0 + 1);
        let mut b = Blocks::new(|c, r| exact(t, c0 + c, r0 + r), &error, [w, h], max_error);
        b.fill([0, 0], [w - 1, h - 1]);
        (b.m, b.done)
    })?;
    // Put together in the order `interpolate` fills them. On an edge two
    // blocks share, a pixel either has exact is exact, and any other is
    // the later block's.
    let mut m = vec![[f64::NAN; N]; ncol * nrow];
    let mut done = vec![false; ncol * nrow];
    for (&([c0, r0], [c1, r1]), (bm, bdone)) in bs.iter().zip(filled) {
        let w = c1 - c0 + 1;
        for r in r0..=r1 {
            let (at, from) = (r * ncol + c0, (r - r0) * w);
            // the first row and column may be an earlier block's
            let shared = if r == r0 { w } else { 1 };
            for k in 0..shared {
                if !done[at + k] {
                    (m[at + k], done[at + k]) = (bm[from + k], bdone[from + k]);
                }
            }
            m[at + shared..at + w].copy_from_slice(&bm[from + shared..from + w]);
            done[at + shared..at + w].copy_from_slice(&bdone[from + shared..from + w]);
        }
    }
    Ok(m)
}

/// The state of [`interpolate`]: matrices so far, and which of them are
/// exact.
struct Blocks<F, E, const N: usize> {
    exact: F,
    error: E,
    m: Vec<[f64; N]>,
    done: Vec<bool>,
    ncol: usize,
    /// Radians.
    max_error: f64,
}

impl<const N: usize, F: Fn(usize, usize) -> [f64; N], E: Fn(&[f64; N], &[f64; N]) -> f64> Blocks<F, E, N> {
    /// `max_error` in degrees.
    fn new(exact: F, error: E, [ncol, nrow]: [usize; 2], max_error: f64) -> Self {
        Blocks {
            exact,
            error,
            m: vec![[f64::NAN; N]; ncol * nrow],
            done: vec![false; ncol * nrow],
            ncol,
            max_error: max_error.to_radians(),
        }
    }

    fn at(&mut self, col: usize, row: usize) -> [f64; N] {
        let i = row * self.ncol + col;
        if !self.done[i] {
            self.m[i] = (self.exact)(col, row);
            self.done[i] = true;
        }
        self.m[i]
    }

    /// Fill the block between two opposite corner pixels, both included.
    fn fill(&mut self, [c0, r0]: [usize; 2], [c1, r1]: [usize; 2]) {
        let corners = [self.at(c0, r0), self.at(c1, r0), self.at(c0, r1), self.at(c1, r1)];
        if c1 - c0 < 2 && r1 - r0 < 2 {
            return;
        }
        let (w, h) = ((c1 - c0).max(1) as f64, (r1 - r0).max(1) as f64);
        let between = |c: usize, r: usize| -> [f64; N] {
            let (x, y) = ((c - c0) as f64 / w, (r - r0) as f64 / h);
            std::array::from_fn(|k| {
                let top = corners[0][k] + (corners[1][k] - corners[0][k]) * x;
                let bottom = corners[2][k] + (corners[3][k] - corners[2][k]) * x;
                top + (bottom - top) * y
            })
        };
        let (cm, rm) = ((c0 + c1) / 2, (r0 + r1) / 2);
        // The middles, a split's new corners, then the quarter points, its
        // blocks' middles: where the turn is an even rotation across the
        // block, the error is nil at the middles and largest near those.
        let (ca, cb, ra, rb) = ((c0 + cm) / 2, (cm + c1) / 2, (r0 + rm) / 2, (rm + r1) / 2);
        let middles = [(cm, rm), (cm, r0), (cm, r1), (c0, rm), (c1, rm)];
        let quarters = [(ca, ra), (cb, ra), (ca, rb), (cb, rb)];
        let good = middles.iter().chain(&quarters).all(|&(c, r)| {
            let m = self.at(c, r);
            // a NaN fails
            (self.error)(&between(c, r), &m) <= self.max_error
        });
        if good {
            for r in r0..=r1 {
                for c in c0..=c1 {
                    let i = r * self.ncol + c;
                    if !self.done[i] {
                        self.m[i] = between(c, r);
                    }
                }
            }
            return;
        }
        // a side one pixel long has nothing to split
        let cols = if cm > c0 { vec![(c0, cm), (cm, c1)] } else { vec![(c0, c1)] };
        let rows = if rm > r0 { vec![(r0, rm), (rm, r1)] } else { vec![(r0, r1)] };
        for &(ra, rb) in &rows {
            for &(ca, cb) in &cols {
                self.fill([ca, ra], [cb, rb]);
            }
        }
    }
}

/// The largest angle, in radians, between the images of one vector under
/// `a` and `b`, over the two axes and the two diagonals. NaN if either has
/// a NaN.
fn direction_error(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    // f64::max would drop a NaN
    [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0)]
        .into_iter()
        .map(|(u, v)| {
            let (p, q) = ((a[0] * u + a[1] * v, a[2] * u + a[3] * v), (b[0] * u + b[1] * v, b[2] * u + b[3] * v));
            (p.0 * q.1 - p.1 * q.0).atan2(p.0 * q.0 + p.1 * q.1).abs()
        })
        .fold(0.0, |w, v| if v > w || v.is_nan() { v } else { w })
}

/// Warp a vector pair and turn it: `src` holds two pixel-interleaved bands,
/// `u` then `v`, and `turn` is the turn for the same transformer and
/// destination window. With a destination offset in `opts`
/// ([`WarpOptions::with_dst_offset`]) that is a [`TurnField::window`] at the
/// same offset.
///
/// The pair goes through one two-band warp, so both components get the
/// same kernel weights, under [`BandNodata::AnyBand`] whatever `opts` says:
/// a source pixel missing either component is dropped from both, so no
/// destination pixel mixes a component's nodata value in or keeps half a
/// vector (GDAL's `UNIFIED_SRC_NODATA=YES` does the first, its default
/// does the second at a mask edge with nearest). For a float type with no
/// destination nodata, missing pixels are NaN rather than zero, which would
/// read as calm water. With nodata per band, each component is missing as
/// its own band's value.
///
/// Returns `dst_ncol * dst_nrow` turned pairs, interleaved.
///
/// # Panics
///
/// If `src` doesn't have two bands, or `turn`'s size or offset isn't the
/// warp's: another window's turn would point the vectors the wrong way.
pub fn warp_pair<T: Sample>(
    t: &impl Transformer,
    src: &SourceBuffer<'_, T>,
    dst_ncol: usize,
    dst_nrow: usize,
    turn: &TurnField,
    opts: &WarpOptions,
) -> Vec<T> {
    let (o, fill) = pair_options::<T>(src.nbands, [dst_ncol, dst_nrow], turn, opts);
    let mut out = warp(t, src, dst_ncol, dst_nrow, &o);
    turn.apply_pairs(&mut out, fill);
    out
}

/// [`warp_pair`] on up to `threads` threads (0 for all available), with the
/// same values, bit for bit. `transformer()` builds a transformer on each
/// thread, as for [`warp_par`]; for `turn` on threads, see
/// [`TurnField::approx_par`].
///
/// Errors with a `transformer()` error, or if a thread panicked.
///
/// # Panics
///
/// As [`warp_pair`].
pub fn warp_pair_par<T: Sample + Sync + Send, X: Transformer>(
    transformer: impl Fn() -> Result<X, String> + Sync,
    src: &SourceBuffer<'_, T>,
    dst_ncol: usize,
    dst_nrow: usize,
    turn: &TurnField,
    opts: &WarpOptions,
    threads: usize,
) -> Result<Vec<T>, String> {
    let (o, fill) = pair_options::<T>(src.nbands, [dst_ncol, dst_nrow], turn, opts);
    let threads = thread_count(threads);
    let mut out = warp_par(transformer, src, dst_ncol, dst_nrow, &o, threads)?;
    if threads == 1 || out.is_empty() {
        turn.apply_pairs(&mut out, fill);
        return Ok(out);
    }
    let per = turn.m.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (uv, m) in out.chunks_mut(2 * per).zip(turn.m.chunks(per)) {
            s.spawn(move || turn_all(m, uv, fill));
        }
    });
    Ok(out)
}

/// The options [`warp_pair`] warps both components with, and the value a
/// missing one is written as (None for NaN, or an integer type's zero).
fn pair_options<T: Sample>(
    nbands: usize,
    size: [usize; 2],
    turn: &TurnField,
    opts: &WarpOptions,
) -> (WarpOptions, [Option<f64>; 2]) {
    assert_eq!(nbands, 2, "warp_pair takes two bands, u then v");
    assert_eq!(turn.size, size, "the turn must match the destination size");
    assert_eq!(
        turn.off,
        [opts.dst_col_off, opts.dst_row_off],
        "the turn must match the destination offset (see TurnField::window)"
    );
    let mut o = opts.clone();
    o.band_nodata = BandNodata::AnyBand;
    let fill = fill_of(opts);
    if fill == [None; 2] && T::from_f64(f64::NAN).is_nan() {
        o.dst_nodata = DstNodata::Value(f64::NAN);
    }
    (o, fill)
}

/// What a missing component is written as: None for NaN, or an integer type's
/// zero.
fn fill_of(opts: &WarpOptions) -> [Option<f64>; 2] {
    [0, 1].map(|b| {
        let v = match &opts.dst_nodata {
            DstNodata::Value(v) => Some(*v),
            DstNodata::PerBand(v) => v.get(b).copied(),
            DstNodata::None => None,
            DstNodata::FromSource => nodata_of(&opts.src_nodata, b),
        };
        v.filter(|v| !v.is_nan())
    })
}

/// Band `b`'s value.
fn nodata_of(nodata: &Nodata, b: usize) -> Option<f64> {
    match nodata {
        Nodata::Value(v) => Some(*v),
        Nodata::PerBand(v) => v.get(b).copied(),
        Nodata::None => None,
    }
}

/// Pixel-interleaved pairs, each through its own matrix.
fn turn_all<T: Sample>(m: &[[f64; 4]], uv: &mut [T], nodata: [Option<f64>; 2]) {
    for (p, m) in uv.chunks_exact_mut(2).zip(m) {
        (p[0], p[1]) = turn_one(m, p[0], p[1], nodata);
    }
}

/// One pair through matrix `m`, with the missing rule of
/// [`TurnField::apply_planar`].
#[inline]
fn turn_one<T: Sample>(m: &[f64; 4], a: T, b: T, nodata: [Option<f64>; 2]) -> (T, T) {
    let (x, y) = (a.to_f64(), b.to_f64());
    let missing = |z: f64, nd: Option<f64>| z.is_nan() || nd == Some(z);
    if missing(x, nodata[0]) || missing(y, nodata[1]) {
        return neither(nodata);
    }
    let (p, q) = (m[0] * x + m[1] * y, m[2] * x + m[3] * y);
    let w = p.hypot(q);
    if !w.is_finite() {
        return (a, b);
    }
    if w == 0.0 {
        return (T::from_f64(0.0), T::from_f64(0.0));
    }
    let k = x.hypot(y) / w;
    (put(p * k, nodata[0]), put(q * k, nodata[1]))
}

/// A missing pair.
fn neither<T: Sample>(nodata: [Option<f64>; 2]) -> (T, T) {
    let f = |nd: Option<f64>| T::from_f64(nd.unwrap_or(f64::NAN));
    (f(nodata[0]), f(nodata[1]))
}

/// A turned value, moved off nodata if it lands on it, as the warp does.
#[inline]
fn put<T: Sample>(z: f64, nodata: Option<f64>) -> T {
    let s = T::from_f64(z);
    if nodata == Some(s.to_f64()) { s.step_off() } else { s }
}

/// The matrix at destination pixel `(x, y)` (pixel coordinates).
fn cell(
    t: &impl Transformer,
    frame: PairFrame,
    dst_gt: &[f64; 6],
    dst_geographic: bool,
    x: f64,
    y: f64,
) -> [f64; 4] {
    const NAN: [f64; 4] = [f64::NAN; 4];
    // destination pixel step -> source pixel step, then inverted
    let Some(j) = t.jacobian(true, x, y) else { return NAN };
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if !det.is_finite() || det == 0.0 {
        return NAN;
    }
    let k = [[j[1][1] / det, -j[0][1] / det], [-j[1][0] / det, j[0][0] / det]];

    // the source frame's two axes as source pixel steps (columns of s)
    let s = match frame {
        PairFrame::Index => [[1.0, 0.0], [0.0, 1.0]],
        PairFrame::World { src_gt: g, src_geographic } => {
            let d = g[1] * g[5] - g[2] * g[4];
            if d == 0.0 {
                return NAN;
            }
            // inverse of the geotransform's linear part: world -> pixel
            let mut s = [[g[5] / d, -g[2] / d], [-g[4] / d, g[1] / d]];
            if src_geographic {
                // per metre east and north at the source point
                let mut px = [x];
                let mut py = [y];
                if !t.transform(true, &mut px, &mut py)[0] {
                    return NAN;
                }
                let lat = (g[3] + px[0] * g[4] + py[0] * g[5]).clamp(-89.999_999, 89.999_999);
                let (ke, kn) = metres_per_degree(lat);
                s[0][0] /= ke;
                s[1][0] /= ke;
                s[0][1] /= kn;
                s[1][1] /= kn;
            }
            s
        }
    };

    // destination pixel steps -> destination world steps
    let gd = [[dst_gt[1], dst_gt[2]], [dst_gt[4], dst_gt[5]]];
    let mut m = mul(&gd, &mul(&k, &s));
    if dst_geographic {
        // degrees -> metres east and north, so directions are on the ground
        let lat = dst_gt[3] + x * dst_gt[4] + y * dst_gt[5];
        let (ke, kn) = metres_per_degree(lat.clamp(-89.999_999, 89.999_999));
        m[0][0] *= ke;
        m[0][1] *= ke;
        m[1][0] *= kn;
        m[1][1] *= kn;
    }
    if frame == PairFrame::Index {
        // index steps have no common length: one per axis, on the ground
        let (n0, n1) = (m[0][0].hypot(m[1][0]), m[0][1].hypot(m[1][1]));
        m = [[m[0][0] / n0, m[0][1] / n1], [m[1][0] / n0, m[1][1] / n1]];
    }
    let out = [m[0][0], m[0][1], m[1][0], m[1][1]];
    if out.iter().all(|v| v.is_finite()) { out } else { NAN }
}

fn mul(a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

// ---------------------------------------------------------------------------
// Through three dimensions
// ---------------------------------------------------------------------------

/// East and north at a longitude and latitude, given as `(sin, cos)`, as
/// unit vectors in earth-centred axes (x to 0E on the equator, z to the north
/// pole).
#[inline]
fn east_north((sl, cl): (f64, f64), (sp, cp): (f64, f64)) -> [[f64; 3]; 2] {
    [[-sl, cl, 0.0], [-sp * cl, -sp * sl, cp]]
}

/// Arrows east and north on a lon/lat source, as three-dimensional vectors:
/// for a warp that is right up to and over a pole.
///
/// Next to a pole, east and north point different ways from one source cell
/// to the next, so resampling `u` and `v` there mixes components along
/// different axes. As vectors in earth-centred axes the same arrows can be
/// resampled anywhere. Then [`CartesianTurn`] brings each onto the
/// destination map, where it points along its image there, at its own speed.
///
/// Away from the poles this gives nearly what [`warp_pair`] does, and with
/// [`ResampleAlg::NearestNeighbour`] a little better: the arrow is turned
/// from the frame of the cell it was read from, not that of the pixel. A mean
/// of arrows that point different ways is shorter than they are, and on a
/// coarse grid the earth's curvature counts here too: halfway between two
/// cells of 1 degree by 4e-5 of the speed, of 5 degrees by 1e-3.
///
/// ```
/// use rwarp::transform::GenImgProjTransformer;
/// use rwarp::turn::{CartesianPair, CartesianTurn};
/// use rwarp::warp::{ResampleAlg, SourceBuffer, WarpOptions};
///
/// // eastward and northward currents, 1 degree, south of 40S, interleaved
/// let uv = [0.2f32, 0.0].repeat(360 * 50);
/// let src = SourceBuffer { data: &uv[..], ncol: 360, nrow: 50, nbands: 2, col_off: 0, row_off: 0 };
/// let src_gt = [0.0, 1.0, 0.0, -40.0, 0.0, -1.0];
/// let dst_gt = [-4e6, 1e5, 0.0, 4e6, 0.0, -1e5];
/// let t = GenImgProjTransformer::new("EPSG:4326", src_gt, "EPSG:3031", dst_gt)?
///     .with_source_size([360, 50]);
/// let opts = WarpOptions::new(ResampleAlg::Bilinear);
/// let turn = CartesianTurn::for_gen_img(&t, [0, 0], [80, 80], 0.01).expect("a lon/lat source");
/// let out: Vec<f32> = CartesianPair::new(&src, src_gt, &opts).warp(&t, &turn, &opts);
/// assert_eq!(out.len(), 80 * 80 * 2);
/// # Ok::<(), String>(())
/// ```
#[derive(Debug, Clone)]
pub struct CartesianPair {
    /// Pixel-interleaved x, y, z; all NaN where the pair is missing.
    xyz: Vec<f64>,
    size: [usize; 2],
    off: [usize; 2],
}

impl CartesianPair {
    /// The vectors of a source window with two pixel-interleaved bands,
    /// eastward then northward, on the lon/lat grid (degrees) `src_gt`, the
    /// whole grid's geotransform.
    ///
    /// A pixel missing either component is missing: where it is NaN or its
    /// band's `src_nodata` in `opts`, or where `opts` has a `mask_band` that
    /// is zero. The rest of `opts` isn't used here.
    ///
    /// # Panics
    ///
    /// If `src` doesn't have two bands, or its data isn't its size.
    pub fn new<T: Sample>(src: &SourceBuffer<'_, T>, src_gt: [f64; 6], opts: &WarpOptions) -> Self {
        assert_eq!(src.nbands, 2, "a vector pair has two bands, u then v");
        assert_eq!(src.data.len(), 2 * src.ncol * src.nrow, "the data must match the window's size");
        let g = src_gt;
        let nodata = [0, 1].map(|b| nodata_of(&opts.src_nodata, b));
        let centre = |col: usize, row: usize| ((src.col_off + col) as f64 + 0.5, (src.row_off + row) as f64 + 0.5);
        let sin_cos = |deg: f64| deg.to_radians().sin_cos();
        let north_up = g[2] == 0.0 && g[4] == 0.0;
        let lons: Vec<_> = (0..src.ncol).map(|c| sin_cos(g[0] + centre(c, 0).0 * g[1])).collect();
        let mut xyz = Vec::with_capacity(3 * src.ncol * src.nrow);
        for row in 0..src.nrow {
            let lat = sin_cos(g[3] + centre(0, row).1 * g[5]);
            for (col, &lon) in lons.iter().enumerate() {
                let p = &src.data[2 * (row * src.ncol + col)..][..2];
                let uv = [p[0].to_f64(), p[1].to_f64()];
                if (0..2).any(|b| uv[b].is_nan() || nodata[b] == Some(uv[b]))
                    || opts.mask_band.is_some_and(|b| uv[b] == 0.0)
                {
                    xyz.extend([f64::NAN; 3]);
                    continue;
                }
                let [e, n] = if north_up {
                    east_north(lon, lat)
                } else {
                    let (x, y) = centre(col, row);
                    east_north(sin_cos(g[0] + x * g[1] + y * g[2]), sin_cos(g[3] + x * g[4] + y * g[5]))
                };
                xyz.extend((0..3).map(|k| uv[0] * e[k] + uv[1] * n[k]));
            }
        }
        Self { xyz, size: [src.ncol, src.nrow], off: [src.col_off, src.row_off] }
    }

    /// Warp the vectors to `turn`'s window of the destination and bring them
    /// onto the map: pixel-interleaved pairs along the destination's x and
    /// y, or east and north for a lon/lat one, as [`warp_pair`] returns
    /// them. `turn` is for the same transformer, and `opts` the options the
    /// vectors were made with.
    ///
    /// Missing pairs are written as for [`warp_pair`]: the destination
    /// nodata of `opts`, or NaN for a float type without one. A pixel with no
    /// turn is missing.
    ///
    /// # Panics
    ///
    /// If `turn`'s offset isn't the one in `opts`, or `opts` has excluded
    /// values or a method that takes each component on its own (mode, the
    /// quantiles, min, max and RMS), which mean nothing for vectors.
    pub fn warp<T: Sample>(&self, t: &impl Transformer, turn: &CartesianTurn, opts: &WarpOptions) -> Vec<T> {
        let (o, fill) = self.options(turn, opts);
        let xyz: Vec<f64> = warp_to(t, &self.buffer(), turn.size[0], turn.size[1], &o);
        let mut out = vec![T::zero(); 2 * turn.m.len()];
        map_all(&turn.m, &xyz, &mut out, fill);
        out
    }

    /// [`Self::warp`] on up to `threads` threads (0 for all available), with
    /// the same values, bit for bit. `transformer()` builds a transformer on
    /// each thread, as for [`warp_par`].
    ///
    /// Errors with a `transformer()` error, or if a thread panicked.
    ///
    /// # Panics
    ///
    /// As [`Self::warp`].
    pub fn warp_par<T: Sample + Sync + Send, X: Transformer>(
        &self,
        transformer: impl Fn() -> Result<X, String> + Sync,
        turn: &CartesianTurn,
        opts: &WarpOptions,
        threads: usize,
    ) -> Result<Vec<T>, String> {
        let (o, fill) = self.options(turn, opts);
        let threads = thread_count(threads);
        let xyz: Vec<f64> = warp_to_par(transformer, &self.buffer(), turn.size[0], turn.size[1], &o, threads)?;
        let mut out = vec![T::zero(); 2 * turn.m.len()];
        let per = turn.m.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for ((out, xyz), m) in out.chunks_mut(2 * per).zip(xyz.chunks(3 * per)).zip(turn.m.chunks(per)) {
                if threads == 1 {
                    map_all(m, xyz, out, fill);
                } else {
                    s.spawn(move || map_all(m, xyz, out, fill));
                }
            }
        });
        Ok(out)
    }

    fn buffer(&self) -> SourceBuffer<'_, f64> {
        SourceBuffer {
            data: &self.xyz,
            ncol: self.size[0],
            nrow: self.size[1],
            nbands: 3,
            col_off: self.off[0],
            row_off: self.off[1],
        }
    }

    /// The options for the three-band warp, and a missing pair's values.
    fn options(&self, turn: &CartesianTurn, opts: &WarpOptions) -> (WarpOptions, [Option<f64>; 2]) {
        assert_eq!(
            turn.off,
            [opts.dst_col_off, opts.dst_row_off],
            "the turn must match the destination offset"
        );
        assert!(
            matches!(
                opts.alg,
                ResampleAlg::NearestNeighbour
                    | ResampleAlg::Bilinear
                    | ResampleAlg::Cubic
                    | ResampleAlg::CubicSpline
                    | ResampleAlg::Lanczos
                    | ResampleAlg::Average
            ),
            "{:?} takes each component on its own, which means nothing for vectors",
            opts.alg
        );
        assert!(opts.average.excluded_values.is_empty(), "excluded values mean nothing for vectors");
        let fill = fill_of(opts);
        let mut o = opts.clone();
        o.band_nodata = BandNodata::AnyBand;
        o.src_nodata = Nodata::None;
        o.dst_nodata = DstNodata::Value(f64::NAN);
        o.mask_band = None;
        (o, fill)
    }
}

/// Per destination pixel, the 2x3 map from a vector in earth-centred axes to
/// components along the destination's world axes, for [`CartesianPair`].
///
/// Unlike [`TurnField`]'s matrices, which turn with east and north, these are
/// smooth over a pole of the source. So they are exact there, and
/// interpolating them is as quick there as elsewhere.
#[derive(Debug, Clone)]
pub struct CartesianTurn {
    /// Two rows of three; NaN where the pixel has no source position.
    m: Vec<[f64; 6]>,
    off: [usize; 2],
    size: [usize; 2],
}

impl CartesianTurn {
    /// The turn for a window of the destination, `size` pixels
    /// (`[ncol, nrow]`) from column and row `off` of `t`'s grid. `t`'s source
    /// is the lon/lat grid (degrees) `src_gt`, and its destination grid is
    /// `dst_gt`, lon/lat in degrees if `dst_geographic`; both are the whole
    /// grids' geotransforms.
    ///
    /// Interpolated between pixels to about `max_error` degrees, as
    /// [`TurnField::approx`]; 0 is exact at every pixel. `t` is best an exact
    /// transformer, not an
    /// [`ApproxTransformer`](crate::approx::ApproxTransformer), whose slope
    /// between its samples isn't the map's. It is used in both directions.
    pub fn new(
        t: &impl Transformer,
        src_gt: [f64; 6],
        dst_gt: [f64; 6],
        dst_geographic: bool,
        off: [usize; 2],
        size: [usize; 2],
        max_error: f64,
    ) -> Self {
        let exact = |col: usize, row: usize| {
            cell_3d(t, &src_gt, &dst_gt, dst_geographic, (off[0] + col) as f64 + 0.5, (off[1] + row) as f64 + 0.5)
        };
        Self { m: interpolate(exact, direction_error_3d, size, max_error), off, size }
    }

    /// [`Self::new`] on up to `threads` threads (0 for all available), with
    /// the same values, bit for bit; `transformer()` as for
    /// [`TurnField::approx_par`].
    ///
    /// Errors with a `transformer()` error, or if a thread panicked.
    #[allow(clippy::too_many_arguments)]
    pub fn new_par<X: Transformer>(
        transformer: impl Fn() -> Result<X, String> + Sync,
        src_gt: [f64; 6],
        dst_gt: [f64; 6],
        dst_geographic: bool,
        off: [usize; 2],
        size: [usize; 2],
        max_error: f64,
        threads: usize,
    ) -> Result<Self, String> {
        let exact = |t: &X, col: usize, row: usize| {
            cell_3d(t, &src_gt, &dst_gt, dst_geographic, (off[0] + col) as f64 + 0.5, (off[1] + row) as f64 + 0.5)
        };
        let m = interpolate_par(transformer, exact, direction_error_3d, size, max_error, threads)?;
        Ok(Self { m, off, size })
    }

    /// [`Self::new`] through a [`GenImgProjTransformer`], whose geotransforms
    /// and CRS kinds it knows. `None` if its source isn't lon/lat, or if it
    /// was built with [`GenImgProjTransformer::with_backend`], which does not
    /// say.
    pub fn for_gen_img(
        t: &GenImgProjTransformer,
        off: [usize; 2],
        size: [usize; 2],
        max_error: f64,
    ) -> Option<Self> {
        let (src_gt, dst_gt) = t.geotransforms();
        let (Some(true), Some(dst_geographic)) = t.geographic() else {
            return None;
        };
        Some(Self::new(t, src_gt, dst_gt, dst_geographic, off, size, max_error))
    }

    /// Destination size, `[ncol, nrow]`.
    pub fn size(&self) -> [usize; 2] {
        self.size
    }

    /// The first pixel's `[column, row]` in the transformer's destination
    /// grid.
    pub fn offset(&self) -> [usize; 2] {
        self.off
    }

    /// The matrix at a pixel of the turn's window: the destination's x (or
    /// east) row, then y (or north). Only the direction it gives means
    /// anything, not the length. NaN where the pixel has no source position.
    pub fn matrix(&self, col: usize, row: usize) -> [[f64; 3]; 2] {
        let m = self.m[row * self.size[0] + col];
        [[m[0], m[1], m[2]], [m[3], m[4], m[5]]]
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: &[f64], b: &[f64]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let w = dot(&a, &a).sqrt();
    a.map(|v| v / w)
}

/// As [`direction_error`], over vectors tangent to the earth, which are those
/// in the plane of `b`'s rows.
fn direction_error_3d(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let e1 = unit([b[0], b[1], b[2]]);
    let e2 = cross(&unit(cross(&b[..3], &b[3..])), &e1);
    let on = |m: &[f64; 6]| [dot(&m[..3], &e1), dot(&m[..3], &e2), dot(&m[3..], &e1), dot(&m[3..], &e2)];
    direction_error(&on(a), &on(b))
}

/// Pixel-interleaved vectors to pairs, each through its own matrix.
fn map_all<T: Sample>(m: &[[f64; 6]], xyz: &[f64], out: &mut [T], nodata: [Option<f64>; 2]) {
    for ((o, p), m) in out.chunks_exact_mut(2).zip(xyz.chunks_exact(3)).zip(m) {
        (o[0], o[1]) = map_one(m, p, nodata);
    }
}

/// A vector's direction on the map, with the length of its part along the
/// ground. What is normal to it is left from resampling over a curved earth.
#[inline]
fn map_one<T: Sample>(m: &[f64; 6], p: &[f64], nodata: [Option<f64>; 2]) -> (T, T) {
    let (x, y) = (dot(&m[..3], p), dot(&m[3..], p));
    let w = x.hypot(y);
    if !w.is_finite() {
        return neither(nodata);
    }
    if w == 0.0 {
        return (put(0.0, nodata[0]), put(0.0, nodata[1]));
    }
    let up = dot(&unit(cross(&m[..3], &m[3..])), p);
    let k = (dot(p, p) - up * up).max(0.0).sqrt() / w;
    (put(x * k, nodata[0]), put(y * k, nodata[1]))
}

/// The 2x3 matrix at destination pixel `(x, y)` (pixel coordinates).
///
/// Steps are taken on the earth, along two directions at right angles, and
/// taken onto the map: at a pole that is as good as anywhere, where a step on
/// the map is a jump in longitude.
fn cell_3d(t: &impl Transformer, src_gt: &[f64; 6], dst_gt: &[f64; 6], dst_geographic: bool, x: f64, y: f64) -> [f64; 6] {
    const NAN: [f64; 6] = [f64::NAN; 6];
    let g = src_gt;
    let d = g[1] * g[5] - g[2] * g[4];
    let (mut px, mut py) = ([x], [y]);
    if d == 0.0 || !t.transform(true, &mut px, &mut py)[0] {
        return NAN;
    }
    let lon = g[0] + px[0] * g[1] + py[0] * g[2];
    let lat = (g[3] + px[0] * g[4] + py[0] * g[5]).clamp(-90.0, 90.0);
    let (l, p) = (lon.to_radians().sin_cos(), lat.to_radians().sin_cos());
    let up = [p.1 * l.1, p.1 * l.0, p.0];
    let axes = east_north(l, p);

    // the point, then a step each way along east and along north: about 6 m
    const H: f64 = 1e-6;
    let (mut xs, mut ys) = ([0.0; 5], [0.0; 5]);
    for i in 0..5 {
        let (a, o) = if i == 0 {
            (lon, lat)
        } else {
            let (e, h) = (&axes[(i - 1) / 2], if i % 2 == 1 { H } else { -H });
            let q: [f64; 3] = std::array::from_fn(|k| up[k] + h * e[k]);
            let a = q[1].atan2(q[0]).to_degrees();
            // on the point's own side of the seam in longitude
            (a + 360.0 * ((lon - a) / 360.0).round(), q[2].atan2(q[0].hypot(q[1])).to_degrees())
        };
        let (a, o) = (a - g[0], o - g[3]);
        xs[i] = (g[5] * a - g[2] * o) / d;
        ys[i] = (g[1] * o - g[4] * a) / d;
    }
    let ok = t.transform(false, &mut xs, &mut ys);
    if ok.iter().any(|&k| !k) {
        return NAN;
    }
    // Destination pixels per radian along axis `k`. A jump, as at the seam of
    // a lon/lat destination, is all on one side of the point.
    let slope = |k: usize| -> [f64; 2] {
        let (f, b) = (2 * k + 1, 2 * k + 2);
        let fwd = [xs[f] - xs[0], ys[f] - ys[0]];
        let bwd = [xs[0] - xs[b], ys[0] - ys[b]];
        let (nf, nb) = (fwd[0].hypot(fwd[1]), bwd[0].hypot(bwd[1]));
        if nf < 0.1 * nb {
            fwd.map(|v| v / H)
        } else if nb < 0.1 * nf {
            bwd.map(|v| v / H)
        } else {
            [(xs[f] - xs[b]) / (2.0 * H), (ys[f] - ys[b]) / (2.0 * H)]
        }
    };
    let (se, sn) = (slope(0), slope(1));
    // ground metres per radian of the normal's direction, east and north
    let w2 = 1.0 - E2 * p.0 * p.0;
    let (re, rn) = (A / w2.sqrt(), A * (1.0 - E2) / (w2 * w2.sqrt()));
    let (me, mn) = if dst_geographic {
        let lat = dst_gt[3] + x * dst_gt[4] + y * dst_gt[5];
        metres_per_degree(lat.clamp(-89.999_999, 89.999_999))
    } else {
        (1.0, 1.0)
    };
    // pixel steps -> world steps, on the ground for a lon/lat destination
    let world = |s: [f64; 2], r: f64| {
        [(dst_gt[1] * s[0] + dst_gt[2] * s[1]) * me / r, (dst_gt[4] * s[0] + dst_gt[5] * s[1]) * mn / r]
    };
    let (we, wn) = (world(se, re), world(sn, rn));
    let out: [f64; 6] = std::array::from_fn(|i| we[i / 3] * axes[0][i % 3] + wn[i / 3] * axes[1][i % 3]);
    let singular = dot(&cross(&out[..3], &out[3..]), &up) == 0.0;
    if !singular && out.iter().all(|v| v.is_finite()) { out } else { NAN }
}
