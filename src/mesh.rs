//! Quadrilateral meshes: curvilinear grids as cells, for coverage.
//!
//! Stages 1 and 2 of `design/curvilinear-frontend.md`. Unstable: this
//! module changes more often than the rest of the crate and may break at
//! any 0.x minor release; patch releases keep it (decision N4,
//! `design/decisions.md`). A [`QuadMesh`] holds the
//! `(nrow + 1) x (ncol + 1)` corners of a curvilinear grid, validates
//! them, and maps points between the grid's own coordinates ("world", in
//! whatever CRS the corners are given in) and its index space: fractional
//! `(col, row)`, with cell `(row, col)` covering `[col, col + 1) x [row,
//! row + 1)` and row 0 the first row of the arrays as stored. That is the
//! space controlledburn burns in (its `design/grid-frontends.md`).
//!
//! Cells are the straight-edged quadrilaterals through their corners. A
//! [`CellMap`] says how a cell's inside maps to the unit square:
//!
//! - [`CellMap::Bilinear`] is GDAL's geolocation model (the inverse is
//!   rwarp's port of `GDALInverseBilinearInterpolation`). Equal areas in
//!   index space are not equal areas in the world, so index-space coverage
//!   fractions are off by up to about 1.5% of a cell on curved grids.
//! - [`CellMap::EqualArea`] splits each cell into four triangles at a
//!   centre point and the unit square into four matching triangles, with
//!   the unit centre chosen so each pair holds the same share of area. The
//!   map is affine per triangle with one area scale per cell, so an area
//!   fraction of a cell in index space is the same fraction of the cell in
//!   the world, exactly. This is the map for coverage and area methods.
//!
//! The cells of the two maps are the same quadrilaterals; only the
//! interior map differs. Coverage always uses the equal-area map (decision
//! N1, `design/decisions.md`): the ring walk, [`QuadMesh::burn`] and
//! [`QuadMesh::cover_ring`] give world-area fractions whatever map the mesh
//! was built with. The mesh's own map, `Bilinear` by default for GDAL
//! parity, is the one its point methods use: [`QuadMesh::to_index`],
//! [`QuadMesh::to_world`], [`QuadMesh::local`] and [`QuadMesh::world`].
//!
//! No CRS is involved: the module builds with `--no-default-features`.
//!
//! # Rings and burns
//!
//! [`QuadMesh::ring_to_index`] moves a whole world ring into index space
//! (under the equal-area map): every segment is cut where it crosses a
//! cell side or a spoke of the four-triangle split, each cut point placed
//! by its parameter along that edge (so neighbouring rings get bitwise the
//! same point), and any stretch outside the mesh is replaced by an arc of
//! the mesh boundary. Burning the result with controlledburn gives each
//! cell's covered fraction of its world area, exactly for polygons with
//! straight edges in the corners' coordinates. [`QuadMesh::burn`] does
//! that for polygons and points, [`QuadMesh::burn_from`] for polygons in
//! another CRS (densified into the mesh's by bigcurve),
//! [`QuadMesh::cover_ring`] for one small ring through a reused
//! `CoverageWindow`. [`Rectilinear`] is the same front end for grids given
//! by column and row edges.
//!
//! # A mesh as a warp source
//!
//! [`MeshTransformer`] makes a mesh the source of a warp, for data on a
//! curvilinear grid with one value per cell, such as an ocean model's
//! output on a tripolar grid. With a destination grid's geotransform and
//! CRS, it is a [`Transformer`](crate::Transformer) whose source pixels
//! are the mesh's cells:
//!
//! - [`exact_weights`](crate::weights::exact_weights) gives conservative
//!   weights from the mesh to the grid, as fractions of each cell's world
//!   area;
//! - [`warp`](crate::warp::warp) with
//!   [`Footprint::Exact`](crate::warp::Footprint::Exact) and an area
//!   method (`Average`, `Mode`, `Rms`, ...) regrids the data directly.
//!
//! Destination outlines are walked onto the mesh, across a seam or fold,
//! as for any ring. [`QuadMesh::window`] gives a source window's cells.
//!
//! # A mesh as a warp target
//!
//! [`MeshTarget`] makes a mesh the target, for data on a grid (or on
//! geolocation arrays, or on another mesh) regridded onto a curvilinear
//! grid such as an ocean model's. Its target pixels are the mesh's cells,
//! and each goes to the mesh's world coordinates and then through an inner
//! transformer to the source ([`MeshTarget::from_grid`] for a grid with a
//! CRS, or any transformer whose destination geotransform is
//! [`WORLD_GT`]). [`exact_weights`](crate::weights::exact_weights) then
//! gives conservative weights onto the mesh, each cell measured as a
//! target pixel in the source's space, and [`warp`](crate::warp::warp)
//! regrids onto it, with point kernels sampling each cell's centre.
//!
//! # Ownership
//!
//! Every point of the mesh belongs to exactly one cell. Orientation tests
//! on each side are computed once, in one canonical direction, so the two
//! cells that share a side see bitwise the same value. A point on a side
//! belongs to the cell on the side's low-index side: a point on the wall
//! between columns `c - 1` and `c` belongs to column `c`, and a point on
//! the wall between rows `r - 1` and `r` belongs to row `r`, as in a
//! half-open raster. So points on the last column's far wall or the last
//! row's far wall are outside the mesh.
//!
//! # Example
//!
//! ```
//! use rwarp::mesh::{CellMap, QuadMesh};
//!
//! // a 3 x 2 polar sector: columns along the angle, rows along the radius
//! let (ncol, nrow) = (3, 2);
//! let (mut x, mut y) = (Vec::new(), Vec::new());
//! for j in 0..=nrow {
//!     for i in 0..=ncol {
//!         let (r, a) = (10.0 + 5.0 * j as f64, (30.0 * i as f64).to_radians());
//!         x.push(r * a.cos());
//!         y.push(r * a.sin());
//!     }
//! }
//! let mesh = QuadMesh::from_corners(ncol, nrow, x, y, CellMap::EqualArea).unwrap();
//! let p = [12.0, 9.0];
//! let idx = mesh.to_index(p, None).unwrap();
//! let back = mesh.to_world(idx).unwrap();
//! assert!((back[0] - p[0]).abs() < 1e-12 && (back[1] - p[1]).abs() < 1e-12);
//! ```
//!
//! # Seams and folds
//!
//! Outer walls that meet in the world are crossed like any side, with
//! nothing to declare. That covers a periodic grid whose seam has no jump
//! in its coordinates (column line `ncol` on column line 0) and a
//! tripolar grid (ORCA and similar), whose last row line folds onto
//! itself (corner `i` on corner `ncol - i`). Give such a grid its corners
//! in a projection in which it is one sheet. For an ocean grid's tripolar
//! north, Lambert azimuthal equal-area on the north pole does this, and
//! its planar areas are true areas; it holds down to the Southern Ocean,
//! but near 80 S it flattens cells 500 to 1 and some become bow-ties. A
//! ring that crosses the seam or the fold
//! leaves through one wall and comes back through the other at the same
//! world point, and each cell gets its coverage as anywhere else. The two
//! walls need to agree only to rounding.
//!
//! Coordinates that jump at the seam, such as longitudes 360 degrees
//! apart, put the seam's two walls in different places in the plane:
//! declare the period, below. A tripolar grid can't be given in longitude
//! and latitude anyway, since the geographic pole is inside one of its
//! cells.
//!
//! ```
//! use controlledburn::{BurnOptions, Coord, Geometry, Polygon};
//! use rwarp::mesh::{CellMap, QuadMesh};
//!
//! // a full annulus: column line 24 is column line 0, along the x axis
//! let (ncol, nrow) = (24, 4);
//! let (mut x, mut y) = (Vec::new(), Vec::new());
//! for j in 0..=nrow {
//!     for i in 0..=ncol {
//!         let a = ((i % ncol) as f64 / ncol as f64) * std::f64::consts::TAU;
//!         let r = 100.0 + 20.0 * j as f64;
//!         x.push(r * a.cos());
//!         y.push(r * a.sin());
//!     }
//! }
//! let mesh = QuadMesh::from_corners(ncol, nrow, x, y, CellMap::EqualArea).unwrap();
//!
//! // a square of area 400 across the seam
//! let sq = [[140.0, -10.0], [160.0, -10.0], [160.0, 10.0], [140.0, 10.0], [140.0, -10.0]];
//! let ring = sq.iter().map(|p| Coord { x: p[0], y: p[1] }).collect();
//! let res = mesh
//!     .burn(&[Geometry::Polygon(Polygon { rings: vec![ring] })], BurnOptions::coverage())
//!     .unwrap();
//! let mut area = 0.0;
//! for e in &res.edges {
//!     area += e.fraction as f64 * mesh.cell_area(e.row as usize, e.col as usize);
//! }
//! for run in &res.runs {
//!     for c in run.col_start..run.col_end {
//!         area += mesh.cell_area(run.row as usize, c as usize);
//!     }
//! }
//! assert!((area - 400.0).abs() < 1e-3, "{area}");
//! // cells either side of the seam share it
//! assert!(res.edges.iter().any(|e| e.col == 0) && res.edges.iter().any(|e| e.col == 23));
//! ```
//!
//! # Longitude: a declared period
//!
//! [`QuadMesh::with_period`] (and [`Rectilinear::with_period`]) declares
//! world x periodic, 360 for longitude in degrees. Polygons are then
//! burned at each whole period at which they overlap the mesh, points are
//! found at any whole period, and a mesh source
//! ([`MeshTransformer`]) takes destination outlines across its seam and
//! round a pole. Where the seam is, and which longitudes the polygons are
//! given in, make no difference beyond rounding. Corners must be
//! continuous: [`unwrap_grid`] and [`unwrap_bounds`] unwrap longitudes
//! stored with a jump, as from `[-180, 180)` or `[0, 360)`.
//!
//! ```
//! use controlledburn::{BurnOptions, Coord, Geometry, Polygon};
//! use rwarp::mesh::{CellMap, QuadMesh};
//!
//! // a global grid of 10 degree cells from 0 to 360, row 0 at the north
//! let (ncol, nrow) = (36, 18);
//! let (mut x, mut y) = (Vec::new(), Vec::new());
//! for j in 0..=nrow {
//!     for i in 0..=ncol {
//!         x.push(10.0 * i as f64);
//!         y.push(90.0 - 10.0 * j as f64);
//!     }
//! }
//! let mesh = QuadMesh::from_corners(ncol, nrow, x, y, CellMap::EqualArea)
//!     .unwrap()
//!     .with_period(360.0)
//!     .unwrap();
//!
//! // a square of 400 square degrees across the seam, from 10 W to 10 E
//! let sq = [[-10.0, 0.0], [10.0, 0.0], [10.0, 20.0], [-10.0, 20.0], [-10.0, 0.0]];
//! let ring = sq.iter().map(|p| Coord { x: p[0], y: p[1] }).collect();
//! let res = mesh
//!     .burn(&[Geometry::Polygon(Polygon { rings: vec![ring] })], BurnOptions::coverage())
//!     .unwrap();
//! let mut area = 0.0;
//! for run in &res.runs {
//!     for c in run.col_start..run.col_end {
//!         area += mesh.cell_area(run.row as usize, c as usize);
//!     }
//! }
//! assert_eq!(area, 400.0);
//! // the first and last columns
//! let mut cols: Vec<i32> = res.runs.iter().flat_map(|r| r.col_start..r.col_end).collect();
//! cols.sort();
//! cols.dedup();
//! assert_eq!(cols, vec![0, 35]);
//! ```
//!
//! # A whole ocean grid: [`MeshSet`]
//!
//! No one projection holds a whole tripolar ocean grid with straight-edged
//! cells, and model files often have land cells with damaged bounds.
//! [`MeshSet::from_cf_bounds`] splits the rows into [`Band`]s, each in a
//! projection that holds it (north-polar and south-polar Lambert azimuthal
//! equal-area for an ORCA grid), leaves out cells that aren't valid where
//! a mask says they may go (land), and covers the rest with rectangular
//! [`Piece`]s, each a mesh of its own. [`MeshSet::weights_to`] and
//! [`MeshSet::weights_onto`] give conservative weights from and onto the
//! whole grid, in the file's numbering, and [`MeshSet::burn`] burns
//! polygons in longitude and latitude onto it, densified into each band's
//! projection. [`SetTransformer`] makes the whole grid the source of a
//! warp: [`warp`](crate::warp::warp)'s area methods take each destination
//! pixel's cells from every piece and band it reaches, and point kernels
//! read across pieces in the set's numbering.
//!
//! # Meshes of polygons: [`PolyMesh`]
//!
//! An unstructured mesh, ICON's triangles, MPAS's hexagons, a UGRID or
//! ESMF mesh, is a [`PolyMesh`]: its nodes and, for each face, its nodes in
//! order round it. [`PolyMesh::weights_onto`] and [`PolyMesh::weights_to`]
//! give conservative weights between it and a grid, both ways, from one
//! table of overlaps: each face measured against the grid's cells as
//! [`exact_weights`](crate::weights::exact_weights) measures a destination
//! pixel (conservative stage 5, `design/conservative.md` section 7).
//!
//! # CF bounds, SCRIP corners and halos
//!
//! [`QuadMesh::from_cf_bounds`] takes each cell's own four vertices (CF's
//! `lon_bnds(j, i, 4)`, SCRIP's `grid_corner_lon(grid_size, 4)`) and a
//! [`Halo`]: the rows and columns an ocean model's file stores again (its
//! halo) or that hold no cells, which are dropped before the mesh is built.
//! A halo left in overlaps the cells it copies and is refused, rather than
//! counted twice. [`Halo::NEMO_F_PIVOT`] and [`Halo::NEMO_T_PIVOT`] are
//! NEMO's ORCA layouts for its T cells, and [`Halo::nemo`] gives the
//! layout of the cells round its U, V and F points too.
//!
//! ```
//! use rwarp::mesh::{CellMap, Halo, QuadMesh};
//!
//! // An annulus of 24 columns written as CF bounds with a cyclic halo:
//! // two more columns at the end, repeating the first two.
//! let (nc, nr) = (26, 3);
//! let corner = |i: usize, j: usize| {
//!     let a = (i % 24) as f64 / 24.0 * std::f64::consts::TAU;
//!     let r = 100.0 + 20.0 * j as f64;
//!     [r * a.cos(), r * a.sin()]
//! };
//! let (mut xb, mut yb) = (Vec::new(), Vec::new());
//! for j in 0..nr {
//!     for i in 0..nc {
//!         for p in [corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)] {
//!             xb.push(p[0]);
//!             yb.push(p[1]);
//!         }
//!     }
//! }
//! let kept = QuadMesh::from_cf_bounds(nc, nr, &xb, &yb, Halo::NONE, CellMap::EqualArea);
//! assert!(kept.unwrap_err().contains("overlap"));
//!
//! let halo = Halo { cols: [0, 2], ..Halo::NONE };
//! let mesh = QuadMesh::from_cf_bounds(nc, nr, &xb, &yb, halo, CellMap::EqualArea).unwrap();
//! assert_eq!((mesh.ncol(), mesh.nrow()), (24, 3));
//! ```
//!
//! # Overlapping swaths: one mesh per scan
//!
//! A mesh is one sheet: no two cells overlap (decision N3). A swath whose
//! scans overlap, as MODIS's do towards the swath edges (the bow-tie),
//! folds over itself when its scans are stored as one array, and
//! [`QuadMesh::from_corners`] refuses it. Each scan alone is one sheet, so
//! build one mesh per scan and offset its rows to the swath's. Each
//! source pixel then gets its own coverage. Where scans overlap the
//! ground is covered twice, and each scan reports it in full; how to
//! combine the scans there (sum, mean, the first scan only) is the
//! caller's choice.
//!
//! ```
//! use controlledburn::{BurnOptions, Coord, Geometry, Polygon};
//! use rwarp::mesh::{CellMap, QuadMesh};
//!
//! // Two scans of 3 rows by 6 columns, given by pixel centres. Scan 1
//! // starts over scan 0, by more rows towards the swath's edges.
//! let (ncol, rows, nscan) = (6, 3, 2);
//! let (mut x, mut y) = (Vec::new(), Vec::new());
//! for s in 0..nscan {
//!     for r in 0..rows {
//!         for i in 0..ncol {
//!             let overlap = s as f64 * (i as f64 - 2.5).abs();
//!             x.push(i as f64);
//!             y.push((s * rows + r) as f64 - overlap);
//!         }
//!     }
//! }
//! // Stored as one array of 6 rows, the swath folds over itself.
//! let all = QuadMesh::from_centres(ncol, nscan * rows, &x, &y, CellMap::EqualArea);
//! assert!(all.unwrap_err().contains("folds"));
//!
//! // A square over the ground both scans cover, near the swath's left edge.
//! let ring = [[0.1, 1.0], [0.9, 1.0], [0.9, 1.8], [0.1, 1.8], [0.1, 1.0]];
//! let ring = ring.iter().map(|p| Coord { x: p[0], y: p[1] }).collect();
//! let geoms = [Geometry::Polygon(Polygon { rings: vec![ring] })];
//!
//! let n = rows * ncol;
//! let mut cells = Vec::new(); // (swath row, col, fraction)
//! for s in 0..nscan {
//!     let (sx, sy) = (&x[s * n..(s + 1) * n], &y[s * n..(s + 1) * n]);
//!     let mesh = QuadMesh::from_centres(ncol, rows, sx, sy, CellMap::EqualArea).unwrap();
//!     let res = mesh.burn(&geoms, BurnOptions::coverage()).unwrap();
//!     let row0 = (s * rows) as i32;
//!     let mut area = 0.0;
//!     for e in &res.edges {
//!         cells.push((row0 + e.row, e.col, e.fraction as f64));
//!         area += e.fraction as f64 * mesh.cell_area(e.row as usize, e.col as usize);
//!     }
//!     for run in &res.runs {
//!         for col in run.col_start..run.col_end {
//!             cells.push((row0 + run.row, col, 1.0));
//!             area += mesh.cell_area(run.row as usize, col as usize);
//!         }
//!     }
//!     // each scan covers the whole square
//!     assert!((area - 0.64).abs() < 1e-6, "scan {s}: {area}");
//! }
//! assert!(cells.iter().any(|c| c.0 < 3) && cells.iter().any(|c| c.0 >= 3));
//! ```

use std::sync::OnceLock;

mod cf;
mod period;
mod poly;
mod rect;
mod reproject;
mod set;
pub(crate) use set::in_parallel_with;
mod set_source;
mod source;
mod target;
mod walk;

pub use cf::{Halo, Nemo, Pivot, Stagger};
pub use period::{unwrap_bounds, unwrap_grid};
pub use poly::PolyMesh;
pub(crate) use period::Period;
pub use rect::Rectilinear;
pub use set::{Band, MeshSet, Piece};
pub(crate) use set::Tiles;
pub use set_source::SetTransformer;
pub use source::MeshTransformer;
pub use target::{MeshTarget, WORLD_GT};

use crate::geoloc_transform::inverse_bilinear;

/// How a cell's inside maps to the unit square, for a mesh's point methods.
/// Coverage always uses [`CellMap::EqualArea`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CellMap {
    /// GDAL's geolocation model: bilinear in the corners. The default,
    /// for parity with point kernels and `geo_to_pixel`.
    #[default]
    Bilinear,
    /// Four triangles per cell with matching area shares: index-space
    /// area fractions are world-area fractions. The map coverage uses.
    EqualArea,
}

/// The unit square's corners, in the order of a cell's corners `P00, P10,
/// P11, P01`: `(u, v)` with `u` along columns and `v` along rows.
const UNIT: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

/// Twice the signed area of the triangle `a, b, p` (positive when `p` is
/// to the left of `a -> b` in a y-up plane).
#[inline]
fn orient(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// Per-cell data computed at construction.
#[derive(Debug, Clone, Copy)]
struct Cell {
    /// Twice the signed area (shoelace over P00, P10, P11, P01).
    area2: f64,
    /// The world centre of the four-triangle split (in the cell's kernel).
    centre: [f64; 2],
    /// The unit-square centre with matching area shares.
    unit: [f64; 2],
    /// Whether the split is exact (always, for convex cells).
    exact: bool,
}

/// A curvilinear grid as straight-edged quadrilateral cells.
#[derive(Debug, Clone)]
pub struct QuadMesh {
    ncol: usize,
    nrow: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    map: CellMap,
    /// +1 or -1: the orientation of every cell with area.
    sign: f64,
    cells: Vec<Cell>,
    buckets: OnceLock<Buckets>,
    /// The outer sides in a bucket grid, for where a segment enters.
    sides: OnceLock<Buckets>,
    /// A declared period of world x ([`QuadMesh::with_period`]).
    period: Option<Period>,
}

impl QuadMesh {
    /// A mesh from row-major corner arrays of `(nrow + 1) * (ncol + 1)`
    /// values each: corner `(j, i)` (row line `j`, column line `i`) is at
    /// `x[j * (ncol + 1) + i]`.
    ///
    /// Errors when the arrays have the wrong length or non-finite values,
    /// when a cell is a bow-tie (two opposite sides cross), or when cells
    /// with area do not all have the same orientation (a fold: cells
    /// overlap, as on an overlapping swath scan, and location would be
    /// ambiguous; build one mesh per scan instead, see the
    /// [module docs](crate::mesh#overlapping-swaths-one-mesh-per-scan);
    /// or longitudes that jump at a seam, which [`unwrap_grid`] makes
    /// continuous). Zero-area
    /// cells (collapsed corners, or an area zero to rounding) are allowed;
    /// they contain no point, and a ring may cross them (their coverage
    /// fraction then weighs nothing).
    ///
    /// Overlap that keeps orientation isn't checked here: a row or column
    /// stored twice, such as an ocean model's halo (NEMO's cyclic columns,
    /// or the duplicated row at its north fold), passes, and its cells
    /// would be counted twice. [`QuadMesh::find_overlap`] finds it (it
    /// costs about what building the mesh does), and
    /// [`QuadMesh::from_cf_bounds`] drops a halo and refuses what's left.
    pub fn from_corners(
        ncol: usize,
        nrow: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        map: CellMap,
    ) -> Result<Self, String> {
        Self::from_corners_with_hint(ncol, nrow, x, y, map, "unwrap_grid")
    }

    /// [`QuadMesh::from_corners`], naming `helper` in the hint for
    /// longitudes that jump at a seam.
    pub(crate) fn from_corners_with_hint(
        ncol: usize,
        nrow: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        map: CellMap,
        helper: &str,
    ) -> Result<Self, String> {
        let sign = validate_corners(ncol, nrow, &x, &y).map_err(|e| {
            let hint = (x.len() == (ncol + 1) * (nrow + 1))
                .then(|| period::seam_hint(ncol + 1, &x, helper))
                .flatten();
            e + hint.as_deref().unwrap_or("")
        })?;
        let mut mesh = QuadMesh {
            ncol,
            nrow,
            x,
            y,
            map,
            sign,
            cells: Vec::with_capacity(ncol * nrow),
            buckets: OnceLock::new(),
            sides: OnceLock::new(),
            period: None,
        };

        for r in 0..nrow {
            for c in 0..ncol {
                let q = mesh.corners(r, c);
                let cell = split(&q, mesh.sign);
                mesh.cells.push(cell);
            }
        }
        Ok(mesh)
    }

    /// A mesh from cell centres (`nrow * ncol` row-major values each):
    /// each interior corner is the mean of the four centres around it, and
    /// the outer corners lie half a cell beyond the outermost centres
    /// (centres extrapolated linearly by one cell first). This is the cell
    /// rwarp's geolocation transformer uses for cell edges with
    /// `GeolocConvention::PixelCenter`.
    pub fn from_centres(
        ncol: usize,
        nrow: usize,
        x: &[f64],
        y: &[f64],
        map: CellMap,
    ) -> Result<Self, String> {
        if ncol < 2 || nrow < 2 {
            return Err(format!(
                "centres must be at least 2 x 2, got {ncol} x {nrow}"
            ));
        }
        if x.len() != ncol * nrow || y.len() != ncol * nrow {
            return Err(format!(
                "centre arrays have {} and {} values, expected {}",
                x.len(),
                y.len(),
                ncol * nrow
            ));
        }
        let corners = |a: &[f64]| -> Vec<f64> {
            // pad by linear extrapolation: (nrow + 2) x (ncol + 2)
            let (pc, pr) = (ncol + 2, nrow + 2);
            let mut p = vec![0.0; pc * pr];
            let at = |r: usize, c: usize| a[r * ncol + c];
            for r in 0..nrow {
                for c in 0..ncol {
                    p[(r + 1) * pc + c + 1] = at(r, c);
                }
                p[(r + 1) * pc] = 2.0 * at(r, 0) - at(r, 1);
                p[(r + 1) * pc + ncol + 1] = 2.0 * at(r, ncol - 1) - at(r, ncol - 2);
            }
            for c in 0..pc {
                p[c] = 2.0 * p[pc + c] - p[2 * pc + c];
                p[(pr - 1) * pc + c] = 2.0 * p[(pr - 2) * pc + c] - p[(pr - 3) * pc + c];
            }
            let mut out = Vec::with_capacity((ncol + 1) * (nrow + 1));
            for j in 0..=nrow {
                for i in 0..=ncol {
                    out.push(
                        0.25 * (p[j * pc + i]
                            + p[j * pc + i + 1]
                            + p[(j + 1) * pc + i]
                            + p[(j + 1) * pc + i + 1]),
                    );
                }
            }
            out
        };
        Self::from_corners(ncol, nrow, corners(x), corners(y), map)
    }

    /// Number of columns of cells.
    pub fn ncol(&self) -> usize {
        self.ncol
    }

    /// Number of rows of cells.
    pub fn nrow(&self) -> usize {
        self.nrow
    }

    /// The cell map of the point methods (coverage always uses
    /// [`CellMap::EqualArea`]).
    pub fn cell_map(&self) -> CellMap {
        self.map
    }

    /// The four corners of cell `(row, col)` in world coordinates, in the
    /// order `P00, P10, P11, P01` (unit-square corners `(0, 0), (1, 0),
    /// (1, 1), (0, 1)`).
    pub fn corners(&self, row: usize, col: usize) -> [[f64; 2]; 4] {
        let w = self.ncol + 1;
        let k = |j: usize, i: usize| [self.x[j * w + i], self.y[j * w + i]];
        [
            k(row, col),
            k(row, col + 1),
            k(row + 1, col + 1),
            k(row + 1, col),
        ]
    }

    /// The world area of cell `(row, col)`.
    pub fn cell_area(&self, row: usize, col: usize) -> f64 {
        0.5 * self.cells[row * self.ncol + col].area2.abs()
    }

    /// The equal-area split of cell `(row, col)`: the world centre point
    /// and the unit-square point it maps to.
    pub fn split_centre(&self, row: usize, col: usize) -> ([f64; 2], [f64; 2]) {
        let c = &self.cells[row * self.ncol + col];
        (c.centre, c.unit)
    }

    /// The cells whose equal-area split is not exact: non-convex cells
    /// whose balanced split line misses the cell's kernel. Their
    /// index-space fractions are close to, not equal to, world fractions.
    pub fn inexact_cells(&self) -> Vec<(usize, usize)> {
        (0..self.cells.len())
            .filter(|&k| !self.cells[k].exact && self.cells[k].area2 != 0.0)
            .map(|k| (k / self.ncol, k % self.ncol))
            .collect()
    }

    /// Whether cell `(row, col)` owns the world point `p` (see the module
    /// docs for the rule on shared sides), in the plane: a declared period
    /// doesn't apply.
    pub fn contains(&self, row: usize, col: usize, p: [f64; 2]) -> bool {
        self.triangle(row, col, p).is_some()
    }

    /// The cell that owns `p`, starting the search at `hint` when given;
    /// with a declared period ([`QuadMesh::with_period`]), at any whole
    /// period.
    ///
    /// With a hint, the search walks cell to cell towards `p` (O(1) when
    /// `p` is near the hint, as consecutive points of a ring or a
    /// refinement midpoint are); otherwise, or when the walk stalls, a
    /// bucket index over the cells' bounding boxes (built on first use)
    /// finds it.
    pub fn locate(&self, p: [f64; 2], hint: Option<(usize, usize)>) -> Option<(usize, usize)> {
        match self.period {
            None => self.locate_planar(p, hint),
            Some(_) => self.locate_shifted(p, hint).map(|(cell, _)| cell),
        }
    }

    /// [`QuadMesh::locate`] with a period: the cell, and `p` moved by the
    /// whole periods that put it there.
    fn locate_shifted(
        &self,
        p: [f64; 2],
        hint: Option<(usize, usize)>,
    ) -> Option<((usize, usize), [f64; 2])> {
        let Some(per) = self.period else {
            return self.locate_planar(p, hint).map(|c| (c, p));
        };
        per.point_shifts(p[0]).find_map(|s| {
            let q = if s == 0.0 { p } else { [p[0] + s, p[1]] };
            self.locate_planar(q, hint).map(|c| (c, q))
        })
    }

    /// [`QuadMesh::locate`] in the plane, whatever the period.
    pub(crate) fn locate_planar(
        &self,
        p: [f64; 2],
        hint: Option<(usize, usize)>,
    ) -> Option<(usize, usize)> {
        if !(p[0].is_finite() && p[1].is_finite()) {
            return None;
        }
        if let Some((mut r, mut c)) = hint {
            if r < self.nrow && c < self.ncol {
                for _ in 0..(2 * (self.ncol + self.nrow) + 4) {
                    let Some((dr, dc)) = self.step(r, c, p) else {
                        return Some((r, c));
                    };
                    let nr = r as i64 + dr;
                    let nc = c as i64 + dc;
                    if nr < 0
                        || nc < 0
                        || nr >= self.nrow as i64
                        || nc >= self.ncol as i64
                        || (dr == 0 && dc == 0)
                    {
                        break;
                    }
                    (r, c) = (nr as usize, nc as usize);
                }
            }
        }
        self.buckets()
            .candidates(p)
            .find(|&k| self.contains(k / self.ncol, k % self.ncol, p))
            .map(|k| (k / self.ncol, k % self.ncol))
    }

    /// Every cell that owns `p` (at any whole period, with a declared
    /// period). For a valid mesh this is at most one; the method exists to
    /// check that.
    pub fn locate_all(&self, p: [f64; 2]) -> Vec<(usize, usize)> {
        if !(p[0].is_finite() && p[1].is_finite()) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut at = |q: [f64; 2]| {
            out.extend(
                self.buckets()
                    .candidates(q)
                    .filter(|&k| self.contains(k / self.ncol, k % self.ncol, q))
                    .map(|k| (k / self.ncol, k % self.ncol)),
            )
        };
        match self.period {
            None => at(p),
            Some(per) => per.point_shifts(p[0]).for_each(|s| at([p[0] + s, p[1]])),
        }
        out
    }

    /// World point to index space `[col, row]` (fractional), or `None`
    /// outside the mesh; with a declared period, at any whole period.
    pub fn to_index(&self, p: [f64; 2], hint: Option<(usize, usize)>) -> Option<[f64; 2]> {
        let ((r, c), q) = self.locate_shifted(p, hint)?;
        let [u, v] = self.local(r, c, q)?;
        Some([c as f64 + u, r as f64 + v])
    }

    /// Index space `[col, row]` to world, for `0 <= col <= ncol` and
    /// `0 <= row <= nrow`; `None` outside. World x is in the corners' own
    /// range, with a declared period too.
    pub fn to_world(&self, idx: [f64; 2]) -> Option<[f64; 2]> {
        let [ci, ri] = idx;
        if !(ci >= 0.0 && ri >= 0.0 && ci <= self.ncol as f64 && ri <= self.nrow as f64) {
            return None;
        }
        let c = (ci.floor() as usize).min(self.ncol - 1);
        let r = (ri.floor() as usize).min(self.nrow - 1);
        Some(self.world(r, c, [ci - c as f64, ri - r as f64]))
    }

    /// The cell-local unit-square position `[u, v]` of world point `p` in
    /// cell `(row, col)`, through the cell map. `None` if the cell has no
    /// area or does not own `p`.
    pub fn local(&self, row: usize, col: usize, p: [f64; 2]) -> Option<[f64; 2]> {
        self.local_in(self.map, row, col, p)
    }

    /// [`QuadMesh::local`] through `map`, whatever the mesh's own.
    fn local_in(&self, map: CellMap, row: usize, col: usize, p: [f64; 2]) -> Option<[f64; 2]> {
        let k = self.triangle(row, col, p)?;
        let q = self.corners(row, col);
        let cell = &self.cells[row * self.ncol + col];
        match map {
            CellMap::EqualArea => {
                let (a, b, x) = (q[k], q[(k + 1) % 4], cell.centre);
                let (ua, ub, ux) = (UNIT[k], UNIT[(k + 1) % 4], cell.unit);
                // barycentric weights of p in (x, a, b)
                let d = orient(x, a, b);
                let wa = orient(b, x, p) / d;
                let wb = orient(x, a, p) / d;
                let wx = 1.0 - wa - wb;
                Some([
                    wx * ux[0] + wa * ua[0] + wb * ub[0],
                    wx * ux[1] + wa * ua[1] + wb * ub[1],
                ])
            }
            _ => {
                // GDAL's corner order: 0 = (i, j), 1 = (i, j + 1), 2 = (i + 1, j), 3 = (i + 1, j + 1)
                let (mut i, mut j) = (0.0, 0.0);
                inverse_bilinear(
                    p[0], p[1], q[0][0], q[0][1], q[3][0], q[3][1], q[1][0], q[1][1], q[2][0],
                    q[2][1], &mut i, &mut j,
                );
                Some([i, j])
            }
        }
    }

    /// World position of the cell-local unit-square point `[u, v]` of
    /// cell `(row, col)`, through the cell map.
    pub fn world(&self, row: usize, col: usize, uv: [f64; 2]) -> [f64; 2] {
        let q = self.corners(row, col);
        let [u, v] = uv;
        match self.map {
            CellMap::EqualArea => {
                let cell = &self.cells[row * self.ncol + col];
                let ux = cell.unit;
                // the unit triangle holding (u, v): by the spokes from ux
                let k = unit_triangle(ux, uv);
                let (ua, ub) = (UNIT[k], UNIT[(k + 1) % 4]);
                let d = orient(ux, ua, ub);
                let wa = orient(ub, ux, uv) / d;
                let wb = orient(ux, ua, uv) / d;
                let wx = 1.0 - wa - wb;
                let (a, b, x) = (q[k], q[(k + 1) % 4], cell.centre);
                [
                    wx * x[0] + wa * a[0] + wb * b[0],
                    wx * x[1] + wa * a[1] + wb * b[1],
                ]
            }
            _ => {
                let w = [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v];
                [
                    w[0] * q[0][0] + w[1] * q[1][0] + w[2] * q[2][0] + w[3] * q[3][0],
                    w[0] * q[0][1] + w[1] * q[1][1] + w[2] * q[2][1] + w[3] * q[3][1],
                ]
            }
        }
    }

    /// The orientation test of side `k` (0: top, 1: right, 2: bottom, 3:
    /// left, in index space) of cell `(row, col)` against `p`, signed so
    /// that positive is inside. Computed in the side's canonical direction
    /// (from the corner with the smaller storage index), so neighbours get
    /// the same value with opposite sign.
    fn side(&self, row: usize, col: usize, k: usize, p: [f64; 2]) -> f64 {
        let w = self.ncol + 1;
        let at = |j: usize, i: usize| [self.x[j * w + i], self.y[j * w + i]];
        // canonical: left to right along a row line, top to bottom along a column line
        let (a, b, flip) = match k {
            0 => (at(row, col), at(row, col + 1), 1.0),
            1 => (at(row, col + 1), at(row + 1, col + 1), 1.0),
            2 => (at(row + 1, col), at(row + 1, col + 1), -1.0),
            _ => (at(row, col), at(row + 1, col), -1.0),
        };
        self.sign * flip * orient(a, b, p)
    }

    /// The fan triangle (0 to 3, by side) of cell `(row, col)` that owns
    /// `p`, if the cell does.
    fn triangle(&self, row: usize, col: usize, p: [f64; 2]) -> Option<usize> {
        let cell = &self.cells[row * self.ncol + col];
        if cell.area2 == 0.0 {
            return None;
        }
        let q = self.corners(row, col);
        let x = cell.centre;
        if p == x {
            // the first triangle with area (one on a side of no length has none)
            return (0..4).find(|&k| q[k] != q[(k + 1) % 4]);
        }
        // the centre is in the cell's kernel, so the rays from it to the
        // corners cut the plane into four wedges, each less than a half
        // turn, one per side; wedge k lies between rays k and k + 1 and owns
        // ray k. Only the wedge's own side is then tested (in a non-convex
        // cell the other sides' half-planes do not contain the cell), and
        // for a point on ray k also side k - 1, so a corner is owned only
        // when both its sides allow it. Low-index sides (top, left) are
        // inclusive.
        let spoke: [f64; 4] = std::array::from_fn(|k| self.sign * orient(x, q[k], p));
        let on_ray = |k: usize| {
            spoke[k] == 0.0
                && (p[0] - x[0]) * (q[k][0] - x[0]) + (p[1] - x[1]) * (q[k][1] - x[1]) > 0.0
        };
        let k = (0..4).find(|&k| (spoke[k] > 0.0 || on_ray(k)) && spoke[(k + 1) % 4] < 0.0)?;
        let allowed = |k: usize| {
            let s = self.side(row, col, k, p);
            s > 0.0 || (s == 0.0 && (k == 0 || k == 3))
        };
        if allowed(k) && (!on_ray(k) || allowed((k + 3) % 4)) {
            Some(k)
        } else {
            None
        }
    }

    /// Which way to walk from cell `(row, col)` towards `p`: `None` when
    /// the cell owns it.
    fn step(&self, row: usize, col: usize, p: [f64; 2]) -> Option<(i64, i64)> {
        if self.contains(row, col, p) {
            return None;
        }
        let s: [f64; 4] = std::array::from_fn(|k| self.side(row, col, k, p));
        let dr = if s[0] < 0.0 {
            -1
        } else if s[2] <= 0.0 {
            1
        } else {
            0
        };
        let dc = if s[3] < 0.0 {
            -1
        } else if s[1] <= 0.0 {
            1
        } else {
            0
        };
        Some((dr, dc))
    }

    fn buckets(&self) -> &Buckets {
        self.buckets.get_or_init(|| Buckets::new(self))
    }

    /// Outer side number `o` as `(row, col, k)`, numbered as
    /// [`QuadMesh::boundary_side_count`] says.
    pub(crate) fn boundary_side(&self, o: usize) -> (usize, usize, usize) {
        let (nc, nr) = (self.ncol, self.nrow);
        if o < 2 * nc {
            if o % 2 == 0 { (0, o / 2, 0) } else { (nr - 1, o / 2, 2) }
        } else {
            let o = o - 2 * nc;
            if o % 2 == 0 { (o / 2, 0, 3) } else { (o / 2, nc - 1, 1) }
        }
    }

    /// The number of outer sides: for each column the top then the
    /// bottom side, then for each row the left then the right side.
    pub(crate) fn boundary_side_count(&self) -> usize {
        2 * (self.ncol + self.nrow)
    }

    /// The outer sides whose bounding box may meet the box `[x0, y0, x1,
    /// y1]`, in ascending order, each once.
    pub(crate) fn boundary_sides_near(&self, bx: [f64; 4], out: &mut Vec<usize>) {
        let b = self.sides.get_or_init(|| {
            let boxes: Vec<[f64; 4]> = (0..self.boundary_side_count())
                .map(|o| {
                    let (row, col, k) = self.boundary_side(o);
                    let q = self.corners(row, col);
                    let (p, r) = (q[k], q[(k + 1) % 4]);
                    [p[0].min(r[0]), p[1].min(r[1]), p[0].max(r[0]), p[1].max(r[1])]
                })
                .collect();
            Buckets::from_boxes(&boxes)
        });
        out.clear();
        let (c0, r0) = b.bucket(bx[0], bx[1]);
        let (c1, r1) = b.bucket(bx[2], bx[3]);
        for r in r0..=r1 {
            for c in c0..=c1 {
                let k = r * b.nx + c;
                out.extend(b.cells[b.offsets[k] as usize..b.offsets[k + 1] as usize].iter().map(|&o| o as usize));
            }
        }
        if r1 > r0 || c1 > c0 {
            out.sort_unstable();
            out.dedup();
        }
    }
}

/// [`QuadMesh::from_corners`]'s checks on row-major corner arrays of
/// `(nrow + 1) * (ncol + 1)` values, without building the mesh: lengths,
/// finite values, no bow-tie, one orientation. The orientation of every
/// cell with area on success (+1 or -1).
pub(crate) fn validate_corners(ncol: usize, nrow: usize, x: &[f64], y: &[f64]) -> Result<f64, String> {
    if ncol == 0 || nrow == 0 {
        return Err(format!("a mesh needs at least one cell, got {ncol} x {nrow}"));
    }
    let n = (ncol + 1) * (nrow + 1);
    if x.len() != n || y.len() != n {
        return Err(format!(
            "corner arrays have {} and {} values, expected (ncol + 1) * (nrow + 1) = {n}",
            x.len(),
            y.len()
        ));
    }
    if let Some(k) = x.iter().chain(y).position(|v| !v.is_finite()) {
        return Err(format!("corner value {} is not finite", k % n));
    }
    let w = ncol + 1;
    let at = |j: usize, i: usize| [x[j * w + i], y[j * w + i]];
    let (mut pos, mut neg) = (0usize, 0usize);
    for r in 0..nrow {
        for c in 0..ncol {
            let q = [at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c)];
            if bow_tie(&q) {
                return Err(format!("cell (row {r}, col {c}) is a bow-tie: two opposite sides cross"));
            }
            let a2 = shoelace2(&q);
            if a2 > 0.0 {
                pos += 1;
            } else if a2 < 0.0 {
                neg += 1;
            }
        }
    }
    if pos > 0 && neg > 0 {
        return Err(format!(
            "cells have both orientations ({pos} one way, {neg} the other): the mesh folds over itself"
        ));
    }
    Ok(if neg > 0 { -1.0 } else { 1.0 })
}

/// Twice the signed area of a quadrilateral; exactly 0 when that is zero
/// to rounding (a cell collapsed onto a line, with corners not quite on
/// it, as the halves of a tripolar grid's pivot cell are), so its sign is
/// never taken for an orientation.
fn shoelace2(q: &[[f64; 2]; 4]) -> f64 {
    let (mut s, mut mag) = (0.0, 0.0);
    for k in 0..4 {
        let (a, b) = (q[k], q[(k + 1) % 4]);
        let (u, v) = (a[0] * b[1], b[0] * a[1]);
        s += u - v;
        mag += u.abs() + v.abs();
    }
    // the forward error bound of the sum, with room
    if s.abs() <= 16.0 * f64::EPSILON * mag {
        0.0
    } else {
        s
    }
}

/// Whether two opposite sides of the quadrilateral cross properly.
fn bow_tie(q: &[[f64; 2]; 4]) -> bool {
    let cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| {
        let (d1, d2) = (orient(a, b, c), orient(a, b, d));
        let (d3, d4) = (orient(c, d, a), orient(c, d, b));
        d1 * d2 < 0.0 && d3 * d4 < 0.0
    };
    cross(q[0], q[1], q[2], q[3]) || cross(q[1], q[2], q[3], q[0])
}

/// The equal-area split of one cell.
///
/// With `T_k(X)` the signed area of side `k`'s triangle to the centre
/// `X`, the split is balanced when `T_0 + T_2 = A / 2` (then `T_1 + T_3 =
/// A / 2` too, since the four always sum to `A`), and the unit centre is
/// `u = 2 T_3 / A`, `v = 2 T_0 / A`. The corner mean is balanced. A convex
/// cell contains it, so all four triangles are proper. A non-convex cell
/// may not: then the point of the balanced line (through the corner mean)
/// inside the cell's kernel that keeps the four triangles furthest from
/// degenerate is used.
///
/// The line may always meet the kernel: no counterexample is known, and
/// the property test `the_balanced_line_meets_the_kernel` searches for
/// one (decision N2, `design/decisions.md`). If it ever misses, a debug
/// build panics, to report it; a release build uses the best kernel point
/// found and flags the cell inexact ([`QuadMesh::inexact_cells`]).
fn split(q: &[[f64; 2]; 4], sign: f64) -> Cell {
    let area2 = shoelace2(q);
    let mean = [
        0.25 * (q[0][0] + q[1][0] + q[2][0] + q[3][0]),
        0.25 * (q[0][1] + q[1][1] + q[2][1] + q[3][1]),
    ];
    if area2 == 0.0 {
        return Cell {
            area2,
            centre: mean,
            unit: [0.5, 0.5],
            exact: true,
        };
    }
    // signed (twice) areas of the four side triangles, scaled to be
    // positive inside
    let t = |x: [f64; 2], k: usize| sign * orient(q[k], q[(k + 1) % 4], x);
    // t is twice a triangle's area and a twice the cell's, so the share
    // T / A is t / a, and the unit triangle on side 0 (area v / 2) holds
    // that share when v = 2 t / a
    let unit = |x: [f64; 2]| {
        let a = sign * area2;
        [2.0 * t(x, 3) / a, 2.0 * t(x, 0) / a]
    };
    let margin = 1e-12 * (sign * area2);
    // A side of no length (two corners on one point, as at a pole in a
    // polar projection) has a triangle of no area wherever the centre is,
    // matched by a unit triangle of no area (the unit centre on that side
    // of the square); only the other three need area.
    let live: [bool; 4] = std::array::from_fn(|k| q[k] != q[(k + 1) % 4]);
    let lowest = |x: [f64; 2]| {
        (0..4)
            .filter(|&k| live[k])
            .map(|k| t(x, k))
            .fold(f64::INFINITY, f64::min)
    };
    let proper = |x: [f64; 2]| lowest(x) > margin;
    if proper(mean) {
        return Cell {
            area2,
            centre: mean,
            unit: unit(mean),
            exact: true,
        };
    }
    // the balanced line: g(X) = T0(X) + T2(X) - A/2 = 0 is affine in X; its
    // gradient is the sum of the two sides' normals, its direction the
    // perpendicular
    let grad = |k: usize| {
        let (a, b) = (q[k], q[(k + 1) % 4]);
        [-(b[1] - a[1]) * sign, (b[0] - a[0]) * sign]
    };
    let (g0, g2) = (grad(0), grad(2));
    let dir = [-(g0[1] + g2[1]), g0[0] + g2[0]];
    // the interval of t with every T_k(mean + t dir) > margin
    let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
    for k in (0..4).filter(|&k| live[k]) {
        let a0 = t(mean, k) - margin;
        let g = grad(k);
        let b = g[0] * dir[0] + g[1] * dir[1];
        if b == 0.0 {
            if a0 <= 0.0 {
                lo = f64::INFINITY;
            }
        } else if b > 0.0 {
            lo = lo.max(-a0 / b);
        } else {
            hi = hi.min(-a0 / b);
        }
    }
    if lo < hi && lo.is_finite() && hi.is_finite() {
        // the balanced point that keeps the four triangles furthest from
        // degenerate: min_k T_k is concave along the line, so a ternary
        // search finds its maximum
        let worst = |tt: f64| lowest([mean[0] + tt * dir[0], mean[1] + tt * dir[1]]);
        let (mut a, mut b) = (lo, hi);
        for _ in 0..200 {
            let (m1, m2) = (a + (b - a) / 3.0, b - (b - a) / 3.0);
            if worst(m1) < worst(m2) {
                a = m1;
            } else {
                b = m2;
            }
        }
        let tt = 0.5 * (a + b);
        let x = [mean[0] + tt * dir[0], mean[1] + tt * dir[1]];
        if proper(x) {
            return Cell {
                area2,
                centre: x,
                unit: unit(x),
                exact: true,
            };
        }
    }
    // no balanced kernel point: a counterexample to decision N2, loud in a
    // debug build; otherwise the best kernel point among corner
    // combinations, flagged inexact
    if cfg!(debug_assertions) {
        panic!(
            "the equal-area split of the cell {q:?} found no balanced point in its kernel: \
             a counterexample to decision N2 (design/decisions.md), please report it"
        );
    }
    let mut best = (f64::NEG_INFINITY, mean);
    let n = 12;
    for i in 0..=n {
        for j in 0..=(n - i) {
            for k in 0..=(n - i - j) {
                let l = n - i - j - k;
                let w = [i as f64, j as f64, k as f64, l as f64].map(|v| v / n as f64);
                let x = [
                    w[0] * q[0][0] + w[1] * q[1][0] + w[2] * q[2][0] + w[3] * q[3][0],
                    w[0] * q[0][1] + w[1] * q[1][1] + w[2] * q[2][1] + w[3] * q[3][1],
                ];
                let m = lowest(x);
                if m > best.0 {
                    best = (m, x);
                }
            }
        }
    }
    Cell {
        area2,
        centre: best.1,
        unit: unit(best.1),
        exact: false,
    }
}

/// The unit-square triangle (by side) that holds `uv`, for the split at
/// unit centre `ux`; points outside the square go to the nearest one.
fn unit_triangle(ux: [f64; 2], uv: [f64; 2]) -> usize {
    let s: [f64; 4] = std::array::from_fn(|k| orient(ux, UNIT[k], uv));
    (0..4)
        .find(|&k| s[k] >= 0.0 && s[(k + 1) % 4] < 0.0)
        .unwrap_or(0)
}

/// A uniform bucket grid over the cells' bounding boxes, compressed
/// (offsets plus one array of cell indices, ascending within a bucket).
#[derive(Debug, Clone)]
struct Buckets {
    x0: f64,
    y0: f64,
    w: f64,
    h: f64,
    nx: usize,
    ny: usize,
    offsets: Vec<u32>,
    cells: Vec<u32>,
}

impl Buckets {
    fn new(mesh: &QuadMesh) -> Self {
        let n = mesh.ncol * mesh.nrow;
        let boxes: Vec<[f64; 4]> = (0..n)
            .map(|k| {
                let q = mesh.corners(k / mesh.ncol, k % mesh.ncol);
                q.iter()
                    .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, p| {
                        [
                            b[0].min(p[0]),
                            b[1].min(p[1]),
                            b[2].max(p[0]),
                            b[3].max(p[1]),
                        ]
                    })
            })
            .collect();
        Self::from_boxes(&boxes)
    }

    /// A bucket grid of about `sqrt(n)` by `sqrt(n)` over `n` boxes `[x0,
    /// y0, x1, y1]`, each listed in every bucket its box meets.
    fn from_boxes(boxes: &[[f64; 4]]) -> Self {
        let n = boxes.len();
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for b in boxes {
            x0 = x0.min(b[0]);
            y0 = y0.min(b[1]);
            x1 = x1.max(b[2]);
            y1 = y1.max(b[3]);
        }
        let side = ((n as f64).sqrt().ceil() as usize).clamp(1, 4096);
        let (nx, ny) = (side, side);
        let w = ((x1 - x0) / nx as f64).max(f64::MIN_POSITIVE);
        let h = ((y1 - y0) / ny as f64).max(f64::MIN_POSITIVE);
        let mut b = Buckets {
            x0,
            y0,
            w,
            h,
            nx,
            ny,
            offsets: vec![0; nx * ny + 1],
            cells: Vec::new(),
        };
        let range = |b: &Buckets, bx: &[f64; 4]| {
            let (c0, r0) = b.bucket(bx[0], bx[1]);
            let (c1, r1) = b.bucket(bx[2], bx[3]);
            (c0, r0, c1, r1)
        };
        for bx in boxes {
            let (c0, r0, c1, r1) = range(&b, bx);
            for r in r0..=r1 {
                for c in c0..=c1 {
                    b.offsets[r * nx + c + 1] += 1;
                }
            }
        }
        for i in 0..nx * ny {
            b.offsets[i + 1] += b.offsets[i];
        }
        let mut fill = b.offsets.clone();
        b.cells = vec![0; *b.offsets.last().unwrap() as usize];
        for (k, bx) in boxes.iter().enumerate() {
            let (c0, r0, c1, r1) = range(&b, bx);
            for r in r0..=r1 {
                for c in c0..=c1 {
                    let slot = &mut fill[r * nx + c];
                    b.cells[*slot as usize] = k as u32;
                    *slot += 1;
                }
            }
        }
        b
    }

    fn bucket(&self, x: f64, y: f64) -> (usize, usize) {
        let c = ((x - self.x0) / self.w)
            .floor()
            .clamp(0.0, (self.nx - 1) as f64) as usize;
        let r = ((y - self.y0) / self.h)
            .floor()
            .clamp(0.0, (self.ny - 1) as f64) as usize;
        (c, r)
    }

    /// Cells whose box may hold `p`, in ascending (row-major) order.
    fn candidates(&self, p: [f64; 2]) -> impl Iterator<Item = usize> + '_ {
        let inside = p[0] >= self.x0
            && p[1] >= self.y0
            && p[0] <= self.x0 + self.w * self.nx as f64
            && p[1] <= self.y0 + self.h * self.ny as f64;
        let (c, r) = self.bucket(p[0], p[1]);
        let k = r * self.nx + c;
        let s = if inside {
            &self.cells[self.offsets[k] as usize..self.offsets[k + 1] as usize]
        } else {
            &[][..]
        };
        s.iter().map(|&k| k as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square_mesh(map: CellMap) -> QuadMesh {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for j in 0..=2 {
            for i in 0..=3 {
                x.push(i as f64);
                y.push(-(j as f64));
            }
        }
        QuadMesh::from_corners(3, 2, x, y, map).unwrap()
    }

    #[test]
    fn a_regular_lattice_maps_to_itself() {
        for map in [CellMap::Bilinear, CellMap::EqualArea] {
            let m = square_mesh(map);
            let idx = m.to_index([1.25, -0.5], None).unwrap();
            assert!(
                (idx[0] - 1.25).abs() < 1e-15 && (idx[1] - 0.5).abs() < 1e-15,
                "{map:?} {idx:?}"
            );
            assert_eq!(m.cell_area(1, 2), 1.0);
        }
    }

    #[test]
    fn shared_walls_belong_to_the_low_index_side() {
        let m = square_mesh(CellMap::EqualArea);
        // the wall between columns 0 and 1, and between rows 0 and 1
        assert_eq!(m.locate([1.0, -0.5], None), Some((0, 1)));
        assert_eq!(m.locate([0.5, -1.0], None), Some((1, 0)));
        assert_eq!(m.locate([1.0, -1.0], None), Some((1, 1)));
        // the far walls are outside
        assert_eq!(m.locate([3.0, -0.5], None), None);
        assert_eq!(m.locate([0.5, -2.0], None), None);
        assert_eq!(m.locate([0.0, 0.0], None), Some((0, 0)));
    }

    #[test]
    fn rejects_bow_ties_and_folds() {
        // corners (row line 1) given in the wrong order: a bow-tie
        let bow = QuadMesh::from_corners(
            1,
            1,
            vec![0.0, 1.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0, 1.0],
            CellMap::EqualArea,
        );
        assert!(bow.unwrap_err().contains("bow-tie"));
        // two cells, the second mirrored back over the first
        let fold = QuadMesh::from_corners(
            2,
            1,
            vec![0.0, 1.0, 0.5, 0.0, 1.0, 0.5],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            CellMap::EqualArea,
        );
        assert!(fold.unwrap_err().contains("fold"));
    }

    /// A small, seeded generator (xorshift64*): uniform in `[lo, hi)`.
    struct Draws(u64);

    impl Draws {
        fn next(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            let u = (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64;
            lo + (hi - lo) * u
        }
    }

    /// Decision N2: for every simple non-convex quadrilateral, the
    /// balanced line through the corner mean meets the cell's kernel, so
    /// the equal-area split is exact and its fallback never runs. The
    /// search of `design/figures/nonconvex-search.R` (the unit square's
    /// corners moved by up to 0.9 each way, the simple anticlockwise
    /// non-convex ones kept), and each cell also flattened 500 to 1,
    /// turned and moved a thousand of its sizes off, and mirrored
    /// (clockwise): the same geometry, harder arithmetic. (A million of
    /// its sizes off, `shoelace2` takes a cell's area, a sum over absolute
    /// coordinates, as zero to rounding: the cell counts as collapsed.)
    #[test]
    fn the_balanced_line_meets_the_kernel() {
        let mut d = Draws(0x9e37_79b9_7f4a_7c15);
        let (mut cells, mut tried) = (0, 0);
        let turn = 0.6f64;
        let variants: [&dyn Fn([f64; 2]) -> [f64; 2]; 4] = [
            &|p| p,
            &|p| [p[0] * 1e3, p[1] * 2.0],
            &|p| [1e3 + p[0] * turn.cos() - p[1] * turn.sin(), -2e3 + p[0] * turn.sin() + p[1] * turn.cos()],
            &|p| [-p[0], p[1]],
        ];
        while tried < 200_000 {
            tried += 1;
            let mut q = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
            for c in &mut q {
                c[0] += d.next(-0.9, 0.9);
                c[1] += d.next(-0.9, 0.9);
            }
            if shoelace2(&q) <= 0.0 || bow_tie(&q) {
                continue;
            }
            let convex = (0..4).all(|k| orient(q[k], q[(k + 1) % 4], q[(k + 2) % 4]) > 0.0);
            if convex {
                continue;
            }
            cells += 1;
            for (v, f) in variants.iter().enumerate() {
                let qv = q.map(f);
                let sign = shoelace2(&qv).signum();
                let cell = split(&qv, sign);
                assert!(cell.exact, "variant {v} of {q:?}: the balanced line misses the kernel");
                let t: Vec<f64> = (0..4).map(|k| sign * orient(qv[k], qv[(k + 1) % 4], cell.centre)).collect();
                assert!(t.iter().all(|&a| a > 0.0), "variant {v} of {q:?}: {t:?}");
            }
        }
        // the R search kept 59,234 of 200,000
        eprintln!("{cells} simple non-convex cells, each in 4 variants: every split exact");
        assert!((55_000..64_000).contains(&cells), "{cells}");
    }

    #[test]
    fn a_non_convex_cell_gets_a_balanced_kernel_point() {
        // an arrowhead: the corner mean lies outside the cell's kernel
        let q = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [3.0, 0.5]];
        let m = QuadMesh::from_corners(
            1,
            1,
            vec![q[0][0], q[1][0], q[3][0], q[2][0]],
            vec![q[0][1], q[1][1], q[3][1], q[2][1]],
            CellMap::EqualArea,
        )
        .unwrap();
        let (x, u) = m.split_centre(0, 0);
        let qq = m.corners(0, 0);
        let a = shoelace2(&qq);
        let t: Vec<f64> = (0..4)
            .map(|k| orient(qq[k], qq[(k + 1) % 4], x) / a)
            .collect();
        assert!(t.iter().all(|&v| v > 0.0), "{t:?}");
        assert!(m.inexact_cells().is_empty());
        assert!((t[0] + t[2] - 0.5).abs() < 1e-12, "{t:?}");
        assert!((u[1] - 2.0 * t[0]).abs() < 1e-15 && (u[0] - 2.0 * t[3]).abs() < 1e-15);
        // the corner mean was not usable
        let mean = [2.75, 1.125];
        assert!((0..4).any(|k| orient(qq[k], qq[(k + 1) % 4], mean) / a <= 0.0));
    }
}
