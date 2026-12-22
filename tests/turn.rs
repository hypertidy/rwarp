//! The turn for vector components (`rwarp::turn`), checked against closed
//! forms on polar stereographic grids, and `warp_pair`'s shared validity.
//!
//! Runs with either CRS backend.

use rwarp::crs::crs_pair;
use rwarp::geoloc_transform::{GenImgGeolocTransformer, GeolocArrays, GeolocConvention, GeolocOptions, PixelGeo};
use rwarp::transform::GenImgProjTransformer;
use rwarp::turn::{warp_pair, PairFrame, TurnField};
use rwarp::warp::{Nodata, ResampleAlg, SourceBuffer, WarpOptions};

/// Signed difference of two angles in degrees, in [-180, 180).
fn dang(a: f64, b: f64) -> f64 {
    (a - b + 540.0).rem_euclid(360.0) - 180.0
}

/// EPSG:3031 at 50 km over the whole south polar cap.
const SOUTH_GT: [f64; 6] = [-5e6, 5e4, 0.0, 5e6, 0.0, -5e4];
/// A 0.25 degree global lon/lat source.
const LL_GT: [f64; 6] = [-180.0, 0.25, 0.0, 90.0, 0.0, -0.25];

/// East/north components on lon/lat to EPSG:3031: east at longitude L
/// points at map angle -L (x = r sin L, y = r cos L there), length kept,
/// and north points away from the pole.
#[test]
fn east_north_to_south_polar() {
    let t = GenImgProjTransformer::new("EPSG:4326", LL_GT, "EPSG:3031", SOUTH_GT).unwrap();
    let turn = TurnField::for_gen_img(&t, [200, 200]).unwrap();
    let mut worst: f64 = 0.0;
    let mut n = 0;
    let mut u = vec![0.3f64; 200 * 200];
    let mut v = vec![0.4f64; 200 * 200];
    turn.apply_planar(&mut u, &mut v, None);
    for row in 0..200 {
        for col in 0..200 {
            let x = SOUTH_GT[0] + (col as f64 + 0.5) * SOUTH_GT[1];
            let y = SOUTH_GT[3] + (row as f64 + 0.5) * SOUTH_GT[5];
            // clear of the pole, inside the projection's useful range
            if x.hypot(y) < 2e5 || x.hypot(y) > 4.5e6 {
                continue;
            }
            let want = -x.atan2(y).to_degrees();
            worst = worst.max(dang(turn.angle(col, row), want).abs());
            let i = row * 200 + col;
            assert!((u[i].hypot(v[i]) - 0.5).abs() < 1e-12, "speed at ({col}, {row})");
            n += 1;
        }
    }
    assert!(n > 20_000);
    assert!(worst < 1e-5, "worst angle error {worst} degrees");

    // northward flow on the 90E meridian (x > 0, y = 0) points at +x
    let (col, row) = (150, 100);
    let mut u = vec![0.0f64; 200 * 200];
    let mut v = vec![1.0f64; 200 * 200];
    turn.apply_planar(&mut u, &mut v, None);
    let i = row * 200 + col;
    assert!((u[i] - 1.0).abs() < 1e-3 && v[i].abs() < 3e-2, "{} {}", u[i], v[i]);
}

/// Grid-relative components of EPSG:3413 (north polar stereographic,
/// lon_0 45W) on a lon/lat destination: the grid's +y axis has bearing
/// L + 45 degrees at longitude L (northward at 45W, east at 45E).
#[test]
fn north_polar_grid_to_lonlat() {
    let src_gt = [-4e6, 25e3, 0.0, 4e6, 0.0, -25e3];
    let dst_gt = [-182.5, 5.0, 0.0, 85.0, 0.0, -5.0];
    let t = GenImgProjTransformer::new("EPSG:3413", src_gt, "EPSG:4326", dst_gt).unwrap();
    let turn = TurnField::for_gen_img(&t, [72, 7]).unwrap();
    let n = 72 * 7;
    let mut u = vec![0.0f64; n];
    let mut v = vec![1.0f64; n];
    turn.apply_planar(&mut u, &mut v, None);
    let mut worst: f64 = 0.0;
    for row in 0..7 {
        for col in 0..72 {
            let lon = -180.0 + 5.0 * col as f64;
            let i = row * 72 + col;
            let bearing = u[i].atan2(v[i]).to_degrees();
            worst = worst.max(dang(bearing, lon + 45.0).abs());
        }
    }
    assert!(worst < 1e-4, "worst bearing error {worst} degrees");
}

/// Index-axis components through geolocation arrays: the same EPSG:3413
/// grid given only as cell-centre longitudes and latitudes (rows from the
/// top, so +row is the grid's -y), with no CRS for the source grid. The
/// turn comes from the arrays alone and matches the closed form to the
/// accuracy of the geolocation interpolation: 0.4 degrees from 72.5N
/// south, 0.6 degrees at 77.5N.
#[test]
fn index_frame_through_geolocation() {
    let (ncol, nrow) = (321, 321);
    let res = 25e3;
    let (_, to_ll) = crs_pair("EPSG:3413", "EPSG:4326").unwrap();
    let mut lon = Vec::with_capacity(ncol * nrow);
    let mut lat = Vec::with_capacity(ncol * nrow);
    for row in 0..nrow {
        for col in 0..ncol {
            let x = -4e6 + (col as f64 + 0.5) * res;
            let y = 4e6 - (row as f64 + 0.5) * res;
            let (a, b) = to_ll.convert(x, y).unwrap();
            lon.push(a);
            lat.push(b);
        }
    }
    let opts = GeolocOptions::default()
        .with_convention(GeolocConvention::PixelCenter)
        .with_lon_wrap(true);
    let g = GeolocArrays::new(lon, lat, ncol, nrow, opts).unwrap();
    let dst_gt = [-182.5, 5.0, 0.0, 80.0, 0.0, -5.0];
    let t = GenImgGeolocTransformer::new(
        PixelGeo::Geoloc(g),
        "EPSG:4326",
        PixelGeo::affine(dst_gt).unwrap(),
        "EPSG:4326",
    )
    .unwrap();
    // The index-axis arithmetic alone, through the exact transformer on the
    // same grid: matches the closed form.
    let exact = GenImgProjTransformer::new("EPSG:3413", [-4e6, res, 0.0, 4e6, 0.0, -res], "EPSG:4326", dst_gt).unwrap();
    let turn = TurnField::new(&exact, PairFrame::Index, dst_gt, true, [72, 5]);
    for row in 0..5 {
        for col in 0..72 {
            let m = turn.matrix(col, row);
            // v = -1 along +row is the grid's +y
            let bearing = (-m[1]).atan2(-m[3]).to_degrees();
            let lon = -180.0 + 5.0 * col as f64;
            assert!(dang(bearing, lon + 45.0).abs() < 1e-4, "exact transformer at ({col}, {row})");
        }
    }

    let turn = TurnField::new(&t, PairFrame::Index, dst_gt, true, [72, 5]);
    let n = 72 * 5;
    // grid +y is -row
    let mut u = vec![0.0f64; n];
    let mut v = vec![-1.0f64; n];
    turn.apply_planar(&mut u, &mut v, None);
    let (mut worst, mut worst_near_pole) = (0.0f64, 0.0f64);
    let mut seen = 0;
    for row in 0..5 {
        for col in 0..72 {
            let i = row * 72 + col;
            if u[i] == 0.0 && v[i] == -1.0 {
                continue; // no source position
            }
            let lon = -180.0 + 5.0 * col as f64;
            let bearing = u[i].atan2(v[i]).to_degrees();
            let e = dang(bearing, lon + 45.0).abs();
            if row == 0 {
                worst_near_pole = worst_near_pole.max(e);
            } else {
                worst = worst.max(e);
            }
            seen += 1;
        }
    }
    assert!(seen > 300, "{seen} cells turned");
    assert!(worst < 0.4, "worst bearing error {worst} degrees");
    // The geolocation inverse interpolates positions piecewise, so its
    // Jacobian's direction is off by about 0.1 to 0.2 degrees at a point
    // (against the exact transformer on the same grid), more at 77.5N, ten
    // cells from the pole. That is the arrays' accuracy, not the turn's.
    assert!(worst_near_pole < 0.6, "worst bearing error at 77.5N {worst_near_pole} degrees");
}

/// A pixel missing either component is missing in both, never half a
/// vector or an unturned component.
#[test]
fn half_missing_pixels_become_missing() {
    let dst_gt = [-1e6, 1e6, 0.0, 1e6, 0.0, -1e6];
    let t = GenImgProjTransformer::new("EPSG:4326", LL_GT, "EPSG:3031", dst_gt).unwrap();
    let turn = TurnField::for_gen_img(&t, [2, 2]).unwrap();

    let mut u = vec![1.0f64, f64::NAN, 1.0, 1.0];
    let mut v = vec![0.0f64, 0.0, f64::NAN, 0.0];
    turn.apply_planar(&mut u, &mut v, None);
    for i in [1, 2] {
        assert!(u[i].is_nan() && v[i].is_nan(), "pixel {i}: {} {}", u[i], v[i]);
    }
    assert!((u[3].hypot(v[3]) - 1.0).abs() < 1e-12 && v[3].abs() > 0.1);

    let mut uv = vec![1000i16, 0, -32768, 0, 1000, -32768, 1000, 0];
    turn.apply_interleaved(&mut uv, Some(-32768.0));
    assert_eq!(&uv[2..6], &[-32768, -32768, -32768, -32768]);
    let s = (uv[6] as f64).hypot(uv[7] as f64);
    assert!((s - 1000.0).abs() <= 1.0, "{s}");
}

/// `warp_pair`: one two-band warp under AnyBand, NaN for missing floats,
/// then the turn. A source cell with u but no v drops out of both bands;
/// everything else is uniform eastward flow, turned and of unit speed.
#[test]
fn warp_pair_shares_validity_and_turns() {
    // 1 degree lon/lat, 80S to 40S
    let src_gt = [-180.0, 1.0, 0.0, -40.0, 0.0, -1.0];
    let (sncol, snrow) = (360, 40);
    let hole = (100usize, 20usize);
    let mut data = Vec::with_capacity(sncol * snrow * 2);
    for r in 0..snrow {
        for c in 0..sncol {
            data.push(1.0f32);
            data.push(if (c, r) == hole { f32::NAN } else { 0.0 });
        }
    }
    let src = SourceBuffer { data: &data[..], ncol: sncol, nrow: snrow, nbands: 2, col_off: 0, row_off: 0 };
    let dst_gt = [-4e6, 2e4, 0.0, 4e6, 0.0, -2e4];
    let (ncol, nrow) = (400, 400);
    let t = GenImgProjTransformer::new("EPSG:4326", src_gt, "EPSG:3031", dst_gt)
        .unwrap()
        .with_source_size([sncol, snrow]);
    let turn = TurnField::for_gen_img(&t, [ncol, nrow]).unwrap();
    let opts = WarpOptions::new(ResampleAlg::Bilinear).with_src_nodata(Nodata::None);
    let out = warp_pair(&t, &src, ncol, nrow, &turn, &opts);

    let (hole_lon, hole_lat) = (-180.0 + hole.0 as f64 + 0.5, -40.0 - hole.1 as f64 - 0.5);
    let (mut missing, mut turned, mut worst) = (0, 0, 0.0f64);
    for row in 0..nrow {
        for col in 0..ncol {
            let (a, b) = (out[(row * ncol + col) * 2], out[(row * ncol + col) * 2 + 1]);
            assert_eq!(a.is_nan(), b.is_nan(), "half a vector at ({col}, {row})");
            let x = dst_gt[0] + (col as f64 + 0.5) * dst_gt[1];
            let y = dst_gt[3] + (row as f64 + 0.5) * dst_gt[5];
            if a.is_nan() {
                missing += 1;
                continue;
            }
            turned += 1;
            assert!(((a as f64).hypot(b as f64) - 1.0).abs() < 1e-5, "speed at ({col}, {row})");
            let want = -x.atan2(y).to_degrees();
            worst = worst.max(dang((b as f64).atan2(a as f64).to_degrees(), want).abs());
        }
    }
    // the hole: target pixels whose centre falls in that source cell
    let (_, to_ll) = crs_pair("EPSG:3031", "EPSG:4326").unwrap();
    let mut in_hole = 0;
    for row in 0..nrow {
        for col in 0..ncol {
            let x = dst_gt[0] + (col as f64 + 0.5) * dst_gt[1];
            let y = dst_gt[3] + (row as f64 + 0.5) * dst_gt[5];
            let (lon, lat) = to_ll.convert(x, y).unwrap();
            if (lon - hole_lon).abs() < 0.5 && (lat - hole_lat).abs() < 0.5 {
                in_hole += 1;
                assert!(out[(row * ncol + col) * 2].is_nan(), "hole pixel ({col}, {row}) has a value");
            }
        }
    }
    assert!(in_hole > 0 && turned > 50_000, "{in_hole} {turned} {missing}");
    assert!(worst < 1e-4, "worst angle error {worst} degrees");
}
