//! The turn for vector components (`rwarp::turn`), checked against closed
//! forms on polar stereographic grids, and `warp_pair`'s shared validity.
//!
//! Runs with either CRS backend.

use rwarp::crs::crs_pair;
use rwarp::geoloc_transform::{GenImgGeolocTransformer, GeolocArrays, GeolocConvention, GeolocOptions, PixelGeo};
use rwarp::transform::{GenImgProjTransformer, Transformer};
use rwarp::turn::{warp_pair, warp_pair_par, CartesianPair, CartesianTurn, PairFrame, TurnField};
use rwarp::warp::{DstNodata, KernelScaling, Nodata, ResampleAlg, SourceBuffer, WarpOptions};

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

/// A pixel centre exactly on the source's longitude seam: source x jumps by
/// 360 degrees there, and a difference taken across the jump turned the
/// vector the wrong way round. With a 0..360 source the seam has data, so it
/// showed in `warp_pair` down the whole 0 meridian.
#[test]
fn pixels_on_the_longitude_seam() {
    let n = 81;
    let dst_gt = [-4.05e6, 1e5, 0.0, 4.05e6, 0.0, -1e5];
    for west in [0.0, -180.0] {
        let src_gt = [west, 0.25, 0.0, 90.0, 0.0, -0.25];
        let t = GenImgProjTransformer::new("EPSG:4326", src_gt, "EPSG:3031", dst_gt)
            .unwrap()
            .with_source_size([1440, 720]);
        let turn = TurnField::for_gen_img(&t, [n, n]).unwrap();
        let data = [1.0f32, 0.0].repeat(1440 * 720);
        let src = SourceBuffer { data: &data[..], ncol: 1440, nrow: 720, nbands: 2, col_off: 0, row_off: 0 };
        let out = warp_pair(&t, &src, n, n, &turn, &WarpOptions::new(ResampleAlg::Bilinear));
        let (mut on_seam, mut worst) = (0, 0.0f64);
        for row in 0..n {
            for col in 0..n {
                let x = dst_gt[0] + (col as f64 + 0.5) * 1e5;
                let y = dst_gt[3] - (row as f64 + 0.5) * 1e5;
                if x.hypot(y) < 2e5 {
                    continue;
                }
                let want = -x.atan2(y).to_degrees();
                worst = worst.max(dang(turn.angle(col, row), want).abs());
                let (a, b) = (out[(row * n + col) * 2] as f64, out[(row * n + col) * 2 + 1] as f64);
                if !a.is_nan() {
                    worst = worst.max(dang(b.atan2(a).to_degrees(), want).abs());
                    on_seam += (west == 0.0 && col == n / 2 && y > 0.0) as usize;
                }
            }
        }
        assert!(worst < 1e-3, "source from {west}: worst angle error {worst} degrees");
        assert!(west != 0.0 || on_seam > 30, "{on_seam} seam pixels with data");
    }
}

/// With nodata per band, a missing vector is each band's own value.
#[test]
fn per_band_nodata() {
    let src_gt = [-180.0, 1.0, 0.0, -40.0, 0.0, -1.0];
    let dst_gt = [-4e6, 1e5, 0.0, 4e6, 0.0, -1e5];
    // west: v missing only; east: eastward flow
    let data: Vec<f32> =
        (0..360 * 40).flat_map(|i| if i % 360 < 180 { [1.0, -888.0] } else { [1.0, 0.0] }).collect();
    let src = SourceBuffer { data: &data[..], ncol: 360, nrow: 40, nbands: 2, col_off: 0, row_off: 0 };
    let t = GenImgProjTransformer::new("EPSG:4326", src_gt, "EPSG:3031", dst_gt)
        .unwrap()
        .with_source_size([360, 40]);
    let turn = TurnField::for_gen_img(&t, [80, 80]).unwrap();
    let nd = vec![-999.0, -888.0];
    for dst in [DstNodata::FromSource, DstNodata::PerBand(nd.clone())] {
        let opts = WarpOptions::new(ResampleAlg::NearestNeighbour)
            .with_src_nodata(Nodata::PerBand(nd.clone()))
            .with_dst_nodata(dst);
        let out = warp_pair(&t, &src, 80, 80, &turn, &opts);
        let (mut missing, mut turned) = (0, 0);
        for p in out.chunks(2) {
            if p[0] == -999.0 {
                assert_eq!(p[1], -888.0);
                missing += 1;
            } else {
                assert!((p[0].hypot(p[1]) - 1.0).abs() < 1e-5, "{p:?}");
                turned += 1;
            }
        }
        assert!(missing > 1000 && turned > 1000, "{missing} {turned}");
    }
}

/// A destination window at an offset is that part of the whole warp, bit for
/// bit, on a projected target and on a lon/lat one (whose turn depends on
/// the latitude too).
#[test]
fn window_at_an_offset_is_part_of_the_whole() {
    let ll_gt = [-180.0, 1.0, 0.0, -40.0, 0.0, -1.0];
    let sp_gt = [-4e6, 1e5, 0.0, 4e6, 0.0, -1e5];
    let cases = [
        ("EPSG:4326", ll_gt, [360, 40], "EPSG:3031", sp_gt, [80, 80], [10, 45], [20, 15]),
        ("EPSG:3031", sp_gt, [80, 80], "EPSG:4326", [-180.0, 5.0, 0.0, -60.0, 0.0, -2.5], [72, 10], [30, 5], [20, 4]),
    ];
    for (src_crs, src_gt, [sw, sh], dst_crs, dst_gt, whole, off, size) in cases {
        let t = GenImgProjTransformer::new(src_crs, src_gt, dst_crs, dst_gt)
            .unwrap()
            .with_source_size([sw, sh]);
        let data: Vec<f64> = (0..sw * sh * 2).map(|i| (i as f64 * 0.7).sin() + 0.1).collect();
        let src = SourceBuffer { data: &data[..], ncol: sw, nrow: sh, nbands: 2, col_off: 0, row_off: 0 };
        // no widening: its scale is estimated over the window warped
        let opts = WarpOptions::new(ResampleAlg::Bilinear).with_scaling(KernelScaling::Point);

        let turn = TurnField::for_gen_img(&t, whole).unwrap();
        assert_eq!(turn.offset(), [0, 0]);
        let all = warp_pair(&t, &src, whole[0], whole[1], &turn, &opts);
        let turn = TurnField::for_gen_img_window(&t, off, size).unwrap();
        assert_eq!((turn.offset(), turn.size()), (off, size));
        let part = warp_pair(&t, &src, size[0], size[1], &turn, &opts.clone().with_dst_offset(off[0], off[1]));

        let mut n = 0;
        for row in 0..size[1] {
            for col in 0..size[0] {
                for b in 0..2 {
                    let p = part[(row * size[0] + col) * 2 + b];
                    let a = all[((row + off[1]) * whole[0] + col + off[0]) * 2 + b];
                    assert_eq!(p.to_bits(), a.to_bits(), "{dst_crs} ({col}, {row}) band {b}: {p} {a}");
                    n += !p.is_nan() as usize;
                }
            }
        }
        assert!(n > 100, "{dst_crs}: {n} values");
    }
}

/// A turn for the grid's first pixels on a warp at an offset: it used to
/// turn every vector by another pixel's angle.
#[test]
#[should_panic(expected = "the turn must match the destination offset")]
fn turn_for_another_window_panics() {
    let t = GenImgProjTransformer::new("EPSG:4326", LL_GT, "EPSG:3031", SOUTH_GT).unwrap();
    let turn = TurnField::for_gen_img(&t, [2, 2]).unwrap();
    let src = SourceBuffer { data: &[1.0f32, 0.0][..], ncol: 1, nrow: 1, nbands: 2, col_off: 0, row_off: 0 };
    warp_pair(&t, &src, 2, 2, &turn, &WarpOptions::default().with_dst_offset(50, 50));
}

/// Largest angle in degrees between `a`'s and `b`'s images of eight
/// directions, over the pixels exact in both; panics where `a` has no turn
/// and `b`, the exact one, does.
fn worst_direction(a: &TurnField, b: &TurnField) -> f64 {
    let (mut worst, mut n) = (0.0f64, 0);
    let [ncol, nrow] = b.size();
    for row in 0..nrow {
        for col in 0..ncol {
            let (p, q) = (a.matrix(col, row), b.matrix(col, row));
            if q[0].is_nan() {
                continue;
            }
            n += 1;
            for k in 0..8 {
                let (s, c) = (k as f64 * 22.5).to_radians().sin_cos();
                let at = |m: &[f64; 4]| (m[2] * c + m[3] * s).atan2(m[0] * c + m[1] * s).to_degrees();
                let d = dang(at(&p), at(&q)).abs();
                assert!(!d.is_nan(), "no turn at ({col}, {row})");
                worst = worst.max(d);
            }
        }
    }
    assert!(n > 0);
    worst
}

/// The interpolated turn is within about its bound of the exact one: over a
/// pole, on a target whose turn is an even rotation along rows (where the
/// interpolation is exact at a block's middle whatever its error), across
/// the source's longitude seam, on one with corners outside the projection,
/// for a window at an offset, and on grids a pixel or two wide.
#[test]
fn approximate_turn_is_within_its_bound() {
    let polar = [-4e6, 2.5e4, 0.0, 4e6, 0.0, -2.5e4];
    let disc = [-1.5e7, 1e5, 0.0, 1.5e7, 0.0, -1e5];
    let north = [-4e6, 25e3, 0.0, 4e6, 0.0, -25e3];
    let seam = [0.0, 0.25, 0.0, 90.0, 0.0, -0.25];
    let ll = [-180.0, 1.125, 0.0, 89.0, 0.0, -0.1];
    let laea = "+proj=laea +lat_0=-17 +lon_0=0";
    let cases = [
        ("pole", "EPSG:4326", LL_GT, "EPSG:3031", polar, [0, 0], [320, 320]),
        ("rotation", "EPSG:3413", north, "EPSG:4326", ll, [0, 0], [320, 200]),
        ("seam", "EPSG:4326", seam, "EPSG:3031", polar, [0, 0], [321, 161]),
        ("disc", "EPSG:4326", LL_GT, laea, disc, [0, 0], [300, 300]),
        ("offset", "EPSG:4326", LL_GT, "EPSG:3031", polar, [150, 33], [70, 129]),
        ("row", "EPSG:4326", LL_GT, "EPSG:3031", polar, [3, 90], [200, 1]),
        ("column", "EPSG:4326", LL_GT, "EPSG:3031", polar, [90, 3], [2, 200]),
        ("pixel", "EPSG:4326", LL_GT, "EPSG:3031", polar, [90, 3], [1, 1]),
    ];
    for (name, src_crs, src_gt, dst_crs, dst_gt, off, size) in cases {
        let t = GenImgProjTransformer::new(src_crs, src_gt, dst_crs, dst_gt).unwrap();
        let exact = TurnField::for_gen_img_window(&t, off, size).unwrap();
        if name == "disc" {
            assert!(exact.matrix(0, 0)[0].is_nan() && !exact.matrix(150, 150)[0].is_nan());
        }
        for bound in [0.1, 0.01, 0.001] {
            let turn = TurnField::for_gen_img_approx(&t, off, size, bound).unwrap();
            assert_eq!((turn.offset(), turn.size()), (off, size));
            let worst = worst_direction(&turn, &exact);
            // the disc has a pole off a block's checks: twice the loose bound
            let allow = if name == "disc" { 2.0 } else { 1.25 };
            assert!(worst < allow * bound, "{name}: {worst} degrees for a bound of {bound}");
        }
        let turn = TurnField::for_gen_img_approx(&t, off, size, 0.0).unwrap();
        assert_eq!(worst_direction(&turn, &exact), 0.0, "{name}: a bound of 0 is exact");
    }
}

/// A transformer that counts the points it transforms.
struct Counting {
    t: GenImgProjTransformer,
    n: std::cell::Cell<usize>,
}

impl Transformer for Counting {
    fn transform(&self, dst_to_src: bool, x: &mut [f64], y: &mut [f64]) -> Vec<bool> {
        self.n.set(self.n.get() + x.len());
        self.t.transform(dst_to_src, x, y)
    }
}

/// It is worth having: a small part of the transforms the exact turn makes.
#[test]
fn approximate_turn_transforms_few_points() {
    let dst_gt = [1e6, 1e4, 0.0, 3e6, 0.0, -1e4];
    let t = GenImgProjTransformer::new("EPSG:4326", LL_GT, "EPSG:3031", dst_gt).unwrap();
    let c = Counting { t, n: Default::default() };
    let frame = PairFrame::World { src_gt: LL_GT, src_geographic: true };
    TurnField::new(&c, frame, dst_gt, false, [256, 256]);
    let exact = c.n.replace(0);
    TurnField::approx(&c, frame, dst_gt, false, [0, 0], [256, 256], 0.01);
    let approx = c.n.get();
    assert!(approx * 5 < exact, "{approx} points against {exact}");
}

/// The turn on threads is the serial one bit for bit, exact or
/// interpolated: over a pole (split blocks, whose shared edges are exact in
/// one block and not in the next), with pixels off the projection, at an
/// offset, and a pixel wide.
#[test]
fn turn_on_threads_is_the_same() {
    let polar = [-4e6, 2.5e4, 0.0, 4e6, 0.0, -2.5e4];
    let disc = [-1.5e7, 1e5, 0.0, 1.5e7, 0.0, -1e5];
    let laea = "+proj=laea +lat_0=-17 +lon_0=0";
    let bits = |t: &TurnField| -> Vec<[u64; 4]> {
        let [ncol, nrow] = t.size();
        (0..ncol * nrow).map(|i| t.matrix(i % ncol, i / ncol).map(f64::to_bits)).collect()
    };
    let frame = PairFrame::World { src_gt: LL_GT, src_geographic: true };
    for (name, dst_crs, dst_gt, off, size) in [
        ("pole", "EPSG:3031", polar, [0, 0], [320, 320]),
        ("disc", laea, disc, [0, 0], [300, 300]),
        ("offset", "EPSG:3031", polar, [101, 33], [70, 129]),
        ("row", "EPSG:3031", polar, [3, 90], [200, 1]),
        ("column", "EPSG:3031", polar, [90, 3], [1, 200]),
        ("empty", "EPSG:3031", polar, [0, 0], [0, 5]),
    ] {
        let build = || GenImgProjTransformer::new("EPSG:4326", LL_GT, dst_crs, dst_gt);
        for bound in [0.0, 0.01, 0.1] {
            let one = TurnField::for_gen_img_approx(&build().unwrap(), off, size, bound).unwrap();
            for threads in [1, 2, 5, 0] {
                let turn = TurnField::approx_par(build, frame, dst_gt, false, off, size, bound, threads).unwrap();
                assert_eq!((turn.offset(), turn.size()), (off, size));
                assert!(bits(&turn) == bits(&one), "{name}: bound {bound}, {threads} threads");
            }
        }
    }
    let fail = || Err::<GenImgProjTransformer, _>("no transformer".to_string());
    for bound in [0.0, 0.01] {
        let e = TurnField::approx_par(fail, frame, polar, false, [0, 0], [100, 100], bound, 3);
        assert_eq!(e.unwrap_err(), "no transformer");
    }
}

/// So is the warp: the kernel's scale is the whole window's, and nodata per
/// component is kept.
#[test]
fn warp_pair_on_threads_is_the_same() {
    let dst_gt = [-4e6, 5e4, 0.0, 4e6, 0.0, -5e4];
    let gt = [-180.0, 1.0, 0.0, 90.0, 0.0, -1.0];
    let mut uv: Vec<f32> = (0..360 * 180 * 2).map(|i| ((i * 7919) % 1000) as f32 / 10.0 - 50.0).collect();
    for i in (0..uv.len()).step_by(97) {
        uv[i] = if i % 2 == 0 { -999.0 } else { -888.0 };
    }
    let ints: Vec<i16> = uv.iter().map(|&x| x as i16).collect();
    let build = || GenImgProjTransformer::new("EPSG:4326", gt, "EPSG:3031", dst_gt).map(|t| t.with_source_size([360, 180]));
    let t = build().unwrap();
    let (off, size) = ([20, 31], [101, 87]);
    let turn = TurnField::for_gen_img_approx(&t, off, size, 0.01).unwrap();
    for alg in [ResampleAlg::NearestNeighbour, ResampleAlg::Cubic, ResampleAlg::Average] {
        for nd in [true, false] {
            let mut o = WarpOptions::new(alg).with_dst_offset(off[0], off[1]);
            if nd {
                o.src_nodata = Nodata::PerBand(vec![-999.0, -888.0]);
                o.dst_nodata = DstNodata::PerBand(vec![-999.0, -888.0]);
            }
            let src = SourceBuffer { data: &uv[..], ncol: 360, nrow: 180, nbands: 2, col_off: 0, row_off: 0 };
            let isrc = SourceBuffer { data: &ints[..], ncol: 360, nrow: 180, nbands: 2, col_off: 0, row_off: 0 };
            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let one = bits(warp_pair(&t, &src, size[0], size[1], &turn, &o));
            let ione = warp_pair(&t, &isrc, size[0], size[1], &turn, &o);
            for threads in [1, 3, 0] {
                let par = warp_pair_par(build, &src, size[0], size[1], &turn, &o, threads).unwrap();
                assert!(bits(par) == one, "{alg:?}, nodata {nd}, {threads} threads");
                let ipar = warp_pair_par(build, &isrc, size[0], size[1], &turn, &o, threads).unwrap();
                assert!(ipar == ione, "i16, {alg:?}, nodata {nd}, {threads} threads");
            }
        }
    }
}

/// A flow straight across the earth's axis, `u` and `v` at each cell of a
/// global 1 degree grid: one vector in earth-centred axes, less its part
/// normal to the ground.
fn across(ncol: usize, nrow: usize) -> Vec<f64> {
    let mut uv = Vec::new();
    for row in 0..nrow {
        for col in 0..ncol {
            let lon = (-180.0 + (col as f64 + 0.5) * 360.0 / ncol as f64).to_radians();
            let lat = (90.0 - (row as f64 + 0.5) * 180.0 / nrow as f64).to_radians();
            uv.extend([-lon.sin(), -lat.sin() * lon.cos()]);
        }
    }
    uv
}

/// The largest error in direction (degrees) and speed of `uv` on an EPSG:3031
/// (`north` false) or EPSG:3413 grid, for the flow of [`across`], over pixels
/// within `r` metres of the pole.
fn across_error(uv: &[f64], gt: [f64; 6], n: usize, north: bool, r: f64) -> (f64, f64) {
    let (_, to_ll) = crs_pair(if north { "EPSG:3413" } else { "EPSG:3031" }, "EPSG:4326").unwrap();
    let (mut turn, mut speed) = (0.0f64, 0.0f64);
    for row in 0..n {
        for col in 0..n {
            let (x, y) = (gt[0] + (col as f64 + 0.5) * gt[1], gt[3] + (row as f64 + 0.5) * gt[5]);
            if x.hypot(y) > r || x.hypot(y) < 1e-6 {
                continue;
            }
            let (lon, lat) = to_ll.convert(x, y).unwrap();
            let (l, p) = (lon.to_radians(), lat.to_radians());
            let (u, v) = (-l.sin(), -p.sin() * l.cos());
            // closed form: east's map angle is lon + 45 in the north, -lon in
            // the south, and north is a quarter turn on from it
            let east = if north { lon + 45.0 } else { -lon };
            let want = east + v.atan2(u).to_degrees();
            let got = &uv[2 * (row * n + col)..][..2];
            turn = turn.max(dang(got[1].atan2(got[0]).to_degrees(), want).abs());
            speed = speed.max((got[0].hypot(got[1]) - u.hypot(v)).abs());
        }
    }
    (turn, speed)
}

/// Over both poles, where east and north differ from one source cell to the
/// next: vectors keep their direction and speed, with every kernel. Turning
/// the resampled components can't, where a footprint goes round the pole.
#[test]
fn cartesian_over_the_poles() {
    let uv = across(360, 180);
    let src = SourceBuffer { data: &uv[..], ncol: 360, nrow: 180, nbands: 2, col_off: 0, row_off: 0 };
    let src_gt = [-180.0, 1.0, 0.0, 90.0, 0.0, -1.0];
    for (crs, north) in [("EPSG:3031", false), ("EPSG:3413", true)] {
        // an odd size has a pixel on the pole itself
        for n in [30, 31] {
            let gt = [-3e5, 6e5 / n as f64, 0.0, 3e5, 0.0, -6e5 / n as f64];
            let t = GenImgProjTransformer::new("EPSG:4326", src_gt, crs, gt).unwrap().with_source_size([360, 180]);
            for alg in [ResampleAlg::NearestNeighbour, ResampleAlg::Bilinear, ResampleAlg::Cubic, ResampleAlg::Average] {
                let o = WarpOptions::new(alg);
                for max_error in [0.0, 0.01] {
                    let turn = CartesianTurn::for_gen_img(&t, [0, 0], [n, n], max_error).unwrap();
                    let out: Vec<f64> = CartesianPair::new(&src, src_gt, &o).warp(&t, &turn, &o);
                    let (angle, speed) = across_error(&out, gt, n, north, 3e5);
                    assert!(angle < 0.03 && speed < 2e-3, "{crs} {n} {alg:?} {max_error}: {angle} degrees, {speed}");
                }
                if alg == ResampleAlg::Average {
                    let old = warp_pair(&t, &src, n, n, &TurnField::for_gen_img(&t, [n, n]).unwrap(), &o);
                    assert!(across_error(&old, gt, n, north, 3e5).0 > 10.0);
                }
            }
        }
    }
}

/// Where east and north turn little, both ways of warping a pair agree: onto
/// a lon/lat grid across the antimeridian, a grid in another projection, and
/// from geotransforms with the rows the other way up or longitudes past 180.
#[test]
fn cartesian_agrees_away_from_the_poles() {
    let mut worst: f64 = 0.0;
    for (src_gt, crs, gt) in [
        ([-180.0, 1.0, 0.0, 90.0, 0.0, -1.0], "EPSG:4326", [-180.0, 4.0, 0.0, 60.0, 0.0, -4.0]),
        ([0.0, 1.0, 0.0, 90.0, 0.0, -1.0], "EPSG:4326", [0.0, 4.0, 0.0, 60.0, 0.0, -4.0]),
        ([0.0, 1.0, 0.0, -90.0, 0.0, 1.0], "EPSG:3857", [-1.9e7, 4e5, 0.0, 8e6, 0.0, -4e5]),
        ([0.0, 1.0, 0.0, 90.0, 0.0, -1.0], "+proj=laea +lat_0=-17 +lon_0=180", [-3e6, 1.5e5, 0.0, 3e6, 0.0, -1.5e5]),
    ] {
        let size = [if crs == "EPSG:4326" { 90 } else { 40 }, 30];
        let mut uv = Vec::new();
        for row in 0..180 {
            for col in 0..360 {
                let lon = (src_gt[0] + (col as f64 + 0.5) * src_gt[1]).to_radians();
                let lat = (src_gt[3] + (row as f64 + 0.5) * src_gt[5]).to_radians();
                uv.extend([1.0 + 0.3 * (2.0 * lon).sin(), 0.5 * lat.cos() + 0.2 * lon.cos()]);
            }
        }
        let src = SourceBuffer { data: &uv[..], ncol: 360, nrow: 180, nbands: 2, col_off: 0, row_off: 0 };
        let t = GenImgProjTransformer::new("EPSG:4326", src_gt, crs, gt).unwrap().with_source_size([360, 180]);
        let o = WarpOptions::new(ResampleAlg::Bilinear).with_scaling(KernelScaling::Point);
        let a = warp_pair(&t, &src, size[0], size[1], &TurnField::for_gen_img(&t, size).unwrap(), &o);
        let turn = CartesianTurn::for_gen_img(&t, [0, 0], size, 0.0).unwrap();
        let b: Vec<f64> = CartesianPair::new(&src, src_gt, &o).warp(&t, &turn, &o);
        let mut n = 0;
        for (i, (a, b)) in a.chunks(2).zip(b.chunks(2)).enumerate() {
            assert_eq!(a[0].is_nan(), b[0].is_nan(), "{crs} pixel {i}");
            if a[0].is_nan() {
                continue;
            }
            worst = worst.max((a[0] - b[0]).hypot(a[1] - b[1]));
            n += 1;
        }
        assert!(n > size[0] * size[1] * 9 / 10, "{crs}: {n}");
    }
    // at the seam the kernel has cells on one side only, half a cell off
    assert!(worst < 0.02, "worst difference {worst}");
}

/// A window of the source and one of the destination, missing values, integer
/// data, and threads.
#[test]
fn cartesian_windows_missing_and_threads() {
    let src_gt = [-180.0, 1.0, 0.0, 90.0, 0.0, -1.0];
    let gt = [-4e6, 5e4, 0.0, 4e6, 0.0, -5e4];
    let build = || Ok(GenImgProjTransformer::new("EPSG:4326", src_gt, "EPSG:3031", gt)?.with_source_size([360, 180]));
    let t = build().unwrap();
    let mut uv: Vec<i16> = across(360, 180).iter().map(|v| (v * 1000.0).round() as i16).collect();
    let nd = [-999, -888];
    // the south polar rows, with one or both components missing in places
    for i in (0..360 * 180).step_by(7) {
        uv[2 * i + (i / 7) % 2] = nd[(i / 7) % 2];
    }
    let whole = SourceBuffer { data: &uv[..], ncol: 360, nrow: 180, nbands: 2, col_off: 0, row_off: 0 };
    let part = SourceBuffer { data: &uv[2 * 360 * 120..], ncol: 360, nrow: 60, nbands: 2, col_off: 0, row_off: 120 };
    let turn = CartesianTurn::for_gen_img(&t, [0, 0], [160, 160], 0.01).unwrap();
    let window = CartesianTurn::for_gen_img(&t, [40, 50], [70, 90], 0.0).unwrap();
    assert_eq!((window.offset(), window.size()), ([40, 50], [70, 90]));
    let exact = CartesianTurn::for_gen_img(&t, [0, 0], [160, 160], 0.0).unwrap();
    for alg in [ResampleAlg::NearestNeighbour, ResampleAlg::Bilinear, ResampleAlg::Average] {
        let o = WarpOptions::new(alg).with_scaling(KernelScaling::Point).with_src_nodata(Nodata::PerBand(vec![-999.0, -888.0]));
        let pair = CartesianPair::new(&part, src_gt, &o);
        let a: Vec<i16> = pair.warp(&t, &turn, &o);
        // the same from the whole source
        assert!(a == CartesianPair::new(&whole, src_gt, &o).warp::<i16>(&t, &turn, &o), "{alg:?}");
        // both components or neither, where warp_pair has them
        let old = warp_pair(&t, &part, 160, 160, &TurnField::for_gen_img(&t, [160, 160]).unwrap(), &o);
        let mut missing = 0;
        for (a, b) in a.chunks(2).zip(old.chunks(2)) {
            assert_eq!(a[0] == -999, a[1] == -888);
            assert_eq!(a[0] == -999, b[0] == -999);
            missing += (a[0] == -999) as usize;
        }
        assert!(missing > 0 && missing < 160 * 160 / 2, "{alg:?}: {missing}");
        // floats without a nodata value to write are NaN
        let f: Vec<f32> = pair.warp(&t, &turn, &o.clone().with_dst_nodata(DstNodata::None));
        assert!(f.chunks(2).zip(a.chunks(2)).all(|(f, a)| f[0].is_nan() == (a[0] == -999) && f[0].is_nan() == f[1].is_nan()));
        // part of the target is part of the whole
        let all: Vec<f64> = pair.warp(&t, &exact, &o);
        let some: Vec<f64> = pair.warp(&t, &window, &o.clone().with_dst_offset(40, 50));
        for row in 0..90 {
            let at = 2 * ((row + 50) * 160 + 40);
            assert!(some[2 * row * 70..][..140] == all[at..][..140], "{alg:?} row {row}");
        }
        for max_error in [0.0, 0.01] {
            let one = if max_error == 0.0 { &exact } else { &turn };
            let want: Vec<i16> = pair.warp(&t, one, &o);
            for threads in [1, 3, 0] {
                assert!(pair.warp_par::<i16, _>(build, one, &o, threads).unwrap() == want, "{alg:?} {threads}");
            }
        }
    }
    for one in [&exact, &turn] {
        let max_error = if std::ptr::eq(one, &turn) { 0.01 } else { 0.0 };
        for threads in [1, 3, 0] {
            let par = CartesianTurn::new_par(build, src_gt, gt, false, [0, 0], [160, 160], max_error, threads).unwrap();
            assert!((0..160 * 160).all(|i| {
                let bits = |t: &CartesianTurn| t.matrix(i % 160, i / 160).map(|r| r.map(f64::to_bits));
                bits(&par) == bits(one)
            }));
        }
    }
    // a projected source has no east and north to go by
    let t = GenImgProjTransformer::new("EPSG:3031", gt, "EPSG:3857", gt).unwrap();
    assert!(CartesianTurn::for_gen_img(&t, [0, 0], [2, 2], 0.0).is_none());
}

/// Over the pole the matrices are smooth, where east and north turn: to the
/// same bound they need far fewer exact ones.
#[test]
fn cartesian_turn_is_smooth_over_the_pole() {
    let n = 256;
    let gt = [-1e6, 2e6 / n as f64, 0.0, 1e6, 0.0, -2e6 / n as f64];
    let t = GenImgProjTransformer::new("EPSG:4326", LL_GT, "EPSG:3031", gt).unwrap();
    let c = Counting { t, n: Default::default() };
    let turn = CartesianTurn::new(&c, LL_GT, gt, false, [0, 0], [n, n], 0.01);
    let cartesian = c.n.replace(0);
    let frame = PairFrame::World { src_gt: LL_GT, src_geographic: true };
    TurnField::approx(&c, frame, gt, false, [0, 0], [n, n], 0.01);
    let plain = c.n.get();
    assert!(cartesian * 10 < plain, "{cartesian} points against {plain}");
    // and are within the bound of the exact ones
    let exact = CartesianTurn::new(&c.t, LL_GT, gt, false, [0, 0], [n, n], 0.0);
    for i in 0..n * n {
        let (a, b) = (turn.matrix(i % n, i / n), exact.matrix(i % n, i / n));
        // along the first row of `b`, which is tangent to the earth
        let on = |m: [[f64; 3]; 2]| {
            let d = m.map(|r| r.iter().zip(&b[0]).map(|(x, y)| x * y).sum::<f64>());
            d[1].atan2(d[0]).to_degrees()
        };
        assert!(dang(on(a), on(b)).abs() < 0.0125, "pixel {i}");
    }
}

#[test]
#[should_panic(expected = "each component on its own")]
fn cartesian_takes_no_mode() {
    let t = GenImgProjTransformer::new("EPSG:4326", LL_GT, "EPSG:3031", SOUTH_GT).unwrap();
    let turn = CartesianTurn::for_gen_img(&t, [0, 0], [2, 2], 0.0).unwrap();
    let src = SourceBuffer { data: &[0.0f32; 8], ncol: 2, nrow: 2, nbands: 2, col_off: 0, row_off: 0 };
    let o = WarpOptions::new(ResampleAlg::Mode);
    let _: Vec<f32> = CartesianPair::new(&src, LL_GT, &o).warp(&t, &turn, &o);
}
