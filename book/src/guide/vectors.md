# Vector fields

Currents and wind are stored as two bands, `u` and `v`, along some pair of
axes. Warped as two scalars, each arrow lands in the right place but still
points along the source's axes. On a polar map, eastward flow then points
right everywhere, up to 180 degrees wrong. GDAL's warper does this.

`rwarp::turn` warps the pair together and turns each arrow into the target's
frame:

```rust,ignore
use rwarp::turn::{warp_pair, TurnField};

// src holds two pixel-interleaved bands, u then v (east and north)
let t = GenImgProjTransformer::new("EPSG:4326", src_gt, "EPSG:3031", dst_gt)?
    .with_source_size([src_ncol, src_nrow]);
let turn = TurnField::for_gen_img(&t, [ncol, nrow]).expect("CRS kinds are known");
let uv = warp_pair(&t, &src, ncol, nrow, &turn, &WarpOptions::new(ResampleAlg::Bilinear));
```

The result is interleaved pairs along the target's x and y, or east and
north on a lon/lat target. The direction is that of the arrow's image on the
target map. The speed is kept.

For a tile of a larger target, warped with `WarpOptions::with_dst_offset`,
make the turn with `TurnField::for_gen_img_window` at the same offset.

## Speed

The turn is exact at every pixel by default, and takes most of the time.
`TurnField::for_gen_img_approx(&t, [0, 0], [ncol, nrow], 0.01)` interpolates
it instead, to about 0.01 degrees here:

| 1000x1000 target | Exact | 0.01 degrees |
|---|---|---|
| EPSG:3031, the whole polar cap | 2.3 s | 0.28 s |
| EPSG:3031, 1000 km away from the pole | 2.3 s | 0.02 s |
| World Mercator (EPSG:3857) | 0.8 s | 0.01 s |

`TurnField::approx_par` and `warp_pair_par` do the two steps on several
threads, with the same values. Each thread builds a transformer, so this
pays for an exact turn, near a pole, or on a large target.

## Over a pole

Next to a pole, east and north point different ways from one lon/lat cell to
the next. `warp_pair` resamples the components before it turns them, so a
kernel that spans many longitudes there mixes different axes.
`CartesianPair` resamples the arrows as three-dimensional vectors instead:

```rust,ignore
use rwarp::turn::{CartesianPair, CartesianTurn};

let opts = WarpOptions::new(ResampleAlg::Average);
let turn = CartesianTurn::for_gen_img(&t, [0, 0], [ncol, nrow], 0.01).expect("a lon/lat source");
let uv: Vec<f32> = CartesianPair::new(&src, src_gt, &opts).warp(&t, &turn, &opts);
```

The largest error in direction, in degrees, for a flow straight over the
south pole on a 0.25 degree grid, warped to 25 km pixels in EPSG:3031:

| Distance from the pole | Average, `warp_pair` | Average, `CartesianPair` | Nearest, `warp_pair` | Nearest, `CartesianPair` |
|---|---|---|---|---|
| under 50 km | 180 | 0.00 | 0.13 | 0.00 |
| 50 to 100 km | 2.1 | 0.00 | 0.13 | 0.00 |
| 100 to 200 km | 0.7 | 0.00 | 0.13 | 0.00 |
| 500 to 1200 km | 0.1 | 0.02 | 0.14 | 0.02 |

Bilinear is within 0.02 degrees both ways here. `warp_pair` can still be half
a source cell of longitude out where the source's columns end, as at 180
degrees.

It needs a lon/lat source with `u` east and `v` north. Its turn is as quick
over a pole as elsewhere: 0.055 s at 0.01 degrees for the polar cap above,
rather than 0.25. The warp has three bands rather than two, and takes about a
quarter to a third longer. The mean of arrows that point different ways is
shorter than they are, and on a coarse grid that includes the earth's
curvature: 4e-5 of the speed on a 1 degree grid, 1e-3 on 5 degrees.

## Which way the components point

`PairFrame` says what `u` and `v` mean on the source:

| Frame | Components along | For example |
|---|---|---|
| `PairFrame::World` | the source's world axes; east and north on lon/lat | CF `eastward_*`, `northward_*` |
| `PairFrame::Index` | the source's columns and rows | grid-relative currents on a ROMS or NEMO grid |

`TurnField::for_gen_img` takes `World`. For anything else, `TurnField::new`
takes any transformer, so it works through
[geolocation arrays and meshes](curvilinear.md) too. `Index` needs no angle
variable, as the grid's coordinates give its bearing.

## Missing values

Half a vector can't be turned, so a source pixel missing either component is
left out of both, and a target pixel is missing in both or neither. For
floats with no target nodata, missing is NaN.

## From R

The R package's [`warp_pair()`](https://hypertidy.github.io/rwarp/r/reference/warp_pair.html)
does both steps for a window held in memory, and `warp_exec()` with
`frame = "world"` for a whole plan, read chunk by chunk. Both interpolate
the turn, to `turn_error = 0.01` degrees by default; 0 is exact.
Both take `threads`, with the same values on any number.

## Limits

- **Next to a pole**, `warp_pair` resamples components measured along
  different axes. Use `CartesianPair` ([above](#over-a-pole)), which the R
  package doesn't yet.
- **Geolocation arrays.** The turn is as accurate as the arrays' own
  interpolation: within 0.4 degrees on a 25 km polar grid, more within ten
  cells of the pole. With a CRS it is within 1e-4 degrees.
