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

- **Next to a pole.** The components are resampled before they are turned.
  Within a cell or two of a pole, east and north on a lon/lat source turn
  quickly, and a kernel there averages arrows measured along different axes.
- **Geolocation arrays.** The turn is as accurate as the arrays' own
  interpolation: within 0.4 degrees on a 25 km polar grid, more within ten
  cells of the pole. With a CRS it is within 1e-4 degrees.
