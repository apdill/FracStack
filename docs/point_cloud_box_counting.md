# Box counting on point clouds

`fracstack/pointcloud.py` estimates the box-counting dimension D0 of a set
given as point coordinates: an `(N, D)` array, one row per point, in any number
of dimensions. The rest of FracStack works on pixel or voxel arrays; this module
is for data that never were an image (a sampled trajectory, a scan, a scatter).

```python
import numpy as np
import fracstack

points = np.random.default_rng(0).random((200_000, 3))

result = fracstack.measure_dimension_points(points, max_divisions=300)
result['D']                      # the estimate
result['range']                  # the scales it was fitted over, and why
result['divisions'], result['counts']    # the whole count curve
```

## How it differs from the image functions

| | image functions (`boxcount`, `measure_dimension`) | point functions |
|---|---|---|
| Input | binary or grayscale array | `(N, D)` coordinates |
| What a box is | `size` pixels on a side | the bounding cube divided into `divisions` per axis |
| Finest scale | one pixel | set by how many points there are |
| Coarsest scale | the image | the whole bounding cube (1 division) |
| Scales available | integer pixel sizes | any integer number of divisions |
| Dimensions | 2 (and 3 in `boxcount_3d`) | any |

The last line of the left column is the practical difference. A raster cannot
resolve below its pixel, and that pixel is chosen before counting. A point
cloud has no such floor: boxes can always be made smaller, and below some size
each one holds a single point, the count stops growing, and the curve flattens.
Where that happens depends on the number of points and on the set. So for point
clouds, choosing the range of scales to fit is part of the estimate, not a
preliminary, and the module ships a rule for it.

## The method

1. **Container.** The cloud is mapped into the unit cube by one scale factor
   for every axis (`normalize_points`, `container='bounding_cube'`): the cube is
   centred on the midpoint of the cloud's bounding box and its edge is the
   widest axis span. The widest axis fills the cube; narrower axes are centred.
   Counts do not depend on the cloud's units or position.
2. **Counting.** At `d` divisions, a point's box index along an axis is
   `min(floor(x * d), d - 1)`. The indices are packed into one 64-bit integer
   per point and the count is the number of distinct integers (one sort per
   scale). Memory is one integer per point at any `d`; nothing of size `d**D`
   is ever allocated, so fine scales in 3-D cost no more than coarse ones.
3. **Scale ladder.** `measure_dimension_points(max_divisions=...)` uses a
   geometric ladder of integer divisions from `min_divisions` (default 3) to
   `max_divisions`, duplicates removed. There is no default for the finest
   scale: it must be given, either as `max_divisions` or as an explicit
   `divisions` list.
4. **Shifted grids** (optional). With `num_offsets > 1` each scale is counted
   on several placements of the grid, shifted by fractions of one box, and the
   counts are reduced to their minimum (`use_min_count=True`, the default, as in
   the image functions) or their arithmetic or geometric mean. `'even'`
   placements form a lattice of `k` shifts per axis with `k**D <= num_offsets`;
   `'random'` placements are drawn from a seeded generator that does not touch
   NumPy's global state. `return_placements=True` returns every placement's
   count.
5. **Scaling range** (`r2floor_magspan_range`, `scaling_range='r2floor_magspan'`).
   Every contiguous window of at least `min_points` scales is fitted by least
   squares on the log-log curve. For each window, its *described range* is found
   by walking outward from the window, one scale at a time, for as long as the
   count stays within `residual_tol` (natural-log units) of that window's line.
   Windows narrower than `min_decade_span` decades, or with a slope outside
   `[d_min, d_max]` when those are given, are discarded. Among the windows with
   R² at or above `min_R2`, the one with the widest described range is chosen;
   ties go to the higher R², then the wider window. If no window reaches
   `min_R2` the floor relaxes to the best available R², a `RuntimeWarning` is
   raised, and `threshold_met` is `False` in the result.

   `scaling_range='all'` fits every scale instead, which is only appropriate
   when the ladder has already been restricted to the scaling region.

The result dictionary carries the same keys as `measure_dimension` (`D`,
`valid_sizes`, `valid_counts`, `fit`, `R2`, `ci_low`, `ci_high`) plus the whole
curve (`divisions`, `sizes`, `counts`), the container (`origin`, `extent`) and
the chosen range (`range`). `sizes` are box edges in the data's own units, so
the curve can be passed to any function that expects box sizes.

## Points and pixels

`points_to_grid(points, resolution)` rasterizes a cloud into a
`resolution`-per-axis `uint8` array with the same container and the same
binning as the counter, for use with the image functions.

The two routes then agree exactly in one situation: a box size `s` that divides
`resolution`, counted on one aligned grid. The image counter at size `s` and
the point counter at `resolution // s` divisions return the same number. This
is tested in 2-D against `boxcount` (dense and sparse kernels) and in 3-D
against `boxcount_3d`. Away from that situation they differ by construction:
at sizes that do not divide the array the image route has partial boxes at the
edges, and the point route never does.

Rasterizing discards everything below the pixel, so choose `resolution` no
finer than the cloud supports. A cloud of N points cannot fill more than N
pixels; a raster much finer than that is mostly a picture of the sampling.

## Accuracy on sets of known dimension

`examples/point_cloud_known_answers.py` samples each object below as a point
cloud, counts it on one aligned grid and on shifted grids, and fits with the
default rule. The table is its output: estimated D minus exact D, median of 3
clouds of 200,000 points, 3 grid placements per axis, geometric ladder of up
to 60 divisions from 3 to 2000 (2-D) or 400 (3-D). "Rotated" means turned by a
generic rotation so that no edge or face lies along the grid.

| object | exact D | aligned | shifted, minimum | shifted, geometric mean | fitted divisions (aligned) |
|---|---|---|---|---|---|
| 2-D  segment, oblique | 1.0000 | +0.014 | +0.017 | -0.013 | 3–2000 |
| 2-D  Koch curve, aligned | 1.2619 | -0.003 | +0.034 | -0.011 | 15–2000 |
| 2-D  Koch curve, rotated | 1.2619 | -0.011 | +0.010 | -0.018 | 3–2000 |
| 2-D  Sierpinski carpet, aligned | 1.8928 | -0.002 | -0.002 | -0.068 | 3–477 |
| 2-D  Sierpinski carpet, rotated | 1.8928 | -0.120 | -0.119 | -0.134 | 3–828 |
| 2-D  filled square, aligned | 2.0000 | -0.031 | -0.031 | -0.093 | 3–428 |
| 2-D  filled square, rotated | 2.0000 | -0.132 | -0.132 | -0.130 | 3–664 |
| 3-D  segment, oblique | 1.0000 | +0.013 | +0.016 | -0.011 | 7–400 |
| 3-D  flat sheet, aligned | 2.0000 | -0.026 | -0.026 | -0.075 | 3–400 |
| 3-D  flat sheet, rotated | 2.0000 | -0.157 | -0.146 | -0.165 | 3–400 |
| 3-D  Menger sponge, aligned | 2.7268 | +0.078 * | +0.078 * | -0.138 | 3–55 |
| 3-D  Menger sponge, rotated | 2.7268 | -0.352 | -0.347 | -0.354 | 3–125 |
| 3-D  filled cube, aligned | 3.0000 | -0.048 | -0.048 | -0.212 | 3–55 |
| 3-D  filled cube, rotated | 3.0000 | -0.364 | -0.358 | -0.367 | 6–90 |

`*` = the R² floor was relaxed.

What the table shows:

- **The estimate is repeatable and the error is systematic.** The three clouds
  of each object agree to within 0.007; the errors below are up to fifty times
  that. More clouds of the same size would not average them away.
- **Sets aligned with the grid are read closely, when the curve is straight.**
  Koch curve -0.003, Sierpinski carpet -0.002. The filled square, sheet and
  cube read 0.03 to 0.05 low. The aligned Menger sponge is the exception: no
  window of its curve reached R² = 0.999, the floor relaxed (marked `*`, with a
  warning at run time), and the estimate is 0.08 high. At divisions that are
  powers of 3 its counts are exact (see the tests).
- **Rotated sets read low, and more so in 3-D.** With the same sets turned off
  the grid: -0.12 and -0.13 for the carpet and the square, -0.16 for the sheet,
  -0.35 and -0.36 for the sponge and the cube. Two effects act in this
  direction. Boxes cut by the edge of the set add to the count by a fraction
  that is largest at coarse scales, which flattens the curve. And at fine
  scales 200,000 points cannot occupy every box the set touches: that many
  points can fill a solid 3-D grid of at most 58 divisions, and the fitted
  ranges of the sponge and the cube run to 125 and 90. The table does not
  separate the two. Thin sets (segment, Koch curve) are within 0.02 on one
  grid.
- **The minimum over shifted grids helps a little on rotated sets and not at
  all on aligned ones.** On five of the six rotated sets it is closer to the
  exact value in every cloud, by less than 0.001 (carpet, square) up to 0.011
  (sheet), which is small beside the error it is correcting. On the aligned
  carpet, square, sheet, sponge and cube it changes nothing to three decimals.
  On the thin sets it reads higher than one grid: +0.034 against -0.003 for the
  aligned Koch curve, where it also moved the start of the fitted range from
  15 divisions to 3.
- **The geometric mean reads lower than the minimum on 13 of the 14 objects**,
  and is further from the exact value than the single aligned grid on 11. It is
  much worse where the aligned grid is the right one (cube -0.21 against
  -0.05).

Only 3 placements per axis were used here (9 grids in 2-D, 27 in 3-D). Bouda
et al. (2016), working on digitised 3-D root systems, report needing 512 or
more placements per box size. A
selected range that ends at the top of the ladder (the segment and Koch rows)
means the ladder stopped before the curve flattened.

These are finite samples of ideal sets, fitted by one rule. The size of the
error depends on the number of points, on the ladder and on the rule's
settings, and the regression's own R² is not a measure of it: the counts at
neighbouring scales are not independent, and published tests on sets of known
dimension find the fit's standard error understating the true error by up to
an order of magnitude (Górski et al. 2012). Report the fitted range with the
estimate, and test the estimator on a known set that resembles the data before
relying on a difference between two estimates.

## Choosing the options

- **`max_divisions`.** High enough that the curve visibly flattens before the
  end of the ladder; the rule then finds where to stop. If the selected range
  ends at `max_divisions`, the ladder was too short to show the saturation.
- **`num_offsets`.** One grid is the cheapest and is exact for sets aligned
  with it. Shifted grids cost one full count per placement.
- **`use_min_count`.** The box-counting number is defined as a minimal cover,
  and an arbitrary grid can only over-count it, which is the argument for the
  minimum (Bouda et al. 2016). The means are provided for comparison.
- **`d_min`, `d_max`.** Leave unset unless a slope outside some interval is
  known to be meaningless for the data. They remove candidate windows; they do
  not clip the estimate.
- **`min_R2`.** A filter on straightness, not an accuracy. A relaxed floor
  (`threshold_met=False`) means no window was straight to that standard.

## What it does not do

- It estimates D0 only. D1 and D2 need the points per box, which the counter
  does not keep.
- It does not rotate the grid. Rotation changes the count as well as
  translation (Bouda et al. 2016).
- It does not correct the counts for finite sampling.
- Box labels are 64-bit, so `(max_divisions + 1) ** D` must stay below 2⁶³:
  about 2 million divisions in 3-D, about 55,000 in 4-D. Larger values raise.

## Where the method sits

Reviews of dimension estimation: Theiler (1990) and Datseris et al. (2023). In
the latter's classification this estimator is the q = 0 case of the
histogram-based (generalized entropy) family: the logarithm of the number of
occupied boxes against the logarithm of the box size, whose slope is the
box-counting or capacity dimension. The counting kernel (integer box labels,
one sort per scale, arbitrary box sizes) is the one they describe in their
Appendix A. Faster kernels have been published (Liebovitch & Toth 1989; Hou et
al. 1990; Molteno 1993); Molteno's chooses the box sizes itself (Datseris et
al. 2023), whereas here the ladder is free, because the range rule needs a
dense one. The range rule is a relative of the methods that fit every window
or look for the largest linear region (Deshmukh et al. 2021; Datseris et al.
2023) and is not the same as either.

## References

- Bouda, M., Caplan, J. S. & Saiers, J. E. (2016). Box-counting dimension
  revisited: presenting an efficient method of minimizing quantization error
  and an assessment of the self-similarity of structural root systems.
  *Frontiers in Plant Science* 7, 149. doi:10.3389/fpls.2016.00149
- Datseris, G., Kottlarz, I., Braun, A. P. & Parlitz, U. (2023). Estimating
  fractal dimensions: a comparative review and open source implementations.
  *Chaos* 33, 102101. doi:10.1063/5.0160394
- Deshmukh, V., Bradley, E., Garland, J. & Meiss, J. D. (2021). Toward
  automated extraction and characterization of scaling regions in dynamical
  systems. *Chaos* 31, 123102. doi:10.1063/5.0069365
- Górski, A. Z., Drożdż, S., Mokrzycka, A. & Pawlik, J. (2012). Accuracy
  analysis of the box-counting algorithm. *Acta Physica Polonica A* 121,
  B-28–B-30. doi:10.12693/APhysPolA.121.B-28
- Hou, X.-J., Gilmore, R., Mindlin, G. B. & Solari, H. G. (1990). An efficient
  algorithm for fast O(N ln N) box counting. *Physics Letters A* 151, 43–46.
  doi:10.1016/0375-9601(90)90844-E
- Liebovitch, L. S. & Toth, T. (1989). A fast algorithm to determine fractal
  dimensions by box counting. *Physics Letters A* 141, 386–390.
  doi:10.1016/0375-9601(89)90854-2
- Molteno, T. C. A. (1993). Fast O(N) box-counting algorithm for estimating
  dimensions. *Physical Review E* 48, R3263–R3266.
  doi:10.1103/PhysRevE.48.R3263
- Theiler, J. (1990). Estimating fractal dimension. *Journal of the Optical
  Society of America A* 7, 1055–1073. doi:10.1364/JOSAA.7.001055
