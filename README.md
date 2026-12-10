# FracStack

A Python package for fractal analysis and box counting with advanced visualization capabilities.

## Installation

### For Development

1. Clone the repository:
```bash
git clone https://github.com/apdill/FracStack.git
cd FracStack
```

2. Install in development mode:
```bash
pip install -e .
```

This installs the package in "editable" mode, so any changes to the code will be immediately available without reinstalling.

### Direct Installation from Git

```bash
pip install git+https://github.com/apdill/FracStack.git
```

## Dependencies

The package requires the following Python packages:
- numpy >= 1.19.0
- matplotlib >= 3.3.0
- scikit-image >= 0.18.0
- scipy >= 1.6.0
- tqdm >= 4.50.0
- scikit-learn >= 0.24.0
- pandas >= 2.2.0
- numba >= 0.50.0
- Pillow >= 8.0.0

These will be automatically installed when you install the package.

## Quick Start

```python
import fracstack
import numpy as np

# Create a simple binary pattern
pattern = np.random.choice([0, 1], size=(256, 256), p=[0.8, 0.2])

# Basic fractal dimension measurement
result = fracstack.measure_dimension(pattern, mode='D0')
print(f"Fractal dimension: {result['D']:.3f}")

# Advanced analysis with visualization
analysis = fracstack.portfolio_plot(pattern, compute_dimensions='both', 
                                   use_dynamic=True, show_plot=True)
```

### Binary or grayscale mass

Every measure takes `mass='binary'` (the default: each non-zero pixel counts
once, and the input must be binary) or `mass='intensity'` (pixel values are
the mass, used by D1, D2 and lacunarity; D0 counts any non-zero pixel).
When loading images, `process_image_to_array(..., mass='intensity')` keeps the
grayscale values inside the thresholded foreground and zeros the background.

```python
result = fracstack.measure_dimension(grayscale, mode='D2', mass='intensity')
```

Functions are silent by default; pass `verbose=True` for progress and summary messages.

### Point clouds

The functions above count boxes on a pixel or voxel array. When the data are
point coordinates (a sampled trajectory, a scan, a scatter), count on the
points directly, in any number of dimensions:

```python
points = np.random.default_rng(0).random((200_000, 3))        # (N, D) coordinates

result = fracstack.measure_dimension_points(points, max_divisions=300)
print(f"D0 = {result['D']:.3f} over divisions "
      f"{result['range']['min_division']}-{result['range']['max_division']}")
```

Boxes subdivide the cloud's bounding cube; the scale is the number of
`divisions` of that cube per axis. A point cloud has no pixel to set the finest
scale, so the fitted range is chosen by a rule (`scaling_range='r2floor_magspan'`,
the default) and reported with the result. `num_offsets` counts over shifted
grids, and `points_to_grid()` turns a cloud into a pixel or voxel array for the
image-based functions. Method, options and accuracy on sets of known dimension:
[docs/point_cloud_box_counting.md](docs/point_cloud_box_counting.md).

## Main Functions

### Core Analysis
- `measure_dimension()`: Basic fractal dimension measurement
- `portfolio_plot()`: Advanced analysis with visualization
- `dynamic_boxcount()`: Optimal scaling range detection
- `boxcount()`: Low-level box counting interface
- `correlation_sums()`: Correlation sums for D2 (gliding or fixed-grid boxes)
- `measure_lacunarity()`: Lacunarity across box sizes

### Point Clouds
- `measure_dimension_points()`: D0 of an (N, D) point cloud, with the fitted range
- `boxcount_points()`: Occupied-box counts on one grid or over shifted grids
- `r2floor_magspan_range()`: Scaling-range rule for a count curve
- `points_to_grid()`: Rasterize a cloud into a pixel or voxel array
- `normalize_points()`, `point_grid_offsets()`: The container and the grid placements

### Image Processing
- `process_image_to_array()`: Load and binarize images
- `pad_image_for_boxcounting()`: Edge effect mitigation
- `find_largest_smallest_objects()`: Object size analysis

### Visualization
- `visualize_box_overlay()`: Show box counting grids
- `plot_pairwise_slopes()`: Detailed scaling analysis
- `show_image_info()`: Display image properties

## Examples

See the examples directory for detailed usage examples and tutorials.

## Support

For questions or issues, please contact the development team or create an issue on GitHub. 
