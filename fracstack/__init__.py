from .boxcount import boxcount
from .correlation import correlation_sums
from .lacunarity import lacunarity_boxcount
from .fitting import compute_dimension
from .scaling_range import (
    dynamic_boxcount,
    get_pairwise_slopes,
    detect_scaling_plateau,
    detect_plateau_pairwise,
    detect_plateau_hybrid,
    filter_by_occupancy,
)
from .grids import (
    get_sizes,
    grid_offsets,
    as_mass,
    default_max_size,
)
from .kernels import numba_d0_sparse, numba_d0_optimized, numba_d1_optimized

from .image_processing import (
    process_image_to_array,
    pad_image_for_boxcounting,
    find_largest_smallest_objects,
    find_largest_empty_spaces,
    create_mask_from_largest_object,
    invert_array,
    bounding_box_diameter,
    create_bounded_pattern
)
from .visualization import (
    plot_scaling_results,
    plot_object_outlines,
    plot_lacunarity_curve,
    show_largest_box_frame,
    create_boxcounting_animation,
    show_image_info,
    illustrate_boxcounting_regions,
    visualize_box_overlay,
    showim
)

from .boxcount_3d import (
    boxcount_3d,
    measure_dimension_3d,
    numba_d0_3d,
    numba_d1_3d,
    generate_random_offsets_3d
)

from .pointcloud import (
    boxcount_points,
    measure_dimension_points,
    normalize_points,
    point_grid_offsets,
    points_to_grid,
    r2floor_magspan_range,
)

from .core import (
    measure_dimension,
    measure_lacunarity,
    analyze_image,
    analyze_images,
    portfolio_plot,
    plot_pairwise_slopes
)

__version__ = '0.2.0'
__author__ = 'Aiden Dillon'

__all__ = [
    # Core functionality
    'boxcount',
    'compute_dimension',
    'dynamic_boxcount',
    'numba_d0_sparse',
    'numba_d0_optimized',
    'numba_d1_optimized',
    'grid_offsets',
    'lacunarity_boxcount',
    'correlation_sums',
    'as_mass',
    'default_max_size',
    'measure_dimension',
    'measure_lacunarity',
    'analyze_image',
    'analyze_images',
    'portfolio_plot',
    'plot_pairwise_slopes',
    'get_sizes',

    # 3D functionality
    'boxcount_3d',
    'measure_dimension_3d',
    'numba_d0_3d',
    'numba_d1_3d',
    'generate_random_offsets_3d',

    # Point clouds
    'boxcount_points',
    'measure_dimension_points',
    'normalize_points',
    'point_grid_offsets',
    'points_to_grid',
    'r2floor_magspan_range',

    # Image processing
    'process_image_to_array',
    'pad_image_for_boxcounting',
    'find_largest_smallest_objects',
    'find_largest_empty_spaces',
    'create_mask_from_largest_object',
    'invert_array',
    'bounding_box_diameter',
    'create_bounded_pattern',
    
    # Visualization
    'plot_scaling_results',
    'plot_object_outlines',
    'show_largest_box_frame',
    'create_boxcounting_animation',
    'show_image_info',
    'illustrate_boxcounting_regions',
    'visualize_box_overlay',
    'showim',
    'plot_lacunarity_curve',

    # Boxcount helper functions
    'get_pairwise_slopes',
    'detect_scaling_plateau',
    'detect_plateau_pairwise',
    'detect_plateau_hybrid',
    'filter_by_occupancy'
]
