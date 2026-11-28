"""D0 on the coastline test images, whose true dimension is in the file name."""
import contextlib
import io
import re
import sys
import unittest
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fracstack  # noqa: E402

IMAGES = sorted((ROOT / "examples" / "test_images").glob("coastline_fractal_*.tif"))


def load(path):
    return (np.array(Image.open(path)) > 0).astype(np.uint8)


def true_dimension(path):
    return float(re.search(r"_(\d\.\d+)_", path.name).group(1))


@unittest.skipUnless(IMAGES, "examples/test_images not available")
class KnownDimensionTests(unittest.TestCase):
    def test_measure_dimension(self):
        for path in IMAGES:
            with self.subTest(path.name):
                d = fracstack.measure_dimension(load(path), mode="D0", seed=0)["D"]
                self.assertAlmostEqual(d, true_dimension(path), delta=0.01)

    def test_dynamic_boxcount(self):
        for path in IMAGES:
            for stretch in (False, True):
                with self.subTest(path.name, stretch=stretch):
                    result = fracstack.dynamic_boxcount(load(path), mode="D0", use_min_count=True, seed=0,
                                                        stretch=stretch, show_progress=False)
                    self.assertAlmostEqual(result["D_value"], true_dimension(path), delta=0.05)
                    self.assertLessEqual(max(result["optimal_range"]), fracstack.default_max_size(load(path).shape))

    def test_portfolio_plot_dynamic(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = fracstack.portfolio_plot(load(IMAGES[0])[:1024, :1024], use_dynamic=True, show_plot=False,
                                              compute_dimensions="D0", seed=0)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
