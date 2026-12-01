"""The scaling-plot legend: chosen items only, and placed clear of the data."""
import sys
import unittest
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fracstack.visualization import LEGEND_ITEMS, _legend_text, plot_scaling_results  # noqa: E402

SIZES = np.array([4.0, 8.0, 16.0, 32.0])
INFO = {"min_box_size": 4, "max_box_size": 32, "smallest_feature_width": np.nan, "image_width": 200,
        "image_height": 100, "magnificiation_range": 0.9}


class LegendTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_items(self):
        everything = _legend_text(1.7, 0.99, SIZES, INFO, None)
        for text in ("D Value: 1.7", "Fine cut-off = 4", "Coarse cut-off = 32", "Image width: 200",
                     "Image height: 100", "Magnification range: 0.9"):
            self.assertIn(text, everything)
        self.assertNotIn("Smallest feature", everything)  # NaN: no line rather than "nan"
        self.assertEqual(_legend_text(1.7, 0.99, SIZES, INFO, ["d_value", "r2"]), "D Value: 1.7\n$R^2$ = 0.99")
        self.assertEqual(_legend_text(1.7, 0.99, SIZES, INFO, []), "")
        self.assertEqual(set(LEGEND_ITEMS), {"d_value", "r2", "smallest_feature", "fine_cutoff", "coarse_cutoff",
                                             "image_size", "magnification"})

    def test_d2_legend_on_the_left(self):
        for mode, show_image, x in (("D0", False, 0.65), ("D2", False, 0.03), ("D1", True, 0.55), ("D2", True, 0.03)):
            plot_scaling_results("x", np.ones((10, 10)), SIZES, SIZES ** 1.8, 1.8, (1.8, 0.0), 0.99, mode=mode,
                                 show_image=show_image, legend_info=INFO)
            texts = plt.gcf().axes[-1].texts
            self.assertEqual(texts[0].get_position()[0], x, (mode, show_image))
            plt.close("all")
        plot_scaling_results("x", np.ones((10, 10)), SIZES, SIZES, 1.0, (1.0, 0.0), 1.0, show_image=False,
                             legend_items=[])
        self.assertEqual(len(plt.gcf().axes[-1].texts), 0)  # nothing chosen: no legend box


if __name__ == "__main__":
    unittest.main()
