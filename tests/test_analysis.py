"""portfolio_plot and analyze_image: per-dimension results, slope analysis, unsaved runs and saved files."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fracstack  # noqa: E402

MASK = np.zeros((300, 300), dtype=np.uint8)
MASK[50:250, 50:250] = np.random.default_rng(0).random((200, 200)) < 0.3
SMALL = dict(min_size=4, max_size=60, num_sizes=12, num_offsets=5, seed=0, show_plot=False)


class PortfolioPlotTests(unittest.TestCase):
    def test_both_reports_each_dimensions_own_interval(self):
        both = fracstack.portfolio_plot(MASK, **SMALL)
        for mode in ("D0", "D1"):
            alone = fracstack.portfolio_plot(MASK, compute_dimensions=mode, **SMALL)
            self.assertAlmostEqual(both[mode], alone[mode])
            self.assertAlmostEqual(both[f"{mode}_ci_low"], alone[f"{mode}_ci_low"])
            self.assertAlmostEqual(both[f"{mode}_ci_high"], alone[f"{mode}_ci_high"])
            self.assertLess(both[f"{mode}_ci_low"], both[mode])
            self.assertGreater(both[f"{mode}_ci_high"], both[mode])
        self.assertEqual(both["ci_type"], "t")

    def test_slope_analysis_saves_beside_the_main_figure(self):
        with tempfile.TemporaryDirectory() as d:
            info = fracstack.portfolio_plot(MASK, compute_dimensions="D0", include_slope_analysis=True,
                                            save_dir=d, f_name="pattern.png", **SMALL)
            self.assertEqual(sorted(os.listdir(d)), ["pattern.png", "pattern_slopes.png"])
        self.assertEqual(len(info["slopes"]), len(info["second_order_slopes"]) + 1)
        unsaved = fracstack.portfolio_plot(MASK, compute_dimensions="D0", include_slope_analysis=True, **SMALL)
        np.testing.assert_allclose(unsaved["slopes"], info["slopes"])


class AnalyzeImageTests(unittest.TestCase):
    KW = dict(min_size=4, num_sizes=12, num_offsets=5, seed=0, show_image=False)

    def test_runs_without_saving(self):
        for mode in ("D0", "D1", "D2"):
            df = fracstack.analyze_image(input_array=MASK, mode=mode, **self.KW)
            self.assertEqual(df.loc[0, "filename"], "input_array")
            self.assertTrue(np.isfinite(df.loc[0, "d_value"]))

    def test_saved_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            df = fracstack.analyze_image(input_array=MASK, save_output=True, save_path=d, **self.KW)
            files = os.listdir(d)
            self.assertIn("image_properties.txt", files)
            self.assertTrue(any(f.endswith("_thresholded.tif") for f in files))
            self.assertTrue(any("_scaling_plot_D0" in f for f in files))
            self.assertTrue(any("_result_D0" in f for f in files))
        self.assertEqual(df.loc[0, "max_box_size"], fracstack.default_max_size(MASK.shape))

    def test_save_output_with_array_needs_save_path(self):
        with self.assertRaises(ValueError):
            fracstack.analyze_image(input_array=MASK, save_output=True, **self.KW)


if __name__ == "__main__":
    unittest.main()
