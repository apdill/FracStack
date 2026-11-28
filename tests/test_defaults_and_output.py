"""Library-wide defaults, silence unless verbose=True, and mass= on the analysis functions."""
import contextlib
import inspect
import io
import sys
import unittest
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fracstack  # noqa: E402

PUBLIC = [getattr(fracstack, n) for n in fracstack.__all__ if callable(getattr(fracstack, n))]
MASK = np.zeros((300, 300), dtype=np.uint8)
MASK[50:250, 50:250] = np.random.default_rng(0).random((200, 200)) < 0.3


def default(fn, name):
    p = inspect.signature(fn).parameters.get(name)
    return None if p is None else p.default


class DefaultTests(unittest.TestCase):
    def test_min_count_and_unweighted_fit_everywhere(self):
        for fn in PUBLIC:
            if fn.__name__.startswith("numba_") or fn.__name__.endswith("_3d"):
                continue  # kernels get use_min_count from their callers; 3D is separate
            with self.subTest(fn.__name__):
                self.assertIn(default(fn, "use_min_count"), (None, True))
                self.assertIn(default(fn, "use_weighted_fit"), (None, False))

    def test_quiet_and_unpadded_by_default(self):
        for fn in PUBLIC:
            if fn is fracstack.pad_image_for_boxcounting:
                continue
            with self.subTest(fn.__name__):
                self.assertIn(default(fn, "verbose"), (None, False))
                self.assertIn(default(fn, "show_progress"), (None, False))
                self.assertIn(default(fn, "pad_factor"), (None, inspect.Parameter.empty))


class SilenceTests(unittest.TestCase):
    def assert_silent(self, call):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            call()
        self.assertEqual(out.getvalue(), "")

    def test_measures_print_nothing(self):
        self.assert_silent(lambda: fracstack.measure_dimension(MASK, seed=0))
        self.assert_silent(lambda: fracstack.dynamic_boxcount(MASK, global_min_size=2, global_max_size=60,
                                                              num_sizes=25, num_offsets=5, seed=0))
        self.assert_silent(lambda: fracstack.portfolio_plot(MASK, show_plot=False, compute_dimensions="D0",
                                                            min_size=4, max_size=60, num_sizes=10, seed=0))

    def test_verbose_prints(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fracstack.dynamic_boxcount(MASK, global_min_size=2, global_max_size=60, num_sizes=25, num_offsets=5,
                                       seed=0, verbose=True)
        self.assertIn("Optimal range found", out.getvalue())


class AnalysisMassTests(unittest.TestCase):
    def test_portfolio_plot_mass(self):
        gray = MASK * np.random.default_rng(1).random(MASK.shape)
        kwargs = dict(show_plot=False, compute_dimensions="D1", min_size=4, max_size=60, num_sizes=10, seed=0)
        with self.assertRaises(ValueError):
            fracstack.portfolio_plot(gray, **kwargs)
        binary = fracstack.portfolio_plot(MASK, **kwargs)
        weighted = fracstack.portfolio_plot(gray, mass="intensity", **kwargs)
        self.assertNotAlmostEqual(binary["D1"], weighted["D1"], places=3)

    def test_process_image_to_array_keeps_foreground_intensity(self):
        image = np.tile(np.arange(10, dtype=float), (4, 1))  # values 0..9 along each row
        out = fracstack.process_image_to_array(input_array=image, threshold=5, mass="intensity")
        np.testing.assert_array_equal(out, np.where(image >= 5, image, 0))
        inverted = fracstack.process_image_to_array(input_array=image, threshold=5, invert=True, mass="intensity")
        np.testing.assert_array_equal(inverted, np.where(image < 5, 9 - image, 0))
        with self.assertRaises(ValueError):
            fracstack.process_image_to_array(input_array=image, threshold=5, mass="intensity", edge_detection=True)


if __name__ == "__main__":
    unittest.main()
