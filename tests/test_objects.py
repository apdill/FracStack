"""find_largest_smallest_objects against a direct per-object calculation."""
import sys
import unittest
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.distance import pdist
from skimage import measure

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fracstack.image_processing import _object_diameters, find_largest_smallest_objects  # noqa: E402


class ObjectTests(unittest.TestCase):
    def test_diameters_match_pairwise_distances(self):
        image = (np.random.default_rng(0).random((120, 120)) < 0.45).astype(np.uint8)
        image[10:60, 10:70] = 1  # one object above the 1000-pixel hull threshold
        labeled, num = measure.label(image, connectivity=1, return_num=True)
        diameters = _object_diameters(labeled, num)
        for region in measure.regionprops(labeled):
            expected = pdist(region.coords).max() if region.area > 1 else 0.0
            self.assertAlmostEqual(diameters[region.label - 1], expected, msg=region.label)

    def test_selected_objects(self):
        image = np.zeros((60, 60), np.uint8)
        image[0:10, 0:30] = 1     # largest, touches the border
        image[20:24, 20:26] = 1   # 24 px
        image[30:33, 40:43] = 1   # 9 px: smallest inner object
        image[45:47, 10:30] = 1   # 40 px, 2 px high: thinnest inner object
        image[50, 50] = 1         # under 2x2: ignored
        largest, smallest, largest_d, smallest_d, width, thinnest, labeled = find_largest_smallest_objects(image, show=False)
        self.assertEqual((largest.area, largest.bbox), (300, (0, 0, 10, 30)))
        self.assertEqual((smallest.area, smallest.bbox), (9, (30, 40, 33, 43)))
        self.assertEqual(thinnest.bbox, (45, 10, 47, 30))
        self.assertEqual((largest_d, smallest_d, width), (np.round(np.hypot(9, 29)), np.round(np.hypot(2, 2)), 2))
        self.assertEqual(labeled.max(), 5)

    def test_no_valid_objects(self):
        self.assertIsNone(find_largest_smallest_objects(np.eye(5, dtype=np.uint8), show=False)[0])
        self.assertIsNone(find_largest_smallest_objects(np.zeros((5, 5), np.uint8), show=False)[0])


if __name__ == "__main__":
    unittest.main()
