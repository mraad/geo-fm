import unittest

import numpy as np

from geofm.tobler import episode
from geofm.bench_tobler import score


class SpatialPriorTest(unittest.TestCase):
  def test_null_has_identical_covariates_to_spatial_task(self):
    for binary in (False, True):
      xy, X, y, n = episode(42, binary, 3)
      spatial_xy, spatial_X, spatial_y, split = episode(42, binary, 0)
      np.testing.assert_array_equal(xy, spatial_xy)
      np.testing.assert_array_equal(X, spatial_X)
      self.assertEqual(n, split)
      self.assertFalse(np.array_equal(y, spatial_y))
      self.assertTrue(0 < n < len(y))
      if binary:
        self.assertEqual(set(y), {0, 1})

  def test_scoring(self):
    self.assertAlmostEqual(score(True, np.array([0, 1]), np.array([.25, .75])), -np.log(.75))
    self.assertEqual(score(False, np.array([1, 2]), np.array([0, 5])), 2)
    with self.assertRaises(ValueError):
      score(True, np.array([1]), np.array([1.1]))
