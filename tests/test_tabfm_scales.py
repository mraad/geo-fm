import unittest

import numpy as np

from geofm.train_tabfm_scales import neighbors
from scripts.watch_tabfm_scales import plateau


class SpatialScaleTests(unittest.TestCase):
  def test_coincident_locations_still_give_64_distinct_training_rows(self):
    xy = np.zeros((120, 2))
    xy[50:, 0] = 1e8
    ref = np.arange(1, 120)
    ids = neighbors(xy, ref, 0, 20)
    self.assertEqual(len(np.unique(ids)), 64)
    self.assertNotIn(0, ids)
    self.assertGreaterEqual(np.count_nonzero(ids < 50), 48)
    np.testing.assert_array_equal(ids, neighbors(xy, ref, 0, 20))
    np.testing.assert_array_equal(ref[:31], neighbors(xy, ref[:31], 0, 20))

  def test_plateau_resets_on_a_material_cumulative_gain(self):
    losses = [1., .9998, .9996, .9994, .9992, .9988]
    self.assertFalse(plateau(list(enumerate(losses))))
    self.assertTrue(plateau(list(enumerate(losses + [.9987] * 5))))
