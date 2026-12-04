import unittest

import numpy as np
import pandas as pd

from geofm.bench_spatial_logit import local_probability


class SpatialLogitTests(unittest.TestCase):
  def test_nearby_examples_get_more_influence_at_query(self):
    x = np.tile([-1., 1.], 60)
    east = np.arange(120) >= 60
    frame = pd.DataFrame({"x": 10. * east, "y": np.arange(120) % 60 / 100.,
                          "X1": x, "target": (x > 0) ^ east})
    q = pd.DataFrame({"x": [0., 10.], "y": [.3, .3], "X1": [1., 1.]})
    west, east = local_probability(frame, q, ["X1"])
    self.assertGreater(west, .9)
    self.assertLess(east, .1)
