import unittest

import numpy as np
import pandas as pd

from geofm.bench_nested_blend import select_weight


class NestedBlendTests(unittest.TestCase):
  def test_selects_interior_or_endpoint_from_inner_labels(self):
    frame = pd.DataFrame(dict(target=[0,1],foundation=[.2,.1],spatial=[.9,.8]))
    self.assertEqual(select_weight(frame)[0], .5)
    frame["spatial"] = [0.,1.]
    weight, loss = select_weight(frame)
    self.assertEqual(weight,1.)
    self.assertTrue(np.isfinite(loss).all())
