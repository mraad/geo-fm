import unittest

import numpy as np

from geofm.bench_residual import correction


class ResidualCorrectionTests(unittest.TestCase):
  def test_distance_and_zero_anchor(self):
    ref = np.array([[0.,0.]])
    delta=correction(ref,np.array([-120.]),np.array([[0.,0.],[25.,0.],[10000.,0.]]))
    weight=np.exp(-.5)
    np.testing.assert_allclose(delta,[-60.,-120*weight/(1+weight),0.])
