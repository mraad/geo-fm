import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from geofm import bench, data

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache" / "real"


class RealDataTest(unittest.TestCase):

  def test_albers_distance_close_to_great_circle(self):
    # Denver to Kansas City: about 900 km on the sphere
    xy = data.albers_km(np.array([-104.99, -94.58]), np.array([39.74, 39.10]))
    self.assertAlmostEqual(np.linalg.norm(xy[0] - xy[1]), 897, delta=15)

  def test_poisson_gwr_prediction_recovers_rate(self):
    rng = np.random.default_rng(0)
    xy, X = rng.random((300, 2)), rng.random((300, 1))
    y = rng.poisson(np.exp(1 + X[:, 0]))
    p = bench.gwr_predict(xy, X, y, xy[:5], X[:5], 200, binary=False, count=True)
    np.testing.assert_allclose(p, np.exp(1 + X[:5, 0]), rtol=0.25)
    self.assertGreater(bench.count_scores(y[:5].astype(float), p)["poisson_deviance"], 0)

  @unittest.skipUnless((CACHE / "landslides.csv").exists(), "real data not cached")
  def test_clearwater_loads_in_native_task(self):
    xy, X, y, task, feats = data.real("clearwater")
    self.assertEqual((task, X.shape, set(np.unique(y))), ("binary", (239, 6), {0.0, 1.0}))


if __name__ == "__main__":
  unittest.main()


class LocationEmbeddingTest(unittest.TestCase):

  @unittest.skipUnless((CACHE / "pdfm_lite_clearwater.npz").exists(), "pdfm_lite embeddings not built")
  def test_pdfm_lite_rows_align_and_mismatch_is_caught(self):
    e = data.location_embedding("clearwater", "pdfm_lite")
    self.assertEqual(e.shape, (len(data.real("clearwater")[2]), 16))
    orig = data.real
    flipped = lambda name, cache=None, **kw: tuple(  # same data, rows reversed
        v[::-1] if isinstance(v, np.ndarray) else v for v in orig(name, cache, **kw))
    with mock.patch.object(data, "real", flipped), self.assertRaises(ValueError):
      data.location_embedding("clearwater", "pdfm_lite")  # misaligned rows must not load silently

  @unittest.skipUnless((CACHE / "landslides.csv").exists(), "real data not cached")
  def test_lagx_is_neighbor_mean_of_covariates(self):
    xy, X, *_ = data.real("clearwater")
    e = data.location_embedding("clearwater", "lagx")
    self.assertEqual(e.shape, X.shape)
    d = ((np.asarray(xy)[:, None] - np.asarray(xy)[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    np.testing.assert_allclose(e[0], np.asarray(X)[np.argsort(d[0])[:8]].mean(0), rtol=1e-6)

  @unittest.skipUnless((CACHE.parent / "outside" / "county_outside.csv").exists(), "outside signals not built")
  def test_outside_signals_join_by_county_fips(self):
    *_, rid = data.real("places", ids=True)
    e = data.location_embedding("places", "outside")
    self.assertEqual(len(e), len(rid))
    self.assertTrue(np.isfinite(e).all())
    with self.assertRaises(ValueError):  # point datasets have no county key
      data.location_embedding("clearwater", "outside")
