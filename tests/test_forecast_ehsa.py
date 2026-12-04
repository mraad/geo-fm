import unittest

import numpy as np

from geofm import data, ehsa, forecast_ehsa as fe


class ForecastEHSATest(unittest.TestCase):

  def setUp(self):
    self.xy, self.cube, self.pats = data.hotspot_cube(T=24)

  def test_spatial_lag_excludes_self(self):
    xy = np.array([[0, 0], [1, 0], [9, 9.0]])
    cube = np.array([[1.0, 1], [3, 3], [7, 7]])
    np.testing.assert_allclose(fe.spatial_lag(xy, cube, 1.5), [[3, 3], [1, 1], [7, 7]])

  def test_sample_paths_within_quantiles(self):
    q = np.sort(np.random.default_rng(0).random((5, 3, 9)), axis=2)
    p = fe.sample_paths(q, 50, np.random.default_rng(1))
    self.assertEqual(p.shape, (50, 5, 3))
    self.assertTrue((p >= q[..., 0] - 1e-12).all() and (p <= q[..., -1] + 1e-12).all())

  def test_oracle_forecaster_recovers_truth(self):
    h = 4
    truth_future = self.cube[:, -h:]

    def oracle(ctx, hh, cov=None):  # all quantiles at the true future
      return np.repeat(truth_future[:, :, None], 9, axis=2)

    res, extras = fe.backtest(self.xy, self.cube, h, oracle, n_samples=3)
    self.assertEqual(extras["timesfm_mae"], 0.0)
    win, _ = fe.backtest(self.xy, self.cube, h, oracle, n_samples=3, window=12)
    self.assertEqual(win["timesfm"]["accuracy"], 1.0)
    self.assertEqual(res["timesfm"]["accuracy"], 1.0)
    self.assertLess(res["timesfm"]["brier_hot"], 1e-12)
    self.assertIn("persistence", res)
    self.assertIn("timesfm_lag_cov", res)

  def test_forecaster_without_covariates_skips_lag_route(self):
    h = 4
    truth_future = self.cube[:, -h:]

    def no_cov(ctx, hh, cov=None):  # like TimesFM 2.5: no past-only covariates
      return None if cov is not None else np.repeat(truth_future[:, :, None], 9, axis=2)

    res, _ = fe.backtest(self.xy, self.cube, h, no_cov, n_samples=3)
    self.assertNotIn("timesfm_lag_cov", res)
    self.assertEqual(res["timesfm"]["accuracy"], 1.0)

  def test_category_probs_sum_to_one(self):
    hist = self.cube[:, :-2]
    q = np.repeat(hist[:, -2:, None], 9, axis=2) * fe.LEVELS[None, None, :] * 2
    P = fe.category_probs(self.xy, hist, q, 1.5, n_samples=5)
    np.testing.assert_allclose(P.sum(1), 1)
    self.assertEqual(P.shape, (len(self.xy), len(ehsa.CATEGORIES)))


class DirectRouteTest(unittest.TestCase):

  def test_direct_backtest_runs_with_linear_classifier(self):
    from sklearn.linear_model import LogisticRegression
    from geofm import gwfm
    xy, cube, _ = data.hotspot_cube(T=40)
    res, pred = fe.direct_backtest(xy, cube, h=2, distance=1.5, window=12, train_origins=4,
                                   gw_factory=lambda: gwfm.GWClassifier(lambda: LogisticRegression(max_iter=500), k=40, kernel="BOX"))
    self.assertEqual(len(pred), len(xy))
    self.assertGreater(res["accuracy"], 0.5)


if __name__ == "__main__":
  unittest.main()
