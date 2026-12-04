import unittest

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

from geofm import data, gwfm


class GWRegressorTest(unittest.TestCase):
  """With a linear base model GW-ICL reduces to local OLS, so it must recover the GWR surfaces."""

  def test_recovers_betas_on_fotheringham_grid(self):
    xy, X, y, B = data.gwr_grid(seed=1)
    gw = gwfm.GWRegressor(LinearRegression, k=60).fit(xy, X, y)
    f = gw.fields(xy, X, names=["X1", "X2"])
    for col, name in ((1, "C_X1"), (2, "C_X2")):
      rmse = np.sqrt(np.mean((f[name] - B[:, col]) ** 2))
      self.assertLess(rmse, 0.45, name)
    self.assertLess(np.sqrt(np.mean((f["INTRCPT"] - B[:, 0]) ** 2)), 0.35)
    self.assertEqual(f["PREDICTED"].shape, (len(y),))

  def test_predict_and_loo(self):
    xy, X, y, _ = data.gwr_grid(n=10, seed=2)
    gw = gwfm.GWRegressor(LinearRegression, k=30).fit(xy, X, y)
    self.assertEqual(gw.predict(xy[:3], X[:3]).shape, (3,))
    self.assertGreater(gw.loo_score(np.arange(20)), 0)

  def test_select_k(self):
    xy, X, y, _ = data.gwr_grid(n=12, seed=3)
    gw = gwfm.GWRegressor(LinearRegression, k=10).fit(xy, X, y)
    k, scores = gwfm.select_k(gw, 8, 100)
    self.assertEqual(gw.k, k)
    self.assertEqual(scores[k], min(scores.values()))

  def test_bad_inputs(self):
    with self.assertRaises(ValueError):
      gwfm.GWRegressor(LinearRegression, kernel="GAUSS")
    with self.assertRaises(ValueError):
      gwfm.GWRegressor(LinearRegression, k=50).fit(np.zeros((10, 2)), np.zeros((10, 1)), np.zeros(10))


class GWClassifierTest(unittest.TestCase):

  def test_binary_logit_slopes_have_true_sign_and_scale(self):
    xy, X, y, B = data.gw_logistic_grid(seed=4)
    gw = gwfm.GWClassifier(lambda: LogisticRegression(C=1e3), k=150, kernel="BOX").fit(xy, X, y)
    _, beta, _ = gw.local_fit(xy, X)
    b = beta[:, :, 1]  # class 1 logit
    corr = np.corrcoef(b[:, 1], B[:, 2])[0, 1]
    self.assertGreater(corr, 0.4)
    self.assertGreater(b.mean(), 0.5)

  def test_single_class_neighborhood(self):
    xy = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [10, 10], [10, 11], [11, 10], [11, 11.0]])
    X = np.arange(16.0).reshape(8, 2)
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
    gw = gwfm.GWClassifier(LogisticRegression, k=3, kernel="BOX").fit(xy, X, y)
    P = gw.predict_proba([[0.5, 0.5], [10.5, 10.5]], X[[0, 5]])
    np.testing.assert_allclose(P[0], [1 - gw.eps, gw.eps])
    self.assertEqual(gw.single_class_, {0: 0})
    np.testing.assert_allclose(P.sum(axis=1), 1)
    self.assertEqual(list(gw.predict([[0.5, 0.5]], X[[0]])), [0])


if __name__ == "__main__":
  unittest.main()


class GlobalGWTest(unittest.TestCase):

  def test_slopes_of_a_model_that_knows_the_surfaces(self):
    """A base model that returns the true GWR function: slopes must equal the true betas."""
    xy, X, y, B = data.gwr_grid(n=8, seed=5)
    lookup = {tuple(p): b for p, b in zip(xy, B)}

    class Truth:
      def fit(self, Z, y):
        return self

      def predict(self, Z):
        b = np.array([lookup[(z[0], z[1])] for z in Z])
        return b[:, 0] + (b[:, 1:] * Z[:, 2:]).sum(1)

    f = gwfm.GlobalGW(Truth).fit(xy, X, y).fields(xy, X)
    np.testing.assert_allclose(f["C_X1"], B[:, 1], atol=1e-9)
    np.testing.assert_allclose(f["C_X2"], B[:, 2], atol=1e-9)
    np.testing.assert_allclose(f["INTRCPT"], B[:, 0], atol=1e-9)

  def test_classifier_logit_slopes(self):
    xy, X, y, B = data.gw_logistic_grid(n=10, seed=6)
    gw = gwfm.GlobalGW(lambda: LogisticRegression(C=1e6)).fit(xy, X, y)
    _, beta, icpt = gw.local_fit(xy, X)
    self.assertEqual(beta.shape, (len(y), 2, 2))
    self.assertEqual(icpt.shape, (len(y), 2))
    self.assertEqual(gw.predict_proba(xy, X).shape, (len(y), 2))
