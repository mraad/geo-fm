"""GW-TabFM: geographically weighted in-context learning.

For each target location the base estimator (TabFM by default) is fitted on the
target's k nearest training rows only. Kernel weights enter as row repetitions:
TabFM attends over context rows, so a row repeated r times gets about r times
the attention mass, the ICL analogue of GWR's weighted least squares.

Local coefficients are central differences of the local model at the target
point, named like arcpy.stats.GWR fields (INTRCPT, C_<name>, ...).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

_EPS = 1e-6


def bisquare(d: np.ndarray, bw: float) -> np.ndarray:
  return np.where(d < bw, (1.0 - (d / bw) ** 2) ** 2, 0.0)


class _GWBase:
  """Shared local-context logic. `make_estimator()` returns an unfitted sklearn estimator."""

  def __init__(self, make_estimator, k: int = 50, kernel: str = "BISQUARE", reps: int = 4, step: float = 0.25):
    if kernel not in ("BISQUARE", "BOX"):
      raise ValueError(f"kernel must be BISQUARE or BOX, got {kernel!r}")
    self.make_estimator, self.k, self.kernel, self.reps, self.step = make_estimator, k, kernel, reps, step

  def fit(self, xy, X, y):
    self.xy_, self.X_, self.y_ = np.asarray(xy, float), np.asarray(X, float), np.asarray(y)
    if not (len(self.xy_) == len(self.X_) == len(self.y_)):
      raise ValueError("xy, X and y must have the same number of rows")
    if self.k > len(self.y_) - 1:
      raise ValueError(f"k={self.k} needs at least k+1 training rows")
    self.tree_ = cKDTree(self.xy_)
    return self

  def _context(self, p: np.ndarray, exclude: int | None):
    """Training row indices for location p, repeated by kernel weight."""
    k = self.k + (exclude is not None)
    d, idx = self.tree_.query(p, k=k)
    if exclude is not None:
      keep = idx != exclude
      d, idx = d[keep][: self.k], idx[keep][: self.k]
    if self.kernel == "BOX":
      return idx
    # Bandwidth just past the k-th neighbor so every selected row keeps some weight.
    w = bisquare(d, d.max() * (1 + 1e-9) + _EPS)
    r = np.maximum(1, np.round(w / w.max() * self.reps).astype(int))
    return np.repeat(idx, r)

  def _probe_rows(self, x: np.ndarray, rows: np.ndarray):
    """x plus +/- step*sd perturbations of each feature (sd over the local context)."""
    h = self.step * np.maximum(self.X_[rows].std(axis=0), _EPS)
    eye = np.eye(len(x)) * h
    return np.vstack([x[None], x + eye, x - eye]), h

  def _local(self, p, x, exclude=None):
    rows = self._context(p, exclude)
    est = self._fit_local(rows)
    probes, h = self._probe_rows(x, rows)
    out = self._score(est, probes)  # (1 + 2p, ...) on the model's output scale
    m = len(x)
    beta = (out[1 : 1 + m] - out[1 + m :]) / (2 * h.reshape((m,) + (1,) * (out.ndim - 1)))
    intercept = out[0] - np.tensordot(x, beta, axes=(0, 0))
    return out[0], beta, intercept

  def _fit_local(self, rows):
    return self.make_estimator().fit(self.X_[rows], self.y_[rows])

  def local_fit(self, xy, X):
    """Per-location prediction (model output scale), coefficients and intercept."""
    xy, X = np.atleast_2d(np.asarray(xy, float)), np.atleast_2d(np.asarray(X, float))
    res = [self._local(p, x) for p, x in zip(xy, X)]
    return tuple(np.array(a) for a in zip(*res))

  def fields(self, xy, X, names=None):
    return gwr_fields(*self.local_fit(xy, X), names)

  def _score(self, est, probes) -> np.ndarray:
    raise NotImplementedError

  def _loo_pred(self, i):
    raise NotImplementedError

  def _loss(self, y, p) -> float:
    raise NotImplementedError

  def loo_score(self, idx=None):
    """Leave-one-out loss over training rows `idx` (all by default), self excluded from its context."""
    idx = np.arange(len(self.y_)) if idx is None else np.asarray(idx)
    preds = [self._loo_pred(i) for i in idx]
    return self._loss(self.y_[idx], np.array(preds))


class GWRegressor(_GWBase):
  """Geographically weighted regressor over any sklearn regressor (TabFMRegressor by default)."""

  def fit(self, xy, X, y):
    # shortcut: float32 y, because TabFM's PyTorch path moves float64 y to the device before
    # casting (tabfm classifier_and_regressor.py:2083) and MPS has no float64. Drop once fixed upstream.
    return super().fit(xy, X, np.asarray(y, np.float32))

  def _score(self, est, probes):
    return np.asarray(est.predict(probes), float)

  def predict(self, xy, X):
    xy, X = np.atleast_2d(np.asarray(xy, float)), np.atleast_2d(np.asarray(X, float))
    return np.array([self._score(self._fit_local(self._context(p, None)), x[None])[0] for p, x in zip(xy, X)])

  def _loo_pred(self, i):
    est = self._fit_local(self._context(self.xy_[i], i))
    return float(est.predict(self.X_[i][None])[0])

  def _loss(self, y, p):
    return float(np.mean((y - p) ** 2))


class GWClassifier(_GWBase):
  """Geographically weighted classifier over any sklearn classifier (TabFMClassifier by default).

  Coefficients are slopes of the one-vs-rest logit, log(p_c / (1 - p_c)), per class;
  for binary problems use class index 1, comparable to Esri GWR Binary coefficients.
  A neighborhood with a single class predicts that class with probability 1 - eps
  and is recorded in `single_class_` (location index -> class).
  """

  eps = 1e-3

  def fit(self, xy, X, y):
    super().fit(xy, X, y)
    self.classes_ = np.unique(self.y_)
    self.single_class_ = {}
    return self

  def _fit_local(self, rows):
    labels = np.unique(self.y_[rows])
    if len(labels) == 1:
      return _Constant(labels[0])
    return super()._fit_local(rows)

  def _proba(self, est, Xq):
    P = np.full((len(Xq), len(self.classes_)), 0.0)
    if isinstance(est, _Constant):
      P[:] = self.eps / max(len(self.classes_) - 1, 1)
      P[:, np.searchsorted(self.classes_, est.label)] = 1 - self.eps
      return P
    cols = np.searchsorted(self.classes_, est.classes_)
    P[:, cols] = est.predict_proba(Xq)
    return P

  def _score(self, est, probes):
    P = np.clip(self._proba(est, probes), self.eps, 1 - self.eps)
    return np.log(P / (1 - P))

  def predict_proba(self, xy, X):
    xy, X = np.atleast_2d(np.asarray(xy, float)), np.atleast_2d(np.asarray(X, float))
    out = []
    for n, (p, x) in enumerate(zip(xy, X)):
      est = self._fit_local(self._context(p, None))
      if isinstance(est, _Constant):
        self.single_class_[n] = est.label
      out.append(self._proba(est, x[None])[0])
    return np.array(out)

  def predict(self, xy, X):
    return self.classes_[self.predict_proba(xy, X).argmax(axis=1)]

  def _loo_pred(self, i):
    return self._proba(self._fit_local(self._context(self.xy_[i], i)), self.X_[i][None])[0]

  def _loss(self, y, p):
    p = np.clip(p, self.eps, 1)
    return float(-np.mean(np.log(p[np.arange(len(y)), np.searchsorted(self.classes_, y)])))


def gwr_fields(pred, beta, icpt, names=None):
  """Output fields named as arcpy.stats.GWR names them: PREDICTED, INTRCPT, C_<name>, ..."""
  names = names or [f"X{j + 1}" for j in range(beta.shape[1])]
  out = {"PREDICTED": pred, "INTRCPT": icpt}
  out.update({f"C_{n}": beta[:, j] for j, n in enumerate(names)})
  return out


class GlobalGW:
  """One global model on [x, y, X]; local coefficients are its central-difference slopes in X at
  each location (on the logit scale for classifiers). Coordinates let the model learn the spatial
  variation itself, so no per-location fits are needed.

  On the Fotheringham grid this recovers the GWR surfaces far better than per-location contexts
  (results/phase1-synthetic, docs in README).
  """

  def __init__(self, make_estimator, step: float = 0.5, eps: float = 1e-3):
    self.make_estimator, self.step, self.eps = make_estimator, step, eps

  def fit(self, xy, X, y):
    X = np.asarray(X, float)
    y = np.asarray(y)
    self.is_classifier_ = not np.issubdtype(y.dtype, np.floating)
    if not self.is_classifier_:
      y = y.astype(np.float32)  # see GWRegressor.fit (MPS float64 bug in TabFM)
    self.sd_ = np.maximum(X.std(axis=0), _EPS)
    self.est_ = self.make_estimator().fit(np.hstack([np.asarray(xy, float), X]), y)
    return self

  def _out(self, Z):
    if not self.is_classifier_:
      return np.asarray(self.est_.predict(Z), float)
    P = np.clip(self.est_.predict_proba(Z), self.eps, 1 - self.eps)
    return np.log(P / (1 - P))

  def predict(self, xy, X):
    Z = np.hstack([np.asarray(xy, float), np.asarray(X, float)])
    return self.est_.predict(Z)

  def predict_proba(self, xy, X):
    return self.est_.predict_proba(np.hstack([np.asarray(xy, float), np.asarray(X, float)]))

  def local_fit(self, xy, X):
    xy, X = np.atleast_2d(np.asarray(xy, float)), np.atleast_2d(np.asarray(X, float))
    n, m = X.shape
    h = self.step * self.sd_
    Z = np.hstack([xy, X])
    shift = np.zeros((m, Z.shape[1]))
    shift[np.arange(m), 2 + np.arange(m)] = h
    batch = np.vstack([Z] + [Z + s for s in shift] + [Z - s for s in shift])
    out = self._out(batch).reshape((1 + 2 * m, n) + self._out(Z[:1]).shape[1:])
    hb = h.reshape((m, 1) + (1,) * (out.ndim - 2))
    beta = np.moveaxis((out[1 : 1 + m] - out[1 + m :]) / (2 * hb), 0, 1)  # (n, m, ...)
    icpt = out[0] - np.einsum("nm,nm...->n...", X, beta)
    return out[0], beta, icpt

  def fields(self, xy, X, names=None):
    return gwr_fields(*self.local_fit(xy, X), names)


class _Constant:
  def __init__(self, label):
    self.label = label


def select_k(gw: _GWBase, lo: int, hi: int, idx=None, tol: int = 2) -> tuple[int, dict]:
  """Golden-section search for k on leave-one-out loss, as GWR's GOLDEN_SEARCH does for neighbors."""
  g = (np.sqrt(5) - 1) / 2
  scores: dict[int, float] = {}

  def f(k):
    k = int(round(k))
    if k not in scores:
      gw.k = k
      scores[k] = gw.loo_score(idx)
    return scores[k]

  a, b = float(lo), float(hi)
  c, d = b - g * (b - a), a + g * (b - a)
  while b - a > tol:
    if f(c) < f(d):
      b, d = d, c
      c = b - g * (b - a)
    else:
      a, c = c, d
      d = a + g * (b - a)
  best = min(scores, key=lambda kk: scores[kk])
  gw.k = best
  return best, scores
