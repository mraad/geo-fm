"""Forecast Emerging Hot Spot categories with a time-series foundation model.

1. Forecast every cube location h steps ahead (TimesFM 3.0 quantiles), optionally
   with the spatial-lag series as a past-only covariate, or blending each forecast
   with its neighbors' forecasts.
2. Sample paths from the quantiles, append each to the cube and rerun EHSA.
3. The share of samples in each category is that category's probability.

A forecaster is any callable f(contexts (L, T), h, covariates (L, T) | None) -> quantiles (L, h, 9)
at levels 0.1 .. 0.9, so tests and baselines need no model.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import accuracy_score, f1_score

from geofm import ehsa

LEVELS = np.linspace(0.1, 0.9, 9)


def neighbor_matrix(xy, distance):
  """Row-normalised binary weights over neighbors within distance, self excluded (zero rows stay zero)."""
  W = (tree := cKDTree(xy)).sparse_distance_matrix(tree, distance, output_type="coo_matrix").tocsr()
  W.data[:] = 1.0
  W.setdiag(0.0)
  W.eliminate_zeros()
  deg = np.asarray(W.sum(axis=1)).ravel()
  return W.multiply(1.0 / np.maximum(deg, 1)[:, None]).tocsr(), deg


def spatial_lag(xy, cube, distance):
  """Mean of neighbor series per step; a location without neighbors gets its own series."""
  W, deg = neighbor_matrix(xy, distance)
  lag = W @ cube
  lag[deg == 0] = cube[deg == 0]
  return lag


def blend(xy, q, distance, lam):
  """(1 - lam) * own quantiles + lam * mean of neighbors' quantiles."""
  L, h, k = q.shape
  return (1 - lam) * q + lam * spatial_lag(xy, q.reshape(L, h * k), distance).reshape(L, h, k)


def timesfm_forecaster(device=None, batch=64):
  """TimesFM 3.0 (PyTorch) as a forecaster callable. Downloads google/timesfm-3.0-pytorch."""
  from timesfm3 import TimesFM3Forecaster

  model = TimesFM3Forecaster.from_pretrained(device=device)

  def f(contexts, h, covariates=None):
    out = []
    for a in range(0, len(contexts), batch):
      ctx = [np.asarray(c, np.float32) for c in contexts[a : a + batch]]
      cov = None if covariates is None else [np.asarray(c, np.float32)[None, :] for c in covariates[a : a + batch]]
      res = model.predict_batch(ctx, horizon=h, past_only_covariates=cov, return_quantiles=True, make_positive=True)
      out += [np.asarray(r.quantiles) for r in res]
    return np.stack(out)  # (L, h, 9)

  return f


def timesfm25_forecaster(batch=64):
  """TimesFM 2.5 (Apache-2.0 weights). Returns None when given covariates.
  shortcut: 2.5 XReg needs covariate values over the horizon too; no past-only covariates, so no lag route."""
  import timesfm

  model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=False)
  model.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=128, per_core_batch_size=batch, normalize_inputs=True,
                                       use_continuous_quantile_head=True, infer_is_positive=True, fix_quantile_crossing=True))

  def f(contexts, h, covariates=None):
    if covariates is not None:
      return None
    _, q = model.forecast(horizon=h, inputs=[np.asarray(c, np.float32) for c in contexts])
    return np.asarray(q)[:, :h, 1:]  # column 0 is the mean; keep the 0.1..0.9 deciles -> (L, h, 9)

  return f


def chronos2_forecaster(device=None, batch=256):
  """Chronos-2 (Apache-2.0 weights); covariates go in as past-only covariates."""
  import torch
  from chronos import Chronos2Pipeline

  dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
  pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=dev)

  def f(contexts, h, covariates=None):
    out = []
    for a in range(0, len(contexts), batch):
      items = [{"target": np.asarray(c, np.float32)} for c in contexts[a : a + batch]]
      if covariates is not None:
        for it, c in zip(items, covariates[a : a + batch]):
          it["past_covariates"] = {"lag": np.asarray(c, np.float32)}
      qs, _ = pipe.predict_quantiles(items, prediction_length=h, quantile_levels=list(LEVELS))
      out += [np.asarray(q.cpu(), float)[0] for q in qs]  # each (1 target, h, 9)
    return np.maximum(np.stack(out), 0.0)  # counts are non-negative

  return f


FORECASTERS = {"timesfm3": lambda device: timesfm_forecaster(device=device),
               "timesfm25": lambda device: timesfm25_forecaster(),
               "chronos2": lambda device: chronos2_forecaster(device=device)}


def sample_paths(q, n, rng):
  """n paths (n, L, h) from quantiles (L, h, 9). One uniform draw per location and path, shared
  across the horizon (comonotone). shortcut: flat beyond the 0.1 / 0.9 quantiles; widen if tails matter."""
  u = rng.uniform(LEVELS[0], LEVELS[-1], size=(n, q.shape[0]))
  pos = np.interp(u, LEVELS, np.arange(len(LEVELS)))
  lo = np.floor(pos).astype(int)
  hi = np.minimum(lo + 1, len(LEVELS) - 1)
  frac = (pos - lo)[..., None]
  idx = np.arange(q.shape[0])
  return q[idx, :, lo] * (1 - frac) + q[idx, :, hi] * frac


def category_probs(xy, hist, q, distance, time_step=1, n_samples=100, seed=0):
  """(L, 17) probability of each ehsa.CATEGORIES entry after appending sampled futures."""
  rng = np.random.default_rng(seed)
  counts = np.zeros((hist.shape[0], len(ehsa.CATEGORIES)))
  cat_index = {c: i for i, c in enumerate(ehsa.CATEGORIES)}
  for path in sample_paths(q, n_samples, rng):
    cats = ehsa.emerging_hot_spots(xy, np.hstack([hist, path]), distance, time_step)["category"]
    counts[np.arange(len(cats)), [cat_index[c] for c in cats]] += 1
  return counts / n_samples


def _hot_cold(cats):
  cats = np.asarray(cats)
  return np.char.find(cats.astype(str), "Hot") >= 0, np.char.find(cats.astype(str), "Cold") >= 0


def scores(truth, pred, probs=None):
  hot, cold = _hot_cold(truth)
  out = {"accuracy": float(accuracy_score(truth, pred)),
         "macro_f1": float(f1_score(truth, pred, average="macro", labels=np.unique(truth), zero_division=0))}
  if probs is not None:
    is_hot, is_cold = _hot_cold(ehsa.CATEGORIES)
    out["brier_hot"] = float(np.mean((probs[:, is_hot].sum(1) - hot) ** 2))
    out["brier_cold"] = float(np.mean((probs[:, is_cold].sum(1) - cold) ** 2))
  return out


def backtest(xy, cube, h, forecaster=None, distance=1.5, time_step=1, n_samples=100, season=None,
             lam=0.5, seed=0, window=None):
  """Hold out the last h steps. Truth = EHSA on the last `window` steps of the full cube
  (all steps if None); forecasters see the whole history. Returns ({method: scores}, extras)."""
  xy, cube = np.asarray(xy, float), np.asarray(cube, float)
  w = window or cube.shape[1]
  hist = cube[:, :-h]
  run = lambda c: ehsa.emerging_hot_spots(xy, c[:, -w:], distance, time_step)["category"]
  truth = run(cube)
  res = {"persistence": scores(truth, run(hist))}
  naive = np.repeat(hist[:, -1:], h, axis=1) if season is None else hist[:, -season:][:, :h]
  res["naive" if season is None else "seasonal_naive"] = scores(truth, run(np.hstack([hist, naive])))
  extras = {"truth": truth}
  if forecaster is not None:
    lag = spatial_lag(xy, hist, distance)
    variants = {"timesfm": forecaster(hist, h)}
    if (q := forecaster(hist, h, lag)) is not None:  # None: this forecaster takes no past-only covariates
      variants["timesfm_lag_cov"] = q
    variants["timesfm_blend"] = blend(xy, variants["timesfm"], distance, lam)
    extras["future"] = cube[:, -h:]
    for name, q in variants.items():
      extras[f"{name}_mae"] = float(np.abs(q[:, :, 4] - cube[:, -h:]).mean())
      P = category_probs(xy, hist[:, -(w - h):], q, distance, time_step, n_samples, seed)
      pred = np.array(ehsa.CATEGORIES)[P.argmax(1)]
      res[name] = scores(truth, pred, P)
      extras[f"{name}_probs"] = P
  return res, extras


def direct_features(xy, cube, window, distance, lags=6):
  """Per-location features at the end of `cube`: last `lags` Gi* z, Mann-Kendall z over the
  window, mean of the last `lags` values of the location and of its neighbors."""
  r = ehsa.emerging_hot_spots(xy, cube[:, -window:], distance)
  lag = spatial_lag(xy, cube[:, -lags:], distance)
  return np.column_stack([r["z"][:, -lags:], r["mk_z"], cube[:, -lags:].mean(1), lag.mean(1)])


def direct_backtest(xy, cube, h, gw_factory, distance=1.5, window=36, train_origins=6, max_classes=10):
  """Second route: a geographically weighted classifier predicts the category of the window ending
  h steps later, trained on the same task at `train_origins` earlier cut points (every h steps).

  gw_factory() returns an unfitted geofm.gwfm.GWClassifier (or anything with fit(xy, X, y) /
  predict(xy, X)). Categories beyond the max_classes - 1 most common become "Other".
  Returns (scores, predicted categories) for the cut at the end of `cube`.
  """
  T = cube.shape[1]
  label = lambda end: ehsa.emerging_hot_spots(xy, cube[:, end - window : end], distance)["category"]
  Xs, ys, xys = [], [], []
  for o in range(1, train_origins + 1):
    end = T - h * o  # label window ends here; features end h steps earlier
    if end - h < window:
      break
    Xs.append(direct_features(xy, cube[:, : end - h], window, distance))
    ys.append(label(end))
    xys.append(xy)
  y = np.concatenate(ys)
  keep, counts = np.unique(y, return_counts=True)
  top = set(keep[np.argsort(-counts)][: max_classes - 1])
  y = np.where(np.isin(y, list(top)), y, "Other")
  gw = gw_factory().fit(np.vstack(xys), np.vstack(Xs), y)
  pred = gw.predict(xy, direct_features(xy, cube[:, : T - h], window, distance))
  truth = label(T)
  return scores(truth, pred), pred
