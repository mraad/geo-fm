"""Emerging Hot Spot Analysis in NumPy, following Esri's documented method.

cube (L locations x T steps) -> Gi* per bin over a space-time neighborhood
(spatial neighbors within `distance`, including self, at the same step and the
`time_step` preceding steps) -> FDR -> per-location Mann-Kendall on Gi* z-scores
-> one of 17 categories.

Checked against arcpy (ArcGIS Pro 3.8.1, docs/fidelity.md): Gi* and Mann-Kendall z
match to 0.0; bins are coded -3..3 by FDR run separately at 90/95/99 % (arcpy HS_BIN),
and a bin counts as hot or cold at 90 % or more.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm

CATEGORIES = [
    "No Pattern Detected",
    "New Hot Spot", "Consecutive Hot Spot", "Intensifying Hot Spot", "Persistent Hot Spot",
    "Diminishing Hot Spot", "Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot",
    "New Cold Spot", "Consecutive Cold Spot", "Intensifying Cold Spot", "Persistent Cold Spot",
    "Diminishing Cold Spot", "Sporadic Cold Spot", "Oscillating Cold Spot", "Historical Cold Spot",
]


def gi_star(xy: np.ndarray, cube: np.ndarray, distance: float, time_step: int = 1):
  """Gi* z-scores and two-sided p-values per bin, binary weights, global mean/sd over all bins."""
  L, T = cube.shape
  W = (tree := cKDTree(xy)).sparse_distance_matrix(tree, distance, output_type="coo_matrix").tocsr()
  W.data[:] = 1.0
  W.setdiag(1.0)  # self is a neighbor (Gi*), also for duplicate points at distance 0
  n = cube.size
  xbar, s = cube.mean(), cube.std()
  space = W @ cube  # (L, T) sum over spatial neighbors
  c = np.concatenate([np.zeros((L, 1)), np.cumsum(space, axis=1)], axis=1)
  t = np.arange(T)
  lo = np.maximum(0, t - time_step)
  total = c[:, t + 1] - c[:, lo]  # sum over the time window t - time_step .. t
  # binary weights: sum w = sum w^2 = number of neighbor bins
  w = np.asarray(W.sum(axis=1)).reshape(L, 1) * (t - lo + 1)[None, :]
  z = (total - xbar * w) / (s * np.sqrt((n * w - w * w) / (n - 1)))
  return z, 2 * norm.sf(np.abs(z))


def fdr(p: np.ndarray, alpha: float) -> np.ndarray:
  """Benjamini-Hochberg: boolean mask of discoveries, same shape as p."""
  flat = p.ravel()
  order = np.argsort(flat)
  ranked = flat[order] <= alpha * np.arange(1, flat.size + 1) / flat.size
  keep = np.zeros(flat.size, bool)
  if ranked.any():
    keep[order[: np.flatnonzero(ranked).max() + 1]] = True
  return keep.reshape(p.shape)


def mann_kendall(series: np.ndarray):
  """Mann-Kendall trend test with tie correction. Returns (z, two-sided p)."""
  x = np.asarray(series, float)
  n = x.size
  s = np.sign(x[None, :] - x[:, None])[np.triu_indices(n, 1)].sum()
  _, counts = np.unique(x, return_counts=True)
  var = (n * (n - 1) * (2 * n + 5) - (counts * (counts - 1) * (2 * counts + 5)).sum()) / 18
  if var <= 0:
    return 0.0, 1.0
  z = (s - np.sign(s)) / np.sqrt(var)
  return float(z), float(2 * norm.sf(abs(z)))


def classify(state: np.ndarray, trend: int, share: float = 0.9) -> str:
  """Category from per-step states (+1 hot, -1 cold, 0 not significant) and MK trend sign (+1/-1/0).

  The trend is in Gi* z: for cold spots "intensifying" means z falling (colder).
  """
  for sign, kind in ((1, "Hot"), (-1, "Cold")):
    on = state == sign
    frac = on.mean()
    final = on[-1]
    up = trend == sign  # intensity growing in this spot's direction
    down = trend == -sign
    if frac > share:  # arcpy: exactly 90 % is not enough (docs/fidelity.md)
      if not final:
        return f"Historical {kind} Spot"
      return f"{'Intensifying' if up else 'Diminishing' if down else 'Persistent'} {kind} Spot"
    if final:
      prior = on[:-1]
      if not prior.any():
        return f"New {kind} Spot"
      run = len(on) - np.flatnonzero(~on).max() - 1 if (~on).any() else len(on)
      if run >= 2 and not on[: len(on) - run].any():
        return f"Consecutive {kind} Spot"
      if (state[:-1] == -sign).any():
        return f"Oscillating {kind} Spot"
      return f"Sporadic {kind} Spot"
  return "No Pattern Detected"


def hs_bin(z: np.ndarray, p: np.ndarray) -> np.ndarray:
  """arcpy HS_BIN: sign(z) * confidence level (1: 90 %, 2: 95 %, 3: 99 %), each level FDR-corrected on its own."""
  level = np.zeros(z.shape, int)
  for a, v in ((0.10, 1), (0.05, 2), (0.01, 3)):
    level = np.where(fdr(p, a), v, level)
  return (np.sign(z) * level).astype(int)


def emerging_hot_spots(xy, cube, distance: float, time_step: int = 1, mk_alpha: float = 0.10):
  """Run the full analysis. Returns dict with z, p, bin, state (L x T) and per-location category, mk_z, mk_p."""
  z, p = gi_star(np.asarray(xy, float), np.asarray(cube, float), distance, time_step)
  bins = hs_bin(z, p)
  state = np.sign(bins)
  mk = np.array([mann_kendall(row) for row in z])
  trend = np.where(mk[:, 1] < mk_alpha, np.sign(mk[:, 0]), 0).astype(int)
  cats = np.array([classify(s, t) for s, t in zip(state, trend)])
  return {"z": z, "p": p, "bin": bins, "state": state, "mk_z": mk[:, 0], "mk_p": mk[:, 1], "category": cats}
