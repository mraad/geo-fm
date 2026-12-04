"""Replay saved arcpy (ArcGIS Pro 3.8.1) Emerging Hot Spot Analysis outputs against geofm.ehsa."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from geofm import ehsa

GOLD = Path(__file__).resolve().parent.parent / "results" / "arcpy"


def load(case):
  d = GOLD / case
  c = pd.read_csv(d / "cube.csv")
  L = c["loc"].max() + 1
  T = c.t.max() + 1
  xy = c.groupby("loc")[["x", "y"]].first().to_numpy()
  cube = c.pivot(index="loc", columns="t", values="value").to_numpy()
  bins = pd.read_csv(d / "ehsa_bins.csv")
  locs = pd.read_csv(d / "ehsa_locations.csv").sort_values("LOC").reset_index(drop=True)
  order = np.argsort(bins.LOC.to_numpy().reshape(T, L).T[:, 0])
  col = lambda s: [c for c in bins.columns if c.endswith(s)][0]
  z = bins[col("_HS_ZSCORE")].to_numpy().reshape(T, L).T[order]
  b = bins[col("_HS_BIN")].to_numpy().reshape(T, L).T[order]
  return xy, cube, z, b, locs


class ArcpyEHSATest(unittest.TestCase):

  def check(self, case):
    xy, cube, z, b, locs = load(case)
    out = ehsa.emerging_hot_spots(xy, cube, distance=1.5, time_step=1)
    np.testing.assert_allclose(out["z"], z, atol=1e-9)
    np.testing.assert_array_equal(out["bin"], b)
    np.testing.assert_allclose(out["mk_z"], locs.TREND_Z, atol=1e-9)
    np.testing.assert_array_equal(out["category"], locs.PATTERN.to_numpy())

  def test_synthetic_cube(self):
    self.check("ehsa_synthetic")

  def test_ninety_percent_edges(self):
    self.check("ehsa_edge")


if __name__ == "__main__":
  unittest.main()
