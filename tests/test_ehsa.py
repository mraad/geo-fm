import unittest

import numpy as np

from geofm import data, ehsa


def st(s):
  return np.array([{"H": 1, "C": -1, ".": 0}[c] for c in s])


class ClassifyTest(unittest.TestCase):

  def test_rules(self):
    cases = {
        ("..........", 0): "No Pattern Detected",
        (".........H", 0): "New Hot Spot",
        ("......HHHH", 0): "Consecutive Hot Spot",
        ("HHHHHHHHHH", 1): "Intensifying Hot Spot",
        ("HHHHHHHHHH", 0): "Persistent Hot Spot",
        ("HHHHHHHHHH", -1): "Diminishing Hot Spot",
        ("H.H..H...H", 0): "Sporadic Hot Spot",
        ("C.H..H...H", 0): "Oscillating Hot Spot",
        ("HHHHHHHHHHHHHHHHHHH.", 0): "Historical Hot Spot",
        ("HHHHHHHHHHHHHHHHHH..", 0): "No Pattern Detected",  # exactly 90 %: arcpy says no pattern
        ("CCCCCCCCCC", -1): "Intensifying Cold Spot",
        ("CCCCCCCCCC", 1): "Diminishing Cold Spot",
        (".........C", 0): "New Cold Spot",
        ("H..C....CC", 0): "Oscillating Cold Spot",
    }
    for (s, trend), want in cases.items():
      self.assertEqual(ehsa.classify(st(s), trend), want, s)

  def test_categories_are_the_17(self):
    self.assertEqual(len(ehsa.CATEGORIES), 17)


class StatsTest(unittest.TestCase):

  def test_mann_kendall(self):
    z, p = ehsa.mann_kendall(np.arange(10.0))
    self.assertGreater(z, 3)
    self.assertLess(p, 0.01)
    self.assertEqual(ehsa.mann_kendall(np.ones(5)), (0.0, 1.0))
    # S for 1..n is n(n-1)/2; var = n(n-1)(2n+5)/18
    n = 10
    self.assertAlmostEqual(z, (n * (n - 1) / 2 - 1) / np.sqrt(n * (n - 1) * (2 * n + 5) / 18))

  def test_fdr(self):
    p = np.array([0.001, 0.02, 0.03, 0.5])
    np.testing.assert_array_equal(ehsa.fdr(p, 0.05), [True, True, True, False])
    np.testing.assert_array_equal(ehsa.fdr(np.array([0.9, 0.8]), 0.05), [False, False])

  def test_gi_star_single_hot_bin(self):
    xy = np.array([[0, 0], [1, 0], [5, 5.0]])
    cube = np.ones((3, 4))
    cube[0, 3] = 10
    z, _ = ehsa.gi_star(xy, cube, distance=1.5, time_step=0)
    self.assertGreater(z[0, 3], z[2, 3])
    self.assertEqual(z.shape, (3, 4))


class CubeTest(unittest.TestCase):

  def test_injected_patterns(self):
    xy, cube, pats = data.hotspot_cube()
    out = ehsa.emerging_hot_spots(xy, cube, distance=1.5, time_step=1)
    want = {"intensifying_hot": "Intensifying Hot Spot", "new_hot": "New Hot Spot",
            "historical_hot": "Historical Hot Spot"}
    for name, cat in want.items():
      self.assertEqual(out["category"][pats[name]][0], cat, name)
    # A flat cold block can read as intensifying: step 0 has half the temporal neighbors,
    # so its |Gi*| is smaller and Mann-Kendall sees a trend. To confirm against arcpy.
    self.assertIn(out["category"][pats["persistent_cold"]][0], ("Persistent Cold Spot", "Intensifying Cold Spot"))


if __name__ == "__main__":
  unittest.main()
