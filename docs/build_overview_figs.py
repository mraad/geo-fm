"""Figures for docs/overview.md, from saved results (no model runs).

uv run --with matplotlib --with numpy python docs/build_overview_figs.py
(matplotlib is not a project dependency; it is only needed here.)
Writes docs/img/{fm-concept,project-map,real-data,hotspot}.png at 1000 px wide.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R, IMG = ROOT / "results", ROOT / "docs" / "img"
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#cccccc"})
SEEDS = range(5)


def box(ax, x, y, w, h, text, color=INK2, fill="white", bold=False, size=10.5):
  ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fill, ec=color, lw=1.5))
  ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight="bold" if bold else "normal")


def arrow(ax, a, b, color=INK2):
  ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.4))


def save(fig, name):
  fig.savefig(IMG / name, dpi=100, bbox_inches="tight", facecolor="white")
  plt.close(fig)
  print(IMG / name)


def fm_concept():
  """Classic per-dataset training vs one pretrained model reading context, for tables, time series, maps."""
  fig, ax = plt.subplots(figsize=(10, 5.2))
  ax.set(xlim=(0, 10), ylim=(0, 5.2)); ax.axis("off")
  ax.text(0.1, 4.95, "Classic model: train a new model for each dataset", fontsize=12, weight="bold")
  box(ax, 0.1, 3.7, 2.2, 0.9, "your data\n(rows with answers)")
  box(ax, 3.2, 3.7, 2.2, 0.9, "train\n(minutes to hours)")
  box(ax, 6.3, 3.7, 2.2, 0.9, "model for this\ndataset only")
  arrow(ax, (2.3, 4.15), (3.2, 4.15)); arrow(ax, (5.4, 4.15), (6.3, 4.15))
  ax.text(0.1, 3.15, "Foundation model: pretrained once on millions of synthetic or real tasks, then reads your data as context",
          fontsize=12, weight="bold")
  box(ax, 0.1, 1.85, 2.2, 0.9, "your data\n= the context", BLUE)
  box(ax, 3.2, 1.85, 2.2, 0.9, "pretrained model\n(no training)", BLUE, "#eaf2fc", bold=True)
  box(ax, 6.3, 1.85, 2.2, 0.9, "predictions for\nnew rows", BLUE)
  arrow(ax, (2.3, 2.3), (3.2, 2.3), BLUE); arrow(ax, (5.4, 2.3), (6.3, 2.3), BLUE)
  kinds = [("Tabular", "context = training rows\n(TabFM, TabICLv2, Mitra)"),
           ("Temporal", "context = the series so far\n(TimesFM, Chronos-2)"),
           ("Spatial", "context = rows with x, y,\nor the nearest neighbors")]
  for i, (k, t) in enumerate(kinds):
    x = 0.1 + i * 3.1
    box(ax, x, 0.15, 2.8, 1.05, f"{k}\n{t}", [BLUE, ORANGE, AQUA][i], size=10)
  save(fig, "fm-concept.png")


def project_map():
  """The three routes and the ArcGIS tool each one is checked against."""
  fig, ax = plt.subplots(figsize=(10, 4.2))
  ax.set(xlim=(0, 10), ylim=(0, 4.2)); ax.axis("off")
  box(ax, 0.1, 1.6, 1.9, 1.0, "Data\nsynthetic, Georgia,\n7 real sets,\nNorth Sea, Chicago", size=9.5)
  rows = [("Tabular FM on x, y, X\nprediction + local slopes", "arcpy GWR, Forest-based,\nGradient Boosted", BLUE, 3.0),
          ("Tabular FM on x, y\n(interpolation)", "kriging, IDW,\nnearest neighbor", AQUA, 1.6),
          ("Time-series FM forecast, then\nhot spot analysis again", "arcpy Emerging\nHot Spot Analysis", ORANGE, 0.2)]
  for fm, ref, c, y in rows:
    box(ax, 3.0, y, 2.8, 1.0, fm, c, bold=False, size=10)
    box(ax, 7.0, y, 2.8, 1.0, ref, GRAY, size=10)
    arrow(ax, (2.0, 2.1), (3.0, y + 0.5), INK2)
    arrow(ax, (5.8, y + 0.5), (7.0, y + 0.5), GRAY)
    ax.text(6.4, y + 0.62, "same folds", ha="center", fontsize=8.5, color=INK2)
  ax.text(8.4, 4.05, "ArcGIS reference (ArcGIS Pro 3.8.1)", ha="center", fontsize=10, color=INK2)
  ax.text(4.4, 4.05, "Foundation model route", ha="center", fontsize=10, color=INK2)
  save(fig, "project-map.png")


def _score(d, task, grp, m):
  key = {"continuous": "rmse", "binary": "log_loss", "count": "poisson_deviance"}[task]
  return np.array([json.loads((R / f"p5-real-{grp}/{d}_s{s}.json").read_text())["oos"][m][key] for s in SEEDS])


def _arcpy(d, task, model):
  import sys
  sys.path.insert(0, str(ROOT))
  from geofm.bench import forest_scores
  key = {"continuous": "rmse", "binary": "log_loss", "count": "poisson_deviance"}[task]
  return np.array([forest_scores(f"{d}_{task}", s)[model][key] for s in SEEDS])


def real_data():
  """Percent change in error against arcpy GWR on the 7 real datasets (negative = better than GWR)."""
  import sys
  sys.path.insert(0, str(ROOT))
  from geofm import data
  label = {"tokyo": "Tokyo deaths (count)", "clearwater": "Clearwater landslides (yes/no)",
           "seattle": "Seattle house prices", "pm25": "PM2.5 stations, China", "sdoh": "US tract poverty",
           "places": "US county obesity", "election": "US county 2024 vote (yes/no)"}
  names = list(data.REAL)
  series = [("TabICLv2 (open foundation model)", BLUE, "o"), ("arcpy Forest-based", ORANGE, "s"),
            ("Global linear model", GRAY, "D")]
  fig, ax = plt.subplots(figsize=(10, 4.8))
  CAP = 60
  for j, (name, c, mk) in enumerate(series):
    xs = []
    for d in names:
      t = data.REAL[d]
      g = _arcpy(d, t, "arcpy_gwr")
      v = (_score(d, t, "tabicl", "tabfm_global_xy") if j == 0 else _arcpy(d, t, "arcpy_forest_based") if j == 1
           else _score(d, t, "baselines", "global_linear"))
      xs.append(float(np.mean((v - g) / g * 100)))
    y = np.arange(len(names)) + (j - 1) * 0.22
    ax.scatter(np.clip(xs, -CAP, CAP), y, s=70, color=c, marker=mk, zorder=3, label=name, edgecolor="white", lw=1.5)
    for xi, yi in zip(xs, y):
      if xi > CAP:
        ax.annotate(f"+{xi:.0f}%", (CAP, yi), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=9, color=INK2)
  ax.axvline(0, color=INK, lw=1)
  ax.text(1, -0.55, "arcpy GWR", fontsize=9.5, color=INK2)
  ax.set_yticks(range(len(names)), [label[d] for d in names])
  ax.invert_yaxis()
  ax.set_xlim(-CAP - 5, CAP + 5)
  ax.set_xlabel("Change in prediction error against arcpy GWR, % (left = better)")
  ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
  for s in ("top", "right"):
    ax.spines[s].set_visible(False)
  ax.legend(loc="lower right", frameon=False, fontsize=9.5)
  save(fig, "real-data.png")


def hotspot():
  """Chicago, 12 origins x 6 crime types: TimesFM 2.5 accuracy minus each naive baseline (mean ± 1 SE)."""
  import sys
  sys.path.insert(0, str(ROOT))
  from geofm import data
  crimes = list(data.CHICAGO_CRIMES)
  fig, ax = plt.subplots(figsize=(10, 3.8))
  for j, (b, name, c, mk) in enumerate((("persistence", "minus persistence (no change)", GRAY, "o"),
                                        ("seasonal_naive", "minus seasonal naive (same month last year)", BLUE, "s"))):
    for i, crime in enumerate(crimes):
      runs = json.loads((R / f"p5-chicago12-{crime}-timesfm25/metrics.json").read_text())["runs"]
      d = np.array([x["scores"]["timesfm"]["accuracy"] - x["scores"][b]["accuracy"] for x in runs])
      ax.errorbar(d.mean(), i + (j - 0.5) * 0.3, xerr=d.std(ddof=1) / np.sqrt(len(d)), color=c, marker=mk, ms=8,
                  mec="white", mew=1.5, lw=1.8, capsize=3, label=name if i == 0 else None)
  ax.axvline(0, color=INK, lw=1)
  ax.set_yticks(range(len(crimes)), [c.replace("_", " ") for c in crimes])
  ax.set_ylim(len(crimes) - 0.5, -0.5)
  ax.set_xlabel("TimesFM 2.5 hot spot category accuracy minus baseline (12 forecast origins, ± 1 SE; right = better)")
  ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
  for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
  ax.legend(loc="lower right", frameon=False, fontsize=9.5)
  save(fig, "hotspot.png")


if __name__ == "__main__":
  fm_concept(); project_map(); real_data(); hotspot()
