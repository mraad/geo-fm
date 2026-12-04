"""Phase 5 comparison tables (Markdown) from saved results: open-weight models against TabFM and arcpy.

python -m geofm.compare [--out results/p5-comparison.md]

Phase 1: every method on the same folds and seeds; arcpy rows come from results/arcpy/ (WinVM).
Mean ± standard error over the seeds a method has; "vs arcpy GWR" is the paired difference per seed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geofm import data
from geofm.bench import forest_scores

R = Path(__file__).resolve().parent.parent / "results"
SEEDS = range(5)


def _load(p):
  return _load_json(f"{p}/metrics.json")


def _ms(v):
  v = np.asarray([x for x in v if x is not None], float)
  if len(v) == 0:
    return "–"
  return f"{v.mean():.3f} ± {v.std(ddof=1) / np.sqrt(len(v)):.3f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.3f} (n=1)"


def phase1_rows(dataset, task):
  key = "rmse" if task == "continuous" else "log_loss"
  tabfm = [_load(f"phase1-{dataset}" + (f"-s{s}" if s else "")) for s in SEEDS]
  per = {m: [_load(f"p5-{m}-{dataset}-s{s}") for s in SEEDS] for m in ("tabicl", "mitra", "mitra_ft")}
  arc = [forest_scores(f"{dataset}_{task}", s) for s in SEEDS]
  get = lambda runs, m: [r[task]["oos"][m][key] if r and task in r else None for r in runs]
  rows = {
      "arcpy GWR (Pro 3.8.1)": [a.get("arcpy_gwr", {}).get(key) for a in arc],
      "GWR, gwr-cuda refit at each new point": get(tabfm, "gwr"),
      "arcpy Forest-based": [a.get("arcpy_forest_based", {}).get(key) for a in arc],
      "arcpy Gradient Boosted": [a.get("arcpy_gradient_boosted", {}).get(key) for a in arc],
      "Global linear": get(tabfm, "global_linear"),
      "TabFM v1 (non-commercial)": get(tabfm, "tabfm_global_xy"),
      "TabICLv2 (BSD-3)": get(per["tabicl"], "tabfm_global_xy"),
      "Mitra (Apache-2.0), zero-shot": get(per["mitra"], "tabfm_global_xy"),
      "Mitra, 50 fine-tuning steps per fit": get(per["mitra_ft"], "tabfm_global_xy"),
  }
  base = rows["arcpy GWR (Pro 3.8.1)"]
  out = []
  for name, v in rows.items():
    d = [a - b for a, b in zip(v, base) if a is not None and b is not None] if name != "arcpy GWR (Pro 3.8.1)" else []
    out.append((name, _ms(v), _ms(d) if d else ""))
  return key, out


def phase2_rows():
  runs = {"TimesFM 3.0 (non-commercial)": _load("phase2-chicago-8o-direct"),
          "TimesFM 2.5 (Apache-2.0)": _load("p5-chicago-timesfm25"), "Chronos-2 (Apache-2.0)": _load("p5-chicago-chronos2")}
  out = []
  for fname, r in runs.items():
    if not r:
      continue
    for m in r["runs"][0]["scores"]:
      acc = [x["scores"][m]["accuracy"] for x in r["runs"]]
      d = [x["scores"][m]["accuracy"] - x["scores"]["persistence"]["accuracy"] for x in r["runs"]]
      label = (m if m in ("persistence", "seasonal_naive") else "TabFM direct classifier (no forecaster)"
               if m == "gw_tabfm_direct" else f"{fname}: {m.replace('timesfm', 'forecast')}")
      if m in ("persistence", "seasonal_naive") and fname != "TimesFM 3.0 (non-commercial)":
        continue
      out.append((label, _ms(acc), _ms(d) if m != "persistence" else ""))
  return out


def wells_rows():
  out = []
  for name, run in (("TabFM v1", "wells-northsea"), ("TabICLv2", "p5-wells-tabicl"), ("Mitra", "p5-wells-mitra"), ("Mitra 50-step fine-tune", "p5-wells-mitra_ft")):
    r = _load(run)
    if not r:
      continue
    for m in r["time"]:
      if m == "sizes" or (name != "TabFM v1" and not m.startswith("tabfm")):
        continue
      label = m if not m.startswith("tabfm") else f"{name}: {m.replace('tabfm_', '')}"
      blk = r["block"][m]["depth"]["rmse"]
      out.append((label, f"{r['time'][m]['depth']['rmse']:.1f}", f"{blk:.1f}" if blk < 1e4 else "failed"))
  return out


REAL_KEY = {"continuous": "rmse", "binary": "log_loss", "count": "poisson_deviance"}


def real_rows(dataset):
  """Phase 5 step 2: one dataset in its native task; each method paired against arcpy GWR by seed."""
  task = data.REAL[dataset]
  key = REAL_KEY[task]
  run = lambda grp, s: _load_json(f"p5-real-{grp}/{dataset}_s{s}.json")
  arc = [forest_scores(f"{dataset}_{task}", s) for s in SEEDS]
  get = lambda grp, m: [r["oos"][m][key] if r and m in r["oos"] else None for r in (run(grp, s) for s in SEEDS)]
  rows = {
      "arcpy GWR (Pro 3.8.1)": [a.get("arcpy_gwr", {}).get(key) for a in arc],
      # baselines-gwrfix: BINARY/COUNT reruns with the 110242 rule (gwr-cuda PR #10)
      "GWR, gwr-cuda refit at each new point": get("baselines-gwrfix" if run("baselines-gwrfix", 0) else "baselines", "gwr"),
      "arcpy Forest-based": [a.get("arcpy_forest_based", {}).get(key) for a in arc],
      "arcpy Gradient Boosted": [a.get("arcpy_gradient_boosted", {}).get(key) for a in arc],
      "Global linear / GLM": get("baselines", "global_linear"),
      "TabFM v1 (non-commercial)": get("tabfm", "tabfm_global_xy"),
      "TabICLv2 (BSD-3)": get("tabicl", "tabfm_global_xy"),
      "Mitra (Apache-2.0), zero-shot": get("mitra", "tabfm_global_xy"),
  }
  for emb, name in (("satclip", "+ SatCLIP embedding (16 PCA)"), ("pdfm_lite", "+ pdfm_lite embedding (16)"),
                    ("lagx", "+ neighbor-mean covariates (control)")):
    v = get(f"tabicl-{emb}", f"tabfm_{emb}_xy")
    if any(x is not None for x in v):
      rows[f"TabICLv2 {name}"] = v
  if dataset in ("places", "election"):  # public county outside signals (bench_real --emb outside / outpc5)
    arc_o = [forest_scores(f"{dataset}-outside_{task}", s) for s in SEEDS]
    arc_p = [forest_scores(f"{dataset}-outpc5_{task}", s) for s in SEEDS]
    extra = {
        "arcpy GWR + outside signals (5 PCs)": [a.get("arcpy_gwr", {}).get(key) for a in arc_p],
        "arcpy GWR + outside signals (24 columns)": [a.get("arcpy_gwr", {}).get(key) for a in arc_o],
        "GWR, gwr-cuda refit + outside signals (5 PCs)": get("baselines-outpc5-gwr", "gwr_outpc5"),
        "GWR, gwr-cuda refit + outside signals (24 columns)": get("baselines-outside-gwr", "gwr_outside"),
        "arcpy Forest-based + outside signals": [a.get("arcpy_forest_based", {}).get(key) for a in arc_o],
        "Global linear / GLM + outside signals": get("baselines-outside-gwr", "global_linear_outside"),
        "TabFM v1 + outside signals": get("tabfm-outside", "tabfm_outside_xy"),
        "TabICLv2 + outside signals": get("tabicl-outside", "tabfm_outside_xy"),
    }
    rows.update({k: v for k, v in extra.items() if any(x is not None for x in v)})
  if dataset in data.REAL_EXPOSURE:  # bench_real --rate: predict y / exposure, multiply back
    for grp, name in (("tabfm", "TabFM v1"), ("tabicl", "TabICLv2"), ("mitra", "Mitra")):
      rows[f"{name}, rate target (y / expected)"] = get(f"{grp}-rate", "tabfm_rate_xy")
  base = rows["arcpy GWR (Pro 3.8.1)"]
  out = []
  for name, v in rows.items():
    d = [a - b for a, b in zip(v, base) if a is not None and b is not None] if name != "arcpy GWR (Pro 3.8.1)" else []
    out.append((name, _ms(v), _ms(d) if d else ""))
  return task, key, out


FORECASTERS12 = (("timesfm25", "TimesFM 2.5"), ("chronos2", "Chronos-2"), ("timesfm3", "TimesFM 3.0"))


def chicago12_rows():
  """12 origins x 6 crime types: plain forecast route minus each naive baseline, paired by origin.
  Rows give both baselines: seasonal crimes (assault, battery) make persistence weak."""
  out, pooled = [], {(f, b): [] for f, _ in FORECASTERS12 for b in ("persistence", "seasonal_naive")}
  for crime in data.CHICAGO_CRIMES:
    cells, base = [], {}
    for f, _ in FORECASTERS12:
      r = _load(f"p5-chicago12-{crime}-{f}")
      if not r:
        cells.append("–")
        continue
      runs, parts = r["runs"], []
      for b in ("persistence", "seasonal_naive"):
        base[b] = [x["scores"][b]["accuracy"] for x in runs]
        d = [x["scores"]["timesfm"]["accuracy"] - x["scores"][b]["accuracy"] for x in runs]
        pooled[(f, b)] += d
        parts.append(_ms(d).replace(" (n=12)", ""))
      cells.append(" / ".join(parts))
    out.append((crime.replace("_", " "), *(_ms(base[b]).replace(" (n=12)", "") if b in base else "–"
                                           for b in ("persistence", "seasonal_naive")), *cells))
  out.append(("all types (pooled origins)", "", "", *[
      " / ".join(_ms(pooled[(f, b)]) for b in ("persistence", "seasonal_naive")) if pooled[(f, "persistence")] else "–"
      for f, _ in FORECASTERS12]))
  return out


def _load_json(p):
  p = R / p
  return json.loads(p.read_text()) if p.exists() else None


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=R / "p5-comparison.md")
  args = ap.parse_args(argv)
  md = ["# Phase 5 step 1: open-weight models against TabFM and arcpy", "",
        "Same spatial block folds and seeds for every method. Lower is better in Phase 1 and NorthSea; "
        "higher is better in Phase 2. Mean ± standard error over seeds (n = seeds available).", ""]
  for dataset in ("synthetic", "georgia"):
    for task in ("continuous", "binary"):
      key, rows = phase1_rows(dataset, task)
      md += [f"## {dataset} {task} ({key})", "", "| Method | Score | vs arcpy GWR (paired) |", "|---|---|---|"]
      md += [f"| {a} | {b} | {c} |" for a, b, c in rows] + [""]
  md += ["# Phase 5 step 2: real datasets, native task", "",
         "Sources and feature choices: `docs/datasets.md`. Sets over 10,000 rows are a fixed 10k sample.", ""]
  for dataset in data.REAL:
    task, key, rows = real_rows(dataset)
    md += [f"## {dataset} {task} ({key})", "", "| Method | Score | vs arcpy GWR (paired) |", "|---|---|---|"]
    md += [f"| {a} | {b} | {c} |" for a, b, c in rows] + [""]
  md += ["## Chicago hot spot category forecast, 8 origins (accuracy)", "",
         "| Method | Accuracy | vs persistence (paired) |", "|---|---|---|"]
  md += [f"| {a} | {b} | {c} |" for a, b, c in phase2_rows()] + [""]
  md += ["## Chicago, 12 origins x 6 crime types: forecast accuracy minus naive baselines (paired by origin)", "",
         "Each forecaster cell: minus persistence / minus seasonal naive (same month last year). Plain forecast route "
         "(no covariates), h = 6, window 36. Pooled SE treats the 72 type-origin pairs as independent, which overstates certainty.", "",
         "| Crime type | Persistence accuracy | Seasonal naive accuracy | " + " | ".join(n for _, n in FORECASTERS12) + " |",
         "|---|---|---|---|---|---|"]
  md += ["| " + " | ".join(r) + " |" for r in chicago12_rows()] + [""]
  md += ["## NorthSea water depth (RMSE, m)", "", "| Method | Wells from 2010 | Block folds |", "|---|---|---|"]
  md += [f"| {a} | {b} | {c} |" for a, b, c in wells_rows()] + [""]
  args.out.write_text("\n".join(md))
  print("\n".join(md))


if __name__ == "__main__":
  main()
